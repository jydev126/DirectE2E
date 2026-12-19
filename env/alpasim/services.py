"""Local mainline SQP + CAT-K services with a NuPlan scene backend."""

import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import grpc
import numpy as np
import torch
import yaml
from alpasim_controller.mpc_controller import ControllerConfig, MPCGains
from alpasim_controller.server import VDCSimService
from alpasim_grpc.v0 import controller_pb2_grpc, traffic_pb2, traffic_pb2_grpc
from alpasim_trafficsim.grpc.catk_servicer import CatkTrafficServicer
from alpasim_trafficsim.grpc.config import CatkConfig, CatkModelConfig
from alpasim_trafficsim.grpc.pipeline.env_builder import parse_object_id
from alpasim_trafficsim.grpc.pipeline.laneline_elevation import agent_center_z_from_nearest_lanelines
from alpasim_trafficsim.grpc.session import factory
from alpasim_utils.geometry import pose_to_grpc_at_time

from .assets import HOT
from .subset import PILOT


def config():
    path = Path(os.environ["ALPASIM_RUNTIME"]) / "services/src/wizard/configs/controller"
    default = yaml.safe_load((path / "default.yaml").read_text())
    sqp = yaml.safe_load((path / "sqp.yaml").read_text())
    assert sqp.pop("defaults") == ["default", "_self_"]
    gains = MPCGains(**(default.pop("gains") | sqp.pop("gains")))
    return ControllerConfig(**(default | sqp), gains=gains)


class NuPlanTraffic(CatkTrafficServicer):
    def _build_session(self, request, context):
        seed = int(request.random_seed)
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        print("CAT-K seed", seed, flush=True)
        scene = request.scene_id
        if scene not in self.scenes:
            context.abort(grpc.StatusCode.NOT_FOUND, scene)
        base = torch.load(HOT / "catk" / (scene + ".pt"), map_location="cpu", weights_only=True)
        if base["metadata"]["scene_id"] != scene:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Scene mismatch")
        # NuPlan uses hex track tokens. The two official fallbacks differ by one.
        # Give CAT-K a one-to-one numeric join, keeping original IDs on the wire.
        ids = base["env"]["agent_object_ids"]
        actors = [o.object_id for o in request.logged_object_trajectories if o.object_id != "EGO"]
        if len(set(actors)) != len(actors) or not set(actors) <= set(ids):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Actor mismatch")
        join = {name: parse_object_id(name, i + 1) for i, name in enumerate(actors)}
        if len(set(join.values())) != len(actors):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Non-unique tracking ids")
        base["agents"]["track_ids"] = torch.tensor(
            [join.get(k, -1 - i) for i, k in enumerate(ids)], dtype=torch.long
        )
        state = factory.build_session_state(
            request,
            base_env_data=base,
            dt_us=self._dt_us,
            minimum_history_length=self._minimum_history_length,
        )
        actual = state.env_data["agents"]["class_ids"].tolist()
        expected = [int(base["agents"]["class_ids"][ids.index(k)]) for k in actors]
        if expected != actual:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Class alignment failed")
        # This worker serves one episode. Keep the ownership clock separate
        # from the 16-slot model window. An interpolated shutter endpoint
        # is not another native observation.
        if self._catk_predictor.min_valid_history_steps != 5 or self._dt_us != 100_000:
            raise ValueError("Unexpected CAT-K observation contract")
        self.session = request.session_uuid
        self.owned = set()
        self._preprocess_session_map(state.env_data)
        return state

    def _simulate_logged_replay(self, *, session_state, session_uuid, query_ts_us):
        # NuPlan timestamps start at zero. The upstream unsigned 16-sample
        # replay window would begin at -983 ms on the first camera update.
        # Shorten only the two unscored replay windows. Never pad model history.
        from alpasim_trafficsim.grpc.pipeline.response_builder import (
            build_simulation_response,
        )
        from alpasim_trafficsim.grpc.session.history import build_resampled_env_data

        first = factory.first_ego_pose_ts_us(session_state.closed_loop_trajectories)
        available = 1 + (query_ts_us - first) // self._dt_us
        if available >= self._minimum_history_length:
            return super()._simulate_logged_replay(
                session_state=session_state, session_uuid=session_uuid, query_ts_us=query_ts_us
            )
        if available < 1 or query_ts_us >= session_state.handover_time_us:
            raise ValueError("Incomplete CAT-K handover history")
        data = build_resampled_env_data(
            session_state, end_ts_us=query_ts_us, history_steps=available, dt_us=self._dt_us
        )
        response, _ = build_simulation_response(
            session_uuid=session_uuid,
            env_data=data,
            query_ts_us=query_ts_us,
            future_step_indices=[],
            dt_us=self._dt_us,
            minimum_history_length=available,
        )
        session_state.current_ts_us = query_ts_us
        session_state.env_data = data
        return response

    def _apply_model_predictions(self, *, session_state, future_step_indices):
        env = session_state.env_data
        valid = env["agents"]["valid_mask"][:, : int(env["env"]["curr_t"]) + 1]
        active = valid[:, -1]
        sparse = active & (valid.sum(1) < self._catk_predictor.min_valid_history_steps)
        names = env["env"]["agent_object_ids"]
        counts = {names[i]: int(valid[i].sum()) for i in active.nonzero().flatten().tolist()}
        if counts.keys() != session_state.closed_loop_trajectories.keys() - {"EGO"} or sparse.any():
            raise ValueError(f"Unexpected CAT-K inputs at {session_state.current_ts_us}: {counts}")
        self.calls.append(dict(anchor=int(session_state.current_ts_us), history=counts))
        # The NuPlan lane surface and logged vehicle centers do not share
        # an absolute height datum. Retain CAT-K's relative road elevation
        # change from the observed center instead of snapping to lane z + h/2.
        agents = env["agents"]
        origin = agents["xyz"][:, int(env["env"]["curr_t"])]
        ground_center = agent_center_z_from_nearest_lanelines(
            env["map"],
            origin[:, :2],
            agent_lwh=agents["lwh"],
            valid_mask=active,
            fallback_z=origin[:, 2],
        )
        offset = origin[:, 2] - ground_center
        steps = super()._apply_model_predictions(
            session_state=session_state, future_step_indices=future_step_indices
        )
        if not steps:
            raise ValueError("CAT-K returned no forecast")
        # Independent of trajectory merging, RPC interpolation and transport.
        # Record the official XY results at 10 Hz, starting with the input origin.
        self.calls[-1]["model_xy"] = {
            name: agents["xyz"][i, [steps[0] - 1, *steps], :2].tolist()
            for i, name in enumerate(names)
            if name in counts
        }
        for idx in steps:
            keep = agents["valid_mask"][:, idx]
            if not torch.equal(keep, active):
                raise ValueError("Prediction mask differs from the handed-over population")
            agents["xyz"][keep, idx, 2] += offset[keep]
        print(
            "model",
            session_state.current_ts_us,
            "steps",
            len(steps),
            "active",
            int(active.sum()),
            "sparse_history_hold",
            int(sparse.sum()),
            "held_actors",
            [env["env"]["agent_object_ids"][i] for i in sparse.nonzero().flatten().tolist()],
            flush=True,
        )
        return steps

    @staticmethod
    def _insert_observation(tr, stamp):
        if stamp in tr.timestamps_us:
            return tr
        point = type(tr).from_poses(np.array([stamp], dtype=np.uint64), [tr.interpolate_pose(stamp)])
        return (
            tr.filter(tr.timestamps_us < stamp)
            .append(point)
            .append(tr.filter(tr.timestamps_us > stamp))
        )

    def _prepare_handover(self, state):
        start = int(state.handover_time_us)
        self.release, self.short = {}, []
        tracks = state.closed_loop_trajectories
        for key, tr in tracks.items():
            if key == "EGO":
                continue
            stamps = tr.timestamps_us
            knots = stamps[stamps % self._dt_us == 0]
            if len(knots) < 5:
                self.short.append(key)
                continue
            anchor = max(start, int(knots[4]))
            if anchor not in tr.time_range_us:
                continue  # Gone before the end of global warm-up.
            self.release[key] = anchor
            # Drop the entire logged suffix once, BEFORE the first forecast.
            # No backup trajectory is retained by the adapter.
            tr = self._insert_observation(tr, anchor)
            tracks[key] = tr.filter(tr.timestamps_us <= anchor)

    def _forecast(self, request, context, state, anchor, targets):
        # Missing tracks are resampled by the official history builder as
        # all-invalid. Pending actors cannot trigger inference or a static hold.
        tracks = state.closed_loop_trajectories
        window = replace(
            state,
            current_ts_us=anchor,
            closed_loop_trajectories={k: tracks[k] for k in self.owned | targets | {"EGO"}},
        )
        result = super()._simulate_session(request, context, window)
        if context.code() not in (None, grpc.StatusCode.OK):
            context.abort(context.code(), "CAT-K prediction failed")
        updates = {u.object_id: u for u in result.object_trajectory_updates}
        if updates.keys() != self.owned | targets:
            context.abort(grpc.StatusCode.DATA_LOSS, "Incomplete CAT-K response")
        # Auxiliary calls use committed neighbours for context. Only the
        # first forecast for each newcomer is committed from such a call.
        for name in targets:
            tr = window.closed_loop_trajectories[name]
            tracks[name] = tr.filter(tr.timestamps_us <= request.time_query_us)
        return window, {k: updates[k] for k in targets}

    def _simulate_session(self, request, context, session_state):
        now = int(request.time_query_us)
        prev = int(session_state.current_ts_us)
        start = int(session_state.handover_time_us)
        tracks_by_id = session_state.closed_loop_trajectories
        arrivals = {}
        if request.session_uuid != self.session or any(
            u.object_id != "EGO" for u in request.object_trajectory_updates
        ):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Unexpected session or actor update")
        if now <= start:
            result = super()._simulate_session(request, context, session_state)
            updates = {u.object_id: u for u in result.object_trajectory_updates}
        else:
            if prev == start:
                self._prepare_handover(session_state)
            self.calls = []
            released, groups = {}, {}
            for name, anchor in self.release.items():
                if name not in self.owned and anchor < now:
                    if anchor < prev:
                        raise ValueError("Late CAT-K handover")
                    groups.setdefault(anchor, set()).add(name)
                    released[name] = anchor
            for name, tr in tracks_by_id.items():
                if (
                    name != "EGO"
                    and prev < int(tr.timestamps_us[0]) <= now
                    and (now in tr.time_range_us or name in released)
                ):
                    prior = tr.timestamps_us[tr.timestamps_us < now]
                    arrivals.setdefault(int(prior[-1]), set()).add(name)
            self.owned.update(groups.pop(prev, set()))
            main, updates = self._forecast(request, context, session_state, prev, self.owned)
            for anchor, names in sorted(groups.items()):
                _, incoming = self._forecast(request, context, session_state, anchor, names)
                self.owned.update(names)
                updates.update(incoming)
                print("catk_entry", now, anchor, sorted(names), flush=True)
            session_state.current_ts_us = now
            session_state.env_data = main.env_data
            tracks_by_id["EGO"] = main.closed_loop_trajectories["EGO"]
            predicted = sorted(updates)
            initializing = []
            for name, tr in tracks_by_id.items():
                if name == "EGO" or name in self.owned or now not in tr.time_range_us:
                    continue
                tr = self._insert_observation(tr, now)
                tracks_by_id[name] = tr
                update = traffic_pb2.ObjectTrajectoryUpdate(object_id=name)
                update.trajectory.poses.append(pose_to_grpc_at_time(tr.interpolate_pose(now), now))
                updates[name] = update
                initializing.append(name)
            event = dict(
                t=now,
                initializing=initializing,
                released=released,
                predicted=predicted,
                short_track_unhanded=self.short,
                calls=self.calls,
            )
            with (self.out / "handover.jsonl").open("a") as f:
                f.write(json.dumps(event, allow_nan=False) + "\n")
            result = traffic_pb2.TrafficReturn()
        for update in updates.values():
            poses = update.trajectory.poses
            if not poses or poses[0].timestamp_us != now:
                context.abort(grpc.StatusCode.DATA_LOSS, "Missing exact CAT-K timestamp")
            del poses[1:]
        # The challenge v0.54 client expects the query pose LAST. Forward
        # the already committed anchor of a newly visible actor as well.
        # This is transport only: do not merge it back into predictor state.
        for anchor, names in arrivals.items():
            for name in sorted(names):
                tr = session_state.closed_loop_trajectories[name]
                if not prev < anchor < now or anchor not in tr.timestamps_us:
                    context.abort(grpc.StatusCode.DATA_LOSS, "Missing entry anchor")
                point = pose_to_grpc_at_time(tr.interpolate_pose(anchor), anchor)
                updates[name].trajectory.poses.insert(0, point)
                print("entry_anchor", name, anchor, now, flush=True)
        tracks = {}
        for name, tr in session_state.closed_loop_trajectories.items():
            if name == "EGO":
                continue
            # Only committed history, including pre-handover observations.
            ts = tr.timestamps_us
            keep = ts <= now
            stamps = ts[keep]
            if len(stamps) and not np.all(np.diff(stamps.astype(np.int64)) > 0):
                context.abort(grpc.StatusCode.DATA_LOSS, f"Disordered timestamps for {name}")
            tracks[name] = dict(
                t=stamps.tolist(), xyz=tr.positions[keep].tolist(), yaw=tr.yaws[keep].tolist()
            )
        with (self.out / "tracks.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(t=now, tracks=tracks), allow_nan=False) + "\n")
        ids = session_state.env_data["env"]["agent_object_ids"]
        result = type(result)(object_trajectory_updates=[updates[k] for k in ids if k in updates])
        print(
            "traffic",
            request.time_query_us,
            len(result.object_trajectory_updates),
            "catk" if request.time_query_us > session_state.handover_time_us else "context",
            flush=True,
        )
        return result


class SQP(VDCSimService):
    def run_controller_and_vehicle(self, request, context):
        response = super().run_controller_and_vehicle(request, context)
        entry = dict(
            session=request.session_uuid,
            t=request.state.timestamp_us,
            end=request.future_time_us,
            solves=response.solver_stats.solve_count,
            failures=response.solver_stats.failed_solve_count,
        )
        with (self.out / "sqp.jsonl").open("a") as f:
            f.write(json.dumps(entry) + "\n")
        return response


def start(out, manifest=PILOT, controller_only=False):
    server = grpc.server(
        ThreadPoolExecutor(max_workers=1),
        options=[("grpc.so_reuseport", 0), ("grpc.max_receive_message_length", 64 << 20)],
    )
    controller = SQP(str(out), config())
    controller.out = out
    controller_pb2_grpc.add_VDCServiceServicer_to_server(controller, server)
    if not controller_only:
        assets = HOT.resolve() / "data/trafficsim-models"
        cfg = CatkConfig(
            device="cuda" if os.environ["CUDA_VISIBLE_DEVICES"] else "cpu",
            model=CatkModelConfig(
                config_path=str(assets / "catk_v120/config.yaml"),
                ckpt_path=str(assets / "catk_v120/latest.ckpt"),
                token_pkl_dir=str(assets / "tokens"),
            ),
        )
        traffic = NuPlanTraffic(server, catk_config=cfg)
        traffic.out = out
        traffic.scenes = set(json.loads(manifest.read_text())["scenes"])
        traffic_pb2_grpc.add_TrafficServiceServicer_to_server(traffic, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    return server, port


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--controller-only", action="store_true")
    parser.add_argument("--manifest", type=Path, default=PILOT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    service, port = start(args.out, args.manifest, args.controller_only)
    (args.out / "port").write_text(str(port))
    print("ready", port, "cuda_initialized", torch.cuda.is_initialized(), flush=True)
    service.wait_for_termination()
