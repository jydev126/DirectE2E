"""NAVSIM v1 AbstractAgent for a DirectE2E NAVSIM training checkpoint."""
import json
from pathlib import Path

import numpy as np
import torch
from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import AgentInput, Trajectory

from env.navsim.data import features, sensor_config
from env.navsim.visual_config import validate_visual_checkpoint
from mmdet3d.models.navsim_planner import NavsimPlanner


class DirectE2EAgent(AbstractAgent):
    def __init__(self, checkpoint_path: str, weights: str = "ema", device: str = "cuda", trajectory_audit_path: str = None, enable_momentum: bool = False, raw_output_path: str = None, scoring_mode: str = "expected_pdms"):
        super().__init__(requires_scene=False)
        if weights not in ("ema", "model"):
            raise ValueError("Choose ema or model weights from the NAVSIM checkpoint")
        self.checkpoint_path = Path(checkpoint_path)
        self.weights = weights
        self.device = torch.device(device)
        self.trajectory_audit_path = trajectory_audit_path
        self.raw_output_path = raw_output_path
        self.scoring_mode = scoring_mode
        if enable_momentum:
            raise ValueError('Single-token Agent cannot maintain cross-call momentum')

    def name(self):
        return type(self).__name__

    def get_sensor_config(self):
        return sensor_config()

    def initialize(self):
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        validate_visual_checkpoint(checkpoint)
        torch.backends.cuda.matmul.allow_tf32 = checkpoint['config'].get('tf32_matmul', False)
        torch.backends.cudnn.allow_tf32 = checkpoint['config'].get('tf32_cudnn', True)
        arch = checkpoint['config'].get('arch_version', 'v1')
        state = checkpoint[self.weights]
        if arch == 'v2a':
            from env.navsim.device_guard import initialize_guard
            if self.device.type == 'cuda':
                initialize_guard()
            from mmdet3d.models.navsim_planner_v2a import NavsimPlannerV2A
            num_quality = int(state['planner_head.safe.1.2.bias'].shape[0])
            self.planner = NavsimPlannerV2A(checkpoint['config']['visual_config'],
                state['planner_head.anchors_64_disp'], auxiliary=False,
                scoring_mode=self.scoring_mode, num_quality=num_quality)
            state = {k: v for k, v in state.items() if not k.startswith('aux_heads.')}
        elif arch == 'v1':
            self.planner = NavsimPlanner(checkpoint["config"]["visual_config"])
        else:
            raise ValueError(f'Unsupported checkpoint architecture: {arch}')
        self.planner.load_state_dict(state, strict=True)
        self.planner.to(self.device).eval()

    @torch.inference_mode()
    def compute_trajectory(self, agent_input: AgentInput) -> Trajectory:
        inputs = {k: v[None].to(self.device) for k, v in features(agent_input).items()}
        if self.raw_output_path:
            output = self.planner(inputs, return_details=True)
            poses = output['poses'][0].cpu()
            parts = [poses.reshape(-1)]
            for layer in output['layers']:
                parts.extend(layer[key][0].reshape(-1).cpu() for key in ('disp', 'traj', 'heading'))
            parts.extend(output[key][0].reshape(-1).cpu() for key in ('z_safe', 'z_im', 'score', 'selected'))
            raw = torch.cat([part.float() for part in parts]).numpy()
            if not np.isfinite(raw).all():
                raise ValueError('Nonfinite NAVSIM raw head output')
            with Path(self.raw_output_path).open('ab') as stream:
                np.save(stream, raw, allow_pickle=False)
        else:
            poses = self.planner(inputs)[0].cpu()
        if not torch.isfinite(poses).all():
            raise ValueError("Nonfinite NAVSIM trajectory")
        if self.trajectory_audit_path is not None:
            with Path(self.trajectory_audit_path).open("a") as stream:
                stream.write(json.dumps(poses.tolist(), allow_nan=False) + "\n")
        return Trajectory(poses=poses.numpy())
