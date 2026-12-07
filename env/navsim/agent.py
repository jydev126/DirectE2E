"""NAVSIM v1 AbstractAgent for a DirectE2E NAVSIM training checkpoint."""
import json
from pathlib import Path

import torch
from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import AgentInput, Trajectory

from env.navsim.data import features, sensor_config
from env.navsim.visual_config import validate_visual_checkpoint
from mmdet3d.models.navsim_planner import NavsimPlanner


class DirectE2EAgent(AbstractAgent):
    def __init__(self, checkpoint_path: str, weights: str = "ema", device: str = "cuda", trajectory_audit_path: str = None):
        super().__init__(requires_scene=False)
        if weights not in ("ema", "model"):
            raise ValueError("Choose ema or model weights from the NAVSIM checkpoint")
        self.checkpoint_path = Path(checkpoint_path)
        self.weights = weights
        self.device = torch.device(device)
        self.trajectory_audit_path = trajectory_audit_path

    def name(self):
        return type(self).__name__

    def get_sensor_config(self):
        return sensor_config()

    def initialize(self):
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        validate_visual_checkpoint(checkpoint)
        torch.backends.cuda.matmul.allow_tf32 = checkpoint['config'].get('tf32_matmul', False)
        torch.backends.cudnn.allow_tf32 = checkpoint['config'].get('tf32_cudnn', True)
        self.planner = NavsimPlanner(checkpoint["config"]["visual_config"])
        self.planner.load_state_dict(checkpoint[self.weights], strict=True)
        self.planner.to(self.device).eval()

    @torch.inference_mode()
    def compute_trajectory(self, agent_input: AgentInput) -> Trajectory:
        inputs = {k: v[None].to(self.device) for k, v in features(agent_input).items()}
        poses = self.planner(inputs)[0].cpu()
        if not torch.isfinite(poses).all():
            raise ValueError("Nonfinite NAVSIM trajectory")
        if self.trajectory_audit_path is not None:
            with Path(self.trajectory_audit_path).open("a") as stream:
                stream.write(json.dumps(poses.tolist(), allow_nan=False) + "\n")
        return Trajectory(poses=poses.numpy())
