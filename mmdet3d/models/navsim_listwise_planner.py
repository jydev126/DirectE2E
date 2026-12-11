"""Freeze and lock the complete depth generator, including its native scorer."""
import torch
from torch import nn

from .fbbev.planner_head.navsim_listwise_scorer import NavsimListwiseScorer


class NavsimListwisePlanner(nn.Module):
    def __init__(self, generator, scorer=None):
        super().__init__()
        self.generator = generator.requires_grad_(False).eval()
        self.scorer = NavsimListwiseScorer() if scorer is None else scorer

    def train(self, mode=True):
        super().train(mode)
        self.generator.eval()
        return self

    @torch.no_grad()
    def frozen_bev(self, features):
        self.generator.eval()
        return self.generator.encode_bev(features).detach()

    @torch.no_grad()
    def online(self, features):
        self.generator.eval()
        return self.generator(features, return_details=True)

    def forward(self, features, canonical_poses):
        return self.scorer(self.frozen_bev(features), canonical_poses.detach(), features['ego_status'], features['command'])
