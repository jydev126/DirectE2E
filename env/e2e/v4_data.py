"""Common NAVSIM geometry reader. New loaders should use V41Dataset with collate."""
import torch
from env.e2e.v4_1.data import V41Dataset, collate, collate_labels
from env.e2e.v4_1.recipes import GT
from env.e2e.v4_1.io import ROOT, sha


class V4Dataset(V41Dataset):
    """Support callers of default_collate without losing a single annotated object."""
    def __init__(self, cfg, split):
        if sha(ROOT/'release.json') != GT:
            raise ValueError('Unexpected NAVSIM GT release')
        super().__init__(cfg, split)

    def labels(self, index, target):
        y = super().labels(index, target)
        extra = self.capacity - len(y['future_boxes'])
        if extra:
            y['future_boxes'] = torch.nn.functional.pad(y['future_boxes'], (0,0,0,0,0,extra))
            y['future_valid'] = torch.nn.functional.pad(y['future_valid'], (0,0,0,extra))
        return y
