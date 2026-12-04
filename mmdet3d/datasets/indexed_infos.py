"""Read-only, per-record annotation storage shared across forked workers.
Records are reconstructed independently, preserving dataset semantics without
retaining a multi-gigabyte Python object graph in every training rank/worker.
"""
import mmap
import pickle
from pathlib import Path
import numpy as np


class IndexedSerializedInfos:
    def __init__(self, annotation_path):
        annotation_path = Path(annotation_path)
        self.path = annotation_path.with_suffix('.records')
        index = annotation_path.with_suffix('.record_index.npz')
        with np.load(index, allow_pickle=False) as arr:
            self.offsets = arr['offsets']
            self.starts = arr['starts']
            self.tokens = arr['tokens']
            self.version = str(arr['version'])
        assert len(self.offsets) == len(self.tokens) + 1
        assert len(self.starts) == len(self.tokens) and self.starts[0]
        assert self.path.stat().st_size == self.offsets[-1]
        self._mapping = None

    def __len__(self):
        return len(self.tokens)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_mapping'] = None
        return state

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        index = int(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self._mapping is None:
            with self.path.open('rb') as f:
                self._mapping = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        beg, end = int(self.offsets[index]), int(self.offsets[index+1])
        info = pickle.loads(self._mapping[beg:end])
        assert info['token'] == self.tokens[index]
        return info
