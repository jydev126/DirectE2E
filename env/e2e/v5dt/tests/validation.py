"""CPU test of the eight-way shard order, best checkpoint and collective stop decision."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from env.e2e.v5b_val import merge_shards, val_records
from env.e2e.v5dt import val
from env.e2e.v5dt.common import WORK, config, read, save, sha


class FakeEMA(torch.nn.Module):
    def forward(self, ids):
        x = ids.float().view(-1, 1, 1).expand(-1, 8, 3)/10000
        return dict(layers=[], candidates=x[:,None].expand(-1,64,-1,-1), poses=x,
                    selected=torch.zeros_like(ids), score=torch.zeros(len(ids),64),
                    z_safe=torch.zeros(len(ids),64,3), z_im=torch.zeros(len(ids),64))


class FakeLoader:
    def __init__(self, records, rank):
        self.dataset = SimpleNamespace(records=records)
        self.ids = torch.arange(rank,len(records),8)

    def __iter__(self):
        yield dict(ids=self.ids), self.ids, {}


def main():
    cfg = config()
    records = val_records(cfg)
    tokens = np.asarray([r['token'] for r in records])
    ema = FakeEMA()
    with TemporaryDirectory(dir=WORK) as tmp:
        root = Path(tmp)
        save(root/'release.json', {})
        for epoch, score in enumerate([.70, .69, .69, .68, .67],1):
            def cpu_score(*args, **kwargs):
                path = root/f'val/epoch_{epoch}'
                table = merge_shards(path, tokens)
                np.testing.assert_array_equal(table['poses'][:,0,0], np.arange(18179,dtype='f')/10000)
                save(path/'metrics.json',dict(val_score=score,metrics={'PDMS':score},slices={'all':{'n':18179}}))

            with (patch.object(val.dist, 'barrier'), patch.object(val.dist, 'broadcast'),
                  patch.object(torch.cuda,'max_memory_allocated',return_value=0),
                  patch.object(val.subprocess,'run',side_effect=cpu_score)):
                for rank in reversed(range(8)):
                    done = val.validate(ema,ema,ema,FakeLoader(records,rank),torch.device('cpu',rank),
                                        cfg,root,epoch,epoch*2660,Mock())
            assert done == (epoch == 5)
        done = read(root/'completed.json')
        assert done['reason'] == 'two_val_drops' and done['best']['epoch'] == 1
        assert done['sha256'] == sha(root/'best.ckpt') and done['last_sha256'] == sha(root/'last.ckpt')
        assert read(root/'early_stop.json')['scores'] == [.69,.68,.67]
        print('PASS simulated 8 ranks, 18179 identifiers, tie reset, stop epoch 5, best epoch 1')


if __name__ == '__main__':
    main()
