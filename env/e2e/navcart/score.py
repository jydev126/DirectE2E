"""Reuse the locked v1 and reactive v2.2 protocols, with configurable model roots."""
import sys
from pathlib import Path
import os
from env.e2e import v4l_score as legacy
from .watch import digest, load


def main():
    cfg,method,mode = sys.argv[1:]
    assert method in ('v4l','navcart') and os.environ['CUDA_VISIBLE_DEVICES']==''
    legacy.ROOT = Path(load(cfg)['eval_dir'])
    legacy.TRAIN = Path(load(cfg)['work_dir'])/'train'
    legacy.METHOD = method
    ck = load(legacy.TRAIN/'best.json')['checkpoint_sha256']
    assert digest(legacy.TRAIN/'best.pth')==ck
    root = legacy.ROOT/('navtest' if mode=='navtest' else 'navhard/'+mode)
    for i in range(8):
        shard = root/f'rank_{i}.npz'
        stamp = load(shard.with_suffix('.json'))
        assert stamp['sha256']==digest(shard) and stamp['binding']['checkpoint']==ck
        assert stamp['binding']['config']==digest(cfg) and stamp['binding']['mode']==mode
    if mode=='navtest':
        legacy.navtest(ck)
    else:
        import score
        globals()['Replay'] = score.Replay
        legacy.hard(mode,ck)


if __name__=='__main__':
    main()
