"""Full, validation-only stopping and model selection."""
import json
import os
import subprocess
import sys
import numpy as np
import torch
import torch.distributed as dist

from env.e2e.v5b_val import pack_candidates, save_checkpoint
from env.e2e.v5c_val import update_curve
from .common import base, early_stop, read, save, sha
from .data import move_inputs


def validate(net, ema, opt, loader, device, cfg, out, epoch, step, writer):
    path = out/'val'/f'epoch_{epoch}'
    path.mkdir(exist_ok=True, parents=True)
    rank = device.index
    parts = []
    with torch.no_grad():
        ema.eval()
        scheduled = ema
        for x, batch_ids, _ in loader:
            batch = move_inputs(x, device)
            result = scheduled(**batch)
            if not parts:
                repeat = ema(**batch)
                if not all(torch.equal(repeat[k], result[k]) for k in ('poses','score','z_safe','z_im','selected')):
                    raise ValueError('EMA forward not repeatable')
            if not base.check_outputs(result) or torch.cuda.max_memory_allocated() >= cfg['peak_gib']*2**30:
                raise RuntimeError('Validation numerical or memory failure')
            parts.append(dict(index=batch_ids.numpy(), **pack_candidates(result)))
        del scheduled
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    tokens = [loader.dataset.records[i]['token'] for i in data['index']]
    # Retain the original four-stride official scoring format. Each pair of
    # eight-way ranks interleaves its disjoint samples, including the short tail.
    partial = path/f'part_{rank}.npz'
    np.savez(partial, tokens=tokens, **data)
    save(partial.with_suffix('.json'), dict(sha256=sha(partial), rank=rank))
    dist.barrier()
    if rank < 4:
        parts = []
        for worker in (rank, rank+4):
            other = path/f'part_{worker}.npz'
            if sha(other) != read(other.with_suffix('.json'))['sha256']:
                raise ValueError('Validation worker digest mismatch')
            with np.load(other) as f:
                np.testing.assert_array_equal(f['index'], np.arange(worker, 18179, 8))
                parts.append(dict(f))
        order = np.concatenate([p['index'] for p in parts]).argsort()
        data = {k: np.concatenate([p[k] for p in parts])[order] for k in parts[0]}
        tokens = data.pop('tokens')
        shard = path/f'rank_{rank}.npz'
        np.savez_compressed(shard, tokens=tokens, **data)
        save(shard.with_suffix('.json'), dict(sha256=sha(shard), rank=rank))
    dist.barrier()
    if rank == 0:
        save(path/'config.json', cfg)
        subprocess.run([sys.executable, '-B', '-m', 'env.e2e.v5c_val', 'score', '--path', str(path)],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1'), check=True)
        curve_path = out/'curve.json'
        curve = read(curve_path) if curve_path.exists() else []
        record = dict(epoch=epoch, step=step, **read(path/'metrics.json'))
        if record['slices']['all']['n'] != 18179:
            raise ValueError('Incomplete val')
        improved = update_curve(curve, record)
        stop = early_stop(curve)
        writer.add_scalar('val/consecutive_drops', 2 if stop else int(len(curve)>1 and
                          record['val_score'] < curve[-2]['val_score']), step)
        best = out/'best.ckpt'
        state = dict(ema=ema.state_dict(), raw=net.state_dict(), epoch=epoch, step=step, config=cfg,
                     val_score=record['val_score'], release=read(out/'release.json'))
        if improved:
            save_checkpoint(best, state)
        save_checkpoint(out/'last.ckpt', dict(**state, optimizer=opt.state_dict(),
                                             curve=curve, best_sha256=sha(best)))
        save(curve_path, curve)
        for key, value in record['metrics'].items():
            writer.add_scalar('val/'+key, value, step)
        writer.flush()
        print(json.dumps(curve[-1]), flush=True)
        if stop or epoch == cfg['epochs']:
            if stop:
                save(out/'early_stop.json', dict(epoch=epoch, step=step, scores=[r['val_score'] for r in curve[-3:]]))
            save(out/'completed.json', dict(reason='two_val_drops' if stop else 'epoch_limit',
                 validation_sha256=sha(__file__), best_checkpoint=str(best.resolve()), sha256=sha(best),
                 best=max(curve, key=lambda e: e['val_score']), curve=curve, last_sha256=sha(out/'last.ckpt')))
    dist.barrier()
    done = torch.tensor([int(rank == 0 and (out/'completed.json').exists())], device=device)
    dist.broadcast(done, src=0)
    return bool(done.item())
