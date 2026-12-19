"""Guard physical RTX identities before allocation and after CUDA initialization."""
import os
from pathlib import Path
import subprocess

import torch
from .common import base


def inventory():
    lines = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.used,utilization.gpu',
                                     '--format=csv,noheader,nounits'], text=True)
    return [line.split(', ') for line in lines.splitlines()]


def idle(n):
    rows = inventory()[:n]
    if len(rows) != n or any(int(i) != j or 'RTX 5090' not in model or int(used) > 100 or int(util)
                             for j, (i, uid, model, used, util) in enumerate(rows)):
        raise RuntimeError(f'Expected idle RTX 5090 cards: {rows}')
    return ','.join(r[1] for r in rows)


def setup(teacher=False):
    rank, count = int(os.environ['LOCAL_RANK']), int(os.environ['WORLD_SIZE'])
    expected = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if (count != 8 or int(os.environ['RANK']) != rank
            or torch.cuda.device_count() != count or expected != [r[1] for r in inventory()[:count]]
            or Path(os.environ['VIRTUAL_ENV']).name != '.venv-5090'):
        raise RuntimeError('Unexpected CUDA assignment')
    # A second process may have started during torchrun / import latency.
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader'], text=True)
    for line in apps.splitlines():
        uid, pid = line.split(', ')
        if uid == expected[rank] and int(pid) != os.getpid():
            raise RuntimeError(f'GPU {rank} acquired during launch, aborting')
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    uuid = 'GPU-'+str(torch.cuda.get_device_properties(rank).uuid).removeprefix('GPU-')
    if uuid != expected[rank]:
        raise RuntimeError((uuid, expected))
    base.precision()
    if teacher:
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    return device, dict(physical=rank, uuid=uuid, deterministic=torch.are_deterministic_algorithms_enabled(),
                        tf32=torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32,
                        math_only=torch.backends.cuda.math_sdp_enabled() and not (
                            torch.backends.cuda.flash_sdp_enabled() or torch.backends.cuda.mem_efficient_sdp_enabled()
                            or torch.backends.cuda.cudnn_sdp_enabled()))


def verify_proofs(peers, teacher=False):
    gpus = inventory()
    return (len(peers) == 8 and all(
        (p['physical'], p['uuid']) == (i, gpus[i][1]) and p['deterministic'] and not p['tf32']
        and p['math_only'] != teacher and 0 < p['peak_gib'] < 85 for i, p in enumerate(peers)))


if __name__ == '__main__':
    import sys
    print(idle(int(sys.argv[1])))
