"""Read-only, node-guarded V4-A preflight. Never signal or reconfigure a peer."""
import json
import os
from pathlib import Path
import sys
import time

from env.navsim.device_guard import initialize_guard, verify_device_nodes

PHYSICAL = (4, 5, 6, 7)
V5 = Path('work_dirs/e2e/navsim_v5c_scratch')


def process_inventory():
    # This SDK opens all visible nodes for each rank. An open descriptor
    # alone is not a per-card memory attribution.
    allowed = {f'/dev/alixpu_ppu{i}': i for i in PHYSICAL}
    peers = []
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if int(proc.name) == os.getpid() or proc.stat().st_uid != os.getuid():
                continue
            ids = set()
            for fd in (proc/'fd').iterdir():
                try:
                    path = os.readlink(fd)
                except FileNotFoundError:
                    continue
                if path in allowed:
                    ids.add(allowed[path])
            if not ids:
                continue
            cmd = (proc/'cmdline').read_bytes().split(b'\0')
            kind = 'v5c' if b'env.e2e.v5c_train' in cmd else 'other'
            peers.append(dict(pid=int(proc.name), physical=sorted(ids), job=kind))
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return peers


def exclusive_idle(devices, peers):
    # The SDK reports up to ~18 MiB above nominal capacity when completely
    # idle. Match the V5-C idle check and retain the raw byte counts.
    return (not peers and [d['physical'] for d in devices] == list(PHYSICAL)
            and all(not d['pids'] and d['free_bytes'] >= d['total_bytes'] > 0 for d in devices))


def verify_exclusive_worker(launcher_pid, free_gib, capacity_gib):
    """Allow just the current torchrun family between preflight and NCCL init."""
    if os.getppid() != launcher_pid or free_gib < capacity_gib-1:
        raise RuntimeError('Unexpected training parent or occupied PPU')
    for peer in process_inventory():
        if peer['pid'] == launcher_pid:
            continue
        proc = Path('/proc')/str(peer['pid'])
        try:
            parent = int((proc/'status').read_text().split('PPid:')[1].split()[0])
            cmd = (proc/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError, ProcessLookupError):
            continue
        if parent != launcher_pid or b'env.e2e.v4a_train' not in cmd:
            raise RuntimeError(f"Unexpected PPU peer {peer['pid']} before NCCL")


def check(stage, path, exclusive=False):
    import torch
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '4,5,6,7':
        raise RuntimeError('Use the guarded launcher')
    initialize_guard()
    peers = process_inventory()
    if exclusive and stage != 'frozen':
        raise ValueError('Exclusive NCCL is restricted to reviewed frozen training')
    expected = json.loads(Path('work_dirs/navsim/v2a/physical_device_guard.json').read_text())['per_rank']
    devices = []
    minimum = {'units': 41, 'attribution': 76, 'frozen': 48, 'stage4_detach_depth': 60}[stage]
    for i, physical in enumerate(PHYSICAL):
        uuid = str(torch.cuda.get_device_properties(i).uuid)
        if (expected[i]['physical'], expected[i]['logical'], expected[i]['uuid']) != (physical, i, uuid):
            raise RuntimeError('Physical PPU identity mismatch')
        free, total = torch.cuda.mem_get_info(i)
        devices.append(dict(physical=physical, uuid=uuid, free_gib=free/2**30, capacity_gib=total/2**30,
                            free_bytes=free, total_bytes=total,
                            pids=[p['pid'] for p in peers if physical in p['physical']]))
    progress = V5/'train/iterations.jsonl'
    v5_step = None
    if progress.exists():
        with progress.open('rb') as f:
            f.seek(max(0, progress.stat().st_size-8192))
            for line in reversed(f.read().splitlines()):
                try:
                    v5_step = json.loads(line)['step']
                    break
                except (ValueError, KeyError):
                    continue
    ok = all(d['free_gib'] >= minimum for d in devices)
    if exclusive:
        ok = ok and exclusive_idle(devices, peers)
    proof = dict(stage=stage, time=time.time(), devices=devices, peers=peers, v5c_step=v5_step,
                 backend='nccl' if exclusive else 'gloo', exclusive=exclusive,
                 minimum_free_gib=minimum, nodes=verify_device_nodes(), passed=ok)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps(proof), flush=True)
    if not ok:
        raise RuntimeError('Insufficient memory or unexpected PPU peer. No worker launched.')


if __name__ == '__main__':
    check(sys.argv[1], Path(sys.argv[2]), exclusive=sys.argv[3:] == ['--exclusive-nccl'])
