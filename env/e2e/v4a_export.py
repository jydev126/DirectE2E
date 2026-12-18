"""Guarded V4-A Ep9 EMA inference. One set of navtest poses for both scoring protocols."""
import os
from pathlib import Path
import sys

import numpy as np
from env.e2e.listwise_cache import digest, immutable_json, read
from env.e2e.v4_navtest import DEFAULT, forward
from env.e2e.v4b_stage2 import metadata, write_arrays, EQ

ROOT = Path('eval_results/e2e/navsim_v4a_bnfix_frozen')
WORK = Path('work_dirs/e2e/navsim_v4a_bnfix_frozen')
HARD = ROOT.parent/'navsim_navhard_two_stage'
CK = 'fdacc21cd00ea394e6ced176d3ad0b64e226493e993e5999ed7e4f32defd4755'
METHOD = 'v4a_epoch_9'


class Mixed:
    def __init__(self, scenes, tokens, hw):
        self.scenes, self.tokens, self.hw = scenes, tokens, hw

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, i):
        import cv2
        from env.e2e.v4a_data import mixed_features
        cv2.setNumThreads(1)
        agent = self.scenes.get_agent_input_from_token(str(self.tokens[i]))
        return i, mixed_features(agent, self.hw)[0]


def hard_inputs(mode):
    sys.path.insert(0, str(HARD.resolve()))
    import protocol as p
    from env.e2e.v4b_hard import PROTOCOL, SCORER
    assert mode in ('smoke', 'full') and p.ROOT == HARD.resolve()
    assert digest(HARD/'protocol.py') == PROTOCOL and digest(HARD/'score.py') == SCORER
    plan = p.read_plan()
    assert read(p.CACHE/'completed.json')['plan'] == plan['binding'] == read(HARD/'full/v4/passed.json')['binding']
    assert p.identity(plan['records']) == plan['source']['records_sha256']
    tokens = p.flatten(plan['smoke'])
    if mode == 'full':
        smoke = read(ROOT/'navhard/smoke/passed.json')
        assert smoke['passed'] and smoke['valid'] == 32 and smoke['binding'] == plan['binding']
        first = set(tokens)
        tokens += [t for t in p.flatten(plan['groups']) if t not in first]
    assert len(tokens) == len(set(tokens)) == (32 if mode == 'smoke' else 5912)
    return p, plan, np.array(tokens)


def export(mode):
    import torch
    from torch.utils.data import DataLoader
    from env.e2e.v4_runtime import setup
    from env.e2e.v4a_runtime import config, build, sources
    from env.navsim.device_guard import verify_device_nodes
    torch.set_grad_enabled(False)
    device, proof = setup()
    rank = device.index
    assert int(os.environ['WORLD_SIZE']) == 4 and int(os.environ['RANK']) == rank
    assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
    assert torch.are_deterministic_algorithms_enabled() and not torch.is_autocast_enabled()
    cfg = config('frozen')
    assert not cfg['amp'] and cfg['energy'] == DEFAULT
    gate = read(WORK/'gate_100/summary.json')
    assert gate['passed'] and gate['updates'] == 100
    path = WORK/'train/epoch_9.ckpt'
    best = read(WORK/'train/best.json')
    assert digest(path) == CK == best['checkpoint_sha256'] and best['epoch'] == 9
    state = torch.load(path, map_location='cpu', weights_only=False)
    assert state['config'] == cfg and state['epoch'] == 9 and state['step'] == state['ema_updates'] == 23940
    model = build(cfg)
    model.load_state_dict(state['ema'], strict=True)
    del state
    model.to(device).eval().requires_grad_(False)
    assert not any(m.training for m in model.modules())
    source = sources()
    if mode == 'navtest':
        from env.e2e.v4a_validate import ValImages
        from env.navsim.data import sensor_config
        from navsim.common.dataloader import SceneLoader
        from navsim.common.dataclasses import SceneFilter
        ids = np.arange(rank, 32, 4)
        val = ValImages(cfg, 'val')
        x, _, _ = next(iter(DataLoader(val, batch_size=8, sampler=ids)))
        pred = forward(model, x, device)
        ref = ROOT/'epoch_9/scores.npz'
        assert digest(ref) == best['scores_sha256']
        with np.load(ref) as old:
            EQ(old['tokens'][ids], [val.tokens[i] for i in ids])
            EQ(old['selected'][ids], pred['selected'])
            EQ(old['poses'][ids], pred['poses64'][np.arange(8), pred['selected']])
        print('EMA replay exact', rank, len(ids))
        torch.distributed.init_process_group('nccl')
        torch.distributed.barrier()
        tokens, logs, _, spec = metadata()
        data = Path(os.environ['OPENSCENE_DATA_ROOT'])
        scenes = SceneLoader(data/'navsim_logs/test', data/'sensor_blobs/test', SceneFilter(**spec), sensor_config())
        assert set(scenes.tokens) == set(tokens)
        EQ(logs, [scenes.scene_frames_dicts[str(t)][3]['log_name'] for t in tokens])
        binding = best['scores_sha256']
        root = ROOT/mode
    else:
        p, plan, tokens = hard_inputs(mode)
        scenes = p.load_scenes(plan, True)
        binding = plan['binding']
        root = ROOT/'navhard'/mode
    root.mkdir(exist_ok=True, parents=True)
    loader = DataLoader(Mixed(scenes, tokens, tuple(cfg['v4a']['front_hw'])), batch_size=8,
                        sampler=range(rank, len(tokens), 4), num_workers=0 if mode == 'smoke' else 5, pin_memory=True)
    parts = []
    for i, (idx, x) in enumerate(loader):
        idx = idx.numpy()
        if mode != 'navtest':
            for key, field in [('ego_status', 'ego'), ('command', 'command')]:
                EQ(x[key].numpy(), [plan['records'][t][field] for t in tokens[idx]])
        result = forward(model, x, device)
        EQ(result['selected'], result['score'].argmax(1))
        parts.append(dict(index=idx, tokens=tokens[idx], **result))
        if i % 25 == 0:
            print('export', mode, rank, i, len(loader))
    out = root/f'rank_{rank}.npz'
    sha = write_arrays(out, **{k: np.concatenate([b[k] for b in parts]) for k in parts[0]})
    proof.update(nodes=verify_device_nodes())
    immutable_json(out.with_suffix('.json'), dict(proof=proof, source=source, export=digest(__file__),
                   checkpoint=CK, sha256=sha, binding=binding, replayed=8 if mode == 'navtest' else 0))
    if mode == 'navtest':
        torch.distributed.destroy_process_group()


def merge(root, tokens, binding):
    parts = []
    for rank in range(4):
        path = root/f'rank_{rank}.npz'
        meta = read(path.with_suffix('.json'))
        assert meta['sha256'] == digest(path) and meta['checkpoint'] == CK and meta['binding'] == binding
        assert meta['export'] == digest(__file__) and meta['proof']['physical'] == rank+4
        assert set(meta['proof']['nodes']) == {f'/dev/alixpu_ppu{i}' for i in range(4, 8)}
        if root == ROOT/'navtest':
            assert meta['replayed'] == 8
        with np.load(path) as f:
            EQ(f['index'], np.arange(rank, len(tokens), 4))
            parts.append(dict(f))
    order = np.concatenate([p['index'] for p in parts]).argsort()
    c = {k: np.concatenate([p[k] for p in parts])[order] for k in parts[0]}
    EQ(c['tokens'], tokens)
    EQ(c['selected'], c['score'].argmax(1))
    c['poses'] = c.pop('poses64')
    assert c['poses'].shape == (len(tokens), 64, 8, 3) and np.isfinite(c['poses']).all()
    return c


if __name__ == '__main__':
    export(sys.argv[1])
