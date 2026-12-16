"""One train-mode graph, seven separate pre-clip backwards. No optimizer or DDP."""
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from env.e2e.v3_data import read, sha
from env.e2e.v4_gate import KEYS
from env.e2e.v4_runtime import setup, move, training_forward
from env.e2e.v4_train import epoch_indices
from env.e2e.v4a_data import V4ADataset
from env.e2e.v4a_runtime import WORK, AUTO, build, config, sources
from env.navsim.device_guard import verify_device_nodes


def stats(gram, keys, weights):
    l2 = np.sqrt(gram.diagonal())
    denom = np.outer(l2, l2)
    ratio, cosine = {}, {}
    for i, a in enumerate(keys):
        ratio[a] = {b: float(l2[i]/l2[j]) if l2[j] else None for j, b in enumerate(keys)}
        cosine[a] = {b: float(np.clip(gram[i, j]/denom[i, j], -1, 1)) if denom[i, j] else None
                     for j, b in enumerate(keys)}
    return dict(weighted_l2=dict(zip(keys, l2.tolist())),
                raw_l2={k: float(l2[i]/weights[k]) for i, k in enumerate(KEYS)},
                norm_ratio=ratio, cosine=cosine)


def run():
    cfg = config('trainable')
    gate = WORK/'gate'
    if any(p.suffix in {'.ckpt', '.pt', '.pth', '.safetensors'} for p in gate.rglob('*')):
        raise RuntimeError('Original gate now contains weights, recheck initialization')
    units = read(AUTO/'units.json')
    if not units['passed'] or units['sources'] != sources():
        raise RuntimeError('Unit proof missing or stale')
    device, proof = setup()
    assert proof['physical'] == 4
    data = V4ADataset(cfg, 'train')
    indices = read(gate/'rank_0.json')['indices'][:8]
    assert indices == epoch_indices(len(data), 0, 0)[:8]
    loader = DataLoader(data, sampler=indices, batch_size=8, num_workers=1, pin_memory=True)
    model = build(cfg).to(device).train()
    torch.manual_seed(0)
    x, y = move(next(iter(loader)), device)
    assert y['index'].tolist() == indices
    _, raw, weighted = training_forward(model, model, x, y, cfg)
    terms = {k: weighted[k] for k in KEYS}
    terms['non_depth'] = sum(weighted.values()) - weighted['depth']
    keys = list(terms)
    net = model.img_backbone.net
    modules = {'stem': net.stem, **{f'stage{i+1}': layer for i, layer in enumerate(net.stages)},
               'output_norm': net.head.norm}
    groups = {k: list(m.parameters()) for k, m in modules.items()}
    params = [p for group in groups.values() for p in group]
    assert set(params) == set(model.img_backbone.parameters())
    # Hold gradients on host. Chunked float64 Gram matrices avoid storing a
    # second set of parameter-sized vectors on the training device.
    vectors = {k: [] for k in groups}
    for i, (key, term) in enumerate(terms.items()):
        model.zero_grad(set_to_none=True)
        term.backward(inputs=params, retain_graph=i+1 < len(keys))
        for name, group in groups.items():
            grad = torch.cat([p.grad.detach().flatten() if p.grad is not None else torch.zeros_like(p).flatten()
                              for p in group]).cpu().numpy()
            if not np.isfinite(grad).all():
                raise FloatingPointError((key, name))
            vectors[name].append(grad)
        print(key, float(term.detach()), flush=True)
    matrices = {}
    for name, parts in vectors.items():
        gram = np.zeros((len(keys), len(keys)), dtype='d')
        for pos in range(0, parts[0].size, 262144):
            a = np.stack([part[pos:pos+262144] for part in parts]).astype('d')
            gram += a @ a.T
        matrices[name] = gram
    matrices['backbone'] = sum(matrices.values())
    metrics = {k: stats(g, keys, cfg['loss_weights']) for k, g in matrices.items()}
    return dict(passed=True, weights='original gate saved no checkpoint; identical pretrained Small + seed 0 initialization',
                seed=0, step=0, batch_size=8, rank=0, indices=indices, device=proof, nodes=verify_device_nodes(),
                model=model.img_backbone.audit, gate_sha256=sha(gate/'summary.json'), sources=units['sources'],
                script_sha256=sha(__file__), loss_weights=cfg['loss_weights'], raw={k: float(v.detach()) for k,v in raw.items()},
                weighted={k: float(v.detach()) for k,v in terms.items()}, metrics=metrics,
                definitions='Rows divided by columns. Null means zero denominator. Weighted pre-clip. non_depth = total - weighted depth.',
                peak_gib=torch.cuda.max_memory_allocated()/2**30)


if __name__ == '__main__':
    result = run()
    # Publish one new file atomically, with no possible replacement in gate/.
    data = json.dumps(result, indent=2, allow_nan=False)+'\n'
    tmp = AUTO/'attribution.partial'
    tmp.write_text(data)
    os.link(tmp, WORK/'gate/grad_attribution.json')
    tmp.unlink()
    print(json.dumps(result['metrics']['backbone']), flush=True)
