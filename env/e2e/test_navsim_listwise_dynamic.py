"""Real fixed-eight frozen-generator/optimizer and canonical replay gate."""
import argparse
from pathlib import Path
import time

import torch
from torch.utils.data import default_collate

from env.e2e.listwise_cache import atomic_json, read
from env.e2e.listwise_runtime import (CanonicalDataset, alignment, load_config, load_generator,
                                    online_poses, setup_device, to_device)
from env.navsim.device_guard import verify_device_nodes
from mmdet3d.models.navsim_listwise_planner import NavsimListwisePlanner
from mmdet3d.models.fbbev.planner_head.navsim_listwise_losses import listwise_losses, loss_gradients


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/e2e/navsim_depth_listwise_scorer.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    config = load_config(args.config)
    device, proof = setup_device(config['seed'])
    ds = CanonicalDataset(config, 'val')
    smoke = read(Path(config['stage1_root']) / 'manifests_v3/smoke_manifest.json')['records'][:8]
    indices = [r['index'] for r in smoke]
    x, labels, _ = to_device(default_collate([ds[i] for i in indices]), device)
    model = NavsimListwisePlanner(load_generator(ds.manifest['identity'], device)).to(device).train()
    frozen = {k: v.detach().cpu().clone() for k, v in model.generator.state_dict().items()}
    first = model.online(x)
    first_poses = online_poses(first)
    replay = alignment(first_poses, labels['poses64'])
    # Real scorer, all three losses, AdamW optimizer; frozen module is excluded.
    opt = torch.optim.AdamW(model.scorer.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    output = model(x, labels['poses64'])
    losses = listwise_losses(output, labels['metrics'], labels['ade'])
    params = list(model.scorer.parameters())
    norms = {k: loss_gradients(losses[k], params).norm().item() for k in ('sub', 'rank', 'im')}
    losses['total'].backward()
    bad_grads = [n for n, p in model.scorer.named_parameters()
                 if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.norm() > 0]
    total_grad = torch.nn.utils.clip_grad_norm_(params, config['gradient_clip']).item()
    scorer_before = {k: v.detach().clone() for k, v in model.scorer.state_dict().items()}
    opt.step()
    second = model.online(x)
    second_poses = online_poses(second)
    changed = [k for k, v in model.generator.state_dict().items() if not torch.equal(v.cpu(), frozen[k])]
    state_max = max((v.cpu().double() - frozen[k].double()).abs().max().item() for k, v in model.generator.state_dict().items())
    new_changed = [k for k, v in model.scorer.state_dict().items() if not torch.equal(v, scorer_before[k])]
    result = dict(parameter_counts=model.scorer.parameter_counts(), scorer_parameters=sum(p.numel() for p in params),
        tokens=[r['token'] for r in smoke], indices=indices, device=proof,
        actual_device_nodes=verify_device_nodes(), deterministic_tf32=True,
        canonical_alignment=replay, state_tensors=len(frozen), state_max_abs_diff=state_max,
        bn_buffers=sum(any(s in k for s in ('running_mean', 'running_var', 'num_batches_tracked')) for k in frozen),
        frozen_changed=changed, frozen_grad_none=all(p.grad is None for p in model.generator.parameters()),
        frozen_eval=all(not m.training for m in model.generator.modules()),
        candidates_bit_exact=torch.equal(first_poses, second_poses),
        candidates_max_abs_diff=(first_poses - second_poses).abs().max().item(),
        bad_scorer_gradients=bad_grads, updated_scorer_tensors=len(new_changed),
        losses={k: v.item() for k, v in losses.items()}, gradient_norms=norms,
        rank_sub_ratio=norms['rank'] / norms['sub'], total_gradient_norm=total_grad,
        optimizer_only_scorer={id(p) for g in opt.param_groups for p in g['params']} == {id(p) for p in params})
    result['passed'] = all((not changed, state_max == 0, result['frozen_grad_none'], result['frozen_eval'],
        result['candidates_bit_exact'], not bad_grads, bool(new_changed), replay['passed'],
        result['scorer_parameters'] == config['scorer_parameters'], result['optimizer_only_scorer']))
    if not replay['passed']:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        fp32 = online_poses(model.online(x))
        result['fp32_attribution'] = dict(vs_canonical=alignment(fp32, labels['poses64']),
                                         vs_same_process_tf32=alignment(fp32, first_poses))
    result['seconds'] = time.perf_counter() - start
    atomic_json(args.out, result)
    print(result, flush=True)
    if not result['passed']:
        raise RuntimeError('Stage 2 dynamic gate failed; do not start four-GPU gate or Stage 3')


if __name__ == '__main__':
    main()
