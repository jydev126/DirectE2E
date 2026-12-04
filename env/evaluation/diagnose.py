"""Bounded read-only checkpoint/forward diagnosis; never optimizer updates."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
def audit(predictions, checkpoints, out):
    report = {'predictions': {}, 'checkpoints': {}}
    for folder in predictions:
        rows = [json.loads(line) for p in sorted(folder.glob('rank*.jsonl')) for line in p.open()]
        assert rows, folder
        p = np.array([r['pred'] for r in rows]); g = np.array([r['gt'] for r in rows])
        mask = np.array([r['valid_mask'] for r in rows]); valid = mask.all(1)
        op = np.diff(p, axis=1, prepend=np.zeros_like(p[:, :1]))
        og = np.diff(g, axis=1, prepend=np.zeros_like(g[:, :1]))
        loss = (np.abs(op-og)*mask[..., None]).sum((1, 2))*5/36
        l2 = np.linalg.norm(p-g, axis=-1)
        report['predictions'][str(folder)] = dict(frames=len(rows),
            loss_max_abs_error=float(np.max(np.abs(loss-np.array([r['val_loss_plan_reg'] for r in rows])))),
            l2_max_abs_error=max(float(np.max(np.abs(l2[valid, :h*2].mean(1)-np.array([r['metrics'][f'plan_L2_{h}s'] for r in rows])[valid]))) for h in (1,2,3)))
    for checkpoint in checkpoints:
        cp = torch.load(checkpoint, map_location='cpu', weights_only=False)
        report['checkpoints'][str(checkpoint)] = {
            k: dict(var_mean=float(v.float().mean()), var_min=float(v.min()), var_max=float(v.max()))
            for k,v in cp['state_dict'].items() if k.endswith('running_var')}
    out.mkdir(parents=True, exist_ok=True)
    (out/'audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


def replay(mode, limit, out, checkpoint, config):
    import infer
    original_build = infer.build_model

    def build(*a, **kw):
        model = original_build(*a, **kw)
        if mode == 'syncbn_eval':
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        if mode == 'no_fastpath':
            torch.backends.mha.set_fastpath_enabled(False)
        if mode == 'pool_probe':
            out.mkdir(parents=True, exist_ok=True)
            def pool_hook(m, inputs, output):
                if getattr(m, '_diagnosed', False):
                    return
                m._diagnosed = True
                cam, context, depth = inputs
                torch.save([x.detach().cpu() for x in cam], out/'camera.pt')
                def stages(args):
                    rot, tran, intr, postrot, posttran, bda = args
                    b,n,_ = tran.shape
                    a = m.frustum.to(rot)-posttran.view(b,n,1,1,1,3)
                    p = torch.inverse(postrot).view(b,n,1,1,1,3,3).matmul(a.unsqueeze(-1))
                    q = torch.cat((p[...,:2,:]*p[...,2:3,:],p[...,2:3,:]),5)
                    combine = rot.matmul(torch.inverse(intr))
                    r = combine.view(b,n,1,1,1,3,3).matmul(q).squeeze(-1)
                    s = r+tran.view(b,n,1,1,1,3)
                    t = bda.view(b,1,1,1,1,3,3).matmul(s.unsqueeze(-1)).squeeze(-1)
                    return [a,p,q,combine,r,s,t]
                cpu_stages = stages([x.detach().cpu() for x in cam])
                ppu_stages = stages(cam)
                coor = m.get_lidar_coor(*cam)
                cpu_coor = m.get_lidar_coor(*[x.detach().cpu() for x in cam])
                cam8 = [x.repeat(8,*([1]*(x.ndim-1))) for x in cam]
                coor8 = m.get_lidar_coor(*cam8)
                rb, rd, rf, starts, lengths = m.voxel_pooling_prepare_v2(coor)
                d = depth.detach().cpu().flatten()
                f = context.permute(0, 1, 3, 4, 2).detach().cpu().reshape(-1, context.shape[2])
                rb, rd, rf = [x.cpu().long() for x in (rb, rd, rf)]
                ref = torch.zeros(int(m.grid_size.prod()), context.shape[2])
                for first in range(0, len(rb), 20000):
                    sl = slice(first, first+20000)
                    ref.index_add_(0, rb[sl], d[rd[sl],None]*f[rf[sl]])
                ref = ref.reshape(1, 128, 128, -1).permute(0, 3, 1, 2)
                actual = output.detach().cpu()
                duplicate = m.view_transform([x.repeat(8,*([1]*(x.ndim-1))) for x in cam],
                    depth.repeat(8,1,1,1,1), context.repeat(8,1,1,1,1)).detach().cpu()
                report = dict(pool_max_abs_error=float((ref-actual).abs().max()),
                    pool_rms_error=float(((ref-actual)**2).mean().sqrt()),
                    batch1_vs8_max_abs_error=float((duplicate-actual).abs().max()),
                    context_std=float(f.std()), depth_max_mean=float(depth.max(2).values.mean()),
                    depth_sum_mean=float(depth.sum(2).mean()), bev_std=float(actual.std()),
                    ref_std=float(ref.std()), points=len(rb))
                report.update(coor_ppu_cpu_max=float((coor.cpu()-cpu_coor).abs().max()),
                    coor_b1_b8_max=float((coor8.cpu()-coor.cpu()).abs().max()),
                    coor_b8_cpu_max=float((coor8.cpu()-cpu_coor).abs().max()),
                    camera0_ppu_first=coor[0,0,0,0,0].tolist(), camera0_cpu_first=cpu_coor[0,0,0,0,0].tolist(),
                    camera0_b8_first=coor8[0,0,0,0,0].tolist())
                report['geometry_stage_errors'] = {name:float((a.cpu()-b).abs().max()) for name,a,b in zip(
                    ['post_subtract','post_matmul','depth_multiply','combine','camera_matmul','translation','bda_matmul'],ppu_stages,cpu_stages)}
                report['bda_bmm_error'] = float((torch.bmm(cam[-1],ppu_stages[-2].reshape(1,-1,3).transpose(1,2)).transpose(1,2).reshape_as(coor).cpu()-cpu_coor).abs().max())
                for i, c in enumerate(cam):
                    if c.shape[-2:] == (3,3):
                        report[f'cam_{i}_inverse_error'] = float((torch.linalg.inv(c).cpu()-torch.linalg.inv(c.cpu())).abs().max())
                corrected = m.voxel_pooling_v2(cpu_coor.to(depth), depth, context).cpu()
                report['cpu_geometry_bev_std'] = float(corrected.std())
                report['b8_vs_cpu_geometry_bev_max'] = float((duplicate-corrected).abs().max())
                (out/'pool_probe.json').write_text(json.dumps(report, indent=2)+'\n')
                print('POOL_PROBE', report, flush=True)
            model.forward_projection.register_forward_hook(pool_hook)
        if mode == 'bn_trace':
            out.mkdir(parents=True, exist_ok=True)
            captured = set()
            def trace(name):
                def hook(m, inputs, output):
                    if name in captured:
                        return
                    captured.add(name)
                    x = inputs[0].detach().cpu()
                    y = output.detach().cpu()
                    dims = (0, *range(2, x.ndim))
                    mean = x.mean(dims)
                    var = x.var(dims, unbiased=False)
                    rm, rv = m.running_mean.cpu(), m.running_var.cpu()
                    ref = torch.nn.functional.batch_norm(x, rm, rv, m.weight.cpu(), m.bias.cpu(), False, 0, m.eps)
                    row = dict(name=name, type=type(m).__name__, shape=list(x.shape),
                        actual_mean_abs=float(mean.abs().mean()), running_mean_abs=float(rm.abs().mean()),
                        actual_var_mean=float(var.mean()), running_var_mean=float(rv.mean()),
                        normalized_mean_error=float(((mean-rm)/(rv+m.eps).sqrt()).abs().mean()),
                        variance_ratio=float((var/(rv+m.eps)).median()), output_std=float(y.std()),
                        cpu_max_error=float((y-ref).abs().max()), cpu_rms_error=float(((y-ref)**2).mean().sqrt()))
                    with (out/'bn_trace.jsonl').open('a') as f:
                        f.write(json.dumps(row)+'\n')
                return hook
            for name,m in model.named_modules():
                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                    m.register_forward_hook(trace(name))
        if mode in ('bn_batch', 'backbone_batch'):
            def change_bn(module, inputs):
                for name, m in module.named_modules():
                    if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                        selected = name.startswith('img_backbone') if mode == 'backbone_batch' else not name.startswith('img_backbone')
                        if selected:
                            m.training = True
                            m.track_running_stats = False
            model.register_forward_pre_hook(change_bn)
        return model

    infer.build_model = build
    sys.argv = ['infer.py', '--config', str(config), '--checkpoint', str(checkpoint), '--out', str(out),
                '--world-size', '1', '--workers', '0', '--limit', str(limit)]
    infer.main()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['audit', 'baseline', 'syncbn_eval', 'bn_batch', 'backbone_batch', 'no_fastpath', 'bn_trace', 'pool_probe'], required=True)
    parser.add_argument('--limit', type=int, default=8)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--predictions', type=Path, nargs='*', default=[])
    parser.add_argument('--checkpoints', type=Path, nargs='*', default=[])
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    if args.mode == 'audit':
        audit(args.predictions,args.checkpoints,args.out)
    else:
        if not args.config or not args.checkpoint:
            parser.error('Replay requires --config and --checkpoint')
        replay(args.mode,args.limit,args.out,args.checkpoint.resolve(),args.config.resolve())
