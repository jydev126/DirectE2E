"""Optional offline attribution for archived V4 pools. Never imported by the HTTP service."""
import argparse
import base64
import fcntl
import json
from pathlib import Path

import numpy as np

from .research_query import frame, import_fields
from .research_store import STORE, digest, key, require


def maps(bev, safe, imitation, a, b, weights):
    """V4 logits for A, log imitation probability for A, and continuous score(A)-score(B).

    Pose, progress and jerk are held fixed. Their terms are constants wrt BEV.
    """
    import torch
    from torch.nn import functional as F

    logits = safe[0].float()
    log_im = imitation[0].float().log_softmax(-1)
    road, col, hw = F.logsigmoid(logits).unbind(-1)
    score = weights['R']*road + weights['C']*col + weights['H']*hw + weights['I']*log_im
    targets = {f'{name} logit #{a}': value for name, value in zip('RCH', logits[a].unbind())}
    targets[f'I log p #{a}'] = log_im[a]
    targets[f'Δ score #{a} − #{b}'] = score[a]-score[b]
    result = {}
    for i, (label, target) in enumerate(targets.items()):
        grad, = torch.autograd.grad(target, bev, retain_graph=i+1<len(targets))
        heat = torch.linalg.vector_norm(grad[0]*bev[0].detach(), dim=0).cpu().numpy().astype('<f4')
        require(heat.shape==(128,128) and np.isfinite(heat).all(),label)
        result[label] = dict(kind='Input × Grad', extent=[-16,48,-32,32], shape=list(heat.shape),
                             raw=base64.b64encode(heat).decode(), vmax=max(float(heat.max()),1e-20))
    return result


def compute(f, a, b, device):
    from .navsim_replay import setup, load_planner
    from .research_scene import sensor_log, DATA

    m, arrays = f['meta'], f['arrays']
    cfg, checkpoint = Path(m['config']), Path(m['checkpoint'])
    require(digest(cfg)==m['config_sha256'] and digest(checkpoint)==m['checkpoint_sha256'],'模型来源已变动')
    setup(device)
    import torch
    from env.navsim.data import AgentInput, features, sensor_config, HISTORY
    from mmdet3d.models.fbbev.planner_head.v3_sampling import DeterministicSampling

    config = json.loads(cfg.read_text())
    model = load_planner(cfg, config, checkpoint, m['weight'], m['checkpoint_sha256'])
    rows, lookup, _ = sensor_log(m['split'],f['log_name'])
    end = lookup[f['token']]+1
    require(end>=HISTORY and int(rows[end-1]['timestamp'])==f['context']['time_us'],'原始输入不匹配')
    blobs = DATA/'sensor_blobs'/('trainval' if m['split']=='val' else 'test')
    obs = AgentInput.from_scene_dict_list(rows[end-HISTORY:end],blobs,HISTORY,sensor_config())
    n = config['per_device_batch_size']
    x = {k:v.unsqueeze(0).expand(n,*v.shape).contiguous().cuda() for k,v in features(obs).items()}
    pool = torch.tensor(arrays['candidates'],device='cuda',dtype=torch.float32)
    pool = pool.unsqueeze(0).expand(n,*pool.shape).contiguous()
    with torch.no_grad():
        bev = model.encode_bev(x)
    bev = bev.detach().requires_grad_(True)
    with DeterministicSampling():
        safe, im = model.planner_head.scorer(bev,pool,x['ego_status'],x['command'])
        for k, logits in [('z_safe',safe),('z_im',im)]:
            np.testing.assert_allclose(logits[0].detach().cpu().numpy(), arrays[k], atol=.001, rtol=1e-4)
        return maps(bev,safe,im,a,b,m['weights'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='v4')
    p.add_argument('--split',choices=('navtest','val'),default='navtest')
    p.add_argument('--token',required=True)
    p.add_argument('--device',required=True,choices=list('4567'))
    p.add_argument('--a',type=int)
    p.add_argument('--b',type=int,required=True)
    args = p.parse_args()
    f = frame(args.run,args.split,key(args.token))
    m = f['meta']
    a = f['row']['selected'] if args.a is None else args.a
    b = args.b
    require(m['model']=='v4' and m['precision']=='float32' and {'z_im','z_safe'}<=f['arrays'].keys(),
            '需要 V4 FP32 原始候选和 logits')
    require(0<=a<m['candidate_count'] and 0<=b<m['candidate_count'] and a!=b,'候选编号无效')
    method = f'scorer_{a}_{b}'
    source = digest(__file__)
    dest = STORE/'gradients'/m['id']/args.token/(method+'_'+source+'.jsonl')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not dest.exists():
            result = dict(run_id=args.run,split=args.split,token=args.token,protocol=m['protocol'],
                          method=method,snapshot=m['id'],code=source,heatmaps=compute(f,a,b,args.device))
            tmp = dest.with_suffix('.writing')
            tmp.write_text(json.dumps(result,allow_nan=False)+'\n')
            tmp.replace(dest)
        import_fields(args.run,args.split,dest)
    print(dest)


if __name__=='__main__':
    main()
