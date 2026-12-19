"""Offline diagnostics only. No change to the network or its depth shell."""
import torch


def flat_shell():
    row = torch.arange(72)*15.+7.-539.5
    depth = 1440./row
    depth = torch.where((depth > .5) & (depth < 150.), depth, 0.)
    near = torch.where(depth > 0, 1440./(row+6.), 0.)
    return torch.stack((depth, near))[:, :, None].expand(2, 72, 128)


import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion

from .common import WORK, CACHE, base, read, save, sha
from .data import load
from .windows import old_rows
from env.e2e.build_v5b_cache import CAMERAS

base.planner_type()
from directe2e_heads.temporal_v5d import continuous_occlusion, need_weight, evidence, project, visibility

EDGES = [0, 10, 20, 30, 40, 60]
OFF = np.array([(i, j) for j in range(-1, 3) for i in range(-1, 3)])
DESIGN = np.column_stack([OFF, np.ones(16)])
PINV = np.linalg.pinv(DESIGN)


def interpolate(shell, uv):
    """Inverse-depth plane test on 16 cells, original nearest fallback including border."""
    anchor = np.floor(uv).astype(int)
    x, y = (anchor[:, None]+OFF).transpose(2, 0, 1)
    valid = ((x >= 0) & (x < 128) & (y >= 0) & (y < 72)).all(1)
    depths = shell[:, y.clip(0, 71), x.clip(0, 127)]
    valid &= ((depths[1] > .5) & (depths[1] <= depths[0]) & (depths[0] < 150)).all(1)
    inv = 1./np.maximum(depths, .5)
    plane = inv[0] @ PINV.T
    fit = plane @ DESIGN.T
    limit = fit+np.abs(plane[:, :2]).sum(1, keepdims=True)*7/15
    valid &= ((np.abs(fit-inv[0]) <= .05*fit) & (inv[1] <= 1.05*limit)).all(1)
    u, v = (uv-anchor).T
    weights = np.stack(((1-u)*(1-v), u*(1-v), (1-u)*v, u*v), 1)
    new = 1./(inv[:, :, [5, 6, 9, 10]]*weights).sum(2)
    i, j = np.floor(uv+.5).astype(int).T
    old = shell[:, j.clip(1, 70), i.clip(1, 126)]
    return old, np.where(valid, new, old), valid


def visibility_values(d, depths):
    m, n = (d-depths)/np.clip(.08*d, .5, 4)
    hit = np.exp(-.5*m*m)
    free = 1/(1+np.exp(np.clip(2*(n+1), -100, 100)))
    surf = np.maximum(hit, np.exp(-.5*n*n))
    occ = (1-hit)/(1+np.exp(np.clip(-2*(n-1), -100, 100)))
    return np.stack([free, surf, occ, np.minimum(1., surf+.25*free)], -1)


def synthetic():
    from env.e2e.test_v5d import local_world
    w = local_world(1)
    shell = flat_shell()
    w['D_shell'][:] = shell
    w['V_ray'][:] = shell[0] > .5
    out = {}
    for z in (0., .15, .85):
        d = np.array([32.01, 31.99])
        g = torch.tensor([[[r, 0., z] for r in d]], dtype=torch.float32)
        proj = project(g, w['ego2cam'], w['K'])
        vis = evidence(visibility(*proj, w))
        need = need_weight(vis, continuous_occlusion(w, g))
        nearest, alt, ok = interpolate(shell.numpy(), proj[-1][0, 0].numpy())
        hit = 1.5*d/(1.5-z)
        out[str(z)] = dict(ray_ground_depth=hit.tolist(), accepted=ok.tolist(), need=need[0].tolist())
        for name, values in [('nearest', nearest), ('inverse', alt)]:
            v = visibility_values(d, values)
            out[str(z)][name] = dict(median_error=(values[0]-hit).tolist(), jump=np.abs(v[0]-v[1]).tolist(),
                                     visibility=v.tolist())
    pole = np.full((2, 72, 128), 30.)
    pole[1, :, 64] = 10.
    uv = np.array([[x, 35.5] for x in np.linspace(62.5, 64.5, 101)])
    a, b, ok = interpolate(pole, uv)
    out['pole'] = dict(false_pass=int(ok.sum()), samples=len(ok),
                       max_change=float(np.abs(a-b).max()))
    if ok.any():
        raise ValueError('Pole crossed the plane guard')
    return out


def rigid(frame):
    m = np.eye(4)
    m[:3, :3] = Quaternion(*frame['ego2global_rotation']).rotation_matrix
    m[:3, 3] = frame['ego2global_translation']
    return m


def project_np(g, e, k):
    cam = g @ e[:3, :3].T+e[:3, 3]
    d = cam[:, 2]
    uv = (cam @ k.T)[:, :2]/np.maximum(.5, d[:, None])
    ok = (d > .5) & (uv >= -.5).all(1) & (uv <= [1919.5, 1079.5]).all(1)
    return uv, d, ok


def measure(row):
    path = Path(os.environ['OPENSCENE_DATA_ROOT'])/'navsim_logs/trainval'/(row['log']+'.pkl')
    frames = {f['token']: f for f in pickle.loads(path.read_bytes())}
    transforms = [rigid(frames[t]) for t in row['keys']]
    # Identical metric probes for the two projections. Radius is measured at the current rear axle.
    r, theta, z = np.meshgrid(np.arange(1., 60., 2.), np.arange(0., 360., 5.)*np.pi/180,
                              [0., .15, .85], indexing='ij')
    g = np.stack([r*np.cos(theta), r*np.sin(theta), z], -1).reshape(-1, 3)
    bins = np.digitize(r.ravel(), EDGES)-1
    results = []
    for h, token in enumerate(row['keys'][:3]):
        x, y, yaw = row['poses'][h]
        c, s = np.cos(yaw), np.sin(yaw)
        simple = (g-[x,y,0.]) @ np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        m = np.linalg.inv(transforms[h]) @ transforms[-1]
        exact = g @ m[:3,:3].T+m[:3,3]
        data, _ = load('train', TABLE[token])
        world = {k:torch.from_numpy(data[k])[None].float() for k in ('K','ego2cam')}
        world['D_shell'] = torch.from_numpy(data['depth_shell'])[None].float()
        world['V_ray'] = world['D_shell'][:, :, 1] > .5
        points = torch.tensor(simple[None], dtype=torch.float32)
        vis = evidence(visibility(*project(points, world['ego2cam'], world['K']), world))
        need = need_weight(vis, continuous_occlusion(world, points))[0].numpy()
        for cam, (e,k) in enumerate(zip(data['ego2cam'], data['K'])):
            a, d, va = project_np(simple, e, k)
            b, _, vb = project_np(exact, e, k)
            ok = va & vb
            i = np.where(ok)[0]
            uv = (a[i]-7)/15
            shell = data['depth_shell'][cam].astype('d')
            old, alt, use = interpolate(shell, uv)
            old2, alt2, use2 = interpolate(shell, uv+[0, .02])
            valid = (old[1] > .5) & (old2[1] > .5)
            jumps = [np.abs(visibility_values(d[i], x)-visibility_values(d[i], y))
                     for x,y in [(old,old2), (alt,alt2)]]
            values = np.column_stack([np.abs(a[i]-b[i]), ((np.floor(uv+.5) !=
                np.floor((b[i]-7)/15+.5)).any(1)), need[i], ~use, *jumps]).astype('f')
            values[~valid, 4:] = np.nan
            for j in range(5):
                results.append((int((bins == j).sum()), values[bins[i] == j]))
    return results, np.ptp([m[2,3] for m in transforms]), max(np.abs(m[2,:2]).max() for m in transforms)


def main():
    global TABLE
    torch.set_num_threads(1)
    TABLE = {r['token']:r for r in old_rows('train')+read(CACHE/'diagnostic.json')['records']}
    rows = read(WORK/'diagnostic.json')
    assert len({r['token'] for r in rows}) == len(rows) == 500
    with ProcessPoolExecutor(16) as pool:
        batches, dz, tilt = zip(*pool.map(measure, rows))
    if max(tilt) == 0 or max(dz) == 0:
        raise ValueError('Planarized log, SE(3) comparison unidentifiable')
    result = []
    names = ['du_px', 'dv_px', 'cross_cell', 'need', 'fallback']+[
        f'{method}_{k}_jump' for method in ('nearest','inverse') for k in ('free','surf','occ','conf')]
    for i, group in enumerate(zip(*batches)):
        total = sum(g[0] for g in group)
        v = np.concatenate([g[1] for g in group])
        item = dict(age=(1.5,1.,.5)[i//40], camera=CAMERAS[(i//5)%8], range_m=EDGES[i%5:i%5+2],
                    probes=total, valid=len(v), coverage=len(v)/total, invalid=1-len(v)/total)
        for key, x in zip(names, v.T):
            x = x[np.isfinite(x)]
            item[key] = dict(n=len(x), mean=float(x.mean()), p50_90_95=np.percentile(x,[50,90,95]).tolist()) if len(x) else None
        result.append(item)
    save(WORK/'geometry.json', dict(groups=result, flat=synthetic(), dz_max=max(dz), tilt_max=max(tilt),
                                     source=sha(__file__), tokens=sha(WORK/'diagnostic.json'),
                                     cache=sha(CACHE/'diagnostic.json')))
    print('geometry', len(rows), len(result), max(dz), max(tilt))


if __name__ == '__main__':
    main()
