"""Static FP32 V4-L deployment graphs, CPU only, fixed val camera rig."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from env.e2e.v4l_runtime import build_model, load_config
from env.e2e.v4l_data import v4l_features
from env.navsim import data
from mmdet3d.models.navsim_planner_v4l import (
    BEV_H, BEV_W, X_MIN, Y_MIN, BEV_RES, Z_MIN, Z_MAX, D_MIN, D_MAX, D_BINS,
    camera_params, depth_to_lid_index, project_points, bev_grid_v4l,
)


class Vision(nn.Module):
    """One front or seven surround views per sweep, with a fixed joint SE calibration."""
    def __init__(self, model, k, ext, front):
        super().__init__()
        self.model = model
        c, d = model._joint_camera_se(k, ext)
        sel = slice(0, 1) if front else slice(1, 8)
        self.branch = 'front' if front else 'other'
        self.register_buffer('c', c[:, sel].clone())
        self.register_buffer('d', d[:, sel].clone())

    def forward(self, rgb):
        feat = self.model._encode_visual(rgb[None])
        context, depth = self.model._depth_context_branch(feat, self.c, self.d, self.branch)
        return context[0], depth[0]


class Bucket(nn.Module):
    """Gather a fixed-width group of cells, padding with a zero probability."""
    def __init__(self, pix, dep):
        super().__init__()
        self.width = pix.shape[-1]
        self.register_buffer('pix', pix.flatten().int())
        self.register_buffer('dep', dep.flatten().int())

    def forward(self, f, p):
        x = f.index_select(0, self.pix) * p.index_select(0, self.dep)[:, None]
        return x.reshape(-1, self.width, 80).sum(1)


class ProjectGroup(nn.Module):
    """Exact fixed-rig frustum bins plus bilinear reverse projection for one scale."""
    def __init__(self, lift, points, k, ext):
        super().__init__()
        xyz = lift.coordinates(k, ext)
        x, y, z = xyz.unbind(-1)
        ix, iy = ((x-X_MIN)/BEV_RES).floor().long(), ((y-Y_MIN)/BEV_RES).floor().long()
        valid = ((ix >= 0) & (ix < BEV_W) & (iy >= 0) & (iy < BEV_H)
                 & (z >= Z_MIN) & (z < Z_MAX))
        cell = (iy*BEV_W + ix)[valid]
        dep = valid.flatten().nonzero().flatten()[cell.argsort(stable=True)]
        n, h, w = k.shape[1], lift.feat_h, lift.feat_w
        pix = dep // (D_BINS*h*w)*(h*w) + dep % (h*w)
        count = torch.bincount(cell, minlength=BEV_H*BEV_W)
        start = count.cumsum(0)-count
        back = torch.full_like(count, -1)
        self.buckets = nn.ModuleList()
        base, lo = 0, 0
        while lo < int(count.max()):
            width = max(4, lo*2)
            ids = torch.where((count > lo) & (count <= width))[0]
            lo = width
            if not len(ids):
                continue
            r, col = torch.where(torch.arange(width)[None] < count[ids, None])
            ptr = start[ids[r]] + col
            pi = torch.zeros((len(ids), width), dtype=torch.long)
            di = torch.full_like(pi, n*h*w*D_BINS)
            pi[r, col], di[r, col] = pix[ptr], dep[ptr]
            self.buckets.append(Bucket(pi, di))
            back[ids] = base + torch.arange(len(ids))
            base += len(ids)
        mapped = torch.cat([b.dep for b in self.buckets])
        assert torch.equal(mapped[mapped < valid.numel()].sort().values, dep.sort().values)
        self.register_buffer('back', back.masked_fill(back < 0, base).int())
        uv, d = project_points(points, camera_params(k, ext))
        size = uv.new_tensor([w*16., h*16.])
        valid = (d >= D_MIN) & (d < D_MAX) & ((uv >= 0) & (uv <= size-1)).all(-1)
        pos = (depth_to_lid_index(d) - .5).clamp(0., D_BINS-1.)
        low = pos.floor().long()
        high = (low + 1).clamp_max(D_BINS-1)
        self.register_buffer('grid', ((uv+.5)/size*2.-1.).reshape(n, -1, 1, 2))
        self.register_buffer('bins', torch.stack((low[0], high[0]), 1))
        self.register_buffer('alpha', torch.stack((1.-(pos-low), pos-low), 2)[0]*valid[0, :, None])

    def forward(self, context, depth):
        f = context.permute(0, 2, 3, 1).reshape(-1, 80)
        p = torch.cat((depth.flatten(), depth.new_zeros(1)))
        cells = [bucket(f, p) for bucket in self.buckets]
        cells.append(f.new_zeros(1, 80))
        lifted = torch.cat(cells).index_select(0, self.back).T.reshape(1, 80, BEV_H, BEV_W)
        c = F.grid_sample(context, self.grid, align_corners=False)[..., 0]
        d = F.grid_sample(depth, self.grid, align_corners=False)[..., 0]
        prob = (d.gather(1, self.bins)*self.alpha).sum(1, keepdim=True)
        return lifted, c, prob


class Project(nn.Module):
    def __init__(self, model, k, ext):
        super().__init__()
        rev = model.backward_projection
        self.front = ProjectGroup(model.front_projection, rev.points, k[:, :1], ext[:, :1])
        self.other = ProjectGroup(model.other_projection, rev.points, k[:, 1:], ext[:, 1:])
        self.refine, self.alpha = rev.refine, rev.alpha

    def forward(self, fc, fd, oc, od):
        a, c1, p1 = self.front(fc, fd)
        b, c2, p2 = self.other(oc, od)
        c, p = torch.cat((c1, c2)), torch.cat((p1, p2))

        def pool(v):
            return v.reshape(1, 8, -1, BEV_H//2, BEV_W//2, 4).sum((1, 5))

        bev = pool(c*p)/(pool(p)+1e-6)
        return a + b + self.alpha*F.interpolate(self.refine(bev), scale_factor=2.,
                                                mode='bilinear', align_corners=False)


class Fusion(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model
        y, x = torch.meshgrid(torch.arange(BEV_H)*BEV_RES + Y_MIN + BEV_RES/2,
                              torch.arange(BEV_W)*BEV_RES + X_MIN + BEV_RES/2, indexing='ij')
        xy = torch.stack((x, y, torch.zeros_like(x), torch.ones_like(x)), -1)
        self.register_buffer('xy', xy.reshape(-1, 4).T[None].expand(3, -1, -1).contiguous())

    def forward(self, sweeps, current_to_history):
        m = self.m
        xy = torch.bmm(current_to_history, self.xy).transpose(1, 2)
        grid = bev_grid_v4l(xy[..., :2]).reshape(3, BEV_H, BEV_W, 2)
        masks = (grid.abs() <= 1.).all(-1).float()[None]
        history = F.grid_sample(sweeps[:3], grid, align_corners=False).flatten(0, 1)[None]
        cur = sweeps[3:4]
        fused = cur + m.temporal(torch.cat((cur, history, masks), 1))
        bev = m.img_bev_encoder_neck(m.img_bev_encoder_backbone(fused))
        return m.position(torch.cat((bev, m.bev_pos_xy), 1))


class Planner(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head
        assert head.energy_cfg['w_prog'] == 0

    def forward(self, bev, ego, command):
        _, layers = self.head.generate(bev, ego, None)
        last = layers[-1]
        poses = last['traj_8']
        safe, im = self.head.scorer(bev, poses, ego, command)
        a, k = last['a_knots'], last['kappa_knots']
        jerk = (a[..., 1:] - a[..., :-1])/.5
        dk = (k[..., 1:] - k[..., :-1])/.5
        penalty = (F.relu(jerk.abs()-4.).square() + F.relu(dk.abs()-.15).square()).mean(-1)
        w = self.head.energy_cfg
        road, col, hw = F.logsigmoid(safe).unbind(-1)
        score = (w['alpha_road']*road + w['alpha_col']*col + w['alpha_hw']*hw
                 - w['w_jerk']*penalty + w['w_im']*im.log_softmax(-1))
        idx = score.argmax(-1)
        return poses[0].index_select(0, idx), idx, score


def digest(path):
    with open(path, 'rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def shapes(items):
    out = {}
    for x in items:
        t = x.type.tensor_type
        if not t.HasField('shape') or any(not d.HasField('dim_value') for d in t.shape.dim):
            raise ValueError(f'Unresolved shape {x.name} {t}')
        out[x.name] = [d.dim_value for d in t.shape.dim]
    return out


def verify(path, inputs):
    model = onnx.load(path)
    assert [(o.domain, o.version) for o in model.opset_import] == [('', 17)]
    assert not model.functions and all(not n.domain for n in model.graph.node)
    ops = Counter(n.op_type for n in model.graph.node)
    assert not ops.keys() & {'NonZero', 'If', 'Loop', 'Scan', 'Unique', 'Compress'}
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    # Legacy attention uses shape arithmetic that ONNX inference leaves symbolic.
    # Read only Shape outputs on the fixed inputs, never the feature maps.
    unknown = []
    for value in model.graph.value_info:
        try:
            shapes([value])
        except ValueError:
            unknown.append(value)
    if unknown:
        g = model.graph
        names = []
        for i, value in enumerate(unknown):
            key = f'probe_{i}'
            names.append(key)
            g.node.append(onnx.helper.make_node('Shape', [value.name], [key]))
            g.output.append(onnx.helper.make_tensor_value_info(key, onnx.TensorProto.INT64, [None]))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        sess = ort.InferenceSession(model.SerializeToString(), opts, providers=['CPUExecutionProvider'])
        dims = sess.run(names, {name: t.numpy() for name, t in inputs.items()})
        del sess
        del g.node[-len(names):]
        del g.output[-len(names):]
        for v, shape in zip(unknown, dims):
            v.type.tensor_type.ClearField('shape')
            v.type.tensor_type.shape.SetInParent()
            for size in shape:
                v.type.tensor_type.shape.dim.add().dim_value = int(size)
    g = model.graph
    internal = shapes(g.value_info)
    outputs = shapes(g.output)
    missing = {v for n in g.node for v in n.output if v} - internal.keys() - outputs.keys()
    assert not missing, sorted(missing)[:3]
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)
    return dict(inputs=shapes(g.input), outputs=outputs, ops=ops, nodes=len(g.node),
                shape_probes=len(unknown), intermediate_shapes=len(internal), sha256=digest(path), bytes=path.stat().st_size)


def as_np(tensors):
    return [t.contiguous().numpy() for t in tensors]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('work_dirs/e2e/navsim_v4l/onnx'))
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    torch.backends.mha.set_fastpath_enabled(False)
    cfg = load_config()
    model = build_model(cfg, load_pretrained=False).eval().requires_grad_(False)
    ds = data.NavtrainDataset(cfg['index'], os.environ['OPENSCENE_DATA_ROOT'], 'val')
    token, hist, _ = ds.record(args.index)
    agent = data.AgentInput.from_scene_dict_list(hist, ds.blobs, data.HISTORY, data.sensor_config())
    batch = {key: t[None] for key, t in v4l_features(agent).items()}
    k, ext = (batch[key][:, 0] for key in ('intrinsics', 'camera_to_ego'))
    assert all(torch.equal(batch[key], batch[key][:, :1].expand_as(batch[key]))
               for key in ('intrinsics', 'camera_to_ego'))
    print('Reference', token)
    ref = model(batch, return_details=True)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    info = dict(seed=0, weights='random', config='configs/e2e/navsim_v4l.json',
                anchor_sha256=digest(cfg['control_anchors']), opset=17, precision='FP32',
                val_token=token, val_index=args.index, intrinsics=k[0].tolist(),
                camera_to_ego=ext[0].tolist(), cameras=data.CAMERAS,
                versions=dict(torch=torch.__version__, onnx=onnx.__version__, ort=ort.__version__),
                source={p: digest(p) for p in ['env/e2e/v4l_onnx.py',
                        'mmdet3d/models/navsim_planner_v4l.py', 'configs/e2e/navsim_v4l.json']},
                graphs={})
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    opts.inter_op_num_threads = 1

    def export(name, net, inputs, outputs):
        print('Exporting', name)
        path = out / (name + '.onnx')
        torch.onnx.export(net.eval(), tuple(inputs.values()), str(path),
                          input_names=list(inputs), output_names=outputs, opset_version=17,
                          dynamo=False)
        info['graphs'][name] = verify(path, inputs)
        print(name, info['graphs'][name]['nodes'])
        session = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
        return lambda *vals: session.run(None, dict(zip(inputs, vals, strict=True)))

    front, other = batch['front'][0], batch['images'][0]
    ego, cmd = batch['ego_status'], batch['command']
    inv = torch.linalg.inv(batch['ego_to_current'][0, :3])
    plan = export('planner', Planner(model.planner_head),
                  dict(bev=ref['bev'], ego_status=ego, command=cmd), ['poses', 'selected', 'score'])
    enc_f = export('front', Vision(model, k, ext, True), dict(rgb=front[0]), ['fc', 'fd'])
    enc_o = export('surround', Vision(model, k, ext, False), dict(rgb=other[0]), ['oc', 'od'])
    sweeps = []
    for t in range(4):
        values = enc_f(front[t].numpy()) + enc_o(other[t].numpy())
        if t == 0:
            project = export('project', Project(model, k, ext),
                             dict(zip(('fc', 'fd', 'oc', 'od'), map(torch.from_numpy, values))),
                             ['sweep'])
        sweeps.append(project(*values)[0])
    sweeps = np.concatenate(sweeps)
    fuse = export('fusion', Fusion(model), dict(sweeps=torch.from_numpy(sweeps),
                                                current_to_history=inv), ['bev'])
    bev = fuse(sweeps, inv.numpy())[0]
    poses, selected, score = plan(bev, ego.numpy(), cmd.numpy())
    assert all(np.isfinite(v).all() for v in (bev, poses, score))
    delta = np.abs(poses-ref['poses'].numpy())
    metrics = dict(selected=int(selected[0]), torch_selected=int(ref['selected'][0]),
                   max_xy_m=float(delta[..., :2].max()), max_yaw_rad=float(delta[..., 2].max()),
                   max_bev=float(np.abs(bev-ref['bev'].numpy()).max()),
                   max_score=float(np.abs(score-ref['score'].numpy()).max()))
    print(metrics)
    assert metrics['selected'] == metrics['torch_selected']
    assert metrics['max_xy_m'] <= .005 and metrics['max_yaw_rad'] <= .001
    info['verification'] = metrics
    (out/'manifest.json').write_text(json.dumps(info, indent=2)+'\n')


if __name__ == '__main__':
    main()
