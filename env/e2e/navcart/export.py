"""B=1 static inference only. Publish the completion manifest last."""
from .model import CONFIG, build_model, data, features, load_config, torch, np
from .watch import digest, dump, load, lock, AUTO
from .geometry import StaticLift, StaticBackward, table
from env.e2e.v4l_onnx import Planner, Fusion, verify, camera_params
from pathlib import Path
import os
import onnx
import onnxruntime as ort
import sys
from torch import nn

OUT = AUTO.parent/'onnx'


class Inference(nn.Module):
    def __init__(self, m, k, ext):
        super().__init__()
        self.m = m
        c,d = m._joint_camera_se(k,ext)
        self.register_buffer('c',c)
        self.register_buffer('d',d)
        self.lift = StaticLift(m.projection,k,ext)
        self.reverse = StaticBackward(m.backward_projection,camera_params(k,ext))
        self.fuse = Fusion(m)
        self.plan = Planner(m.planner_head)

    def forward(self, images, rig_id, current_to_history, ego_status, command):
        c,d = (table(v,rig_id).unsqueeze(0).expand(4,-1,-1,-1,-1) for v in (self.c,self.d))
        ctx,depth = self.m.vision(images,c,d)
        args = ctx.flatten(0,1), depth.flatten(0,1), rig_id
        sweeps = self.lift(*args)+self.reverse(*args)
        bev = self.fuse(sweeps,current_to_history)
        return self.plan(bev,ego_status,command)[0]


def cases(ds):
    # Frozen V4 Ep8 val margins, independent of either test split.
    with np.load('eval_results/e2e/navsim_v4_kinematic/epoch_8/candidates.npz') as z:
        scores = z['score'].astype(np.float32)
        top = np.sort(scores,axis=1)[:,-2:]
        margins = dict(zip(z['tokens'].astype(str),top[:,1]-top[:,0]))
    assert len(margins) == len(ds) == 18179
    found = {}
    for i in range(0,len(ds),7):
        tok,h,target = ds.record(i)
        x,y,yaw = target[-1]
        if abs(yaw)>.65 and x>2:
            found.setdefault('turn',i)
        if np.hypot(x,y)<1.5:
            found.setdefault('slow',i)
        if x>32 and abs(yaw)<.1:
            found.setdefault('straight',i)
        if len(found)==3:
            break
    assert len(found)==3
    hard = set(sorted(margins,key=margins.get)[:3])
    for tok in sorted(hard):
        row, = ds.db.execute("select rowid from scenes where token=? and split='val'",(tok,)).fetchone()
        found['close_'+tok] = ds.ids.index(row)
        hard.remove(tok)
    assert not hard
    found['alignment'] = 0
    return found,margins


def sample(ds,i):
    token,h,target = ds.record(i)
    x = features(data.AgentInput.from_scene_dict_list(h,ds.blobs,4,data.sensor_config()))
    assert all(torch.equal(x[key],x[key][:1].expand_as(x[key])) for key in ('intrinsics','camera_to_ego'))
    return token,{k:v[None] for k,v in x.items()},target


def pack(x,rig):
    return dict(images=x['images'][0],rig_id=torch.tensor([rig],dtype=torch.int32),
                current_to_history=torch.linalg.inv(x['ego_to_current'][0,:3]),
                ego_status=x['ego_status'],command=x['command'])


def lower(path):
    """W[40,8] x knots[B,K,8] is a right MatMul with a constant transpose."""
    import onnx
    proto = onnx.load(path)
    g = proto.graph
    weights = {v.name: v for v in g.initializer}
    new = {}
    for n in g.node:
        if n.op_type != 'Einsum':
            continue
        equation = next(a.s for a in n.attribute if a.name == 'equation')
        key = n.input[0]
        if equation != b'st,bkt->bks' or key not in weights:
            raise ValueError((equation, key))
        if key not in new:
            new[key] = key + '_transpose'
            g.initializer.append(onnx.numpy_helper.from_array(
                onnx.numpy_helper.to_array(weights[key]).T.copy(), new[key]))
        n.op_type = 'MatMul'
        del n.attribute[:]
        n.input[:] = [n.input[1], new[key]]
    used = {v for n in g.node for v in n.input}
    for key in new:
        if key not in used:
            g.initializer.remove(weights[key])
    onnx.save(proto, path)


def debug_session(path,opts):
    proto = onnx.load(path)
    g = proto.graph
    needed = {'waypoints'}
    assert not proto.training_info
    for n in reversed(g.node):
        assert needed.intersection(n.output), n.name
        needed.update(n.input)
    assert all(t.name in needed and not t.external_data for t in g.initializer)
    arg, = [n for n in g.node if n.op_type=='ArgMax']
    for name,dtype,shape in [(arg.output[0],onnx.TensorProto.INT64,[1]),(arg.input[0],onnx.TensorProto.FLOAT,[1,64])]:
        g.output.append(onnx.helper.make_tensor_value_info(name,dtype,shape))
    return ort.InferenceSession(proto.SerializeToString(),opts,providers=['CPUExecutionProvider'])


@torch.no_grad()
def main(kind):
    assert kind in ('preview','best') and os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(10)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(0)
    cfg = load_config(CONFIG)
    folder = OUT/kind
    folder.mkdir(parents=True,exist_ok=True)
    guard = lock(folder/'export.lock')
    marker = folder/'manifest.json'
    assert not marker.exists()
    weights = 'preview/untrained (nuImages backbone, seed 0)'
    m = build_model(cfg,kind=='preview').eval().requires_grad_(False)
    if kind=='best':
        weights = load(AUTO/'navcart.json')['best']
        ck = Path(cfg['work_dir'])/'train/best.pth'
        assert digest(ck)==weights['checkpoint_sha256']
        m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['ema'],strict=True)
    ds = data.NavtrainDataset(cfg['index'],os.environ['OPENSCENE_DATA_ROOT'],'val')
    examples,margins = cases(ds)
    rows,rigs = [],[]
    for label,i in examples.items():
        tok,x,y = sample(ds,i)
        pair = x['intrinsics'][0,0],x['camera_to_ego'][0,0]
        rid = next((j for j,(k,e) in enumerate(rigs) if torch.equal(k,pair[0]) and torch.equal(e,pair[1])),len(rigs))
        if rid==len(rigs):
            rigs.append(pair)
        rows.append((label,i,tok,x,y,rid))
    print('cases',examples,'rigs',len(rigs))
    graph = Inference(m,*(torch.stack(v) for v in zip(*rigs))).eval()
    inputs = pack(rows[0][3],0)
    name = 'V4L-Navcart_'+kind+'.onnx'
    path = folder/(name+'.partial')
    torch.onnx.export(graph,tuple(inputs.values()),str(path),input_names=list(inputs),
                      output_names=['waypoints'],dynamo=False,opset_version=17)
    lower(path)
    info = verify(path,inputs)
    assert info['inputs']=={k:list(v.shape) for k,v in inputs.items()} and info['outputs']=={'waypoints':[1,8,3]}
    assert not set(info['ops']) & {'Dropout','Einsum','Scatter','ScatterND','ScatterElements'}
    print('verified',info)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 10
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    session = ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
    debug = debug_session(path,opts)
    records = []
    for label,i,tok,x,y,rid in rows:
        ref = m(x,return_details=True)
        feed = {k:v.numpy() for k,v in pack(x,rid).items()}
        poses, = session.run(None,feed)
        shadow,winner,scores = debug.run(None,feed)
        np.testing.assert_array_equal(poses,shadow)
        delta = np.abs(poses-ref['poses'].numpy())
        top = torch.topk(ref['score'][0],2)
        record = dict(case=label,index=i,token=tok,rig=rid,speed=float(x['ego_status'][0,0]),
                      target=y[-1].tolist(),history_xy=feed['current_to_history'][0,:2,3].tolist(),
                      historical_margin=float(margins[tok]),margin=float(top.values[0]-top.values[1]),
                      selected=int(winner[0]),reference=int(ref['selected'].item()),
                      max_xy_m=float(delta[...,:2].max()),max_yaw_rad=float(delta[...,2].max()),
                      max_score=float(np.abs(scores-ref['score'].numpy()).max()))
        print(record)
        records.append(record)
        dump(folder/'validation.json',records)
        if not (np.isfinite(scores).all() and record['selected']==record['reference']
                and record['max_xy_m']<=.005 and record['max_yaw_rad']<=.001):
            np.savez(AUTO/f'{kind}-mismatch.npz',scores=scores,reference=ref['score'].numpy(),
                     candidates=ref['layers'][-1]['traj_8'].numpy(),poses=poses)
            raise ValueError(record)
    io = dict(inputs={k:dict(shape=list(v.shape),dtype=str(v.numpy().dtype)) for k,v in inputs.items()},
              cameras=data.CAMERAS,images='oldest first, RGB rectified 960x552 + 4 zero rows top and bottom',
              rigs=[dict(intrinsics=k.tolist(),camera_to_ego=e.tolist()) for k,e in rigs],
              projection=graph.lift.stats,rig_id='exact match of all 4 frames, zero-based',
              current_to_history='inverse of ego_to_current for frames 0..2',
              ego_status=['vx','vy','ax','ay'],command=['left','straight','right','other'],
              waypoints='FP32 [1,8,3], rear axle, x forward m, y left m, yaw rad, 0.5..4s')
    dump(folder/'io_spec.json',io)
    path.replace(folder/name)
    dump(marker,dict(model='V4L-Navcart',weights=weights,opset=17,custom_ops=[],graph=info,
                     config=digest(CONFIG),validation_passed=True,selected_rate=1.,samples=len(rows),
                     ort=ort.__version__,torch=torch.__version__,onnx=onnx.__version__,
                     files={f:digest(folder/f) for f in [name,'io_spec.json','validation.json']}))


if __name__ == '__main__':
    main(sys.argv[1])
