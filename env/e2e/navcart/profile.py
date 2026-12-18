"""B=1 real-window dense MAC accounting. Elementwise, pooling and RK2 excluded."""
from collections import Counter
from pathlib import Path
from .model import CONFIG, Dataset, build_model, load_config, torch, np, data
from .watch import AUTO, dump, digest, CFG
from env.e2e import v4l_runtime, v4l_data
from torch import nn


@torch.no_grad()
def measure(model, x):
    model.eval()
    mac, activation = Counter(), Counter()
    hooks = []

    def hook(key):
        def measure_op(layer, args, output):
            if isinstance(layer, nn.MultiheadAttention):
                b, n, c = args[0].shape
                s = args[1].shape[1]
                mac[key] += b*((2*n+2*s)*c*c+2*n*s*c)
                return
            mac[key] += output.numel()*layer.weight[0].numel()
            activation[key] = max(activation[key], output.numel()*4)
        return measure_op

    for name, layer in model.named_modules():
        if isinstance(layer, (nn.Conv2d,nn.Linear,nn.MultiheadAttention)):
            key = 'scorer' if name.startswith('planner_head.scorer') else name.split('.')[0]
            hooks.append(layer.register_forward_hook(hook(key)))
    pred = model(x,return_details=True)
    for h in hooks:
        h.remove()
    assert pred['bev'].shape == (1,256,208,304) and torch.isfinite(pred['score']).all()
    valid = []
    for proj, sl in ([(model.projection,slice(None))] if hasattr(model,'projection') else
                     [(model.front_projection,slice(1)),(model.other_projection,slice(1,None))]):
        a,b,c = proj.coordinates(x['intrinsics'][:,3,sl],x['camera_to_ego'][:,3,sl]).unbind(-1)
        valid.append(int(((a>=-52)&(a<100)&(b>=-52)&(b<52)&(c>=-5)&(c<3)).sum()))
    pixels = sum(x[k].numel() for k in ('front','images') if k in x)//12
    img = sum(mac[k] for k in ('img_backbone','img_neck','depth_net'))
    return dict(mac=mac,dense_gmac=sum(mac.values())/1e9,image_gmac_per_sweep=img/4e9,
                parameters=sum(p.numel() for p in model.parameters()),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                largest_layer_output_bytes_fp32=activation,pixels_per_sweep=pixels,
                frustum_per_sweep=pixels//256*128,valid_per_sweep=sum(valid),
                lift_mac=4*sum(valid)*80,lift_read_bytes_no_reuse=4*sum(valid)*(80*4+4+8),
                lift_output_bytes=4*80*208*304*4,reverse_samples=4*8*104*152*4,
                reverse_dense_fp32_bytes_per_sweep=8*104*152*4*(80+128)*4)


if __name__ == '__main__':
    torch.set_num_threads(8)
    torch.manual_seed(0)
    cfg = load_config(CONFIG)
    ds = Dataset(cfg,'train')
    x,y = ds[0]
    token,hist,_ = ds.record(0)
    agent = data.AgentInput.from_scene_dict_list(hist, ds.blobs, 4, data.sensor_config())
    old = v4l_data.v4l_features(agent)
    for k in ('camera_to_ego','ego_to_current','command','ego_status'):
        assert torch.equal(old[k],x[k])
    for i in range(8):
        s = .75 if i == 0 else 1.5
        a = torch.tensor([[s,0,.5*s-.5],[0,s,4+.5*s-.5],[0,0,1]])
        torch.testing.assert_close(a@old['intrinsics'][:,i],x['intrinsics'][:,i],atol=.0002,rtol=0)
    assert x['images'].shape == (4,8,3,560,960)
    assert not x['images'][...,:4,:].any() and not x['images'][...,-4:,:].any()
    for k,limit in [('gt_depth_front',108),('gt_depth_other',60)]:
        d = y[k]
        assert d.shape[-2:] == (35,60) and (d>=1).any() and ((d==0)|((d>=1)&(d<limit))).all()
    info = dict(token=token,cameras=data.CAMERAS,raw_hw=[getattr(agent.cameras[0],k).image.shape[:2] for k in data.CAMERAS],
                config=digest(CONFIG),pretrained=digest(cfg['v4l']['nuimages_ckpt']),anchors=digest(cfg['control_anchors']))
    for name,model,features in [('V4-L',v4l_runtime.build_model(load_config()),old),
                                ('V4L-Navcart',build_model(cfg),x)]:
        info[name] = measure(model,{k:v[None] for k,v in features.items()})
        print(name,info[name])
    dump(AUTO/'profile.json',info)
