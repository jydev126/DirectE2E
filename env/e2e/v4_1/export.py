"""Four-rank export for the validation winner. No test annotations in the model input."""
import os,sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import default_collate
from .io import read,save,sha
from .recipes import config,config_path
from .runtime import build,setup,forward,move
from .validation import selected,batches,validation_data

def winner(k):
    cfg=config(k)
    train=Path(cfg['work_dir'])/'train'
    last=read(train/'last.json')
    best=read(train/'best.json')
    assert last['done'] and best==max(last['curve'],key=lambda v:v['pdms'])
    ck=train/('best.ckpt' if k in 'acdt' else 'best.pth')
    assert sha(ck)==best['checkpoint_sha256']
    return cfg,best,ck

def scenes_for(mode,cfg):
    if mode=='navtest':
        from env.e2e.v4b_stage2 import metadata
        from navsim.common.dataloader import SceneLoader
        from navsim.common.dataclasses import SceneFilter
        from env.navsim.data import sensor_config
        tokens,logs,_,spec=metadata()
        root=Path(os.environ['OPENSCENE_DATA_ROOT'])
        scenes=SceneLoader(root/'navsim_logs/test',root/'sensor_blobs/test',SceneFilter(**spec),sensor_config())
        assert set(scenes.tokens)==set(tokens)
        np.testing.assert_array_equal(logs,[scenes.scene_frames_dicts[str(t)][3]['log_name'] for t in tokens])
        return scenes,None,tokens
    import protocol as p
    plan=p.read_plan()
    tokens=p.flatten(plan['smoke'])
    if mode=='full':
        smoke=read(Path(cfg['eval_dir'])/'navhard/smoke/passed.json')
        assert smoke['passed'] and smoke['valid']==32 and smoke['binding']==plan['binding']
        first=set(tokens)
        tokens+=[t for t in p.flatten(plan['groups']) if t not in first]
    assert len(tokens)==len(set(tokens))==(32 if mode=='smoke' else 5912)
    return p.load_scenes(plan,True),plan,np.array(tokens)

def visual(k,cfg,agent):
    if k=='n':
        from env.e2e.navcart.model import features
    elif k=='a':
        from env.e2e.v4a_data import mixed_features
        return mixed_features(agent,tuple(cfg['v4a']['front_hw']))[0]
    elif k=='l':
        from env.e2e.v4l_data import v4l_features
        return v4l_features(agent,tuple(cfg['v4l']['front_hw']),tuple(cfg['v4l']['other_hw']))
    else:
        from env.navsim.data import features
    return features(agent)

def online(k,cfg,device,rank,scenes,plan,tokens):
    import cv2
    cv2.setNumThreads(1)
    ids=np.arange(rank,len(tokens),4)
    batch=cfg['per_device_batch_size']
    if k in 'cdt':
        from env.e2e.v5dt.evaluate import hard_rig,online_batch
        from env.e2e.v5dt.data import move_inputs
        from env.e2e import build_v5d_cache as teacher
        if k=='c':
            from env.e2e import build_v5b_cache as teacher
        import timm  # resolve the 5090 build before the teacher changes sys.path
        extractor=teacher.FrozenDualTeacherExtractor(cfg['teachers'],device)
    for pos in range(0,len(ids),batch):
        group=ids[pos:pos+batch]
        if k not in 'cdt':
            x=move(default_collate([visual(k,cfg,scenes.get_agent_input_from_token(str(tokens[i]))) for i in group]),device)
        else:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            if k=='t':
                if plan is None:
                    windows={i:scenes.scene_frames_dicts[str(tokens[i])][:4] for i in group}
                    x=online_batch(group,extractor,windows=windows)
                else:
                    x=online_batch(group,extractor,hard=(scenes,plan,tokens))
                x=move_inputs(x,device)
            else:
                items=[]
                for i in group:
                    token=str(tokens[i])
                    if plan is None:
                        f=scenes.scene_frames_dicts[token][3]
                        assert f['token']==token
                        blobs=Path(os.environ['OPENSCENE_DATA_ROOT'])/'sensor_blobs/test'
                        rig=teacher.images(blobs,f) if k=='c' else teacher.old.images(blobs,f)
                        ego,cmd=f['ego_dynamic_state'],f['driving_command']
                    else:
                        row,rigs=hard_rig(scenes,plan,token)
                        rig=list(rigs)[-1]
                        ego,cmd=row['ego_status'],row['command']
                    datum=extractor([rig])[0]
                    if k=='c': datum=teacher.pack(*datum)
                    items.append(dict(datum,ego_status=np.asarray(ego,'f'),command=np.asarray(cmd,'f')))
                x=move(default_collate(items),device)
            from env.e2e.v5d_common import precision
            if k=='c':
                from env.e2e.v5b_common import precision
            precision()
        yield x,torch.as_tensor(group),None

@torch.no_grad()
def main(k,mode):
    cfg,best,ck=winner(k)
    rank=int(os.environ['LOCAL_RANK'])
    device,uuid=setup(k,rank)
    net=build(k,cfg)
    state=torch.load(ck,map_location='cpu',weights_only=False)
    assert state['config']==cfg and state['epoch']==best['epoch']
    net.load_state_dict(state['ema'],strict=True)
    del state
    net.to(device).eval().requires_grad_(False)
    root=Path(cfg['eval_dir'])
    val=mode=='val'
    if val:
        ds=validation_data(k,cfg)
        tokens=np.asarray(ds.tokens)
        stream=batches(ds,k,cfg,device,rank)
        out=root/f"epoch_{best['epoch']}"
    else:
        scenes,plan,tokens=scenes_for(mode,cfg)
        stream=online(k,cfg,device,rank,scenes,plan,tokens)
        out=root/('navtest' if mode=='navtest' else 'navhard/'+mode)
    out.mkdir(parents=True,exist_ok=True)
    path=out/f'rank_{rank}.npz'
    bind=dict(mode=mode,config=sha(config_path(k)),checkpoint=best['checkpoint_sha256'],source=sha(__file__))
    parts=[]
    for x,i,y in stream:
        pred=forward(k,net,x)
        sel,poses=selected(pred)
        layer=pred['layers'][-1]
        values={n:pred[n] for n in ('z_safe','z_im','score','progress','jerk_norm','fixed','log_im','z_prog') if n in pred}
        values.update(poses=poses,candidates=layer['traj_8'],traj_20=layer['traj_20'],traj_40=layer['traj_40'],
                      z_control=layer['z'],ego=x['ego_status'],command=x['command'])
        part={key:t.float().cpu().numpy() for key,t in values.items()}
        assert all(np.isfinite(v).all() for v in part.values())
        part.update(index=i.numpy(),selected=sel.cpu().numpy())
        if val:
            part['ade']=np.linalg.norm(part['candidates'][...,:2]-y.numpy()[:,None,:,:2],axis=-1).mean(-1)
        parts.append(part)
        if len(parts)%50==0: print(mode,rank,len(parts))
    data={key:np.concatenate([p[key] for p in parts]) for key in parts[0]}
    ids=data['index']
    np.testing.assert_array_equal(ids,np.arange(rank,len(tokens),4))
    if val:
        with np.load(out/'scores.npz') as reference:
            for key in ('selected','poses'):
                np.testing.assert_array_equal(data[key],reference[key][ids])
    with path.with_suffix('.partial').open('wb') as f:
        np.savez(f,**data,tokens=tokens[ids],checkpoint_sha256=bind['checkpoint'])
    path.with_suffix('.partial').replace(path)
    save(path.with_suffix('.json'),dict(sha256=sha(path),binding=bind,uuid=uuid))

if __name__=='__main__': main(*sys.argv[1:])
