"""Gate 2: five seeded intersection/following cache overlays and label checks."""
import argparse
import json
import os,pickle,sqlite3,zlib
from functools import lru_cache
from env.navsim.data import split_config
from env.navsim.build_v2a_cache import rotation
from navsim.common.dataclasses import Scene,SceneFilter,SensorConfig
from navsim.common.dataloader import SceneLoader
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon


def main():
    p=argparse.ArgumentParser(); p.add_argument('--cache',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--index',type=Path,required=True); p.add_argument('--evidence',type=Path,required=True); a=p.parse_args()
    manifest=json.loads((a.cache/'manifest.json').read_text()); assert manifest['complete']
    identity=json.loads((a.cache/'identity.json').read_text())
    arrays={n:np.load(a.cache/(n+'.npy'),mmap_mode='r') for n in
            ('semantics','det_boxes','det_valid_mask','pseudo','pseudo_valid','targets','has_valid_map','sample_weight','future_boxes','future_valid')}
    gt=arrays['targets']; det=arrays['det_boxes']; dv=arrays['det_valid_mask']; pv=arrays['pseudo_valid']
    turning=(abs(gt[:,-1,2])>.3)&(np.linalg.norm(gt[:,-1,:2],axis=-1)>5)&arrays['has_valid_map']
    following=(dv&(det[:,:,9]==0)&(det[:,:,0]>4)&(det[:,:,0]<30)&(abs(det[:,:,1])<3)).any(-1)&arrays['has_valid_map']
    rng=np.random.default_rng(0)
    spec,_=split_config()
    database=sqlite3.connect(a.index.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
    @lru_cache(maxsize=8)
    def load_log(name):
        return SceneLoader(Path(os.environ['OPENSCENE_DATA_ROOT'])/'navsim_logs/trainval',None,
                           SceneFilter(**dict(spec,log_names=[name])),SensorConfig.build_no_sensors()).scene_frames_dicts
    def frames_for(i):
        token=identity['tokens'][i]
        blob=database.execute('SELECT data FROM scenes WHERE token=?',(token,)).fetchone()[0]
        history,_=pickle.loads(zlib.decompress(blob))
        name=history[-1]['cams']['CAM_F0']['data_path'].split('/')[0]
        return load_log(name)[token]
    chosen=[]
    for i in rng.permutation(np.flatnonzero(turning)):
        frame=frames_for(int(i))[3]; pose=Scene._build_ego_status(frame).ego_pose
        api=Scene._build_map_api(frame['map_location'])
        points=np.concatenate((np.zeros((1,2)),gt[i,:,:2]))@rotation(pose[2]).T+pose[:2]
        if any(api.is_in_layer(Point2D(*point),SemanticMapLayer.INTERSECTION) for point in points):
            chosen.append(int(i))
        if len(chosen)==3: break
    assert len(chosen)==3, 'Need three verified intersection scenes'
    chosen+=list(rng.choice(np.array([i for i in np.flatnonzero(following) if i not in chosen]),2,replace=False))
    a.out.mkdir(parents=True,exist_ok=True); a.evidence.mkdir(parents=True,exist_ok=True)
    records=[]
    colors=np.array([[.35,.6,.8],[.95,.7,.25],[.7,.3,.8],[.9,.2,.2]])
    for position,i in enumerate(chosen):
        frames=frames_for(int(i)); raw=frames[3]['anns']; pose=Scene._build_ego_status(frames[3]).ego_pose
        current=np.asarray(raw['gt_boxes']); order=np.argsort(np.linalg.norm(current[:,:2],axis=-1),kind='stable')
        selected=[j for j in order if -16<=current[j,0]<48 and -32<=current[j,1]<32 and (current[j,3:6]>0).all()][:48]
        assert np.allclose(det[i,dv[i],:7],current[selected],atol=1e-6)
        assert np.allclose(det[i,dv[i],7:9],np.asarray(raw['gt_velocity_3d'])[selected,:2],atol=1e-6)
        tracks=[raw['track_tokens'][j] for j in order if np.isfinite(current[j]).all() and (current[j,3:6]>0).all()][:32]
        max_future_error=0.
        for t,frame in enumerate(frames[4:12]):
            future_pose=Scene._build_ego_status(frame).ego_pose
            lookup={token:j for j,token in enumerate(frame['anns']['track_tokens'])}
            for j,token in enumerate(tracks):
                if not arrays['future_valid'][i,j,t]: continue
                source=np.asarray(frame['anns']['gt_boxes'][lookup[token]])
                xy=(source[:2]@rotation(future_pose[2]).T+future_pose[:2]-pose[:2])@rotation(pose[2])
                yaw=source[6]+future_pose[2]-pose[2]
                expected=np.array([*xy,*source[3:5],np.arctan2(np.sin(yaw),np.cos(yaw))])
                max_future_error=max(max_future_error,float(abs(expected-arrays['future_boxes'][i,j,t]).max()))
        assert max_future_error<1e-5
        packed=arrays['semantics'][i]
        masks=np.stack([((packed>>c)&1).astype(bool) for c in range(4)])
        rgb=np.ones((128,128,3))
        for c in range(4): rgb[masks[c]]=.35*rgb[masks[c]]+.65*colors[c]
        fig,ax=plt.subplots(figsize=(10,10)); ax.imshow(rgb,origin='lower',extent=(-16,48,-32,32))
        for box in det[i,dv[i]]:
            x,y,z,l,w,h,yaw,vx,vy,cls=box
            co,si=np.cos(yaw),np.sin(yaw); r=np.array([[co,-si],[si,co]])
            corner=np.array([[-1,-1],[-1,1],[1,1],[1,-1]])*[l/2,w/2]
            ax.add_patch(Polygon(corner@r.T+[x,y],fill=False,color=colors[int(cls)],linewidth=1.1))
            ax.arrow(x,y,vx,vy,width=.04,head_width=.4,color='black',length_includes_head=True)
        ax.plot(*np.concatenate((np.zeros((1,2)),gt[i,:,:2])).T,'k-o',label='Expert')
        for j in np.flatnonzero(pv[i]):
            path=arrays['pseudo'][i,j]
            ax.plot(*np.concatenate((np.zeros((1,2)),path)).T,'--o',label=f'Pseudo {j+1}',linewidth=1.3)
        ax.scatter([0],[0],c='black',marker='^',s=80,label='Rear axle')
        ax.set(xlim=(-16,48),ylim=(-32,32),xlabel='x forward (m)',ylabel='y left (m)',
               title=f'{identity["tokens"][i]} | {identity["splits"][i]} | velocity arrows: 1 s')
        ax.set_aspect('equal'); ax.legend(loc='upper left'); fig.tight_layout()
        filename=f'cache_{identity["tokens"][i]}.png'; fig.savefig(a.out/filename,dpi=140); plt.close(fig)
        assert np.isfinite(det[i]).all() and np.isfinite(arrays['pseudo'][i]).all()
        records.append(dict(index=int(i),token=identity['tokens'][i],figure=str(a.out/filename),
                            selection='verified_intersection' if position<3 else 'following',future_max_error=max_future_error,detections=int(dv[i].sum()),pseudo=int(pv[i].sum()),
                            semantic_pixels=masks.sum((1,2)).tolist()))
    validation=np.array(identity['splits'])=='val'
    assert np.all(arrays['sample_weight'][validation]==1)
    result=dict(samples=records,seed=0,layout='Y,X',bounds=[-16,48,-32,32],resolution=.5,val_unweighted=True,
                visual_review='pending',independent_boxes_velocities_future_verified=True)
    (a.evidence/'gate2.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
