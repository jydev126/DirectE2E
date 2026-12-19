"""Versioned run identities. Legacy inputs are read-only."""
from pathlib import Path
from .io import ROOT, read, save

GT = '77d89aa59ce4abd00d4cde264025db122069b1d6527103669e9c0f235c470243'
MODELS = dict(l='4l', c='5c_latent', n='4l_navcart', d='5d_surf_field',
              v='4_kinematic', a='4a_bnfix_frozen', p='4p1', t='5d_temporal')
ROOTS = {k:'navsim_v'+s[0]+'.1'+s[1:] for k,s in MODELS.items()}
ROOTS['c'] = 'navsim_v5.1c_scratch'
PLAN = Path('work_dirs/e2e/navsim_v4.1_kinematic/queue')
def config_path(k):
    s = MODELS[k]
    return Path('configs/e2e')/f'navsim_v{s[0]}.1{s[1:]}.json'

def derive(k):
    base = read('configs/e2e/navsim_v4_kinematic.json')
    c = read('configs/e2e/navsim_v'+MODELS[k]+'.json') if k!='a' else dict(base)
    if k == 'p':
        c = dict(base, **c)
        c['base'] = str(config_path('v'))
    if k == 'a':
        spec = read('configs/e2e/navsim_v4a.json')
        spec.update(backbone_mode='frozen',backbone_lr_multiplier=0.,base=str(config_path('v')),
                    work_dir='work_dirs/e2e/'+ROOTS[k],eval_dir='eval_results/e2e/'+ROOTS[k])
        c.update(v4a=spec,backbone_mode='frozen',backbone_lr=0.)
    if k in 'cdt':
        c['v4_config'] = str(config_path('v'))
    if k in 'vap':
        c['visual_config'] = str(config_path('v'))
        c['nuimages'] = read('configs/e2e/navsim_v4p1.json')['nuimages']
    batch = 8 if k in 'cd' else 4
    epochs = list(range(5,c['epochs']+1))
    c.update(work_dir='work_dirs/e2e/'+ROOTS[k],eval_dir='eval_results/e2e/'+ROOTS[k],
             world_size=4,per_device_batch_size=batch,accumulation=8//batch,gt_release=GT,
             cache=str(ROOT), index=str(ROOT/'navtrain.sqlite'),manifests=str(ROOT),
             road_cache=str(ROOT/'geometry'),val_epochs=epochs,official_epochs=epochs,early_stop_drops=2,
             workers=5 if k in 'ln' else 4,val_workers=3,run_name=ROOTS[k])
    return c

def config(k):
    c = read(config_path(k))
    if c!=derive(k):
        raise ValueError('Recipe drift: '+k)
    return c

if __name__=='__main__':
    for key in MODELS:
        save(config_path(key),derive(key))
