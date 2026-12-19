"""Aggregate v4_turns.py outputs and draw paired medians in a common turn direction."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('eval_results/e2e/navsim_v4_kinematic/tracking_all')


def read(name):
    return pd.read_csv(ROOT / (name+'.csv'), dtype={'token':str}).set_index('token',verify_integrity=True)


def stats(a):
    result = dict(n=len(a), logs=a.log.nunique(), over_half=(a.lat>.5).sum(), over_meter=(a.lat>1).sum())
    for k in ['lat','fde','p_radius','t_radius','p_jx','t_jx','p_jy','t_jy','p_ay','t_ay',
              'p_rate','t_rate','p_dk','t_dk','steer_max','steer_rate']:
        for q in [.5,.95]:
            result[f'{k}_p{int(q*100)}'] = a[k].quantile(q)
    for key in ['dac','nc','either']:
        ref, tracked = a[key+'_ref']<1, a[key]<1
        result.update({key+'_both':(ref & tracked).sum(), key+'_added':(~ref & tracked).sum(),
                       key+'_avoided':(ref & ~tracked).sum(), key+'_pass':(~ref & ~tracked).sum()})
    return result


def paired(a):
    # Resample whole logs. Each draw retains both trajectories and all windows of each log.
    rng = np.random.default_rng(42)
    logs = list(a.groupby('log').indices.values())
    metrics = ['radius','ay','jy','jx','rate']
    diff = np.stack([a['t_'+k]-a['p_'+k] for k in metrics],axis=1)
    samples = []
    for draw in rng.integers(len(logs),size=(3000,len(logs))):
        samples.append(np.median(diff[np.concatenate([logs[i] for i in draw])],axis=0))
    lo,hi = np.percentile(samples,[2.5,97.5],axis=0)
    return pd.DataFrame(dict(median=np.median(diff,axis=0),lo=lo,hi=hi,
                             fraction_positive=(diff>0).mean(0)),index=metrics)


def draw(a):
    with np.load(ROOT/'paths.npz') as z:
        paths = np.stack([z[token] for token in a.index])
    p, t = paths[:,:9], paths[:,9::5]
    direction = np.sign(a.p_yaw.to_numpy())[:,None]
    def curves(x):
        h = np.unwrap(x[:,:,2])*direction
        ds = np.linalg.norm(np.diff(x[:,:,:2],axis=1),axis=2)
        k = np.diff(h)/ds.clip(.5)
        k[ds<.5] = 0
        return np.degrees(h), k
    hp,kp = curves(p)
    ht,kt = curves(t)
    e = t-p
    lat = direction*(e[:,:,1]*np.cos(p[:,:,2])-e[:,:,0]*np.sin(p[:,:,2]))
    data = pd.DataFrame(dict(time_s=np.arange(9)*.5,plan_deg=np.median(hp,0),track_deg=np.median(ht,0),
                             lat_p10=np.percentile(lat,10,axis=0),lat_med=np.median(lat,0),
                             lat_p90=np.percentile(lat,90,axis=0)))
    data.to_csv(ROOT/'timing.csv',index=False)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="380" viewBox="0 0 1080 380">',
           '<rect width="100%" height="100%" fill="#f7f9fc"/>',
           '<g font-family="sans-serif" fill="#193148">']
    def label(x,y,s,size=14,color='#193148',align='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{align}">{s}</text>')
    teal,red = '#00776e','#c44c23'
    label(24,32,f'V4 Ep8   /   navtest   ·   {len(a):,} turns   ·   pointwise medians',19)
    label(745,32,'Plan',16,teal)
    label(824,32,'Tracked',16,red)
    label(930,32,'10–90% offset',15,'#576c83')
    for i,(title,ticks,series) in enumerate([
        ('Heading into turn (°)',[0,15,30,45,60],[hp,ht]),
        ('Curvature into turn (1/m)',[0,.02,.04,.06,.08],[kp,kt]),
        ('Lateral offset (m)',[-1.2,-.8,-.4,0,.4],[lat])]):
        x0 = 59+i*356
        label(x0,76,title,16)
        y = lambda v: 310-208*(v-ticks[0])/(ticks[-1]-ticks[0])
        for tick in ticks:
            yy = y(tick)
            label(x0-9,yy+5,str(tick),12,align='end')
            svg.append(f'<path d="M{x0} {yy}h264" stroke="{"#8799ac" if tick==0 else "#d8e1e9"}"/>')
        for j in range(5):
            label(x0+66*j,335,str(j)+'s',12,align='middle')
        def points(arr):
            return ' '.join(f'{x0+33*(j+(len(arr)==8)*.5):.1f},{y(v):.2f}' for j,v in enumerate(arr))
        if i==2:
            poly = points(data.lat_p10)+' '+' '.join(points(data.lat_p90).split()[::-1])
            svg.append(f'<polygon points="{poly}" fill="#849fbd" opacity=".28"/>')
            label(x0,363,'Negative means outside the turn',13)
        for j,z in enumerate(series):
            color = [teal,red][j] if i<2 else '#294f7e'
            pts = points(np.median(z,0))
            svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3"/>')
            for pt in pts.split():
                xx,yy = pt.split(',')
                svg.append(f'<circle cx="{xx}" cy="{yy}" r="3.5" fill="{color}"/>')
    out = Path('figure/e2e/navsim_v4_kinematic/turns.svg')
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text('\n'.join(svg+['</g></svg>']))


def summary():
    a = read('pairs')
    angle = a.p_yaw.abs()
    moving = a.p_speed >= 2
    turn = moving & (angle>=30)
    assert len(a)==12146 and turn.sum()==2226
    paired(a[turn]).to_csv(ROOT/'paired.csv')
    draw(a[turn])
    ref = read('reference')
    assert set(ref.index)==set(a.index)
    a = a.join(ref)
    for suffix in ['', '_ref']:
        a['either'+suffix] = a[['dac'+suffix,'nc'+suffix]].min(axis=1)
    groups = dict(all=a, slow=a[~moving], under10=a[moving & (angle<10)],
                  mild=a[moving & angle.between(10,30,inclusive='left')], turn=a[turn],
                  passed=a[turn & (a.either==1)], failed=a[turn & (a.either<1)],
                  sharp=a[moving & (angle>=60)])
    pd.DataFrame({k:stats(v) for k,v in groups.items()}).T.to_csv(ROOT/'summary.csv')
    wheel = read('wheel').join(read('wheel_score'),how='inner')
    assert set(wheel.index)==set(a.index[turn])
    b = a[turn].join(wheel)
    np.testing.assert_allclose(b.lat,b.cold,atol=1e-4)
    b['either_wheel'] = b[['dac_wheel','nc_wheel']].min(axis=1)
    for key in ['dac','nc','either']:
        print(key)
        print(b.groupby([key+'_ref',key,key+'_wheel']).size())
    b.to_csv(ROOT/'turns.csv')


def history_summary():
    df = read('pairs')
    h, scores = read('history_input'),read('history')
    assert set(df.index)==set(h.index)==set(scores.index)
    assert (df.log==h.loc[df.index,'log']).all()
    df = df.join(h.drop(columns='log')).join(scores)
    df['lat2'] = df.lat2.abs()
    df['jy'] = df.t_jy
    df['jx'] = df.t_jx
    df['radius'] = df.t_radius
    for suffix in ('','_h'):
        df['either'+suffix] = df[['dac'+suffix,'nc'+suffix]].min(axis=1)
    assert np.isfinite(df[['lat_h','jy_h','jx_h','fde_h','nc_h','dac_h']]).all().all()
    off = df[~df.usable]
    for key in ('lat','jy','jx','fde','dac','nc'):
        np.testing.assert_allclose(off[key],off[key+'_h'],atol=1e-8,rtol=0)
    angle = df.p_yaw.abs()
    moving = df.p_speed>=2
    turn = moving & (angle>=30)
    groups = dict(all=df, usable=df[df.usable], slow=df[~moving],
                  under10=df[moving & (angle<10)], mild=df[moving & (angle>=10) & ~turn],
                  turn=df[turn], turn_usable=df[turn & df.usable], sharp=df[moving & (angle>=60)],
                  fallback=off)
    rows = {}
    for name,d in groups.items():
        r = dict(n=len(d),logs=d.log.nunique(),used=d.usable.sum())
        for k in ['lat','lat2','jy','jx','fde','radius']:
            for col in [k,k+'_h']:
                r[col] = d[col].median()
                r[col+'_95'] = d[col].quantile(.95)
        for col in ['lat','lat_h']:
            r[col+'_half'] = (d[col]>.5).sum()
            r[col+'_meter'] = (d[col]>1).sum()
        r['improved'] = (d.lat_h<d.lat-1e-8).sum()
        r['worse'] = (d.lat_h>d.lat+1e-8).sum()
        for k in ['dac','nc','either']:
            before,after = d[k]<1,d[k+'_h']<1
            r[k] = before.sum()
            r[k+'_h'] = after.sum()
            r[k+'_added'] = (~before & after).sum()
            r[k+'_fixed'] = (before & ~after).sum()
            r[k+'_mean'] = d[k].mean()
            r[k+'_h_mean'] = d[k+'_h'].mean()
        rows[name] = r
    pd.DataFrame(rows).T.to_csv(ROOT/'history_summary.csv')
    df.to_csv(ROOT/'history_paired.csv')
    output = []
    for name in ['all','turn']:
        d = groups[name]
        logs = list(d.groupby('log').indices.values())
        delta = np.column_stack([d.lat_h-d.lat,d.jy_h-d.jy])
        rates = np.column_stack([(d[k+'_h']<1).astype(float)-(d[k]<1).astype(float)
                                 for k in ['dac','nc','either']])
        def difference(idx):
            return np.r_[np.median(delta[idx],axis=0),100*rates[idx].mean(0)]
        rng = np.random.default_rng(42)
        vals = [difference(np.concatenate([logs[i] for i in draw]))
                for draw in rng.integers(len(logs),size=(3000,len(logs)))]
        lo,hi = np.percentile(vals,[2.5,97.5],axis=0)
        for k,v,l,u in zip(['lat','jy','dac_pp','nc_pp','either_pp'],difference(slice(None)),lo,hi):
            output.append(dict(group=name,metric=k,delta=v,lo=l,hi=u))
    pd.DataFrame(output).to_csv(ROOT/'history_ci.csv',index=False)


if __name__ == '__main__':
    summary()
    if (ROOT/'history.csv').exists():
        history_summary()
