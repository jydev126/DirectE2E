"""Supplement E3 with pairwise displacement and counts near the frame maximum."""
from env.e2e.frozen64_common import OUT, np, bootstrap, atomic_json, read, digest, eq


def measures(model):
    spec=read(OUT/'replay/navtest'/f'frozen64-{model}-pool.json')
    part,=spec['parts']
    assert digest(part['path'])==part['sha256']
    with np.load(part['path']) as f:
        p=f['all_v1'][...,6].astype(float)
        xy=f['candidates'][...,:2]
        logs,tokens=f['logs'],f['tokens']
    i,j=np.triu_indices(64,1)
    assert len(i)==2016
    dis=[]
    for batch in np.array_split(xy,200):
        delta=batch[:,i].astype(float)-batch[:,j]
        dis.append(np.sqrt((delta**2).sum(-1)).mean((1,2)))
    top=p.max(1)
    return tokens,logs,dict(pairwise=np.concatenate(dis),near=(p>=top[:,None]-.01).sum(1),
                            n99=(p>=.99).sum(1),single90=((p>=.9).sum(1)==1),oracle=top,mean=p.mean(1))


if __name__=='__main__':
    t,l,x=measures('v4')
    u,g,y=measures('v5c')
    eq(t,u)
    eq(l,g)
    boot=bootstrap(l)
    res={k:dict(v4=boot(x[k]),v5=boot(y[k]),diff=boot(y[k].astype(float)-x[k])) for k in x}
    higher=y['oracle']>x['oracle']
    worse=y['mean']<x['mean']
    res['paradox']=boot(higher&worse,higher)
    res['lower_mean']=boot(worse)
    atomic_json(OUT/'diversity.json',res)
    print(res['pairwise'])
