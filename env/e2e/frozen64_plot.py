"""Local plots from the compact server tables. Requires NumPy and Matplotlib."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('eval_results/e2e/frozen64')
DEST=Path('figure/e2e/frozen64')
COLORS={'V4':'#007276','V5-C':'#cf552d'}
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bac7cc',
                     'axes.labelcolor':'#34515c','text.color':'#142d39','ytick.color':'#415b64',
                     'xtick.color':'#415b64','axes.titleweight':'bold','axes.titlesize':11,
                     'axes.titlepad':10,'ytick.major.size':0,'axes.axisbelow':True})


def panel(title,sub,rows,cols):
    fig,axes=plt.subplots(rows,cols,figsize=(13,3.25*rows+1))
    fig.subplots_adjust(left=.065,right=.98,top=.805,bottom=.11,wspace=.3,hspace=.65)
    fig.text(.04,.94,title,fontsize=17,weight='bold')
    fig.text(.04,.894,sub,fontsize=10,color='#465e66')
    for x,(n,c) in zip([.82,.89],COLORS.items()):
        fig.text(x,.937,'● '+n,color=c,weight='bold',fontsize=12)
    for ax in axes.flat:
        ax.grid(axis='y',color='#dce5ea',lw=.75)
    return fig,axes.ravel()


def pool():
    fig,ax=panel('Candidate quality and selection','NAVSIM v1.1   /   12,146 matched frames   /   64 native candidates per frame',2,3)
    means=[]
    for n,c in COLORS.items():
        data=np.load(ROOT/n/'plot.npz')
        p=data['p'].astype(float)
        means.append(p.mean(1))
        for i,x in enumerate([p.ravel(),(p>=.9).sum(1),p.max(1)-data['selected']]):
            vals,cnt=np.unique(x,return_counts=True)
            ax[i].step(vals,100*cnt.cumsum()/x.size,where='post',color=c,lw=2)
        for j,key in enumerate(['S','I']):
            ax[3].plot(np.arange(1,65),100*(data[key]>=.9).mean(0),ls=['-','--'][j],color=c,lw=2)
            ax[4].plot(np.arange(1,65),data[key].mean(0,dtype=float),ls=['-','--'][j],color=c,lw=2)
    for i in [3,4]:
        ax[i].set_xscale('log',base=2)
        ax[i].set_xticks([1,2,4,8,16,32,64],labels=[1,2,4,8,16,32,64])
    diff=means[1]-means[0]
    ax[5].hist(diff,bins=np.arange(-1,1.01,.02),color='#446686',weights=np.full(len(diff),100/len(diff)))
    ax[5].axvline(diff.mean(),color='#cf552d',ls='--',label=f'Mean {diff.mean():+.4f}')
    ax[5].set_xlim(-.4,.4)
    ax[5].legend(frameon=False)
    for a,t,x in zip(ax,['Candidate CDF (%)','Frame CDF (%)','Oracle gap CDF (%)','Coverage at PDMS ≥ 0.90 (%)',
                        'Oracle within Top-K','Paired frame differences (%)'],
                     ['PDMS','Number at PDMS ≥ 0.90','Best PDMS − selected PDMS',
                      'K   (solid score, dashed imitation)','K   (solid score, dashed imitation)',
                      'Mean PDMS, V5-C − V4 (central range)']):
        a.set_title(t,loc='left')
        a.set_xlabel(x)
    fig.savefig(DEST/'pool.png',dpi=165)


def inertia():
    result=json.loads((ROOT/'inertial.json').read_text())
    fig,ax=panel('Inertial reranking on frozen plans','NAVSIM v2 one-stage   /   changes in percentage points vs λ = 0   /   shaded bands show paired 95% intervals',2,4)
    for n,c in COLORS.items():
        rows=result[n]['rows']
        grid=[r['lam'] for r in rows]
        def series(key):
            return 100*np.array([r['paired'][key]['mean'] for r in rows])
        for i,key in enumerate(['EPDMS','EC','EP','DAC','NC']):
            ci=100*np.array([r['paired'][key]['ci95'] for r in rows])
            a=ax[i]
            a.plot(range(10),series(key),'.-',color=c)
            a.fill_between(range(10),*ci.T,alpha=.12,color=c)
            a.set_xticks([0,2,4,6,8,9],labels=['0','.005','.02','.1','.5','1'])
            a.set_xlabel('λ  (fixed grid)')
            a.set_title('Δ '+key,loc='left')
        for i,(x,y) in enumerate([('EC','DAC'),('EC','NC'),('changed','EPDMS')],5):
            a=ax[i]
            a.plot(series(x),series(y),'.-',color=c)
            a.set_xlabel('Changed frames (%)' if x=='changed' else 'Δ EC')
            a.set_title('Δ '+y+' vs '+('changes' if x=='changed' else 'Δ EC'),loc='left')
    for a in ax:
        a.axhline(0,color='#6d808c',lw=.6)
    fig.savefig(DEST/'inertia.png',dpi=165)


def road():
    counts=json.loads((ROOT/'val.json').read_text())['counts']
    geometry=json.loads((ROOT/'geometry.json').read_text())
    fig,(a,b)=plt.subplots(1,2,figsize=(13,4.7),gridspec_kw={'width_ratios':[1.07,1]})
    fig.subplots_adjust(left=.065,right=.975,top=.75,bottom=.18,wspace=.26)
    fig.text(.04,.91,'Road violations at two stages of selection',fontsize=17,weight='bold')
    for axis in (a,b):
        axis.spines['left'].set_visible(False)
        axis.set_axisbelow(True)
    a.grid(axis='y',color='#dce5ea')
    a.set_title('V4 validation   /   Label says compliant given DAC = 0',loc='left')
    for offset,label,color in [(-.09,'All candidates','#394c86'),(.09,'Winner','#bd4a20')]:
        keys=['all' if offset<0 else 'selected_bad']
        keys.extend(('' if offset<0 else 'selected_')+'bad_R'+r for r in ['0.9','0.95','0.97','0.99'])
        rows=[counts[k]['mismatch_given_bad'] for k in keys]
        y=np.array([r['mean'] for r in rows])*100
        ci=np.array([r['ci95'] for r in rows]).T*100
        a.errorbar(np.arange(5)+offset,y,yerr=abs(ci-y),color=color,fmt='o-',capsize=3,label=label)
    a.legend(loc='upper left',frameon=False)
    a.set_xticks(range(5),['All R','≥0.90','≥0.95','≥0.97','≥0.99'])
    a.set_ylim(0,87)
    a.set_ylabel('Share of violations (%)')
    a.set_xlabel('Predicted road compliance threshold')
    b.set_title('Navtest   /   Winning plans with DAC = 0',loc='left')
    pos=np.array([2,1,0])
    b.grid(axis='x',color='#dce5ea')
    for j,(name,color) in enumerate(COLORS.items()):
        data=geometry[name]['bad']
        vals=[data[k] for k in ['knot_bad','interpolation','only_tracking']]
        assert sum(vals)==data['n']
        bars=b.barh(pos+(.18 if not j else -.18),vals,.31,color=color,label=f"{name}  (n={data['n']})")
        b.bar_label(bars,padding=4)
    b.legend(loc='center right',frameon=False)
    b.set_yticks(pos,['8 knots','Interpolation','Tracking'])
    b.set_xlim(0,235)
    b.set_xlabel('Frames by first observed violation')
    fig.text(.04,.035,'Left: 95% log bootstrap intervals.    Right: mutually exclusive counts at the 8-knot, 41-point open-loop and tracked stages.',fontsize=9,color='#415b64')
    fig.savefig(DEST/'road.png',dpi=165)


if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    pool()
    if (ROOT/'inertial.json').exists():
        inertia()
    if (ROOT/'geometry.json').exists():
        road()
