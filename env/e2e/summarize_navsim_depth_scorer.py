"""Assemble verified NAVSIM depth/scorer evidence and publication-style plots."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from env.e2e.navsim_scorer_experiments import bootstrap, metrics_summary, apply_platt


def read(p):return json.loads(Path(p).read_text())


def diff(a,b,prefix=''):
    if isinstance(a,dict) and isinstance(b,dict):
        out=[]
        for k in sorted(a.keys()|b.keys()):out+=diff(a.get(k),b.get(k),prefix+'.'+k if prefix else k)
        return out
    return [] if a==b else [dict(key=prefix,base=a,depth=b)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--figure-dir',type=Path,required=True)
    p.add_argument('--base-run',type=Path,required=True);p.add_argument('--depth-run',type=Path,required=True)
    args=p.parse_args();r=args.root
    comparison=read(r/'comparison/comparison.json');depth={};training={};starts={}
    for name,run in [('base',args.base_run),('depth',args.depth_run)]:
        v=np.load(r/'val_inference'/f'val_{name}.npz');s=v['depth_stats'].sum(0);n=s[0]
        depth[name]=dict(samples=len(v['tokens']),valid_blocks=int(n),mae=s[1]/n,rmse=np.sqrt(s[2]/n),
                         absrel=s[3]/n,delta1=s[4]/n,argmax_mae=s[5]/n,entropy=v['depth_stats'][:,-1].mean(),
                         total_blocks=int(len(v['tokens'])*8*16*44))
        logs=[json.loads(l) for l in (run/'metrics.jsonl').read_text().splitlines()]
        start=next(x for x in logs if x['event']=='start');starts[name]=start
        updates=[x for x in logs if x['event']=='update'];epochs=[x for x in logs if x['event']=='epoch']
        training[name]=dict(completed=read(run/'completed.json'),initialization=start['initialization'],
                            identity=start['identity'],config=start['config'],epochs=epochs,
                            logged_updates=len(updates),last_50_updates={k:float(np.mean([x[k] for x in updates[-50:]]))
                                for k in updates[-1] if isinstance(updates[-1][k],(int,float)) and k not in ['timestamp_unix','step','epoch']})
    controls=dict(config_differences=diff(starts['base']['config'],starts['depth']['config']),
                  same_initialization=starts['base']['initialization']==starts['depth']['initialization'],
                  same_index=starts['base']['identity']['index_sha256']==starts['depth']['identity']['index_sha256'],
                  same_cache=starts['base']['identity']['cache_identity_sha256']==starts['depth']['identity']['cache_identity_sha256'])
    table=np.load(r/'depth_all64.npz');meta=np.load(r/'navtest_metadata.npz');rr=np.arange(len(table['tokens']))
    baseline=table['metrics'][rr,table['selected'],6];oracle=table['metrics'][...,6].max(-1)
    variants={}
    for exp in ['imi','safety']:
        results=read(r/exp/'results.json');verified=read(r/exp/'official/verified.json')
        assert results['samples']==verified['valid']==12146 and verified['max_table_error']<1e-5
        variants.update(results['variants'])
    dr=np.load(r/'drivor/rerank.npz');verified=read(r/'drivor/official/verified.json')
    assert np.array_equal(table['tokens'],dr['tokens']) and verified['valid']==12146
    ds=table['metrics'][rr,dr['selected'],6];delta=ds-baseline
    variants['drivor']={**metrics_summary(table['metrics'],dr['selected']),
        'changed':int((dr['selected']!=table['selected']).sum()),'better':int((delta>1e-6).sum()),
        'worse':int((delta < -1e-6).sum()),'paired_log_bootstrap':bootstrap(delta,meta['log_names']),
        'oracle_gap_recovered':float(delta.mean()/(oracle-baseline).mean())}
    truth=table['metrics'][..., [0,1,3,2,4,5]];rules=read(r/'frozen_rules.json');calibration={}
    for name,q in [('depth_raw',expit(table['z_safe'])),
                   ('depth_platt',apply_platt(table['z_safe'],rules['platt_ab'])),('drivor',expit(dr['z']))]:
        calibration[name]={k:dict(mse=float(np.mean((q[...,j]-truth[...,j])**2)),
                                  pred_mean=float(q[...,j].mean()),actual_mean=float(truth[...,j].mean()))
                           for j,k in enumerate(['NC','DAC','TTC','EP','Comfort','DDC'])}
    zero=baseline==0
    avoidable=dict(zero_selected=int(zero.sum()),zero_with_oracle_gt09=int((zero&(oracle>.9)).sum()),
                   oracle_gt09=int((oracle>.9).sum()),oracle_equal_selected=int((np.abs(oracle-baseline)<1e-6).sum()))
    summary=dict(samples=len(baseline),depth=depth,training=training,controls=controls,variants=variants,
                 avoidable=avoidable,comparison=comparison,calibration=calibration,
                 drivor_control=read(r/'drivor_control/verified.json'),
                 drivor_identity=read(r/'drivor/verified.json')['identity'])
    (r/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
    args.figure_dir.mkdir(parents=True,exist_ok=True)
    colors=['#456990','#e07848']
    fig,ax=plt.subplots(1,3,figsize=(14,4.1))
    vals=[depth[x]['mae'] for x in ['base','depth']]
    ax[0].bar(['base','depth'],vals,color=colors);ax[0].set_ylabel('Depth MAE (m)');ax[0].set_title('Geometry learned (1,069 val frames)')
    for i,v in enumerate(vals):ax[0].text(i,v+.3,f'{v:.2f}',ha='center')
    for j,n in enumerate(['base','depth']):
        vals=[comparison[n]['selected']['PDMS']*100,comparison[n]['oracle']*100]
        ax[1].bar(np.arange(2)+(j-.5)*.34,vals,width=.34,color=colors[j],label=n)
        for i,v in enumerate(vals):ax[1].text(i+(j-.5)*.34,v+.2,f'{v:.2f}',ha='center',fontsize=9)
    ax[1].set_xticks([0,1],['Selected','64-candidate oracle']);ax[1].set_ylim(80,101);ax[1].set_ylabel('Official PDMS (0-100 scale)');ax[1].legend();ax[1].set_title('Candidate ceiling barely changes')
    ks=['NC','DAC','EP','TTC','Comfort']
    for j,n in enumerate(['base','depth']):
        ax[2].bar(np.arange(5)+(j-.5)*.34,[100*comparison[n]['exact_lost_score'][k] for k in ks],width=.34,color=colors[j],label=n)
    ax[2].set_xticks(range(5),ks);ax[2].set_ylabel('Lost PDMS points');ax[2].set_title('Road loss offsets dynamic gains')
    fig.tight_layout();fig.savefig(args.figure_dir/'depth_mechanism.png');plt.close(fig)
    names=['imi_joint','weights_only','safety_calibrated','drivor'];labels=['IMI + Expected PDMS','Weights only','Safety + calibration','DrivoR scorer']
    means=[];lo=[];hi=[]
    for n in names:
        b=variants[n]['paired_log_bootstrap'];means.append(b['mean']*100);lo.append((b['mean']-b['ci95'][0])*100);hi.append((b['ci95'][1]-b['mean'])*100)
    fig,ax=plt.subplots(figsize=(9,4.2));ax.axvline(0,color='#777',lw=1)
    ax.errorbar(means,np.arange(4),xerr=np.array([lo,hi]),fmt='o',capsize=5,color='#456990')
    ax.set_yticks(range(4),labels);ax.invert_yaxis();ax.set_xlabel('Paired PDMS change (points; 95% log bootstrap CI)')
    ax.set_title('Frozen scorers; same 12,146 navtest candidate sets')
    for y,v in enumerate(means):ax.annotate(f'{v:+.3f}',(v,y),xytext=(0,10),textcoords='offset points',ha='center')
    fig.tight_layout();fig.savefig(args.figure_dir/'scorer_comparison.png');plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for j,n in enumerate(['base','depth']):
        ep=training[n]['epochs'];ax[0].plot([x['epoch'] for x in ep],[x['ade'] for x in ep],'-o',color=colors[j],label=n)
        ax[1].plot([x['epoch'] for x in ep],[x['minade'] for x in ep],'-o',color=colors[j],label=n)
    for a in ax:a.set_xlabel('Epoch');a.legend();a.grid(alpha=.2)
    ax[0].set_ylabel('Selected ADE (m)');ax[1].set_ylabel('minADE of 64 (m)');ax[0].set_title('Full navtrain-val (18,179 samples)');ax[1].set_title('Full navtrain-val candidate quality')
    fig.tight_layout();fig.savefig(args.figure_dir/'training_comparison.png');plt.close(fig)
    print(json.dumps(dict(depth=depth,variants=variants,controls=controls,avoidable=avoidable),indent=2),flush=True)


if __name__=='__main__':main()
