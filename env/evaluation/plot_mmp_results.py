"""Plot measured completed FB-MMP training and paired validation artifacts."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--eval',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(x) for x in (a.run/'train/rank0.jsonl').open()]
    assert len(rows)==10548
    x=np.array([r['step'] for r in rows]);width=100
    smooth=lambda key: np.convolve([r[key] for r in rows],np.ones(width)/width,mode='valid')
    fig,axes=plt.subplots(1,3,figsize=(15,4.3))
    for key,label in [('loss_im_reg','Expert regression (weighted)'),('loss_distill','Distillation (weighted)')]:axes[0].plot(x[width-1:]/879,smooth(key),label=label)
    axes[0].legend();axes[0].set(ylabel='Training loss',title='Planning losses')
    for key,label in [('loss_road','Road'),('loss_coll','Collision')]:axes[1].plot(x[width-1:]/879,smooth(key),label=label)
    axes[1].set_yscale('log');axes[1].legend();axes[1].set(ylabel='Training loss (log scale)',title='Geometry losses')
    axes[2].plot(x[width-1:]/879,smooth('pred_distance')/smooth('gt_distance'),color='tab:green')
    axes[2].axhline(.6,ls='--',color='tab:red',label='Progress component of hard stop')
    axes[2].axhline(1,ls=':',color='gray');axes[2].legend(fontsize=8);axes[2].set(ylabel='Predicted / GT total distance',title='100-step window progress',ylim=(0,1.25))
    for ax in axes:ax.set_xlabel('Epoch (879 updates)');ax.grid(alpha=.2);ax.set_xlim(0,12)
    fig.suptitle('Continuous 12-epoch training; 100-step rolling windows (training samples, not validation)')
    fig.tight_layout();fig.savefig(a.out/'training.png',dpi=170);plt.close(fig)
    result=json.loads((a.eval/'scores/summary.json').read_text())['conditions'];names=['normal','image_zero','image_shuffle','bev_blind'];colors=['#306b87','#dc7633','#977bb6','#7f8c8d']
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    for ax,key,label in [(axes[0],'L2','Average L2 over 1/2/3 s (m)'),(axes[1],'progress','Total predicted / GT distance')]:
        values=[result[n]['progress']['total_distance_ratio'] if key=='progress' else result[n][key] for n in names]
        bars=ax.bar(names,values,color=colors);ax.bar_label(bars,fmt='%.3f',padding=4)
        ax.set(ylabel=label,ylim=(0,max(values)*1.22));ax.tick_params(axis='x',rotation=15);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[1].axhline(1,ls=':',color='gray');fig.suptitle('Paired Final EMA validation: 5,119 complete-future frames')
    fig.tight_layout();fig.savefig(a.out/'blind_test.png',dpi=170);plt.close(fig)


if __name__=='__main__':main()
