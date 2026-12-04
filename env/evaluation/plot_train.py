"""Plot selected training logs, with explicit rollback boundaries for multiple attempts."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime import load_config, resolve


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=resolve,required=True)
    parser.add_argument('--logs',type=resolve,nargs='+',required=True)
    parser.add_argument('--end-iters',type=int,nargs='+',help='Last retained step of each attempt, in log order')
    parser.add_argument('--out',type=resolve,required=True)
    parser.add_argument('--data-out',type=resolve,required=True)
    args=parser.parse_args()
    if len(args.logs)>1 and not args.end_iters:
        parser.error('Multiple attempts require explicit --end-iters rollback boundaries')
    if args.end_iters and len(args.end_iters)!=len(args.logs):
        parser.error('Provide one end iteration per log')
    cfg=load_config(args.config)
    steps=cfg.num_iters_per_epoch
    rows=[]; previous=0
    for index,path in enumerate(args.logs):
        records=[json.loads(line) for line in path.open() if line.strip()]
        records=[r for r in records if r.get('mode')=='train']
        end=args.end_iters[index] if args.end_iters else max(r['iter'] for r in records)
        assert end>previous
        rows.extend(r for r in records if previous<r['iter']<=end)
        previous=end
    assert rows and all(a['iter']<b['iter'] for a,b in zip(rows,rows[1:]))
    epochs=[]
    for epoch in range(1,(previous+steps-1)//steps+1):
        values=[r for r in rows if (epoch-1)*steps<r['iter']<=epoch*steps]
        if values:
            epochs.append(dict(epoch=epoch,logged_windows=len(values),mean_loss=statistics.mean(r['loss'] for r in values)))
    args.data_out.mkdir(parents=True,exist_ok=True)
    for name,values in [('epoch_train.csv',epochs),('train_windows.csv',[dict(iter=r['iter'],loss=r['loss']) for r in rows])]:
        with (args.data_out/name).open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(values[0]))
            writer.writeheader();writer.writerows(values)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(12,7),constrained_layout=True)
    axes[0].plot([r['iter']/steps for r in rows],[r['loss'] for r in rows],linewidth=.7)
    axes[1].plot([r['epoch'] for r in epochs],[r['mean_loss'] for r in epochs],'o-')
    for ax,title in zip(axes,('Retained logged windows','Mean of retained windows per epoch')):
        ax.set(xlabel='Epoch',ylabel='Training loss',title=title);ax.grid(alpha=.2)
    fig.suptitle(f'{args.config.stem} | {len(rows)} retained log windows')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.out,dpi=160);plt.close(fig)


if __name__=='__main__':
    main()
