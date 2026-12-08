"""Audit 100-update timing, per-rank device activity traces, and one-shot weights."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def union_duration(intervals):
    total=0.; end=-float('inf')
    for start,stop in sorted(intervals):
        if stop>end: total+=stop-max(start,end); end=stop
    return total


def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',type=Path,required=True); p.add_argument('--config',type=Path,required=True)
    p.add_argument('--lock-weights',action='store_true'); a=p.parse_args()
    result=json.loads((a.run/'verified.json').read_text())
    rows=[json.loads(line) for line in (a.run/'metrics.jsonl').read_text().splitlines()]
    updates=[row for row in rows if row['event']=='update']
    assert [r['step'] for r in updates]==list(range(1,101))
    assert all(np.isfinite([r['loss'],r['grad_norm'],r['data_time'],r['iter_time']]).all() for r in updates)
    # Timing excludes calibration overhead; peak memory must cover all 100 updates.
    result['steady_allocated_mib']=result['allocated_mib']
    result['steady_reserved_mib']=result['reserved_mib']
    result['allocated_mib']=max(r['allocated_mib'] for r in updates)
    result['reserved_mib']=max(r['reserved_mib'] for r in updates)
    result['memory_scope']='All 100 updates including one-shot gradient calibration'
    cal=result['calibration']; assert cal['single_calibration']
    assert all(.5-1e-6<=x<=2.5+1e-6 for key in ('det_ratios','seg_ratios') for x in cal[key])
    activity={}
    for rank in range(4):
        path=a.run/f'device_trace_rank{rank}.json'; events=json.loads(path.read_text())['traceEvents']
        # PPU also emits mirrored gpu_user_annotation markers; use host wall windows only.
        windows=[(e['ts'],e['ts']+e['dur']) for e in events if e.get('ph')=='X'
                 and e.get('cat')=='user_annotation' and e.get('name','').startswith('ProfilerStep#')]
        assert len(windows)==3
        kernels=[e for e in events if e.get('ph')=='X' and e.get('cat')=='kernel']
        assert kernels
        clipped=[]
        for e in kernels:
            for start,end in windows:
                lo,hi=max(e['ts'],start),min(e['ts']+e['dur'],end)
                if hi>lo: clipped.append((lo,hi))
        busy=union_duration(clipped); wall=union_duration(windows)
        assert 0<busy<=wall
        activity[str(rank+4)]=dict(device_active_percent=100*busy/wall,kernel_seconds=busy/1e6,
                                   sampled_seconds=wall/1e6,kernel_events=len(kernels),
                                   trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    result['device_activity']=activity
    result['hardware_management_query']='nvidia-smi and ppu-smi returned No devices were found in this container; native Torch CUDA traces used'
    if a.lock_weights:
        cfg=json.loads(a.config.read_text())
        if 'gradient_calibration' in cfg: raise ValueError('Weights already locked; do not recalibrate')
        cfg.update(w_det=cal['w_det'],w_seg=cal['w_seg'],gradient_calibration=dict(run=str(a.run),single_calibration=True,
                   raw_norms=cal['raw_norms_det_seg_plan_bev_backbone'],det_ratios=cal['det_ratios'],seg_ratios=cal['seg_ratios']))
        a.config.write_text(json.dumps(cfg,indent=2)+'\n'); result['weights_locked']=True
    (a.run/'benchmark_verified.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
