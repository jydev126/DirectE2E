"""Bounded watcher: report first 100 logged training iterations, then exit.
Never stop a healthy training job at iteration 100.
"""
from pathlib import Path
import argparse
import json
import math
import statistics
import time
import sys

def records(run):
    rows={}
    for path in sorted(run.glob("*.log.json")):
        with path.open() as f:
            for line in f:
                try:
                    row=json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("mode")=="train" and 1 <= row.get("iter",0) <= 100:
                    rows[row["iter"]]=row
    return [rows[i] for i in sorted(rows)]

def emit(message):
    print(message,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run_dir",type=Path)
    parser.add_argument("--max-iters",type=int,required=True)
    parser.add_argument("--global-batch",type=int,required=True)
    args=parser.parse_args()
    run=args.run_dir
    seen=set()
    last_progress=time.monotonic()
    while True:
        rows=records(run)
        for row in rows:
            step=row["iter"]
            if step in seen:
                continue
            for key in ("loss","loss_plan_reg","grad_norm","time","data_time"):
                assert isinstance(row[key],(int,float)) and math.isfinite(row[key]), f"Nonfinite/missing {key} at {step}: {row}"
            seen.add(step)
            last_progress=time.monotonic()
            emit(f"Iter {step}/100 loss={row['loss']:.5f} grad_norm={row['grad_norm']:.5f} "
                 f"time={row['time']:.3f}s data={row['data_time']:.3f}s memory={row.get('memory')} MiB")
        if rows and rows[-1]["iter"]==100:
            tail=rows[-5:]
            stable=statistics.median(x["time"] for x in tail)
            summary=dict(
                monitored_through=100, log_windows=rows, stable_median_seconds_per_iter=stable,
                global_batch=args.global_batch, throughput_samples_per_second=args.global_batch/stable,
                total_training_hours=args.max_iters*stable/3600,
                remaining_training_hours=(args.max_iters-100)*stable/3600,
                tensorboard_dir=str(run/"tf_logs"))
            # Only inspect event records for the first 100 steps.
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            acc=EventAccumulator(str(run/"tf_logs"), size_guidance={"scalars":0})
            acc.Reload()
            tags=acc.Tags().get("scalars",[])
            summary["tensorboard_scalars"]={tag: [e.step for e in acc.Scalars(tag) if e.step<=100] for tag in tags}
            assert any("loss" in tag and steps for tag, steps in summary["tensorboard_scalars"].items()), summary
            with (run/"first100_summary.json").open("w") as f:
                json.dump(summary,f,indent=2)
            emit("FIRST100_COMPLETE "+json.dumps({k:v for k,v in summary.items() if k not in ("log_windows","tensorboard_scalars")}))
            emit("TensorBoard scalar tags: "+", ".join(tags))
            return
        attempts=sorted(run.glob('attempt_*'))
        if attempts and (attempts[-1]/'exit_status.json').exists():
            status=json.loads((attempts[-1]/'exit_status.json').read_text())
            raise RuntimeError(f'Training exited before iter 100: {status}')
        if time.monotonic()-last_progress>420:
            emit("No new training log for >7 min; inspect launcher.log")
            last_progress=time.monotonic()
        time.sleep(5)

if __name__=="__main__":
    main()
