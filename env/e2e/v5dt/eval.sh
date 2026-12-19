# Sourced only by run.sh eval. Never part of the training chain.
E=eval_results/e2e/navsim_v5d_temporal
mkdir -p "$E"
step eval_lock python -m env.e2e.v5dt.evaluate lock navtest
step navtest_export gpu 8 evaluate export navtest
step navtest_v1 python -m env.e2e.v5dt.evaluate score navtest
(
    export H="$PWD/eval_results/e2e/navsim_navhard_two_stage"
    export NAVSIM_DEVKIT_ROOT="$PWD/work_dirs/navsim_runtime/navsim-0a380a9"
    export PYTHONPATH="$V/native:$H:$NAVSIM_DEVKIT_ROOT:$V/devkit:$V/packages:$PWD:$PWD/work_dirs/navsim_runtime/nuplan:$PWD/$W/packages:$PWD/$W/v2packages"
    export NAVSIM_EXP_ROOT="$PWD/work_dirs/navsim/epdms_navtest"
    cache="$NAVSIM_EXP_ROOT/metric_cache"
    step navtest_v2 python -m env.e2e.navsim_epdms --cache "$cache" --predictions "$E/navtest/predictions.npz" --out "$E/navtest" --workers 24
    step navtest_ref python -m env.e2e.navsim_epdms_reference --cache "$cache" --out "$E/navtest" --work "$E/navtest/reference"
    export NAVSIM_EXP_ROOT="$H"
    for mode in smoke full; do
        step "navhard_${mode}_export" gpu 8 evaluate export "$mode"
        step "navhard_${mode}_score" python -m env.e2e.v5dt.evaluate score "$mode"
    done
)
step analysis python -m env.e2e.v5dt.analysis
