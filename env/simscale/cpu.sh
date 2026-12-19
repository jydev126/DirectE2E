#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=''
source env/cuda5090-env.sh
set -u
export OPENSCENE_DATA_ROOT=/dataset/yjy/navsim NUPLAN_MAPS_ROOT=$PWD/work_dirs/simscale_check/maps
export NAVSIM_DEVKIT_ROOT=$PWD/work_dirs/navsim_runtime/navsim
v=$PWD/work_dirs/cuda5090/v4
export PYTHONPATH=$v/native:$v/devkit:$v/packages:$PWD:$NAVSIM_DEVKIT_ROOT:$PWD/work_dirs/navsim_runtime/nuplan
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GDAL_PAM_ENABLED=NO
export TMPDIR=$PWD/work_dirs/simscale_check/tmp XDG_CACHE_HOME=$PWD/work_dirs/simscale_check/cache
export MPLCONFIGDIR=$XDG_CACHE_HOME/mpl NUMBA_CACHE_DIR=$XDG_CACHE_HOME/numba
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
mkdir -p "$NUPLAN_MAPS_ROOT/.maplocks"
for asset in "$OPENSCENE_DATA_ROOT"/maps/*; do
    link=$NUPLAN_MAPS_ROOT/${asset##*/}
    if [[ ! -e "$link" ]]; then ln -s "$asset" "$link"; fi
    [[ "$link" -ef "$asset" ]] || exit 1
done
exec nice -n 12 python -P -u -m "$@"
