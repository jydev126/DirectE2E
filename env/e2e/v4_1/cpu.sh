#!/usr/bin/env bash
# Run from the project root on the 5090 host. This entry point never trains.
set -eo pipefail
source env/cuda5090-env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GDAL_PAM_ENABLED=NO
V="$PWD/work_dirs/cuda5090/v4"
N="$PWD/work_dirs/navsim_runtime"
export NAVSIM_DEVKIT_ROOT="$N/navsim" OPENSCENE_DATA_ROOT=/dataset/yjy/navsim
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0 NUPLAN_MAPS_ROOT="$N/maps"
export PYTHONPATH="$V/native:$V/devkit:$V/packages:$PWD:$NAVSIM_DEVKIT_ROOT:$N/nuplan"
case "$1" in
  build|publish|check|replay|test_gt) name=$1; shift ;;
  *) echo "Expected build, publish, check, replay or test_gt" >&2; exit 2 ;;
esac
if [[ "$name" == build || "$name" == publish ]]; then
    mkdir -p work_dirs/navsim/v4.1
    exec 9>>work_dirs/navsim/v4.1/build.lock
    flock -n 9
    test ! -e work_dirs/navsim/v4.1/gt/release.json
fi
exec python -Bu -m "env.e2e.v4_1.$name" "$@"
