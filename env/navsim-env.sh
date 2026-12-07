# Source on the PPU server from the DirectE2E repository.
source "$(dirname "${BASH_SOURCE[0]}")/ppu-env.sh"
export NAVSIM_RUNTIME="$DIRECTE2E_ROOT/work_dirs/navsim_runtime"
export NAVSIM_DEVKIT_ROOT="$NAVSIM_RUNTIME/navsim"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-/dataset/yjy/navsim}"
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export NUPLAN_MAPS_ROOT="$NAVSIM_RUNTIME/maps"
export NAVSIM_EXP_ROOT="$DIRECTE2E_ROOT/work_dirs/navsim"
export PYTHONPATH="$NAVSIM_RUNTIME/packages:$NAVSIM_DEVKIT_ROOT:$NAVSIM_RUNTIME/nuplan:$PYTHONPATH"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS=1
export GDAL_PAM_ENABLED=NO
