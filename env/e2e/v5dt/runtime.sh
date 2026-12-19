# Source from the repository root on the RTX 5090 host.
source env/cuda5090-env.sh
export V="$PWD/work_dirs/cuda5090/v4" NAVSIM_DEVKIT_ROOT="$PWD/work_dirs/navsim_runtime/navsim"
export OPENSCENE_DATA_ROOT=/dataset/yjy/navsim NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export NUPLAN_MAPS_ROOT="$PWD/work_dirs/navsim_runtime/maps" NAVSIM_EXP_ROOT="$PWD/work_dirs/navsim"
export PYTHONPATH="$V/native:$V/devkit:$V/packages:$PWD:$NAVSIM_DEVKIT_ROOT:$PWD/work_dirs/navsim_runtime/nuplan"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GDAL_PAM_ENABLED=NO
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES='' CUDA_DEVICE_ORDER=PCI_BUS_ID
ulimit -c 0
W=work_dirs/e2e/navsim_v5d_temporal
mkdir -p "$W"
export UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV"
export PYTHONPATH="$PWD/$W/packages:$PYTHONPATH"
