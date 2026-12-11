"""Verify actual open kernel device nodes before any V2-A tensor allocation."""
import os
from pathlib import Path


def verify_device_nodes():
    if os.environ.get('DIRECTE2E_PHYSICAL_PPU_GUARD')!='4,5,6,7':
        raise RuntimeError('Use bash env/navsim/launch_v2a.sh: physical device guard is required')
    paths=set()
    for fd in Path('/proc/self/fd').iterdir():
        try: path=os.readlink(fd)
        except OSError: continue
        if path.startswith('/dev/alixpu_ppu'): paths.add(path)
    allowed={f'/dev/alixpu_ppu{i}' for i in (4,5,6,7)}
    if not paths or not paths<=allowed:
        raise RuntimeError(f'Physical PPU node verification failed: {sorted(paths)}')
    return sorted(paths)


def initialize_guard(expected_count=4):
    """Use the native CUDA count when the vendor management interface is broken.

    The installed Torch/SDK are unchanged. This process-local fallback follows
    Torch's own negative-NVML-count path while the libc node guard stays active.
    """
    if os.environ.get('DIRECTE2E_PHYSICAL_PPU_GUARD')!='4,5,6,7':
        raise RuntimeError('Use bash env/navsim/launch_v2a.sh: physical device guard is required')
    import ctypes
    import torch
    library_path=os.environ['DIRECTE2E_PPU_RUNTIME']+'/navsim_device_guard.so'
    if library_path not in os.environ.get('LD_PRELOAD','').split(':'):
        raise RuntimeError('Physical node guard was not preloaded')
    library=ctypes.CDLL(library_path,mode=os.RTLD_NOLOAD)
    library.directe2e_forbidden_ppu.argtypes=[ctypes.c_char_p]
    library.directe2e_forbidden_ppu.restype=ctypes.c_int
    if not all(library.directe2e_forbidden_ppu(f'/dev/alixpu_ppu{i}'.encode()) for i in range(4)):
        raise RuntimeError('Physical node guard did not reject 0-3')
    if not getattr(torch.cuda,'_directe2e_native_count',False):
        torch.cuda._device_count_nvml=lambda: -1
        torch.cuda._cached_device_count=None
        torch.cuda._directe2e_native_count=True
    native=torch._C._cuda_getDeviceCount()
    if native!=expected_count or torch.cuda.device_count()!=expected_count:
        raise RuntimeError(f'Expected {expected_count} native visible devices, got {native}')
    nodes=verify_device_nodes()
    return dict(native_device_count=native,actual_device_nodes=nodes,physical_guard=True,
                management_count_fallback='native CUDA; management count was incorrectly zero')
