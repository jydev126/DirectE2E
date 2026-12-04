#!/usr/bin/env python3
"""Recover only the failed nuPlan maps file; original dataset download is untouched."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import download_navsim as dl

RUN = None
WORK = None
SIZE = dl.MAP_ENTRY['size']
FINAL, OLD_PART = dl.paths(dl.MAP_ENTRY)
URL = dl.MAP_URLS[-1]


def recover_range(i, first, last):
    """Persist only bytes from an explicitly validated HTTP Content-Range."""
    out = WORK / f'range_{i}.part'
    scratch = WORK / f'range_{i}.new'
    headers = WORK / f'range_{i}.headers'
    length = last-first+1
    for attempt in range(1, 41):
        have = out.stat().st_size if out.exists() else 0
        if have == length:
            return out
        if have > length:
            raise ValueError(f'chunk {i} oversized')
        offset = first+have
        dl.log(f'MAP_RANGE {i} range={offset}-{last} attempt={attempt}')
        scratch.unlink(missing_ok=True)
        headers.unlink(missing_ok=True)
        process = subprocess.run([
            'curl', '--fail', '--location', '--silent', '--show-error',
            '--connect-timeout', '20', '--speed-limit', '4096',
            '--speed-time', '120', '--max-time', '1800',
            '--range', f'{offset}-{last}', '--dump-header', str(headers),
            '--output', str(scratch), '--write-out',
            'http=%{http_code} bytes=%{size_download} speed=%{speed_download}', URL
        ], capture_output=True, text=True)
        text = headers.read_text(errors='replace') if headers.exists() else ''
        matches = re.findall(r'(?im)^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$', text)
        expected = (offset, last, SIZE)
        got = scratch.stat().st_size if scratch.exists() else 0
        if matches and tuple(map(int, matches[-1])) == expected and 0 < got <= last-offset+1:
            with out.open('ab') as dest, scratch.open('rb') as src:
                shutil.copyfileobj(src, dest, length=8*1024*1024)
            scratch.unlink()
            dl.log(f'MAP_RANGE_PROGRESS {i} bytes={have+got}/{length} {process.stdout.strip()}')
        else:
            dl.log(f'MAP_RANGE_RETRY {i} response={process.stdout.strip()} error={process.stderr.strip()[:200]}')
        headers.unlink(missing_ok=True)
        if out.exists() and out.stat().st_size == length:
            return out
        time.sleep(min(2*attempt, 30))
    raise RuntimeError(f'range {i} incomplete after retry limit')


def main():
    global RUN, WORK
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args()
    RUN=args.run_dir.resolve()
    assert RUN.is_relative_to(dl.PROJECT)
    WORK=RUN/'map_recovery'
    WORK.mkdir(parents=True,exist_ok=True)
    if FINAL.exists():
        if not dl.verified(FINAL, dl.MAP_ENTRY):
            raise ValueError('existing map archive checksum mismatch')
    else:
        # Fetch disjoint ranges of the full trusted public file. The original
        # mixed-source incomplete part is retained, rather than used blindly.
        workers = 4
        bounds = [(SIZE*i//workers, SIZE*(i+1)//workers-1) for i in range(workers)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            paths = list(pool.map(lambda x: recover_range(x[0], *x[1]), enumerate(bounds)))
        candidate = FINAL.with_name(FINAL.name + '.candidate')
        with candidate.open('wb') as dest:
            for p in paths:
                with p.open('rb') as src:
                    shutil.copyfileobj(src, dest, length=8*1024*1024)
        if not dl.verified(candidate, dl.MAP_ENTRY):
            raise ValueError('assembled map SHA256/size mismatch; retained candidate and chunks')
        candidate.rename(FINAL)
        dl.log(f'MAP_VERIFIED bytes={SIZE} sha256={dl.MAP_ENTRY["sha256"]}')
    dl.extract(FINAL, dl.MAP_ENTRY, RUN / 'extracted')
    (WORK / 'exit_status.json').write_text(json.dumps({'success': True, 'archive': str(FINAL)})+'\n')
    dl.log('MAP_RECOVERY_COMPLETE')

if __name__ == '__main__':
    main()
