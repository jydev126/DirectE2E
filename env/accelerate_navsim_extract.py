#!/usr/bin/env python3
"""Safely overlap verified NAVSIM test archives with the original extractor.

The original downloader extracts train archives serially and keeps owning its
queue. This helper only handles test data while the original processes train
data. It stops if the original enters the test phase, and leaves the first
six camera archives exclusively to the original. A completion marker is
written only after an entire archive has been successfully extracted.
"""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
import threading
import time

import download_navsim as dl

RUN = None
LOG = MARKS = None
TARGET = dl.DATA / 'sensor_blobs/test'
PREFIX = ('openscene-v1.1', 'sensor_blobs', 'test')
stop = threading.Event()
stripes = [threading.Lock() for _ in range(512)]


def parent_phase_started(phase):
    prefix = ' EXTRACT_BEGIN openscene_sensor_test_'
    if phase == 'lidar':
        prefix += 'lidar_'
    with LOG.open('r') as f:
        return any(prefix in line for line in f)


def watch_parent(phase):
    while not stop.wait(1):
        if parent_phase_started(phase):
            dl.log(f'STOP: original extractor has entered the {phase} phase')
            stop.set()
            return


def assert_identical(source, destination, size):
    if destination.stat().st_size != size:
        raise ValueError(f'existing file has different size: {destination}')
    with destination.open('rb') as current:
        while True:
            a = source.read(1024 * 1024)
            b = current.read(1024 * 1024)
            if a != b:
                raise ValueError(f'existing file has different content: {destination}')
            if not a:
                return


def extract(entry):
    name = PurePosixPath(entry['path']).name
    marker = MARKS / (name + '.ok')
    archive = dl.ARCHIVES / name
    if marker.exists():
        return
    if not archive.exists() or archive.stat().st_size != entry['size']:
        raise ValueError(f'verified archive absent or wrong size: {name}')
    match = re.fullmatch(r'openscene_sensor_test_(lidar|camera)_\d+\.tgz', name)
    if not match:
        raise ValueError(f'unexpected archive {name}')
    sensor = match.group(1)
    allowed = {'MergedPointCloud'} if sensor == 'lidar' else {
        'CAM_F0', 'CAM_B0', 'CAM_L0', 'CAM_L1', 'CAM_L2', 'CAM_R0', 'CAM_R1', 'CAM_R2'}
    dl.log(f'HELPER_BEGIN {name} archive_bytes={entry["size"]}')
    begin = time.monotonic()
    files = 0
    duplicates = 0
    TARGET.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, mode='r|gz') as t:
        for member in t:
            if stop.is_set():
                dl.log(f'HELPER_CANCEL {name} files={files} marker_not_written')
                return
            parts = dl.checked_parts(member.name)
            if len(parts) <= len(PREFIX) and parts == PREFIX[:len(parts)] and member.isdir():
                continue
            if parts[:len(PREFIX)] != PREFIX or len(parts) <= len(PREFIX):
                raise ValueError(f'unexpected path in {name}: {member.name}')
            if not (member.isdir() or member.isfile()):
                raise ValueError(f'non-regular entry in {name}: {member.name}')
            relative = parts[len(PREFIX):]
            if len(relative) >= 2 and relative[1] not in allowed:
                raise ValueError(f'unexpected sensor entry in {name}: {member.name}')
            dest = TARGET.joinpath(*relative)
            with stripes[hash(str(dest)) % len(stripes)]:
                dest.parent.mkdir(parents=True, exist_ok=True)
                if member.isfile() and dest.exists():
                    source = t.extractfile(member)
                    if source is None:
                        raise ValueError(f'unreadable archive member {member.name}')
                    with source:
                        assert_identical(source, dest, member.size)
                    duplicates += 1
                else:
                    target = member.replace(name=str(PurePosixPath(*relative)))
                    t.extract(target, path=TARGET, set_attrs=False, filter='data')
                files += member.isfile()
                if files and files % 1000 == 0 and member.isfile():
                    dl.log(f'HELPER_PROGRESS {name} files={files} elapsed={time.monotonic()-begin:.1f}')
    if stop.is_set():
        dl.log(f'HELPER_CANCEL {name} files={files} marker_not_written')
        return
    tmp = MARKS / (name + f'.ok.helper.{os.getpid()}.tmp')
    tmp.write_text(entry['sha256'] + '\n')
    os.replace(tmp, marker)
    elapsed = time.monotonic() - begin
    dl.log(f'HELPER_OK {name} files={files} duplicates={duplicates} seconds={elapsed:.1f} archive_MBps={entry["size"]/elapsed/1e6:.2f}')


def main():
    global RUN, LOG, MARKS
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--all-ready', action='store_true')
    parser.add_argument('--lidar-only', action='store_true')
    parser.add_argument("--run-dir",type=Path,required=True)
    args = parser.parse_args()
    RUN=args.run_dir.resolve()
    assert RUN.is_relative_to(dl.PROJECT)
    LOG=RUN/"download.log"
    MARKS=RUN/"extracted"
    entries = json.loads((RUN / 'manifest.json').read_text())
    candidates = sorted((x for x in entries if '/openscene_sensor_test_lidar/' in x['path']), key=lambda x: x['size'])
    if not args.all_ready:
        candidates = [x for x in candidates if PurePosixPath(x['path']).name in
                      {'openscene_sensor_test_lidar_30.tgz', 'openscene_sensor_test_lidar_25.tgz'}]
    else:
        by_name = {PurePosixPath(x['path']).name: x for x in entries}
        verified = []
        with LOG.open() as f:
            for line in f:
                fields = line.split()
                if len(fields) >= 3 and fields[1] == 'VERIFIED' and fields[2] in by_name:
                    verified.append(fields[2])
        cameras = [name for name in verified if name.startswith('openscene_sensor_test_camera_')]
        lidars = [name for name in verified if name.startswith('openscene_sensor_test_lidar_')]
        protected = set(lidars[:6] if args.lidar_only else cameras[:6])
        cameras = [] if args.lidar_only else [by_name[name] for name in reversed(cameras) if name not in protected]
        lidar = [by_name[name] for name in reversed(lidars) if name not in protected]
        candidates = cameras + lidar
        dl.log(f'HELPER_QUEUE cameras={len(cameras)} lidar={len(lidar)} protected={sorted(protected)}')
    phase = 'lidar' if args.lidar_only else 'test'
    if parent_phase_started(phase):
        raise RuntimeError(f'original extractor already entered {phase} phase; no work started')
    t = threading.Thread(target=watch_parent, args=(phase,), daemon=True)
    t.start()
    failures = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            pending = list(candidates)
            while pending or futures:
                while pending and len(futures) < args.workers and not stop.is_set():
                    x = pending.pop(0)
                    name = PurePosixPath(x['path']).name
                    if (MARKS / (name + '.ok')).exists():
                        continue
                    if not (dl.ARCHIVES / name).is_file():
                        dl.log(f'HELPER_SKIP_NOT_READY {name}')
                        continue
                    futures[pool.submit(extract, x)] = name
                if not futures:
                    break
                done, _ = concurrent.futures.wait(futures, timeout=2, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    name = futures.pop(future)
                    try:
                        future.result()
                    except Exception as exc:
                        failures.append(name)
                        stop.set()
                        dl.log(f'HELPER_FAILED {name}: {exc}')
            if stop.is_set():
                for future in futures:
                    future.result()
    finally:
        stop.set()
        t.join()
    dl.log(f'HELPER_FINISHED failures={failures}')
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
