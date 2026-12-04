#!/usr/bin/env python3
"""Download public NAVSIM v1 train/test + maps, resume, verify, and unpack.

Run with the vendor Python's stdlib only (-S). The manifest is created from
the publisher's ModelScope repository inventory. No model environment or
other users' directories are touched.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import tarfile
import threading
import time
import zipfile
import zlib

PROJECT = Path('/ada/yjy/DirectE2E')
DATA = Path('/dataset/yjy/navsim')
ARCHIVES = DATA / '_archives'
MS = 'https://www.modelscope.cn/datasets/OpenDriveLab/OpenScene/resolve/master/'
HF_MIRROR = 'https://hf-mirror.com/datasets/OpenDriveLab/OpenScene/resolve/main/'
MAP_URLS = [
    'https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip',
    'https://s3.ap-northeast-1.amazonaws.com/motional-nuplan/public/nuplan-v1.1/nuplan-maps-v1.1.zip',
    'https://hf-mirror.com/datasets/pengxiang/nuplan_maps/resolve/main/nuplan-maps-v1.1.zip',
]
MAP_ENTRY = {'path': 'nuplan-maps-v1.1.zip', 'size': 970997691,
             'sha256': '444860429f9a3bcf89a6459d683fa82eb9219aa259d8d9b8cdefdb37f0b56b05'}
PRINT_LOCK = threading.Lock()

def log(msg):
    with PRINT_LOCK:
        print(time.strftime('%Y-%m-%dT%H:%M:%S%z'), msg, flush=True)

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(8*1024*1024):
            h.update(chunk)
    return h.hexdigest()

def paths(entry):
    final = ARCHIVES / PurePosixPath(entry['path']).name
    return final, final.with_name(final.name + '.part')

def bytes_on_disk(entry):
    final, part = paths(entry)
    for p in (final, part):
        try:
            return min(entry['size'], p.stat().st_size)
        except FileNotFoundError:
            pass
    return 0

def verified(path, entry):
    return path.stat().st_size == entry['size'] and sha256(path) == entry['sha256']

def download(entry):
    final, partial = paths(entry)
    if final.exists():
        if verified(final, entry):
            log(f'VERIFIED existing {final.name}')
            return final
        raise RuntimeError(f'Unexpected invalid existing completed file {final}')
    for attempt in range(1, 21):
        if partial.exists() and partial.stat().st_size >= entry['size']:
            if verified(partial, entry):
                os.replace(partial, final)
                log(f'VERIFIED {final.name} bytes={entry["size"]}')
                return final
            quarantine = partial.with_name(partial.name + f'.bad.{time.time_ns()}')
            partial.rename(quarantine)
            log(f'CHECKSUM_OR_SIZE_MISMATCH {final.name}; preserved {quarantine.name}')
        if entry['path'] == MAP_ENTRY['path']:
            url = MAP_URLS[min((attempt-1)//2, 2)]
        else:
            url = (MS if attempt % 5 else HF_MIRROR) + entry['path']
        offset = partial.stat().st_size if partial.exists() else 0
        host = url.split('/')[2]
        log(f'FETCH {final.name} attempt={attempt} offset={offset} host={host}')
        cmd = ['curl', '--fail', '--location', '--silent', '--show-error',
               '--connect-timeout', '20', '--speed-limit', '65536',
               '--speed-time', '90', '--continue-at', '-', '--output', str(partial),
               '--write-out', 'http=%{http_code} transferred=%{size_download} speed=%{speed_download}',
               url]
        result = subprocess.run(cmd, capture_output=True, text=True)
        log(f'FETCH_EXIT {final.name} code={result.returncode} {result.stdout.strip()} {result.stderr.strip()[:300]}')
        if partial.exists() and partial.stat().st_size == entry['size']:
            if verified(partial, entry):
                os.replace(partial, final)
                log(f'VERIFIED {final.name} bytes={entry["size"]}')
                return final
            quarantine = partial.with_name(partial.name + f'.bad.{time.time_ns()}')
            partial.rename(quarantine)
            log(f'CHECKSUM_MISMATCH {final.name}; preserved {quarantine.name}')
        time.sleep(min(30, attempt*2))
    raise RuntimeError(f'{final.name}: retry budget exhausted; partial preserved')

def checked_parts(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError(f'Unsafe archive path {name}')
    return p.parts

def extract(path, entry, marks):
    marker = marks / (path.name + '.ok')
    if marker.exists():
        return
    log(f'EXTRACT_BEGIN {path.name}')
    if entry['path'] == MAP_ENTRY['path']:
        with zipfile.ZipFile(path) as z:
            root = DATA / 'maps'
            root.mkdir(exist_ok=True)
            for item in z.infolist():
                p = checked_parts(item.filename)
                if not p or stat.S_ISLNK(item.external_attr >> 16):
                    raise ValueError(f'Unexpected maps archive entry {item.filename}')
                if p == ('LICENSE',) and not item.is_dir():
                    dest = DATA / 'LICENSE.nuplan'
                elif p[0] != 'nuplan-maps-v1.0':
                    raise ValueError(f'Unexpected maps archive entry {item.filename}')
                elif len(p) == 1:
                    if not item.is_dir():
                        raise ValueError(item.filename)
                    continue
                else:
                    dest = root.joinpath(*p[1:])
                if item.is_dir():
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.is_symlink():
                        raise ValueError(f'Unexpected symlink: {dest}')
                    if dest.is_file() and dest.stat().st_size == item.file_size:
                        crc = 0
                        with dest.open('rb') as existing:
                            while chunk := existing.read(1024*1024):
                                crc = zlib.crc32(chunk, crc)
                        if crc == item.CRC:
                            continue
                    temporary = dest.with_name(dest.name + f'.recover.{os.getpid()}.tmp')
                    with z.open(item) as src, temporary.open('xb') as dst:
                        while chunk := src.read(1024*1024):
                            dst.write(chunk)
                    os.replace(temporary, dest)
    else:
        if entry['path'].startswith('navsim/'):
            prefix = (path.name.removesuffix('.tgz'),)
            root = DATA / 'sensor_blobs/trainval'
        elif 'metadata_' in path.name:
            split = 'trainval' if 'trainval' in path.name else 'test'
            prefix = ('openscene-v1.1', 'meta_datas', split)
            root = DATA / 'navsim_logs' / split
        else:
            prefix = ('openscene-v1.1', 'sensor_blobs', 'test')
            root = DATA / 'sensor_blobs/test'
        root.mkdir(parents=True, exist_ok=True)
        count = 0
        with tarfile.open(path, mode='r|gz') as t:
            for member in t:
                parts = checked_parts(member.name)
                if len(parts) <= len(prefix) and parts == prefix[:len(parts)] and member.isdir():
                    continue
                if parts[:len(prefix)] != prefix or len(parts) <= len(prefix):
                    raise ValueError(f'Unexpected entry in {path.name}: {member.name}')
                if not (member.isdir() or member.isfile()):
                    raise ValueError(f'Unexpected non-regular archive entry: {member.name}')
                # Store only the official split-relative path; Python's data
                # filter prevents extracting outside the destination.
                target = member.replace(name=str(PurePosixPath(*parts[len(prefix):])))
                t.extract(target, path=root, set_attrs=False, filter='data')
                count += member.isfile()
        log(f'EXTRACT_FILES {path.name} files={count}')
    marker.write_text(entry['sha256'] + '\n')
    log(f'EXTRACT_OK {path.name}')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('manifest', type=Path)
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    if not args.manifest.resolve().is_relative_to(PROJECT):
        raise ValueError('Manifest must live in DirectE2E')
    if DATA.resolve() != DATA:
        raise ValueError('Dataset path must not be a symlink')
    entries = json.loads(args.manifest.read_text())
    assert len(entries) == 130
    entries = entries[:2] + [MAP_ENTRY] + entries[2:]
    assert len({PurePosixPath(e['path']).name for e in entries}) == len(entries)
    assert all(e['size'] > 0 and len(e['sha256']) == 64 for e in entries)
    ARCHIVES.mkdir(parents=True, exist_ok=True)
    marks = args.manifest.parent / 'extracted'
    marks.mkdir(exist_ok=True)
    total = sum(e['size'] for e in entries)
    initial = sum(bytes_on_disk(e) for e in entries)
    log(f'START files={len(entries)} total_bytes={total} existing_bytes={initial} workers={args.workers}')
    stop = threading.Event()
    def progress():
        previous, before = initial, time.monotonic()
        while not stop.wait(15):
            now = time.monotonic()
            downloaded = sum(bytes_on_disk(e) for e in entries)
            rate = (downloaded-previous)/(now-before)
            done = sum(paths(e)[0].exists() for e in entries)
            log(f'PROGRESS bytes={downloaded} total={total} verified={done}/{len(entries)} bytes_per_sec={rate:.0f}')
            previous, before = downloaded, now
    monitor = threading.Thread(target=progress, daemon=True)
    monitor.start()
    failed = []
    extracted = []
    try:
        with cf.ThreadPoolExecutor(max_workers=args.workers) as net, cf.ThreadPoolExecutor(max_workers=1) as unpack:
            downloads = {net.submit(download, e): e for e in entries}
            for future in cf.as_completed(downloads):
                e = downloads[future]
                try:
                    path = future.result()
                    extracted.append((e, unpack.submit(extract, path, e, marks)))
                except Exception as exc:
                    failed.append(e['path'])
                    log(f'DOWNLOAD_FAILED {e["path"]}: {exc}')
            log(f'DOWNLOAD_PHASE_DONE failed={len(failed)}')
            for e, future in extracted:
                try:
                    future.result()
                except Exception as exc:
                    failed.append(e['path'])
                    log(f'EXTRACTION_FAILED {e["path"]}: {exc}')
    finally:
        stop.set()
        monitor.join()
    status = {'finished_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
              'verified_archives': sum(paths(e)[0].exists() for e in entries),
              'extracted_archives': sum((marks / (paths(e)[0].name + '.ok')).exists() for e in entries),
              'total_archives': len(entries), 'failed': failed}
    (args.manifest.parent / 'exit_status.json').write_text(json.dumps(status, indent=2) + '\n')
    log(f'FINISH {status}')
    return int(bool(failed))

if __name__ == '__main__':
    raise SystemExit(main())
