"""Personal validation-inference server. Access its private Unix socket over SSH."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import functools
import gzip
from http.server import BaseHTTPRequestHandler
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import socketserver
import subprocess
import sys
import threading
import time
import traceback
from urllib.parse import urlsplit
import uuid

import numpy as np

from env.runtime import ROOT, atomic_json, digest
from env.evaluation import navsim_contract as navsim
from env.evaluation.replay_contract import is_e2e_config

HERE = Path(__file__).resolve().parent
SCENE = r'scene-\d{4}'
JOB = r'[0-9a-f]{32}'
ALLOWED_DEVICES = {'4', '5', '6', '7'}


def _validate_devices(devices):
    bad = [d for d in devices if d not in ALLOWED_DEVICES]
    if not devices or bad or len(set(devices)) != len(devices):
        raise ValueError(f'仅允许物理 PPU 4–7，收到非法设备: {devices}')
    return devices


def _guarded_env(device: str | None):
    if device is not None:
        _validate_devices([device])
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': device or '', 'DIRECTE2E_PHYSICAL_PPU_GUARD': '4,5,6,7'}
    guard = Path(os.environ.get('DIRECTE2E_PPU_RUNTIME', str(ROOT / 'work_dirs/ppu_runtime'))) / 'navsim_device_guard.so'
    if not guard.is_file():
        raise FileNotFoundError(f'缺少物理 PPU 节点保护: {guard}')
    env['DIRECTE2E_PPU_RUNTIME'] = str(guard.parent)
    prev = env.get('LD_PRELOAD', '')
    if str(guard) not in prev.split(':'):
        env['LD_PRELOAD'] = f'{guard}:{prev}' if prev else str(guard)
    return env


def read(path):
    return json.loads(path.read_text())


def verify_predictions(job, identity, *, complete=True):
    is_navsim = identity.get('dataset') == 'NAVSIM'
    if is_navsim:
        data, groups = navsim.load_validation(identity['manifest'], identity['manifest_sha256'])
        expected = [r['token'] for r in data['records']]
        if identity.get('scope'):
            groups = {identity['scope']: groups[identity['scope']]}
        quality_names = navsim.quality_names(identity['model'])
        if identity['quality_names'] != quality_names:
            raise ValueError('NAVSIM 质量分项与模型不匹配')
    else:
        expected = read(ROOT/'work_dirs/fb_mmp/val_geometry/manifest.json')['tokens']
    steps = 8 if is_navsim else 6
    encoded_length = 4 * math.ceil((2 * 128 * 128 * 4) / 3)  # Base64 of both float32 grids.
    seen = {}
    paths = sorted((job/'predictions').glob('scene-*.json'))
    for path in paths:
        with gzip.open(job/'attribution'/(path.stem+'.json.gz'), 'rt', encoding='utf-8') as stream:
            heat = json.load(stream)
        if (heat['scene'] != path.stem or heat['shape'] != [2,128,128]
                or heat['checkpoint'] != identity['checkpoint_sha256']
                or heat.get('weight_key', identity.get('weight_key', 'state_dict')) != identity.get('weight_key', 'state_dict')
                or heat['model'] != identity.get('model', Path(identity['config']).name)):
            raise ValueError(f'归因身份不匹配: {path.stem}')
        rows = read(path)
        if is_navsim:
            if (path.stem not in groups or heat.get('dataset') != 'NAVSIM'
                    or heat.get('generator_sha256') != identity.get('generator_sha256')
                    or heat.get('weight_key') != identity['weight_key']
                    or heat.get('extent') != [-16, 48, -32, 32]
                    or len(rows) != len(groups[path.stem])):
                raise ValueError(f'NAVSIM 日志不完整或归因身份错误 {path.stem}')
        for pos, (row, frame) in enumerate(zip(rows, heat['frames'], strict=True)):
            if (frame['index'] != row['index'] or frame['token'] != row['token']
                    or len(frame['raw']) != encoded_length
                    or frame.get('selectedIndex', row.get('selected_index')) != row.get('selected_index')):
                raise ValueError(f'归因与轨迹帧不匹配: {path.stem} {row["index"]}')
            raw = np.frombuffer(base64.b64decode(frame['raw'], validate=True), dtype='<f4')
            if raw.size != 2 * 128 * 128 or not np.isfinite(raw).all() or (raw < 0).any():
                raise ValueError(f'归因网格无效: {path.stem} {row["index"]}')
            selected = np.asarray(row['conditions']['normal'])
            proposals = np.asarray(row['proposals'])
            if selected.shape != (steps, 2) or not np.isfinite(selected).all():
                raise ValueError('选轨数据无效')
            if is_navsim:
                record = groups[path.stem][pos]
                if (row['log'] != record['log'] or row['index'] != record['index']
                        or type(row.get('selected_index')) is not int or not proposals.size
                        or frame.get('selectedIndex') != row['selected_index']
                        or frame.get('gridToEgo') != [1, 0, 0, 1, 0, 0]):
                    raise ValueError('NAVSIM 帧顺序或选轨错误')
                for key, shape in [('gt', (8, 2)), ('gt_yaws', (8,)), ('proposal_yaws', (64, 8))]:
                    values = np.asarray(row[key])
                    if values.shape != shape or not np.isfinite(values).all():
                        raise ValueError(f'NAVSIM {key} 无效')
            if proposals.size:
                expected_count = 64 if Path(identity['config']).suffix == '.json' else 32
                if proposals.shape != (expected_count, steps, 2) or not np.isfinite(proposals).all():
                    raise ValueError('候选数据无效')
                idx = row.get('selected_index')
                if idx is not None:
                    if type(idx) is not int or not 0 <= idx < expected_count or not np.array_equal(proposals[idx], selected):
                        raise ValueError('选轨不属于对应候选')
                elif not np.any(np.all(proposals == selected, axis=(1, 2))):
                    raise ValueError('选轨不属于候选')
            if Path(identity['config']).suffix == '.json':
                quality = np.asarray(row.get('quality_probs'))
                count = len(quality_names) if is_navsim else 6
                if quality.shape != (count,) or not np.isfinite(quality).all() or not ((quality >= 0) & (quality <= 1)).all():
                    raise ValueError('质量概率无效')
            idx = row['index']
            if not 0 <= idx < len(expected) or row['scene'] != path.stem or idx in seen or row['token'] != expected[idx]:
                raise ValueError(f'Invalid validation row in {path.name} at {idx}')
            seen[idx] = row['token']
    total = sum(map(len, groups.values())) if is_navsim else 6019
    scenes = len(groups) if is_navsim else 150
    if not paths or (complete and (len(paths) != scenes or len(seen) != total)):
        raise ValueError(f'Incomplete validation: {len(paths)} scenes, {len(seen)} frames')
    return len(seen)


def supervise(job, devices):
    _validate_devices(devices)
    meta = read(job/'job.json')
    children = []
    try:
        if meta.get('scope'):
            devices = devices[:1]
        for rank, device in enumerate(devices):
            if meta['dataset'] == 'NAVSIM':
                cmd = ['bash', 'env/navsim/launch_v2a.sh', '-m', 'env.evaluation.navsim_replay',
                       '--job', str(job), '--device', device]
            else:
                cmd = [sys.executable, '-m', 'env.evaluation.replay_inference', '--config', meta['config'],
                       '--checkpoint', meta['checkpoint'], '--out', str(job), '--model-name', meta['model'],
                       '--weight-key', meta.get('weight_key', 'state_dict')]
                if meta.get('e2e_cache'):
                    cmd.extend(['--e2e-cache', meta['e2e_cache']])
            cmd.extend(['--rank', str(rank), '--shards', str(len(devices))])
            with (job/f'rank-{rank}.log').open('xb') as log:
                children.append(subprocess.Popen(cmd, env=_guarded_env(device),
                                                 stdout=log, stderr=subprocess.STDOUT))
        while True:
            codes = [p.poll() for p in children]
            if any(code not in (None,0) for code in codes):
                failed = next(i for i,c in enumerate(codes) if c not in (None,0))
                tail = (job/f'rank-{failed}.log').read_text(errors='replace').splitlines()
                raise RuntimeError(f'rank {failed}: '+ ' '.join(tail[-3:])[-500:])
            if None not in codes:
                break
            time.sleep(1)
        ids = [read(job/f'identity-{r}.json') for r in range(len(devices))]
        if any(i != ids[0] for i in ids):
            raise ValueError('Different config/checkpoint identities across shards')
        if meta['dataset'] == 'NAVSIM' and any(
                meta[k] != ids[0][k] for k in ('config', 'checkpoint', 'weight_key', 'model', 'dataset',
                                               'scope', 'manifest_sha256', 'manifest', 'navsim_cache')):
            raise ValueError('推理分片与 NAVSIM 任务不一致')
        frames = verify_predictions(job, ids[0])
        meta.update(state='complete', frames=frames, checkpoint_sha256=ids[0]['checkpoint_sha256'])
    except Exception as exc:
        meta.update(state='failed', error=str(exc))
        traceback.print_exc()
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
            child.wait()
        atomic_json(job/'job.json', meta)


class App:
    def __init__(self, args):
        self.root = args.out.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.devices = _validate_devices([d.strip() for d in args.devices.split(',') if d.strip()])
        self.e2e_cache = args.e2e_cache
        self.catalog = {}
        self.datasets = {}
        self.navsim_logs = {}
        self.navsim_manifest = getattr(args, 'navsim_manifest', navsim.DEFAULT_MANIFEST)
        self.navsim_cache = getattr(args, 'navsim_cache', navsim.DEFAULT_CACHE)
        preferred = dict(getattr(args, 'preferred_weight', None) or [])
        self.runs = {}
        self.run_info = {}
        self.source_configs = {}
        for config, folder in args.model:
            cfg, directory = Path(config), Path(folder)
            if not cfg.is_file() or not directory.is_dir():
                raise FileNotFoundError(f'{cfg} or {directory}')
            is_navsim = cfg.name in navsim.LABELS
            self.datasets[cfg.name] = 'NAVSIM' if is_navsim else 'nuScenes'
            if is_navsim:
                effective = cfg
                label, entries = navsim.registration(cfg, directory)
                if not self.navsim_logs:
                    self.manifest_sha = digest(self.navsim_manifest)
                    data, logs = navsim.load_validation(self.navsim_manifest, self.manifest_sha)
                    self.navsim_root = Path(data['identity']['data_root'])
                    self.navsim_logs = {s: dict(log=rows[0]['log'], frames=len(rows)) for s, rows in logs.items()}
                if cfg.name in preferred and preferred[cfg.name] not in entries:
                    raise ValueError(f'指定的首选权重不存在 {cfg}')
            elif is_e2e_config(cfg):
                effective = directory / 'resolved_config.json'
                effective = effective if effective.is_file() else cfg
                if not is_e2e_config(effective) or read(effective)['arch_version'] != read(cfg)['arch_version']:
                    raise ValueError(f'训练版本与模型架构不匹配: {directory}')
                spec = read(effective)
                label = '深度监督' if float(spec['model']['depth_net']['loss_depth_weight']) > 0 else '无深度监督'
                if spec.get('filter_incomplete_train', False):
                    label += ' + 尾帧过滤'
                epoch_files = [p for p in directory.glob('epoch_*.pth') if re.fullmatch(r'epoch_\d+\.pth', p.name)]
                epoch_files.sort(key=lambda p: int(p.stem.split('_')[1]), reverse=True)
                entries = {}
                for p in epoch_files:
                    entries[f'{p.name}#ema'] = (p, 'ema')
                    entries[f'{p.name}#raw'] = (p, 'model')
                if not entries:
                    raise ValueError(f'Invalid DirectE2E model registration: {cfg}')
            else:
                effective, label = cfg, '训练权重'
                weights = {p.name: p for p in directory.glob('iter_*.pth')
                           if re.fullmatch(r'iter_\d+(_ema)?\.pth', p.name)}
                ordered = sorted(weights, key=lambda w: (int(w.split('_')[1].split('.')[0]), '_ema' in w), reverse=True)
                if not ordered:
                    raise ValueError(f'Invalid model registration: {cfg}')
                entries = {w: (weights[w], 'state_dict') for w in ordered}
            run = directory.name
            if is_navsim and run in ('train', 'stage3_train'):
                run = directory.parent.name
            if (run in self.runs.get(cfg.name, {})
                    or cfg.name in self.source_configs and self.source_configs[cfg.name].resolve() != cfg.resolve()):
                raise ValueError(f'重复的模型/训练版本: {cfg.name} / {run}')
            self.source_configs[cfg.name] = cfg
            self.runs.setdefault(cfg.name, {})[run] = effective, entries
            self.run_info.setdefault(cfg.name, []).append(dict(
                id=run, label=f'{label} · {run}', directory=str(directory),
                resolved_config=str(effective), weights=list(entries), preferred=preferred.get(cfg.name)))
            # First registration is the default for existing clients without a run field.
            self.catalog.setdefault(cfg.name, (effective, entries))
        self.lock = threading.Lock()
        self.renderer = ThreadPoolExecutor(max_workers=1)
        self.views = {}
        self.context = None

    def jobs(self):
        items = [read(p) for p in self.root.glob('*/job.json')]
        return sorted(items, key=lambda i:-i['created'])

    def start(self, body):
        model = body['config']
        dataset = self.datasets[model]
        if body.get('dataset') != dataset:
            raise ValueError('数据集与模型配置不匹配')
        scope = body.get('scope') or None
        if scope and (dataset != 'NAVSIM' or scope not in self.navsim_logs):
            raise ValueError('无效的 NAVSIM 验证日志')
        run = body.get('run') or next(iter(self.runs[model]))
        cfg, weights = self.runs[model][run]
        weight_label = body['weight']
        weight_path, weight_key = weights[weight_label]
        with self.lock:
            if any(j['state']=='running' and self.running(self.root/j['id']) for j in self.jobs()):
                raise ValueError('已有推理运行中，请查看该任务。')
            key = uuid.uuid4().hex
            job = self.root/key
            job.mkdir()
            meta = dict(id=key, state='running', created=time.time(), dataset=dataset,
                        config=str(cfg), source_config=str(self.source_configs[model]),
                        checkpoint=str(weight_path), model=model, run=run,
                        weight=weight_label, weight_key=weight_key,
                        e2e_cache=str(self.e2e_cache) if dataset == 'nuScenes' and is_e2e_config(cfg) else None)
            if dataset == 'NAVSIM':
                meta.update(manifest=str(self.navsim_manifest), manifest_sha256=self.manifest_sha,
                            navsim_cache=str(self.navsim_cache), scope=scope,
                            total_scenes=1 if scope else len(self.navsim_logs),
                            total_frames=self.navsim_logs[scope]['frames'] if scope else 18179)
            atomic_json(job/'job.json', meta)
            try:
                with (job/'supervisor.log').open('xb') as log:
                    proc = subprocess.Popen([sys.executable,'-m','env.evaluation.val_replay_server',
                                             '--supervise',str(job),'--devices',','.join(self.devices)],
                                            start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
                # PID is separate so that finishing workers never overwrite it with stale state.
                (job/'pid').write_text(str(proc.pid))
                threading.Thread(target=proc.wait,daemon=True).start()
            except Exception:
                meta.update(state='failed', error='启动推理进程失败')
                atomic_json(job/'job.json', meta)
                raise
            return key

    def status(self, key):
        job = self.root/key
        meta = read(job/'job.json')
        scenes = sorted(p.stem for p in (job/'predictions').glob('scene-*.json'))
        if meta['state']=='running' and not self.running(job):
            meta.update(state='failed',error='推理进程已退出，请重新启动任务。')
        return dict(**meta, scenes=scenes)

    def running(self, job):
        pid = job/'pid'
        return pid.exists() and alive(int(pid.read_text()))

    def render(self, job, scene):
        meta = read(job/'job.json')
        if meta['dataset'] == 'NAVSIM':
            # Keep the nuPlan geospatial dependencies out of the nuScenes process.
            subprocess.run(['bash', '-c', 'source env/navsim-env.sh && export CUDA_VISIBLE_DEVICES="" && '
                            'export LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD" && '
                            'exec python "$@"',
                            'navsim-render', '-m', 'env.evaluation.navsim_scene_replay',
                            '--job', str(job), '--scene', scene], check=True)
            return
        from env.evaluation.mmp_scene_replay import load_context, scene_data
        root = ROOT/'data/nuscenes'
        if self.context is None:
            self.context = load_context(root,ROOT/'work_dirs/fb_mmp/val_geometry',
                                        ROOT/'work_dirs/fb_mmp/cache/vocab_2048.npy')
        data, images = scene_data(read(job/'predictions'/(scene+'.json')),self.context,root,linked=True)
        data.update(images=images, model=meta['model'], weight=meta['weight'],
                    weightKey=meta.get('weight_key', 'state_dict'))
        dest = job/'views'/(scene+'.json')
        atomic_json(dest, data)

    def attribution_status(self, key, scene):
        # Older open tabs poll this route. It only reports existing files.
        if (self.root/key/'attribution'/(scene+'.json.gz')).is_file():
            return dict(state='ready',url=f'/attribution/{key}/{scene}')
        return dict(state='failed',error='此场景尚无已保存的归因')

    def view_status(self, key, scene):
        job = self.root/key
        if not (job/'predictions'/(scene+'.json')).exists():
            raise ValueError('场景推理尚未完成')
        dest = job/'views'/(scene+'.json')
        if read(job/'job.json')['dataset']=='NAVSIM':
            from .research_import import validation_replay
            return dict(state='ready',url=validation_replay(job,scene))
        if dest.exists():
            return dict(state='ready',url=f'/view/{key}/{scene}')
        with self.lock:
            future = self.views.get(dest)
            if future is None:
                future = self.views[dest] = self.renderer.submit(self.render,job,scene)
            if future.done() and future.exception():
                del self.views[dest]
                return dict(state='failed',error=str(future.exception()))
        return dict(state='preparing')


def alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid,0)
        return True
    except ProcessLookupError:
        return False


@functools.lru_cache(maxsize=160)
def photo(name, root=ROOT/'data/nuscenes'):
    from PIL import Image
    with Image.open(root/name) as im:
        im.thumbnail((896,504),Image.Resampling.LANCZOS)
        out = BytesIO()
        im.convert('RGB').save(out,'JPEG',quality=83)
        return out.getvalue()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, status, content, mime='application/json', cache=False, encoding=None):
        if mime=='application/json':
            content = json.dumps(content,ensure_ascii=False).encode()
        if isinstance(content,str):
            content = content.encode()
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','private, max-age=86400' if cache else 'no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        if encoding:
            self.send_header('Content-Encoding',encoding)
        self.send_header('Content-Length',str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    @property
    def app(self):
        return self.server.app

    def dispatch(self, post):
        host = self.headers.get('Host','')
        if not re.fullmatch(r'(127\.0\.0\.1|localhost)(:\d{1,5})?',host):
            return self.send(403,{})
        path = urlsplit(self.path).path
        if post:
            if self.headers.get('Origin')!='http://'+host or self.headers.get('X-Replay-Request')!='1':
                return self.send(403,{})
            size = int(self.headers.get('Content-Length',0))
            if not 0 <= size <= (16384 if path.startswith('/api/research/') else 2048):
                return self.send(413,{})
            body = json.loads(self.rfile.read(size) or '{}')
            if path.startswith('/api/research/'):
                from .research_http import dispatch
                return dispatch(self,path,body)
            if path=='/api/jobs':
                return self.send(201,dict(id=self.app.start(body)))
            m = re.fullmatch(f'/api/attribution/({JOB})/({SCENE})',path)
            if m:
                return self.send(200,self.app.attribution_status(*m.groups()))
            m = re.fullmatch(f'/api/prepare/({JOB})/({SCENE})',path)
            if m:
                return self.send(200,self.app.view_status(*m.groups()))
        elif path.startswith('/api/research/') or path in ('/research','/research.js','/research.css'):
            from .research_http import dispatch
            return dispatch(self,path)
        elif path=='/':
            return self.send(200,(HERE/'val_replay.html').read_bytes(),'text/html; charset=utf-8')
        elif path=='/api/catalog':
            return self.send(200,dict(research=1,models={k:list(v[1]) for k,v in self.app.catalog.items()},
                                      model_datasets=self.app.datasets, navsim_logs=self.app.navsim_logs,
                                      model_runs={k:str(next(iter(v[1].values()))[0].parent) for k,v in self.app.catalog.items()},
                                      training_runs=self.app.run_info,
                                      jobs=self.app.jobs()))
        else:
            m = re.fullmatch(f'/api/jobs/({JOB})',path)
            if m:
                return self.send(200,self.app.status(m[1]))
            m = re.fullmatch(f'/attribution/({JOB})/({SCENE})',path)
            if m:
                data = (self.app.root/m[1]/'attribution'/(m[2]+'.json.gz')).read_bytes()
                return self.send(200,data,'application/json; charset=utf-8',cache=True,encoding='gzip')
            m = re.fullmatch(f'/view/({JOB})/({SCENE})',path)
            if m:
                job = self.app.root/m[1]
                meta = read(job/'job.json')
                if meta['dataset']=='NAVSIM' and urlsplit(self.path).query!='classic=1':
                    target = self.app.view_status(*m.groups())['url']
                    self.send_response(302)
                    self.send_header('Location',target)
                    self.send_header('Content-Length','0')
                    self.end_headers()
                    return
                scene = read(job/'views'/(m[2]+'.json'))
                scene['checkpoint'] = meta.get('checkpoint_sha256') or read(next(job.glob('identity-*.json')))['checkpoint_sha256']
                data = json.dumps(scene,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
                html = (HERE/'scene_replay.html').read_text().replace('<!--REPLAY_DATA-->',data)
                if 'gzip' in self.headers.get('Accept-Encoding', ''):
                    return self.send(200, gzip.compress(html.encode(), compresslevel=2),
                                     'text/html; charset=utf-8', encoding='gzip')
                return self.send(200,html,'text/html; charset=utf-8')
            m = re.fullmatch(r'/photo/(samples/(CAM_(?:FRONT|BACK)(?:_LEFT|_RIGHT)?)/[A-Za-z0-9_+-]+\.jpg)',path)
            if m:
                return self.send(200,photo(m[1]),'image/jpeg',cache=True)
            m = re.fullmatch(r'/photo/navsim/(' + navsim.LOG + r')/(CAM_[FLRB][012])/([0-9a-f]+\.jpg)', path)
            if (m and m[2] in navsim.CAMERAS
                    and any(r['log'] == m[1] for r in self.app.navsim_logs.values())):
                root = self.app.navsim_root/'sensor_blobs/trainval'
                return self.send(200,photo('/'.join(m.groups()), root),'image/jpeg',cache=True)
        self.send(404,dict(error='未找到'))

    def handle_request_method(self, post=False):
        try:
            self.dispatch(post)
        except (BrokenPipeError,ConnectionResetError):
            pass
        except FileNotFoundError:
            self.send(404,dict(error='文件不存在'))
        except (KeyError,ValueError,TypeError) as exc:
            self.send(400,dict(error=str(exc)))
        except Exception as exc:
            traceback.print_exc()
            self.send(500,dict(error=str(exc)))

    do_GET = handle_request_method

    def do_POST(self):
        self.handle_request_method(True)


class Server(socketserver.ThreadingMixIn,socketserver.UnixStreamServer):
    daemon_threads=True
    request_queue_size=64


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',nargs=2,action='append',metavar=('CONFIG','WEIGHT_DIR'))
    p.add_argument('--out',type=Path)
    p.add_argument('--socket',type=Path)
    p.add_argument('--devices',default='4,5')
    p.add_argument('--e2e-cache',type=Path,default=Path('work_dirs/e2e/nuscenes_cache'))
    p.add_argument('--navsim-manifest', type=Path, default=navsim.DEFAULT_MANIFEST)
    p.add_argument('--navsim-cache', type=Path, default=navsim.DEFAULT_CACHE)
    p.add_argument('--preferred-weight', nargs=2, action='append', metavar=('CONFIG_NAME', 'WEIGHT'))
    p.add_argument('--supervise',type=Path)
    a=p.parse_args()
    os.chdir(ROOT)
    # Rendering may import Torch. Keep the service and supervisor CPU-only even
    # when started from a shell that has visible accelerators.
    env = _guarded_env(None)
    if any(os.environ.get(k) != env[k] for k in ('LD_PRELOAD', 'CUDA_VISIBLE_DEVICES', 'DIRECTE2E_PHYSICAL_PPU_GUARD')):
        os.execve(sys.executable, [sys.executable, '-m', 'env.evaluation.val_replay_server', *sys.argv[1:]], env)
    if a.supervise:
        return supervise(a.supervise,a.devices.split(','))
    if not (a.model and a.out and a.socket):
        p.error('--model, --out and --socket are required')
    app=App(a)
    from . import research_http
    research_http.start()
    a.socket.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with Server(str(a.socket),Handler) as server:
        a.socket.chmod(0o600)
        server.app=app
        try:
            server.serve_forever()
        finally:
            a.socket.unlink(missing_ok=True)


if __name__=='__main__':
    main()
