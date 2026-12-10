"""Personal validation-inference server. Access its private Unix socket over SSH."""
import argparse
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

from env.runtime import ROOT, atomic_json

HERE = Path(__file__).resolve().parent
SCENE = r'scene-\d{4}'
JOB = r'[0-9a-f]{32}'
ALLOWED_DEVICES = {'4', '5', '6', '7'}


def is_e2e_config(path: Path) -> bool:
    if path.suffix != '.json':
        return False
    try:
        return json.loads(path.read_text()).get('arch_version') == 'e2e_nuscenes_direct'
    except Exception:
        return False


def _validate_devices(devices):
    bad = [d for d in devices if d not in ALLOWED_DEVICES]
    if not devices or bad:
        raise ValueError(f'仅允许物理 PPU 4–7，收到非法设备: {devices}')
    return devices


def _guarded_env(device: str):
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': device, 'DIRECTE2E_PHYSICAL_PPU_GUARD': '4,5,6,7'}
    guard = Path(os.environ.get('DIRECTE2E_PPU_RUNTIME', str(ROOT / 'work_dirs/ppu_runtime'))) / 'navsim_device_guard.so'
    if guard.is_file():
        prev = env.get('LD_PRELOAD', '')
        if str(guard) not in prev.split(':'):
            env['LD_PRELOAD'] = f'{guard}:{prev}' if prev else str(guard)
    return env


def read(path):
    return json.loads(path.read_text())


def verify_predictions(job, identity):
    expected = read(ROOT/'work_dirs/fb_mmp/val_geometry/manifest.json')['tokens']
    encoded_length = 4 * math.ceil((2 * 128 * 128 * 4) / 3)  # Base64 of both float32 grids.
    seen = {}
    paths = sorted((job/'predictions').glob('scene-*.json'))
    for path in paths:
        with gzip.open(job/'attribution'/(path.stem+'.json.gz'), 'rt', encoding='utf-8') as stream:
            heat = json.load(stream)
        if (heat['scene'] != path.stem or heat['shape'] != [2,128,128]
                or heat['checkpoint'] != identity['checkpoint_sha256']
                or heat['model'] != Path(identity['config']).name):
            raise ValueError(f'归因身份不匹配: {path.stem}')
        for row, frame in zip(read(path), heat['frames'], strict=True):
            if (frame['index'] != row['index'] or frame['token'] != row['token']
                    or len(frame['raw']) != encoded_length):
                raise ValueError(f'归因与轨迹帧不匹配: {path.stem} {row["index"]}')
            idx = row['index']
            if not 0 <= idx < len(expected) or row['scene'] != path.stem or idx in seen or row['token'] != expected[idx]:
                raise ValueError(f'Invalid validation row in {path.name} at {idx}')
            seen[idx] = row['token']
    if len(paths) != 150 or len(seen) != len(expected) or len(seen) != 6019:
        raise ValueError(f'Incomplete validation: {len(paths)} scenes, {len(seen)} frames')
    return len(seen)


def supervise(job, devices):
    _validate_devices(devices)
    meta = read(job/'job.json')
    children = []
    try:
        for rank, device in enumerate(devices):
            cmd = [sys.executable, '-m', 'env.evaluation.replay_inference', '--config', meta['config'],
                   '--checkpoint', meta['checkpoint'], '--out', str(job), '--rank', str(rank),
                   '--shards', str(len(devices)), '--weight-key', meta.get('weight_key', 'state_dict')]
            if meta.get('e2e_cache'):
                cmd.extend(['--e2e-cache', meta['e2e_cache']])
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
        for config, folder in args.model:
            cfg, directory = Path(config), Path(folder)
            if not cfg.is_file() or not directory.is_dir():
                raise FileNotFoundError(f'{cfg} or {directory}')
            if is_e2e_config(cfg):
                epoch_files = [p for p in directory.glob('epoch_*.pth') if re.fullmatch(r'epoch_\d+\.pth', p.name)]
                epoch_files.sort(key=lambda p: int(p.stem.split('_')[1]), reverse=True)
                entries = {}
                for p in epoch_files:
                    entries[f'{p.name}#ema'] = (p, 'ema')
                    entries[f'{p.name}#raw'] = (p, 'model')
                if not entries or cfg.name in self.catalog:
                    raise ValueError(f'Invalid DirectE2E model registration: {cfg}')
                self.catalog[cfg.name] = cfg, entries
            else:
                weights = {p.name: p for p in directory.glob('iter_*.pth')
                           if re.fullmatch(r'iter_\d+(_ema)?\.pth', p.name)}
                ordered = sorted(weights, key=lambda w: (int(w.split('_')[1].split('.')[0]), '_ema' in w), reverse=True)
                if not ordered or cfg.name in self.catalog:
                    raise ValueError(f'Invalid model registration: {cfg}')
                self.catalog[cfg.name] = cfg, {w: (weights[w], 'state_dict') for w in ordered}
        self.lock = threading.Lock()
        self.renderer = ThreadPoolExecutor(max_workers=1)
        self.views = {}
        self.context = None

    def jobs(self):
        items = [read(p) for p in self.root.glob('*/job.json')]
        return sorted(items, key=lambda i:-i['created'])

    def start(self, body):
        if body.get('dataset') != 'nuScenes':
            raise ValueError('当前仅支持 nuScenes')
        cfg, weights = self.catalog[body['config']]
        weight_label = body['weight']
        weight_path, weight_key = weights[weight_label]
        with self.lock:
            if any(j['state']=='running' and self.running(self.root/j['id']) for j in self.jobs()):
                raise ValueError('已有推理运行中，请查看该任务。')
            key = uuid.uuid4().hex
            job = self.root/key
            job.mkdir()
            meta = dict(id=key, state='running', created=time.time(), dataset='nuScenes',
                        config=str(cfg), checkpoint=str(weight_path), model=cfg.name,
                        weight=weight_label, weight_key=weight_key,
                        e2e_cache=str(self.e2e_cache) if is_e2e_config(cfg) else None)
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
        from env.evaluation.mmp_scene_replay import load_context, scene_data
        root = ROOT/'data/nuscenes'
        if self.context is None:
            self.context = load_context(root,ROOT/'work_dirs/fb_mmp/val_geometry',
                                        ROOT/'work_dirs/fb_mmp/cache/vocab_2048.npy')
        meta = read(job/'job.json')
        data, images = scene_data(read(job/'predictions'/(scene+'.json')),self.context,root,linked=True)
        data.update(images=images, model=meta['model'], weight=meta['weight'])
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
def photo(name):
    from PIL import Image
    with Image.open(ROOT/'data/nuscenes'/name) as im:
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
            if not 0 <= size <= 2048:
                return self.send(413,{})
            body = json.loads(self.rfile.read(size) or '{}')
            if path=='/api/jobs':
                return self.send(201,dict(id=self.app.start(body)))
            m = re.fullmatch(f'/api/attribution/({JOB})/({SCENE})',path)
            if m:
                return self.send(200,self.app.attribution_status(*m.groups()))
            m = re.fullmatch(f'/api/prepare/({JOB})/({SCENE})',path)
            if m:
                return self.send(200,self.app.view_status(*m.groups()))
        elif path=='/':
            return self.send(200,(HERE/'val_replay.html').read_bytes(),'text/html; charset=utf-8')
        elif path=='/api/catalog':
            return self.send(200,dict(models={k:list(v[1]) for k,v in self.app.catalog.items()},jobs=self.app.jobs()))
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
                scene = read(job/'views'/(m[2]+'.json'))
                meta = read(job/'job.json')
                scene['checkpoint'] = meta.get('checkpoint_sha256') or read(next(job.glob('identity-*.json')))['checkpoint_sha256']
                data = json.dumps(scene,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
                return self.send(200,(HERE/'scene_replay.html').read_text().replace('<!--REPLAY_DATA-->',data),'text/html; charset=utf-8')
            m = re.fullmatch(r'/photo/(samples/(CAM_(?:FRONT|BACK)(?:_LEFT|_RIGHT)?)/[A-Za-z0-9_+-]+\.jpg)',path)
            if m:
                return self.send(200,photo(m[1]),'image/jpeg',cache=True)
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
    p.add_argument('--supervise',type=Path)
    a=p.parse_args()
    os.chdir(ROOT)
    if a.supervise:
        return supervise(a.supervise,a.devices.split(','))
    if not (a.model and a.out and a.socket):
        p.error('--model, --out and --socket are required')
    app=App(a)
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
