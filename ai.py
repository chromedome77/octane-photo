"""Neural tools for Octane: detail enhance, AI denoise, AI enlarge and area removal.

Runs open ONNX models locally with ONNX Runtime (DirectML GPU, CPU fallback). Models are downloaded on
demand into %LOCALAPPDATA%\\Octane\\Models, pinned to an exact upstream revision and verified by SHA-256.
Nothing is uploaded; only the model files are downloaded, and only when the user asks.

(Ollama serves language/vision-to-text models and cannot output images, so it is not used here.)
"""
import hashlib
import json
import math
import os
import threading
import time
import urllib.request
import uuid
from pathlib import Path

import cv2
import numpy as np

HOME = Path(os.environ.get('OCTANE_HOME') or Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local')) / 'Octane')
MODELS_DIR = HOME / 'Models'
SETTINGS_FILE = HOME / 'ai.json'
MAX_OUTPUT_MP = 150          # refuse enlargements bigger than this (memory)
TILE, PAD = 224, 16          # fixed 256x256 model input: DirectML compiles one shape and reuses it

_ESRGAN_REV = '899dc1e4b22bbf1955c2f1739c085edc080cb366'
_LAMA_REV = 'c3c0c9e468934d62e79c329e35d82dd09ff8c444'
_NAFNET_REV = 'f1f255116cdb628a311d2b5749871189a4639d84'
_PGL_REV = 'd49b2460135e41f559253b623c1842390768be09'
MODELS = {
    'enhance': dict(
        title='Detail enhance and AI enlarge', name='Real-ESRGAN x4plus', file='realesrgan-x4plus.onnx',
        url=f'https://huggingface.co/jonathanst29/tinier-upscale-models/resolve/{_ESRGAN_REV}/realesrgan-x4plus.onnx',
        bytes=67051618, sha256='4ed6a45a8185bde6c8d7c7790a6e80e3c5b9f608946f634021068dd0fd0473c8', license='BSD-3-Clause',
        about='Restores and adds believable fine detail; also used to enlarge 2x or 4x.'),
    'denoise': dict(
        title='AI noise reduction', name='Real-ESRGAN general x4v3', file='realesr-general-x4v3.onnx',
        url=f'https://huggingface.co/jonathanst29/tinier-upscale-models/resolve/{_ESRGAN_REV}/realesr-general-x4v3.onnx',
        bytes=4866396, sha256='924ebad6532777303582d4ce7811849b88869231a3ae7093e0f21200249df8d5', license='BSD-3-Clause',
        about='Trained to remove sensor noise and compression artefacts while keeping texture.'),
    'deblur': dict(
        title='Camera shake removal', name='NAFNet (GoPro motion deblur)', file='deblurring_nafnet_2025may.onnx',
        url=f'https://huggingface.co/opencv/deblurring_nafnet/resolve/{_NAFNET_REV}/deblurring_nafnet_2025may.onnx',
        bytes=91736251, sha256='07263f416febecce10193dd648e950b22e397cf521eedab1a114ef77b2bc9587', license='MIT',
        about='Recovers detail lost to camera shake and motion blur. Works best on moderate blur.'),
    'dehaze': dict(
        title='Haze removal', name='PGL-Net-S (real-world dehazing, RUDB)', file='rudb_pglnet_s.onnx',
        url=f'https://huggingface.co/klay11/PGL-Net/resolve/{_PGL_REV}/onnx/rudb_pglnet_s.onnx',
        bytes=2741848, sha256='3149597a9da7328c0bcaf2ac594b4d6b54f8ea92d67162faf8a48b4ccd5d9cc2', license='Apache-2.0',
        about='Removes haze, mist and low-contrast veiling from landscapes and skies.'),
    'inpaint': dict(
        title='AI area removal', name='LaMa (big-lama)', file='lama_fp32.onnx',
        url=f'https://huggingface.co/Carve/LaMa-ONNX/resolve/{_LAMA_REV}/lama_fp32.onnx',
        cpu_only=True, bytes=208044816, sha256='1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6', license='Apache-2.0',
        about='Fills a painted-over area with plausible background, e.g. to remove people or objects.'),
}


class AiError(Exception):
    pass


# ------------------------------------------------------------------ settings
_settings_lock = threading.Lock()


def load_settings():
    try:
        data = json.loads(SETTINGS_FILE.read_text())
    except (OSError, ValueError):
        data = {}
    return {'device': data.get('device', 'auto'), 'dmlDevice': data.get('dmlDevice'), 'calibration': data.get('calibration', [])}


def save_settings(**changes):
    with _settings_lock:
        current = load_settings()
        current.update(changes)
        HOME.mkdir(parents=True, exist_ok=True)
        tmp = SETTINGS_FILE.with_suffix('.tmp')
        tmp.write_text(json.dumps(current))
        tmp.replace(SETTINGS_FILE)
        _sessions.clear()
        return current


# ------------------------------------------------------------------ jobs
class Job:
    def __init__(self, kind, label):
        self.id = uuid.uuid4().hex
        self.kind, self.label = kind, label
        self.progress, self.state, self.message, self.result = 0.0, 'running', '', None
        self.cancel = threading.Event()
        self.started = time.time()

    def public(self):
        return {'id': self.id, 'kind': self.kind, 'label': self.label, 'progress': round(self.progress, 4),
                'state': self.state, 'message': self.message, 'result': self.result,
                'elapsed': round(time.time() - self.started, 1)}


_jobs = {}
_jobs_lock = threading.Lock()
_busy = threading.Lock()  # one neural job at a time keeps VRAM/CPU predictable


def start_job(kind, label, fn):
    """Run fn(job) on a thread. Returns the Job, or raises AiError if another job is running."""
    if not _busy.acquire(blocking=False):
        raise AiError('Another AI task is still running. Wait for it to finish or cancel it.')
    job = Job(kind, label)
    with _jobs_lock:
        for old in [k for k, j in _jobs.items() if j.state != 'running' and time.time() - j.started > 1800]:
            _jobs.pop(old)
        _jobs[job.id] = job

    def run():
        try:
            job.result = fn(job)
            job.state = 'cancelled' if job.cancel.is_set() else 'done'
            job.progress = 1.0 if job.state == 'done' else job.progress
        except AiError as e:
            job.state, job.message = ('cancelled', 'Cancelled') if job.cancel.is_set() else ('error', str(e))
        except MemoryError:
            job.state, job.message = 'error', 'Not enough memory for this operation at this size.'
        except Exception as e:  # surface, never crash the host
            job.state, job.message = 'error', f'{type(e).__name__}: {e}'
        finally:
            _busy.release()
    threading.Thread(target=run, daemon=True, name='ai-' + kind).start()
    return job


def get_job(job_id):
    with _jobs_lock:
        job = _jobs.get(job_id)
    return job.public() if job else None


def cancel_job(job_id):
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job:
        job.cancel.set()
    return bool(job)


# ------------------------------------------------------------------ model files
def model_path(model_id):
    return MODELS_DIR / MODELS[model_id]['file']


def is_installed(model_id):
    spec, path = MODELS[model_id], model_path(model_id)
    try:
        return path.is_file() and path.stat().st_size == spec['bytes']
    except OSError:
        return False


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download_model(model_id, job):
    """Stream one model to disk (.part -> verify size + SHA-256 -> atomic rename)."""
    spec = MODELS[model_id]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    final, part = model_path(model_id), model_path(model_id).with_suffix('.part')
    request = urllib.request.Request(spec['url'], headers={'User-Agent': 'Octane-Windows/1.0'})
    digest = hashlib.sha256()
    done = 0
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(part, 'wb') as out:
            total = int(response.headers.get('Content-Length') or spec['bytes'])
            while True:
                if job.cancel.is_set():
                    raise AiError('Cancelled')
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                job.message = f"Downloading {spec['name']}  {done / 1e6:.0f} / {total / 1e6:.0f} MB"
                job.progress = done / max(total, 1)
        if done != spec['bytes']:
            raise AiError(f"{spec['name']} download was incomplete ({done} of {spec['bytes']} bytes). Try again.")
        if spec['sha256'] and digest.hexdigest() != spec['sha256']:
            raise AiError(f"{spec['name']} failed its integrity check; the file was discarded.")
        part.replace(final)
    except OSError as e:
        raise AiError(f"Could not download {spec['name']}: {e}")
    finally:
        if part.exists():
            try:
                part.unlink()
            except OSError:
                pass


LEGACY_FILES = ['rw2ah_pglnet_s.onnx']  # replaced models: removed on the next install


def install_models(model_ids, job):
    for legacy in LEGACY_FILES:
        try:
            (MODELS_DIR / legacy).unlink()
        except OSError:
            pass
    ids = [m for m in model_ids if m in MODELS]
    todo = [m for m in ids if not is_installed(m)]
    weight = {m: MODELS[m]['bytes'] for m in todo}
    total = sum(weight.values()) or 1
    finished = 0
    for model_id in todo:
        sub = Job('dl', '')
        sub.cancel = job.cancel
        # map this model's progress into the overall bar
        def tick(model_id=model_id, sub=sub, base=finished):
            while sub.state == 'running':
                job.message = sub.message
                job.progress = (base + sub.progress * weight[model_id]) / total
                time.sleep(0.15)
        threading.Thread(target=tick, daemon=True).start()
        try:
            download_model(model_id, sub)
        finally:
            sub.state = 'done'
        finished += weight[model_id]
    job.message = 'Detecting the fastest processor…'
    calibrate(job)
    return status()


# ------------------------------------------------------------------ onnx runtime
_sessions = {}
_session_lock = threading.Lock()
_provider_used = {}


def _ort():
    try:
        import onnxruntime as ort
        return ort
    except Exception as e:
        raise AiError(f'ONNX Runtime is not available: {e}')


def available_providers():
    try:
        return _ort().get_available_providers()
    except AiError:
        return []


def _make_session(model_id, device, dml_index):
    ort = _ort()
    options = ort.SessionOptions()
    options.log_severity_level = 3
    use_dml = device != 'cpu' and 'DmlExecutionProvider' in ort.get_available_providers()
    if use_dml:
        options.enable_mem_pattern = False  # required by DirectML
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            session = ort.InferenceSession(str(model_path(model_id)), options,
                                           providers=[('DmlExecutionProvider', {'device_id': int(dml_index or 0)}), 'CPUExecutionProvider'])
            if 'DmlExecutionProvider' in session.get_providers():
                return session, 'DirectML GPU %d' % int(dml_index or 0)
        except Exception:
            pass
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(model_path(model_id)), options, providers=['CPUExecutionProvider']), 'CPU'


def get_session(model_id):
    if not is_installed(model_id):
        raise AiError(f"{MODELS[model_id]['name']} is not installed. Open AI settings and choose Install.")
    with _session_lock:
        if model_id not in _sessions:
            s = load_settings()
            # LaMa's FFT layers are not supported by DirectML; it runs fine on the CPU (a few seconds per region).
            device = 'cpu' if MODELS[model_id].get('cpu_only') else s['device']
            _sessions[model_id] = _make_session(model_id, device, s['dmlDevice'])
            _provider_used[model_id] = _sessions[model_id][1]
        return _sessions[model_id][0]


def calibrate(job=None):
    """Time one 256x256 tile on every DirectML adapter and the CPU; remember the fastest.
    Matters on PCs with an integrated or secondary GPU, where adapter 0 is not the fast one."""
    ort = _ort()
    model_id = 'denoise' if is_installed('denoise') else next((m for m in MODELS if is_installed(m) and m != 'inpaint'), None)
    results = []
    if model_id and 'DmlExecutionProvider' in ort.get_available_providers():
        probe = np.random.default_rng(1).random((1, 3, 256, 256), dtype=np.float32)
        for index in range(4):
            try:
                session, provider = _make_session(model_id, 'auto', index)
                if not provider.startswith('DirectML'):
                    break
                name = session.get_inputs()[0].name
                session.run(None, {name: probe})  # warm-up/compile
                t = time.time()
                for _i in range(3):
                    session.run(None, {name: probe})
                results.append({'device': 'dml', 'index': index, 'ms': round((time.time() - t) / 3 * 1000, 1)})
            except Exception:
                break
    if model_id:
        try:
            session, _ = _make_session(model_id, 'cpu', 0)
            probe = np.random.default_rng(1).random((1, 3, 256, 256), dtype=np.float32)
            name = session.get_inputs()[0].name
            session.run(None, {name: probe})
            t = time.time()
            session.run(None, {name: probe})
            results.append({'device': 'cpu', 'index': 0, 'ms': round((time.time() - t) * 1000, 1)})
        except Exception:
            pass
    gpu = [r for r in results if r['device'] == 'dml']
    best = min(gpu, key=lambda r: r['ms']) if gpu else None
    save_settings(dmlDevice=best['index'] if best else None, calibration=results)
    return results


# ------------------------------------------------------------------ tiled super-resolution
def _tiles(h, w):
    for y in range(0, h, TILE):
        for x in range(0, w, TILE):
            yield y, x, min(TILE, h - y), min(TILE, w - x)


def _run_tile(session, name, img, y, x, th, tw):
    h, w = img.shape[:2]
    y0, x0 = y - PAD, x - PAD
    size = TILE + 2 * PAD
    top, left = max(0, -y0), max(0, -x0)
    sy0, sx0 = max(0, y0), max(0, x0)
    sy1, sx1 = min(h, y0 + size), min(w, x0 + size)
    patch = img[sy0:sy1, sx0:sx1]
    patch = cv2.copyMakeBorder(patch, top, size - top - patch.shape[0], left, size - left - patch.shape[1], cv2.BORDER_REFLECT_101)
    if patch.shape[0] != size or patch.shape[1] != size:  # tiny image: reflect cannot reach; fall back to replicate
        patch = cv2.resize(patch, (size, size))
    blob = np.ascontiguousarray(patch.transpose(2, 0, 1)[None], np.float32)
    out = session.run(None, {name: blob})[0][0].transpose(1, 2, 0)
    core = out[PAD * 4:PAD * 4 + th * 4, PAD * 4:PAD * 4 + tw * 4]
    return np.clip(core, 0.0, 1.0)


def super_resolve(img, model_id, out_scale, blend, job):
    """img: float32 sRGB [0,1] HxWx3. Returns float32 image scaled by out_scale (1, 2 or 4).
    out_scale 1 with blend<1 mixes the neural result with the original (strength control)."""
    session = get_session(model_id)
    name = session.get_inputs()[0].name
    h, w = img.shape[:2]
    oh, ow = round(h * out_scale), round(w * out_scale)
    if oh * ow > MAX_OUTPUT_MP * 1_000_000:
        raise AiError(f'The result would be {oh * ow / 1e6:.0f} megapixels (limit {MAX_OUTPUT_MP}). Use a smaller scale.')
    out = np.empty((oh, ow, 3), np.float32 if out_scale <= 1 else np.uint16)
    tiles = list(_tiles(h, w))
    for i, (y, x, th, tw) in enumerate(tiles):
        if job.cancel.is_set():
            raise AiError('Cancelled')
        core = _run_tile(session, name, img, y, x, th, tw)
        ty0, tx0 = round(y * out_scale), round(x * out_scale)
        ty1, tx1 = round((y + th) * out_scale), round((x + tw) * out_scale)
        core = cv2.resize(core, (tx1 - tx0, ty1 - ty0), interpolation=cv2.INTER_AREA if out_scale < 4 else cv2.INTER_LINEAR)
        if out_scale <= 1:
            base = img[y:y + th, x:x + tw]
            core = base + (core - base) * blend
            out[y:y + th, x:x + tw] = core
        else:
            out[ty0:ty1, tx0:tx1] = (np.clip(core, 0, 1) * 65535 + 0.5).astype(np.uint16)
        job.progress = (i + 1) / len(tiles)
        job.message = f'Tile {i + 1} of {len(tiles)}'
    return out


TEXTURE_STRIP = 512


def _luma(a):
    return a @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def restore_texture(out, src, amount, job):
    """GAN upscalers flatten skin and cloth into a painted look. Two standard remedies, both applied in place,
    in strips (so a 100 MP result stays within memory):
    1. texture transfer - where the neural result has less mid-frequency energy than the (Lanczos-resampled)
       source, the missing source band is added back; edges are untouched because only lost energy is restored;
    2. matched grain - fine, luminance-only grain at the source's own noise level, strongest in smooth areas
       (skin, sky, cloth) and midtones and absent at strong edges, which is what makes pores and weave read
       as real instead of airbrushed."""
    if amount <= 0:
        return out
    sh, sw = src.shape[:2]
    oh, ow = out.shape[:2]
    s = ow / sw
    ys = _luma(src)[::3, ::3]
    hp = ys - cv2.GaussianBlur(ys, (0, 0), 1.0)
    sigma_n = float(np.clip(1.5 * np.percentile(np.abs(hp), 35), 0.010, 0.03))   # source noise level
    s1, s2 = max(0.8, 0.5 * s), max(2.5, 2.0 * s)
    halo = int(6 * s2) // 2 + 2
    is_int = out.dtype == np.uint16
    rng = np.random.default_rng(20240607)
    total = (oh + TEXTURE_STRIP - 1) // TEXTURE_STRIP
    for n, y0 in enumerate(range(0, oh, TEXTURE_STRIP)):
        if job.cancel.is_set():
            raise AiError('Cancelled')
        y1 = min(oh, y0 + TEXTURE_STRIP)
        a0, a1 = max(0, y0 - halo), min(oh, y1 + halo)
        o = out[a0:a1].astype(np.float32) / 65535.0 if is_int else out[a0:a1].copy()
        c0 = max(0, int(a0 / s) - 3)
        c1 = min(sh, int(a1 / s) + 4)
        m = np.float32([[1 / s, 0, 0.5 / s - 0.5], [0, 1 / s, 0.5 / s - 0.5 - c0 + (a0 / s) * 0]])
        # destination row r (of the strip) corresponds to output row a0 + r
        m[1, 2] = (0.5 + a0) / s - 0.5 - c0
        low = cv2.warpAffine(src[c0:c1], m, (ow, a1 - a0), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REFLECT_101)
        yo, yl = _luma(o), _luma(low)
        band_o = cv2.GaussianBlur(yo, (0, 0), s1) - cv2.GaussianBlur(yo, (0, 0), s2)
        band_l = cv2.GaussianBlur(yl, (0, 0), s1) - cv2.GaussianBlur(yl, (0, 0), s2)
        eo = np.sqrt(np.maximum(cv2.GaussianBlur(band_o * band_o, (0, 0), s2), 0))
        el = np.sqrt(np.maximum(cv2.GaussianBlur(band_l * band_l, (0, 0), s2), 0))
        lost = np.clip(1.0 - eo / (el + 1e-4), 0.0, 1.0)            # fraction of source texture the network removed
        delta = (0.8 * amount) * lost * band_l
        # grain: fine + medium scale, normalised to unit variance
        g = np.zeros_like(yo)
        for sig, wgt in ((0.6, 0.55), (0.45 * s + 0.4, 0.85)):
            nz = cv2.GaussianBlur(rng.standard_normal(yo.shape, dtype=np.float32), (0, 0), sig)
            g += wgt * nz / (float(nz.std()) + 1e-6)
        edge = cv2.GaussianBlur(np.abs(yo - cv2.GaussianBlur(yo, (0, 0), s2)), (0, 0), s2)
        smooth = np.clip(1.0 - edge / 0.04, 0.0, 1.0)
        yd = np.minimum(yo * 1.6, 1.0)   # the stored base is un-exposed; weight by roughly how it displays
        tone = np.clip(4.0 * yd * (1.0 - yd), 0.4, 1.0)
        delta += (1.0 * amount * sigma_n) * g * (0.5 + 0.5 * smooth) * tone
        r0, r1 = y0 - a0, y1 - a0
        o = np.clip(o[r0:r1] + delta[r0:r1, :, None], 0.0, 1.0)
        out[y0:y1] = (o * 65535.0 + 0.5).astype(np.uint16) if is_int else o
        job.progress = (n + 1) / total
        job.message = 'Restoring natural texture…'
    return out


DEBLUR_TILE, DEBLUR_PAD = 384, 32   # NAFNet needs >= ~384 px inputs (smaller tiles give garbage)


def deblur(img, strength, job):
    """img float32 sRGB [0,1]; same-size output blended with the original by `strength`."""
    session = get_session('deblur')
    name = session.get_inputs()[0].name
    h, w = img.shape[:2]
    size = DEBLUR_TILE + 2 * DEBLUR_PAD
    padded = cv2.copyMakeBorder(img, DEBLUR_PAD, size, DEBLUR_PAD, size, cv2.BORDER_REFLECT_101)
    out = np.empty_like(img)
    tiles = [(y, x) for y in range(0, h, DEBLUR_TILE) for x in range(0, w, DEBLUR_TILE)]
    for i, (y, x) in enumerate(tiles):
        if job.cancel.is_set():
            raise AiError('Cancelled')
        th, tw = min(DEBLUR_TILE, h - y), min(DEBLUR_TILE, w - x)
        patch = padded[y:y + size, x:x + size]
        res = session.run(None, {name: np.ascontiguousarray(patch.transpose(2, 0, 1)[None], np.float32)})[0][0].transpose(1, 2, 0)
        core = np.clip(res[DEBLUR_PAD:DEBLUR_PAD + th, DEBLUR_PAD:DEBLUR_PAD + tw], 0.0, 1.0)
        base = img[y:y + th, x:x + tw]
        out[y:y + th, x:x + tw] = base + (core - base) * strength
        job.progress = (i + 1) / len(tiles)
        job.message = f'Tile {i + 1} of {len(tiles)}'
    return out


def _box(a, r):
    return cv2.boxFilter(a, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT_101)


def dehaze(img, strength, job):
    """The stored base layer is un-exposed linear data (it looks dark), but PGL-Net was trained on normally
    exposed photos, so the haze estimate is made on the image as the editor displays it. The correction is
    then fitted as a per-pixel linear map (guided-filter regression, gain never below 1 so contrast can only
    increase), applied to the full-size display image and carried back to the base layer as a linear ratio,
    which keeps full-resolution detail and highlight headroom."""
    import engine
    session = get_session('dehaze')
    inp = session.get_inputs()[0]
    dtype = np.float16 if 'float16' in inp.type else np.float32
    gain = 2.0 ** engine.BASELINE_EV
    lin = engine.srgb_decode(img)
    disp = engine.srgb_encode(np.minimum(lin * gain, 1.0))
    h, w = disp.shape[:2]
    s = 512 / max(h, w)
    small = cv2.resize(disp, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    padded = cv2.copyMakeBorder(small, 0, 512 - sh, 0, 512 - sw, cv2.BORDER_REFLECT_101)
    job.message = 'Estimating haze…'
    out = session.run(None, {inp.name: np.ascontiguousarray(padded.transpose(2, 0, 1)[None]).astype(dtype)})[0][0]
    clean = np.clip(out.astype(np.float32).transpose(1, 2, 0)[:sh, :sw], 0.0, 1.0)
    job.progress = 0.5
    # Per-channel guided-filter regression clean ~ a * hazy + b over a window of ~4% of the frame.
    r = max(4, int(max(sh, sw) * 0.04))
    a = np.empty_like(small)
    b = np.empty_like(small)
    for c in range(3):
        g, t = small[..., c], clean[..., c]
        mg, mt = _box(g, r), _box(t, r)
        var = _box(g * g, r) - mg * mg
        cov = _box(g * t, r) - mg * mt
        ac = cov / (var + 4e-4)
        a_s, b_s, mg_s = _box(ac, r), _box(mt - ac * mg, r), _box(mg, r)
        a_c = np.maximum(a_s, 1.0)                 # haze removal may add contrast, never remove it
        a[..., c] = a_c
        b[..., c] = b_s + (a_s - a_c) * mg_s         # keep the local mean mapping after clamping
    a_full = cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC)
    b_full = cv2.resize(b, (w, h), interpolation=cv2.INTER_CUBIC)
    fixed = np.clip(a_full * disp + b_full, 0.0, 1.0)
    ratio = np.clip(engine.srgb_decode(fixed) / np.maximum(engine.srgb_decode(disp), 1e-4), 0.25, 8.0)
    result = np.clip(engine.srgb_encode(lin * ratio), 0.0, 1.0)
    job.progress = 1.0
    return img + (result - img) * strength


def sharpen(img, strength, job):
    """AI restoration pass (Real-ESRGAN general, which resolves soft edges) followed by a
    halo-limited luminance unsharp mask, scaled to the image size."""
    restored = super_resolve(img, 'denoise', 1, 1.0, job)
    job.message = 'Sharpening…'
    luma = restored @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    sigma = max(0.8, max(luma.shape) / 3500)
    detail = luma - cv2.GaussianBlur(luma, (0, 0), sigma)
    detail = 0.06 * np.tanh(detail / 0.06)       # soft limit: no bright/dark halos on strong edges
    return np.clip(restored + (strength * 1.6) * detail[..., None], 0.0, 1.0)


# ------------------------------------------------------------------ LaMa inpainting
def inpaint(img, mask, job, grow=None):
    """img float32 sRGB [0,1] HxWx3; mask uint8 HxW (255 = remove). Returns (image, regions_filled)."""
    session = get_session('inpaint')
    in_img, in_mask = None, None
    for i in session.get_inputs():
        if len(i.shape) == 4 and i.shape[1] == 3:
            in_img = i.name
        elif len(i.shape) == 4 and i.shape[1] == 1:
            in_mask = i.name
    if not in_img or not in_mask:
        raise AiError('The inpainting model has an unexpected interface.')
    h, w = img.shape[:2]
    grow = grow if grow is not None else max(4, int(max(h, w) * 0.003))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    mask = cv2.dilate((mask > 127).astype(np.uint8) * 255, k)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    comps = [stats[i] for i in range(1, count) if stats[i][4] > 8]
    if not comps:
        raise AiError('Paint over the area you want removed first.')
    out = img.copy()
    for n, (cx, cy, bw, bh, _area) in enumerate(comps):
        if job.cancel.is_set():
            raise AiError('Cancelled')
        side = int(max(max(bw, bh) * 2.0, 384))
        side = min(side, min(h, w))
        x0 = int(min(max(cx + bw // 2 - side // 2, 0), w - side))
        y0 = int(min(max(cy + bh // 2 - side // 2, 0), h - side))
        region = out[y0:y0 + side, x0:x0 + side]
        m = (labels[y0:y0 + side, x0:x0 + side] > 0).astype(np.uint8)  # all masked pixels in the window
        interp_dn = cv2.INTER_AREA if side > 512 else cv2.INTER_CUBIC
        r512 = cv2.resize(region, (512, 512), interpolation=interp_dn)
        m512 = (cv2.resize(m, (512, 512), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
        result = session.run(None, {in_img: np.ascontiguousarray(r512.transpose(2, 0, 1)[None], np.float32),
                                    in_mask: m512[None, None]})[0][0].transpose(1, 2, 0)
        if result.max() > 2.0:  # model returns 0..255
            result = result / 255.0
        filled = cv2.resize(np.clip(result, 0, 1), (side, side), interpolation=cv2.INTER_CUBIC if side > 512 else cv2.INTER_AREA)
        feather = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.5, side * 0.004))[..., None]
        feather = np.maximum(feather, m[..., None].astype(np.float32) * 0.0)
        out[y0:y0 + side, x0:x0 + side] = region * (1 - feather) + filled * feather
        job.progress = (n + 1) / len(comps)
        job.message = f'Filled area {n + 1} of {len(comps)}'
    return out, len(comps)


# ------------------------------------------------------------------ status
def gpu_names():
    try:
        import subprocess
        out = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
                              '(Get-CimInstance Win32_VideoController).Name -join "|"'],
                             capture_output=True, text=True, timeout=15, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        return [n for n in out.stdout.strip().split('|') if n]
    except Exception:
        return []


_gpu_cache = []


# ------------------------------------------------------------------ AI enlarge backends
# AI enlarge is pluggable: a backend turns an sRGB image into a larger one, and everything around it (size limit,
# natural texture, new photo from a crop) is shared. Real-ESRGAN (ONNX) ships today. A local model served by Ollama
# (127.0.0.1:11434) can register here once it returns images; it then appears in the AI enlarge model menu.
ENLARGE_BACKENDS = {}


def register_enlarge_backend(name, label, run, available=lambda: True, note=''):
    """run(srgb, scale, max_edge, job) -> enlarged sRGB float32 in [0, 1]. scale is 2 or 4; max_edge is the
    long-edge limit in px (0 = none), so a backend can avoid computing pixels the limit will discard."""
    ENLARGE_BACKENDS[name] = {'label': label, 'run': run, 'available': available, 'note': note}


def _esrgan_enlarge(srgb, scale, max_edge, job):
    h, w = srgb.shape[:2]
    if max_edge and max_edge <= max(h, w):
        return super_resolve(srgb, 'enhance', 1, 1.0, job)  # no room to grow: enhance at 1x
    return super_resolve(srgb, 'enhance', min(scale, max_edge / max(h, w)) if max_edge else scale, 1.0, job)


register_enlarge_backend('realesrgan', 'Real-ESRGAN x4plus', _esrgan_enlarge, lambda: is_installed('enhance'),
                         'ONNX on the GPU (DirectML)')


def status():
    s = load_settings()
    providers = available_providers()
    if not _gpu_cache:
        _gpu_cache.extend(gpu_names())
    models = {}
    for model_id, spec in MODELS.items():
        models[model_id] = {k: spec[k] for k in ('title', 'name', 'license', 'about', 'bytes')}
        models[model_id]['installed'] = is_installed(model_id)
    active = None
    for model_id, (_s, provider) in list(_sessions.items()):
        active = provider
    return {'runtime': bool(providers), 'directml': 'DmlExecutionProvider' in providers, 'device': s['device'],
            'dmlDevice': s['dmlDevice'], 'calibration': s['calibration'], 'gpus': list(_gpu_cache), 'active': active,
            'models': models, 'folder': str(MODELS_DIR), 'ready': all(is_installed(m) for m in MODELS),
            'enlargeBackends': [{'name': k, 'label': b['label'], 'note': b['note'], 'available': bool(b['available']())}
                                for k, b in ENLARGE_BACKENDS.items()]}


# ------------------------------------------------------------------ applying a tool to a photo
def _mask_from_png(png_bytes, size_hw, crop):
    """Decode the painted mask (white/alpha = remove) and place it into a full-frame mask.
    `crop` is the (x, y, w, h) fraction of the base that the on-screen preview showed."""
    h, w = size_hw
    data = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if data is None:
        raise AiError('The painted area could not be read.')
    plane = data[..., 3] if data.ndim == 3 and data.shape[2] == 4 else (data if data.ndim == 2 else data[..., 0])
    cx, cy, cw, ch = crop if crop else (0.0, 0.0, 1.0, 1.0)
    x0, y0 = max(0, round(cx * w)), max(0, round(cy * h))
    x1, y1 = min(w, round((cx + cw) * w)), min(h, round((cy + ch) * h))
    if x1 - x0 < 1 or y1 - y0 < 1:
        raise AiError('Invalid crop for the painted area.')
    resized = cv2.resize(plane, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    full = np.zeros((h, w), np.uint8)
    full[y0:y1, x0:x1] = np.where(resized > 127, 255, 0).astype(np.uint8)
    return full


def apply_op(eng, photo_dir, original, op, params, mask_png, job):
    """Run one neural tool on a photo and store the result as its new base layer."""
    import engine
    photo_dir = Path(photo_dir)
    base = photo_dir / engine.AI_BASE
    job.message = 'Preparing image…'
    if base.is_file():
        srgb = engine.read_base_srgb(base)
    else:
        choice = json.loads((photo_dir / 'meta.json').read_text()).get('edit', {}).get('cameraProfile', 'auto')
        srgb = np.ascontiguousarray(engine.srgb_encode(eng.full_linear(original, choice)), np.float32)
    h, w = srgb.shape[:2]
    strength = min(100.0, max(0.0, float(params.get('strength', 70)))) / 100
    max_edge = int(params.get('maxEdge') or 0)  # 0 = no limit
    if op == 'denoise':
        out = super_resolve(srgb, 'denoise', 1, strength, job)
    elif op == 'detail':
        out = restore_texture(super_resolve(srgb, 'enhance', 1, strength, job), srgb, 0.5 * strength, job)
    elif op == 'deblur':
        out = deblur(srgb, strength, job)
    elif op == 'dehaze':
        out = dehaze(srgb, strength, job)
    elif op == 'sharpen':
        out = sharpen(srgb, strength, job)
    elif op == 'enlarge':
        scale = int(params.get('scale', 2))
        if scale not in (2, 4):
            raise AiError('Choose 2x or 4x.')
        backend = ENLARGE_BACKENDS.get(params.get('model') or 'realesrgan')
        if backend is None:
            raise AiError('Unknown AI enlarge model.')
        if not backend['available']():
            raise AiError(backend['label'] + ' is not set up yet.')
        out = restore_texture(backend['run'](srgb, scale, max_edge, job), srgb, strength, job)
    elif op == 'remove':
        if not mask_png:
            raise AiError('Paint over the area you want removed first.')
        mask = _mask_from_png(mask_png, (h, w), params.get('crop'))
        out, _n = inpaint(srgb, mask, job)
    else:
        raise AiError('Unknown AI tool.')
    if max_edge and max(out.shape[:2]) > max_edge:
        job.message = f'Reducing to {max_edge} px long edge…'
        s = max_edge / max(out.shape[:2])
        out = cv2.resize(out, (max(1, round(out.shape[1] * s)), max(1, round(out.shape[0] * s))), interpolation=cv2.INTER_AREA)
    job.message = 'Saving result…'
    new_w, new_h = engine.write_base(photo_dir, out)
    return {'op': op, 'width': new_w, 'height': new_h, 'originalWidth': w, 'originalHeight': h,
            'provider': next(iter(_provider_used.values()), 'CPU')}