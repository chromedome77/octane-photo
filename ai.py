"""Neural tools for Octane: detail enhance, AI denoise, AI enlarge, area removal and AI subject, sky and person masks.

Runs open ONNX models locally with ONNX Runtime (DirectML GPU, CPU fallback). Models are downloaded on
demand into %LOCALAPPDATA%\\Octane\\Models, pinned to an exact upstream revision and verified by SHA-256.
Nothing is uploaded; only the model files are downloaded, and only when the user asks.

On NVIDIA RTX GPUs, AI enlarge and the subject mask can optionally run through NVIDIA TensorRT for RTX: an ONNX
Runtime plugin downloaded on request from NVIDIA's own GitHub release into %LOCALAPPDATA%\\Octane\\Runtimes. It loads
into the same ONNX Runtime as DirectML, which stays the default and the fallback.

(Ollama serves language/vision-to-text models and cannot output images, so it is not used here.)
"""
import functools
import hashlib
import json
import math
import os
import queue
import threading
import shutil
import time
import urllib.request
import uuid
import zipfile
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HOME = Path(os.environ.get('OCTANE_HOME') or Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local')) / 'Octane')
MODELS_DIR = HOME / 'Models'
RUNTIMES_DIR = HOME / 'Runtimes'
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
        fp16=True, level_lock=True, about='Restores and adds believable fine detail; also used to enlarge 2x or 4x.'),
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
    # Optional models are not part of "set up everything"; each has its own Install button.
    # 4xNomos2_hq_dat2 by Philip Hofmann (github.com/Phhofm/models), CC BY 4.0; Octane converts it to FP16 on this PC.
    # The release asset is pinned by size and SHA-256 (the hash OpenModelDB lists for it).
    # display_input: the model sees each tile at display exposure (see DISPLAY_KNEE).
    # level_lock: the result keeps each tile's own local levels; the model adds only fine detail (see LEVEL_SIGMA).
    'faithful': dict(
        title='AI enlarge · faithful', name='4xNomos2_hq_dat2 by Philip Hofmann', file='4xNomos2_hq_dat2_fp32.onnx',
        url='https://github.com/Phhofm/models/releases/download/4xNomos2_hq_dat2/4xNomos2_hq_dat2_fp32.onnx',
        bytes=52855546, sha256='f5b0b05f767ebc4b85431df6743f52995824eb3f965a8b9b97d94e5b896df5ca', license='CC BY 4.0',
        fp16=True, optional=True, display_input=True,
        about='Optional. Enlarges 2x or 4x while keeping the photo\'s own skin, hair and fabric detail instead of '
              'painting new detail. Several times slower than Real-ESRGAN. Downloaded from the author\'s GitHub '
              'release.'),
    # Finds faces for AI enlarge's face texture (add_face_texture). OpenCV runs it (cv2.FaceDetectorYN), not ONNX
    # Runtime; it installs by itself the first time AI enlarge adds face texture.
    'face': dict(
        title='AI enlarge · face finder', name='YuNet (OpenCV Zoo, 2023mar)', file='face_detection_yunet_2023mar.onnx',
        url='https://huggingface.co/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx',
        bytes=232589, sha256='8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4', license='MIT',
        optional=True,
        about='Optional. Finds faces so AI enlarge can add pores and lashes sized to each face. Installed by itself '
              'the first time AI enlarge adds face texture.'),
    # AI masks (segment()): each is downloaded the first time that kind of mask is made. mask_input: the square
    # input size; logits: the output needs a sigmoid (U2-Net models output probabilities). dml_fusion=False: DirectML
    # runs the graph node by node (see _make_session); idle_release: its DirectML session closes after that many
    # seconds without an AI task (see release_idle_sessions); rtx: runs in FP32 on NVIDIA TensorRT for RTX when
    # installed.
    'maskSubject': dict(
        title='AI mask · subject', name='BiRefNet lite', file='birefnet_lite.onnx',
        url='https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/de15b22ba131738a16dff04aab8bdf8dc32e3ac1/onnx/model.onnx',
        bytes=224005088, sha256='5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333', license='MIT',
        optional=True, mask_input=1024, logits=True, dml_fusion=False, idle_release=60, rtx=True,
        about='Optional. Selects the main subject for Masks > Subject (salient object segmentation).'),
    'maskSky': dict(
        title='AI mask · sky', name='Sky segmentation (U2-Net, xiongzhu666)', file='skyseg.onnx',
        url='https://huggingface.co/JianyuanWang/skyseg/resolve/3ba8c6df1d9ba9ff26f637c7ba9568ac11a9aa7f/skyseg.onnx',
        bytes=175997079, sha256='ab9c34c64c3d821220a2886a4a06da4642ffa14d5b30e8d5339056a089aa1d39', license='MIT',
        optional=True, mask_input=320,
        about='Optional. Selects the sky for Masks > Sky.'),
    'maskPerson': dict(
        title='AI mask · people', name='U2-Net human segmentation', file='u2net_human_seg.onnx',
        url='https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_human_seg.onnx',
        bytes=175997641, sha256='01eb6a29a5c4d8edb30b56adad9bb3a2a0535338e480724a213e0acfd2d1c73c', license='Apache-2.0',
        optional=True, mask_input=320,
        about='Optional. Selects people for Masks > Person. Downloaded from the rembg project\'s GitHub release.'),
}
STANDARD_MODELS = [m for m in MODELS if not MODELS[m].get('optional')]   # what "set up everything" installs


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
        self.base_ev = 0.0   # exposure the editor adds to the base layer (RAW originals: engine.BASELINE_EV)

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
            if kind != 'mask':
                release_idle_sessions()  # e.g. AI enlarge gets the video memory a subject mask's session holds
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
            _arm_idle_release()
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
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    _download(MODELS[model_id], model_path(model_id), job)


def _download(spec, final, job):
    """Stream one pinned file to disk (.part -> verify size + SHA-256 -> atomic rename)."""
    part = final.with_suffix('.part')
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
    for model_id in todo:  # compile for TensorRT now, so the first mask starts quickly
        if MODELS[model_id].get('rtx') and is_runtime_installed('tensorrt'):
            _prepare_rtx(model_id, job)
    job.message = 'Detecting the fastest processor…'
    calibrate(job)
    return status()


def remove_model(model_id):
    model_path(model_id).unlink(missing_ok=True)
    stem = Path(MODELS[model_id]['file']).stem
    for derived in [*MODELS_DIR.glob(stem + '.*.fp16v*.onnx'),  # FP16 copy, and its compiled TensorRT engine
                    *(p for r in RUNTIMES for p in (runtime_dir(r) / 'cache').glob(stem + '.*.ctx.onnx'))]:
        try:
            derived.unlink(missing_ok=True)
        except OSError:
            pass  # an engine still loaded this session; the next compile replaces it


# ------------------------------------------------------------------ FP16 weights
# The GPU runs the enlarge model about 1.5x (DirectML) to 3x (TensorRT) faster with half-precision weights, and the
# result is visually identical (~60 dB PSNR against FP32). The FP16 copy is made here from the verified FP32 download,
# so there is no extra download and no third-party conversion to trust. The `onnx` package normally does this, but
# Octane only ships protobuf (an ONNX Runtime dependency): the few ONNX schema fields the conversion edits are declared
# below, and every other field is carried through untouched as an unknown field.
FP16_VERSION = 1
_FLOAT, _FLOAT16, _ATTR_INT = 1, 10, 2
_onnx_classes = []


def _onnx_model_class():
    if not _onnx_classes:
        from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
        F = descriptor_pb2.FieldDescriptorProto
        proto = descriptor_pb2.FileDescriptorProto(name='octane_onnx_subset.proto', package='octane_onnx', syntax='proto2')
        for name, fields in (
                ('Tensor', [('dims', 1, 'r', F.TYPE_INT64), ('data_type', 2, 'o', F.TYPE_INT32), ('float_data', 4, 'r', F.TYPE_FLOAT),
                            ('name', 8, 'o', F.TYPE_STRING), ('raw_data', 9, 'o', F.TYPE_BYTES), ('data_location', 14, 'o', F.TYPE_INT32)]),
                ('Attribute', [('name', 1, 'o', F.TYPE_STRING), ('i', 3, 'o', F.TYPE_INT64), ('t', 5, 'o', 'Tensor'), ('type', 20, 'o', F.TYPE_INT32)]),
                ('Node', [('input', 1, 'r', F.TYPE_STRING), ('output', 2, 'r', F.TYPE_STRING), ('name', 3, 'o', F.TYPE_STRING),
                          ('op_type', 4, 'o', F.TYPE_STRING), ('attribute', 5, 'r', 'Attribute')]),
                ('ValueInfo', [('name', 1, 'o', F.TYPE_STRING)]),
                ('Graph', [('node', 1, 'r', 'Node'), ('initializer', 5, 'r', 'Tensor'), ('input', 11, 'r', 'ValueInfo'),
                           ('output', 12, 'r', 'ValueInfo'), ('value_info', 13, 'r', 'ValueInfo')]),
                ('Model', [('graph', 7, 'o', 'Graph')])):
            message = proto.message_type.add(name=name)
            for fname, number, label, ftype in fields:
                field = message.field.add(name=fname, number=number, label=F.LABEL_REPEATED if label == 'r' else F.LABEL_OPTIONAL)
                if isinstance(ftype, str):
                    field.type, field.type_name = F.TYPE_MESSAGE, '.octane_onnx.' + ftype
                else:
                    field.type = ftype
                if fname == 'float_data':
                    field.options.packed = True
        pool = descriptor_pool.DescriptorPool()
        pool.Add(proto)
        _onnx_classes.append(message_factory.GetMessageClass(pool.FindMessageTypeByName('octane_onnx.Model')))
    return _onnx_classes[0]


def _half(tensor):
    if tensor.data_type != _FLOAT:
        return 0
    if tensor.data_location == 1 or not (tensor.raw_data or len(tensor.float_data)):
        raise ValueError('external or empty float tensor')
    data = np.frombuffer(tensor.raw_data, '<f4') if tensor.raw_data else np.array(tensor.float_data, np.float32)
    tensor.raw_data = data.astype('<f2').tobytes()
    del tensor.float_data[:]
    tensor.data_type = _FLOAT16
    return 1


def convert_fp16(src, dst):
    """Write an FP16 copy of a single-input, single-output ONNX model. Float32 inputs and outputs are kept (a Cast at
    each end), and so are Resize's roi/scales, which ONNX requires to be float32. Graphs exported with shape arithmetic
    (the DAT transformer behind AI enlarge · faithful) also hold float ConstantOfShape fills and Casts to float: those
    become float16, and Casts to integer or bool types are left alone."""
    model = _onnx_model_class()()
    model.ParseFromString(Path(src).read_bytes())
    g = model.graph
    if len(g.input) != 1 or len(g.output) != 1 or len(g.value_info):
        raise ValueError('unexpected model interface')
    for n in g.node:
        if n.op_type in ('CastLike', 'If', 'Loop', 'Scan') or any(a.name in ('value_float', 'value_floats') for a in n.attribute):
            raise ValueError('unsupported node ' + n.op_type)
    keep32 = {n.input[i] for n in g.node if n.op_type == 'Resize' for i in (1, 2) if i < len(n.input)}
    for t in g.initializer:
        if t.name not in keep32:
            _half(t)
    for n in g.node:
        if n.output[0] in keep32:
            continue
        if n.op_type in ('Constant', 'ConstantOfShape'):
            for a in n.attribute:
                if a.name == 'value' and a.HasField('t'):
                    _half(a.t)
        elif n.op_type == 'Cast':
            for a in n.attribute:
                if a.name == 'to' and a.i == _FLOAT:
                    a.i = _FLOAT16
    x, y = g.input[0].name, g.output[0].name
    for n in g.node:
        n.input[:] = [{x: x + '_fp16', y: y + '_fp16'}.get(v, v) for v in n.input]
        n.output[:] = [y + '_fp16' if v == y else v for v in n.output]
    nodes = list(g.node)
    del g.node[:]
    g.node.add(name='octane_fp16_in', op_type='Cast', input=[x], output=[x + '_fp16']).attribute.add(name='to', type=_ATTR_INT, i=_FLOAT16)
    g.node.extend(nodes)
    g.node.add(name='octane_fp16_out', op_type='Cast', input=[y + '_fp16'], output=[y]).attribute.add(name='to', type=_ATTR_INT, i=_FLOAT)
    Path(dst).write_bytes(model.SerializeToString())


def onnx_input_name(path):
    model = _onnx_model_class()()
    model.ParseFromString(Path(path).read_bytes())
    return model.graph.input[0].name


def fp16_model_path(model_id):
    spec = MODELS[model_id]
    return MODELS_DIR / f"{Path(spec['file']).stem}.{spec['sha256'][:12]}.fp16v{FP16_VERSION}.onnx"


def ensure_fp16(model_id):
    """The FP16 copy of an installed model, converted on first use (about a second)."""
    path = fp16_model_path(model_id)
    if not path.is_file():
        tmp = path.with_suffix('.tmp')
        try:
            convert_fp16(model_path(model_id), tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return path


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
        if MODELS[model_id].get('dml_fusion') is False:
            # DirectML compiles a model into fused partitions by default. BiRefNet's export (16,400 nodes, most of them
            # shape arithmetic, plus a deformable-convolution decoder) ran as slowly that way as on the CPU: 3.95 s
            # against 3.9 s per mask on an RTX 5080, and 0.4-2.8 s from run to run once its graph was pre-folded.
            # Node by node it takes 0.16 s, steadily, with the same result (within 0.03/255).
            options.add_session_config_entry('ep.dml.disable_graph_fusion', '1')
        # FP16 weights where the model allows it (faster on the GPU); FP32 if that fails for any reason.
        for path, tag in ([(lambda: ensure_fp16(model_id), ' · FP16')] if MODELS[model_id].get('fp16') else []) + [(lambda: model_path(model_id), '')]:
            try:
                session = ort.InferenceSession(str(path()), options,
                                               providers=[('DmlExecutionProvider', {'device_id': int(dml_index or 0)}), 'CPUExecutionProvider'])
                if 'DmlExecutionProvider' in session.get_providers():
                    return session, 'DirectML GPU %d%s' % (int(dml_index or 0), tag)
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


# DirectML pools every buffer a session allocates until the session closes, and a buffer freed during a run is reused
# only once the GPU has finished with it. BiRefNet's pool reaches about 10 GB at 1024 px (with pooling off it peaks at
# 16 GB and runs 25-60x slower; ONNX Runtime's arena shrinkage cannot reach the pool), so a model with idle_release
# closes its DirectML session that many seconds after the last AI task, and when a task other than a mask starts.
# Closing takes about 0.25 s; reopening costs the next mask about 3.7 s.
_release_timer = [None]


def _releasable():
    """Model ids of the open DirectML sessions with idle_release (callers hold _session_lock)."""
    return [m for m, (_s, provider) in _sessions.items()
            if MODELS.get(m, {}).get('idle_release') and provider.startswith('DirectML')]


def release_idle_sessions():
    """Close the DirectML sessions of models with idle_release. Callers hold _busy, so no task is using them."""
    with _session_lock:
        for model_id in _releasable():
            _sessions.pop(model_id)


def _release_when_idle():
    if _busy.acquire(blocking=False):  # else a task is running, and it restarts the countdown when it ends
        try:
            release_idle_sessions()
        finally:
            _busy.release()


def _arm_idle_release():
    """Restart the countdown when an AI task ends (callers hold _busy)."""
    if _release_timer[0]:
        _release_timer[0].cancel()
    with _session_lock:
        delays = [MODELS[m]['idle_release'] for m in _releasable()]
    _release_timer[0] = None
    if delays:
        _release_timer[0] = threading.Timer(min(delays), _release_when_idle)
        _release_timer[0].daemon = True
        _release_timer[0].start()


def calibrate(job=None):
    """Time one 256x256 tile on every DirectML adapter and the CPU; remember the fastest.
    Matters on PCs with an integrated or secondary GPU, where adapter 0 is not the fast one."""
    ort = _ort()
    model_id = 'denoise' if is_installed('denoise') else next(
        (m for m in MODELS if is_installed(m) and m != 'inpaint' and not MODELS[m].get('optional')), None)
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


# ------------------------------------------------------------------ model input exposure
# A RAW photo's base layer is the un-exposed render: engine.BASELINE_EV darker than the editor shows it (job.base_ev),
# with highlight headroom up to sensor white (1.0). A model flagged display_input sees each tile at display exposure
# instead. Linear light is multiplied by 2^base_ev, kept as it is up to DISPLAY_KNEE, and above it rolled into a
# logarithmic shoulder, knee + m ln(1 + (v - knee) / m), with m chosen so sensor white lands exactly on 1.0. The
# headroom is folded in rather than clipped, and the model's output is mapped back exactly. A JPEG's base is already
# display-referred (base_ev 0) and goes in unchanged.
# Measured on A7C portrait crops, including sunlit skin and white lace: Nomos2's result gained 0.7-1.7 dB PSNR at 2x
# and 1.0-1.3 dB at 4x (before natural texture), and highlight levels stayed within 1% of the dark base. Real-ESRGAN x4plus and general-x4v3 gained
# too, but their highlights above display white came back 2-20% brighter, so those models keep the base as it is.
# A knee higher up compresses the top harder: highlights and 2x tile seams got worse.
DISPLAY_KNEE = 0.2


@functools.lru_cache(maxsize=None)
def _display_luts(ev):
    """(to_model, from_model) for a base that needs +ev (> 0): float32 tables indexed by a 16-bit sRGB code."""
    import engine
    g, k = 2.0 ** ev, DISPLAY_KNEE
    lo, hi = 1e-6, 1e3   # k + m ln(1 + (g - k) / m) grows with m: bisect for the m that maps white to 1
    for _ in range(100):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if k + m * math.log1p((g - k) / m) < 1.0 else (lo, m)
    lin = engine.srgb_decode(np.arange(65536) / 65535.0).astype(np.float64)
    v = lin * g
    to_model = engine.srgb_encode(np.where(v <= k, v, k + m * np.log1p(np.maximum(v - k, 0.0) / m)))
    from_model = engine.srgb_encode(np.where(lin <= k, lin, k + m * np.expm1(np.maximum(lin - k, 0.0) / m)) / g)
    return to_model, from_model


def _lookup(lut, img):
    return lut.take((np.clip(img, 0.0, 1.0) * 65535 + 0.5).astype(np.uint16))


# ------------------------------------------------------------------ level lock
# Real-ESRGAN x4plus sharpens and invents fine detail, but it also moves local tone and colour. A model flagged
# level_lock keeps the photo's own local levels. After the model, the input tile blurred by LEVEL_SIGMA input pixels,
# minus the model's result area-downsized to the input scale and blurred alike, is added to the result. Detail finer
# than that is the model's, and everything coarser stays the photo's.
# The difference is taken in sRGB code values, the space the model works in. Taken in linear light, the correction
# beside a bright edge is as large as the bright side, and it crushed the dark side into a halo.
# Measured on A7C portrait crops, including sunlit skin and white lace: PSNR rose 1.9-2.9 dB at the UI defaults, colour
# error fell from 0.9-2.7 dE to 0.1-1.1, and the faint seams between tiles went away. A smaller sigma scored higher on
# clean crops but copied the input's colour noise back into noisy ones.
LEVEL_SIGMA = 2.0


def _level_offset(patch, out):
    """The level lock's correction for one model tile, at the input scale (patch: the model's input, out: its result)."""
    n = patch.shape[0]
    low = cv2.resize(out, (n, n), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(patch, (0, 0), LEVEL_SIGMA) - cv2.GaussianBlur(low, (0, 0), LEVEL_SIGMA)


def _level_map(level, oh, ow, th, tw):
    """The offset (patch coordinates, input scale) sampled at the pixels of a th x tw tile core resized to oh x ow."""
    sy, sx = oh / th, ow / tw
    m = np.float32([[1 / sx, 0, PAD + 0.5 / sx - 0.5], [0, 1 / sy, PAD + 0.5 / sy - 0.5]])
    return cv2.warpAffine(level, m, (ow, oh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


# ------------------------------------------------------------------ tiled super-resolution
def _tiles(h, w):
    for y in range(0, h, TILE):
        for x in range(0, w, TILE):
            yield y, x, min(TILE, h - y), min(TILE, w - x)


def _run_tile(session, name, img, y, x, th, tw, to_model=None, lock=False):
    """The model's result for one tile core, clipped to [0, 1]. With lock, the whole result tile and the model's input
    instead: the level lock is worked out on the calling thread while the next tile runs."""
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
    if to_model is not None:
        patch = _lookup(to_model, patch)
    blob = np.ascontiguousarray(patch.transpose(2, 0, 1)[None], np.float32)
    out = session.run(None, {name: blob})[0][0].transpose(1, 2, 0)
    if lock:
        return out, patch
    core = out[PAD * 4:PAD * 4 + th * 4, PAD * 4:PAD * 4 + tw * 4]
    return np.clip(core, 0.0, 1.0)


def super_resolve(img, model_id, out_scale, blend, job, engine=None):
    """img: float32 sRGB [0,1] HxWx3. Returns float32 image scaled by out_scale (1, 2 or 4).
    out_scale 1 with blend<1 mixes the neural result with the original (strength control).
    engine: an open (session, label) to use instead of the model's DirectML/CPU session (e.g. TensorRT).
    The next tile runs on a worker thread while this one is resized and stored, hiding the CPU work behind the GPU.
    For a display_input model and a base that needs job.base_ev, the tiles go in at display exposure and each result
    is mapped back here, also while the next tile runs. For a level_lock model, each tile's level offset is added here."""
    session, job.provider = engine or (get_session(model_id), _provider_used.get(model_id, 'CPU'))
    name = session.get_inputs()[0].name
    display = MODELS[model_id].get('display_input') and job.base_ev > 0
    to_model, from_model = _display_luts(job.base_ev) if display else (None, None)
    lock = bool(MODELS[model_id].get('level_lock'))
    h, w = img.shape[:2]
    oh, ow = round(h * out_scale), round(w * out_scale)
    if oh * ow > MAX_OUTPUT_MP * 1_000_000:
        raise AiError(f'The result would be {oh * ow / 1e6:.0f} megapixels (limit {MAX_OUTPUT_MP}). Use a smaller scale.')
    out = np.empty((oh, ow, 3), np.float32 if out_scale <= 1 else np.uint16)
    tiles = list(_tiles(h, w))
    pool = ThreadPoolExecutor(1, thread_name_prefix='ai-tile')
    try:
        pending = pool.submit(_run_tile, session, name, img, *tiles[0], to_model, lock)
        for i, (y, x, th, tw) in enumerate(tiles):
            if job.cancel.is_set():
                raise AiError('Cancelled')
            core = pending.result()
            if i + 1 < len(tiles):
                pending = pool.submit(_run_tile, session, name, img, *tiles[i + 1], to_model, lock)
            # The steps below work in place on arrays this loop owns. At 4x on a fast GPU this thread is the bottleneck,
            # and fresh arrays, or OpenCV's copies of non-contiguous ones, cost more than the arithmetic.
            if lock:
                res, patch = core
                res = cv2.merge(tuple(res.transpose(2, 0, 1)))  # the model's planes, interleaved once for OpenCV
                np.clip(res, 0.0, 1.0, out=res)
                core, level = res[PAD * 4:PAD * 4 + th * 4, PAD * 4:PAD * 4 + tw * 4], _level_offset(patch, res)
            if from_model is not None:
                core = _lookup(from_model, core)
            ty0, tx0 = round(y * out_scale), round(x * out_scale)
            ty1, tx1 = round((y + th) * out_scale), round((x + tw) * out_scale)
            if core.shape[:2] != (ty1 - ty0, tx1 - tx0):  # at 4x it is the output tile already: resize would only copy
                core = cv2.resize(core, (tx1 - tx0, ty1 - ty0), interpolation=cv2.INTER_AREA if out_scale < 4 else cv2.INTER_LINEAR)
            if lock:
                core += _level_map(level, ty1 - ty0, tx1 - tx0, th, tw)
            if out_scale <= 1:
                if lock:
                    np.clip(core, 0.0, 1.0, out=core)
                base = img[y:y + th, x:x + tw]
                core = base + (core - base) * blend
                out[y:y + th, x:x + tw] = core
            else:
                np.clip(core, 0, 1, out=core)
                core *= 65535
                core += 0.5
                out[ty0:ty1, tx0:tx1] = core  # the cast truncates, as astype(np.uint16) does
            job.progress = (i + 1) / len(tiles)
            job.message = f'Tile {i + 1} of {len(tiles)}'
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return out


TEXTURE_STRIP = 512
TEXTURE_WORKERS = max(1, min(12, (os.cpu_count() or 2) - 1))
TEXTURE_MEMORY = 5 << 29   # 2.5 GiB for the strips in flight, each ~48 bytes per pixel (strip + halo)


def _luma(a):
    return a @ np.array([0.2126, 0.7152, 0.0722], np.float32)


HALO_MARGIN = 0.02   # how far an enlargement may pass the source's local range (sRGB 0-1, about 5 levels), softly
HALO_ROWS = 128      # output rows per strip of suppress_halos


def suppress_halos(out, src, job, margin=HALO_MARGIN):
    """GAN upscalers draw outlines the photo does not have: a dark line along a cheek, a bright ring around an eye,
    light rims on strands of hair. Each output pixel is held to the range of the 3 x 3 source pixels around it
    (bilinear on the output grid), and whatever passes it is squeezed into `margin` with a soft knee
    (margin * tanh(excess / margin)): detail inside the source's range stays, the overshoot goes. On a portrait
    enlarged 2x it took edge pixels more than 8 levels past that range from 5.4% to 0.1% and kept about 78% of the
    added detail. In place (uint16 or float32 out, float32 sRGB src), in strips on a thread pool."""
    sh, sw = src.shape[:2]
    oh, ow = out.shape[:2]
    s = ow / sw
    k = np.ones((3, 3), np.uint8)
    lo_src, hi_src = cv2.erode(src, k), cv2.dilate(src, k)
    is_int = out.dtype == np.uint16
    job.message = 'Removing halos…'

    def strip(y0):
        y1 = min(oh, y0 + HALO_ROWS)
        c0, c1 = max(0, int(y0 / s) - 2), min(sh, int(y1 / s) + 3)
        # output pixel centre (x + 0.5) / s - 0.5 in source pixels, as cv2.resize maps them
        m = np.float32([[1 / s, 0, 0.5 / s - 0.5], [0, 1 / s, (0.5 + y0) / s - 0.5 - c0]])
        lo = cv2.warpAffine(lo_src[c0:c1], m, (ow, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        hi = cv2.warpAffine(hi_src[c0:c1], m, (ow, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        o = out[y0:y1].astype(np.float32)
        if is_int:
            o /= 65535.0
        up = np.maximum(o - hi, 0.0)
        dn = np.maximum(lo - o, 0.0)
        o += margin * np.tanh(up / margin) - up + dn - margin * np.tanh(dn / margin)
        if is_int:
            np.clip(o, 0.0, 1.0, out=o)
            o *= 65535
            o += 0.5
        out[y0:y1] = o  # the cast truncates, as in super_resolve

    with ThreadPoolExecutor(min(6, TEXTURE_WORKERS)) as pool:
        list(pool.map(strip, range(0, oh, HALO_ROWS)))
    return out


def restore_texture(out, src, amount, job):
    """GAN upscalers flatten skin and cloth into a painted look. Two standard remedies, both applied in place,
    in strips (so a 100 MP result stays within memory):
    1. texture transfer - where the neural result has less mid-frequency energy than the (Lanczos-resampled)
       source, the missing source band is added back; edges are untouched because only lost energy is restored;
    2. matched grain - fine, luminance-only grain at the source's own noise level, strongest in smooth areas
       (skin, sky, cloth) and midtones and absent at strong edges, which is what makes pores and weave read
       as real instead of airbrushed.
    Strips run on a thread pool (OpenCV and NumPy release the GIL). Each strip reads its halo rows as they were
    before any strip was written, and the grain is drawn from one seeded generator in strip order, so the result
    does not depend on the number of threads or their timing."""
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

    def strip(y0, y1, above, below, noise):
        a0, a1 = y0 - len(above), y1 + len(below)
        o = np.concatenate((above, out[y0:y1], below), dtype=np.float32)
        if is_int:
            o /= 65535.0
        c0 = max(0, int(a0 / s) - 3)
        c1 = min(sh, int(a1 / s) + 4)
        # destination row r (of the strip) corresponds to output row a0 + r
        m = np.float32([[1 / s, 0, 0.5 / s - 0.5], [0, 1 / s, (0.5 + a0) / s - 0.5 - c0]])
        # The maths below works in place (out=, dst=): with several strips in flight, fresh 18 MB temporaries
        # cost more than the arithmetic. Each line keeps the evaluation order of the expression in its comment.
        yo = _luma(o)
        yl = _luma(cv2.warpAffine(src[c0:c1], m, (ow, a1 - a0), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REFLECT_101))
        wide = cv2.GaussianBlur(yo, (0, 0), s2)
        band_o = cv2.GaussianBlur(yo, (0, 0), s1)
        band_o -= wide                                              # band_o = blur(yo, s1) - blur(yo, s2)
        band_l = cv2.GaussianBlur(yl, (0, 0), s1)
        band_l -= cv2.GaussianBlur(yl, (0, 0), s2, dst=yl)
        del yl
        eo = cv2.GaussianBlur(np.multiply(band_o, band_o, out=band_o), (0, 0), s2, dst=band_o)
        np.sqrt(np.maximum(eo, 0, out=eo), out=eo)                  # eo = sqrt(max(blur(band_o²), 0)), el alike
        el = cv2.GaussianBlur(band_l * band_l, (0, 0), s2)
        np.sqrt(np.maximum(el, 0, out=el), out=el)
        el += 1e-4
        lost = np.divide(eo, el, out=eo)
        np.subtract(1.0, lost, out=lost)
        np.clip(lost, 0.0, 1.0, out=lost)                           # lost = clip(1 - eo / (el + 1e-4), 0, 1):
        del el                                                      # fraction of source texture the network removed
        delta = lost
        delta *= 0.8 * amount
        delta *= band_l                                             # delta = (0.8 amount) lost band_l
        del band_l
        # grain: fine + medium scale, normalised to unit variance
        g, noise = None, noise.result()
        for sig, wgt in ((0.6, 0.55), (0.45 * s + 0.4, 0.85)):
            nz = noise.pop(0)                                       # pop: freed once used
            cv2.GaussianBlur(nz, (0, 0), sig, dst=nz)
            d = float(nz.std()) + 1e-6
            nz *= wgt
            nz /= d                                                 # g += wgt nz / (std(nz) + 1e-6)
            g = nz if g is None else np.add(g, nz, out=g)
        del nz
        edge = np.abs(np.subtract(yo, wide, out=wide), out=wide)
        cv2.GaussianBlur(edge, (0, 0), s2, dst=edge)
        edge /= 0.04
        smooth = np.clip(np.subtract(1.0, edge, out=edge), 0.0, 1.0, out=edge)    # smooth = clip(1 - edge / 0.04, 0, 1)
        # the stored base is un-exposed; weight by roughly how it displays
        yd = np.minimum(np.multiply(yo, 1.6, out=yo), 1.0, out=yo)  # yd = min(yo 1.6, 1)
        tone = 4.0 * yd
        tone *= np.subtract(1.0, yd, out=yd)
        np.clip(tone, 0.4, 1.0, out=tone)                           # tone = clip(4 yd (1 - yd), 0.4, 1)
        g *= 1.0 * amount * sigma_n
        smooth *= 0.5
        smooth += 0.5
        g *= smooth
        g *= tone
        delta += g                                                  # delta += (amount sigma_n) g (0.5 + 0.5 smooth) tone
        core = o[y0 - a0:y1 - a0]
        core += delta[y0 - a0:y1 - a0, :, None]
        np.clip(core, 0.0, 1.0, out=core)
        if is_int:
            core *= 65535.0
            core += 0.5
        out[y0:y1] = core   # float -> uint16 truncates, as astype does

    def draw(orders):
        """The grain, strip after strip from the one generator; strips start before theirs is ready."""
        for fut, shape in iter(orders.get, None):
            try:
                fut.set_result([rng.standard_normal(shape, dtype=np.float32) for _ in range(2)])
            except BaseException as e:
                fut.set_exception(e)

    strips = [(y0, min(oh, y0 + TEXTURE_STRIP)) for y0 in range(0, oh, TEXTURE_STRIP)]
    most = max(1, min(TEXTURE_WORKERS, len(strips), TEXTURE_MEMORY // ((TEXTURE_STRIP + 2 * halo) * ow * 48)))
    rounds = -(-len(strips) // most)
    workers = -(-len(strips) // rounds)   # as few threads as finish in the same number of rounds: less memory, no slower
    pool = ThreadPoolExecutor(workers, thread_name_prefix='ai-texture')
    orders = queue.SimpleQueue()
    drawer = threading.Thread(target=draw, args=(orders,), daemon=True, name='ai-texture-grain')
    drawer.start()
    pending, done = deque(), 0
    job.progress, job.message = 0.0, 'Restoring natural texture…'
    try:
        above = out[:0].copy()
        for y0, y1 in strips:
            if job.cancel.is_set():
                raise AiError('Cancelled')
            a1 = min(oh, y1 + halo)
            # copy the neighbours' halo rows now, while no strip that writes them has been queued
            below, next_above = out[y1:a1].copy(), out[max(y0, y1 - halo):y1].copy()
            noise = Future()
            orders.put((noise, (a1 - y0 + len(above), ow)))
            pending.append(pool.submit(strip, y0, y1, above, below, noise))
            above = next_above
            while len(pending) > workers or (pending and y1 == oh):
                pending.popleft().result()
                done += 1
                job.progress = done / len(strips)
    finally:
        orders.put(None)   # the drawer serves every strip queued before this, so no strip waits forever
        pool.shutdown(wait=True, cancel_futures=True)
        drawer.join()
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
    """A RAW photo's stored base layer is un-exposed linear data (it looks dark), but PGL-Net was trained on
    normally exposed photos, so the haze estimate is made on the image as the editor displays it: job.base_ev
    brighter (a JPEG's base is already display-referred and goes in as it is). The correction is
    then fitted as a per-pixel linear map (guided-filter regression, gain never below 1 so contrast can only
    increase), applied to the full-size display image and carried back to the base layer as a linear ratio,
    which keeps full-resolution detail and highlight headroom."""
    import engine
    session = get_session('dehaze')
    inp = session.get_inputs()[0]
    dtype = np.float16 if 'float16' in inp.type else np.float32
    gain = 2.0 ** job.base_ev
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
# natural texture, new photo from a crop) is shared. Real-ESRGAN and the optional Nomos2 (both ONNX) ship today. A
# local model served by Ollama (127.0.0.1:11434) can register here once it returns images; it then appears in the AI
# enlarge model menu.
ENLARGE_BACKENDS = {}


def register_enlarge_backend(name, label, run, available=lambda: True, note='', visible=lambda: True):
    """run(srgb, scale, max_edge, job) -> enlarged sRGB float32 in [0, 1]. scale is 2 or 4 (lower when the full size
    would pass MAX_OUTPUT_MP); max_edge is a long-edge limit in px (0 = none). apply_op passes 0 and reduces the
    finished result to the limit itself, which keeps it crisper than enlarging straight to the limit.
    visible() False hides the backend from the menu (e.g. hardware this PC does not have)."""
    ENLARGE_BACKENDS[name] = {'label': label, 'run': run, 'available': available, 'note': note, 'visible': visible}


def _tiled_enlarge(model_id, srgb, scale, max_edge, job, engine=None):
    """Enlarge with one of the 4x models in MODELS (2x = the 4x result area-downsized per tile)."""
    h, w = srgb.shape[:2]
    if engine is None and model_id not in _sessions:
        job.message = f"Loading {MODELS[model_id]['name']}…"
    if max_edge and max_edge <= max(h, w):
        return super_resolve(srgb, model_id, 1, 1.0, job, engine)  # no room to grow: enhance at 1x
    return super_resolve(srgb, model_id, min(scale, max_edge / max(h, w)) if max_edge else scale, 1.0, job, engine)


def _esrgan_enlarge(srgb, scale, max_edge, job, engine=None):
    return _tiled_enlarge('enhance', srgb, scale, max_edge, job, engine)


def _faithful_enlarge(srgb, scale, max_edge, job, engine=None):
    return _tiled_enlarge('faithful', srgb, scale, max_edge, job, engine)


register_enlarge_backend('realesrgan', 'Real-ESRGAN x4plus', _esrgan_enlarge, lambda: is_installed('enhance'),
                         'ONNX on the GPU (DirectML, FP16)')


# ------------------------------------------------------------------ NVIDIA TensorRT for RTX (optional runtime)
# NVIDIA's ONNX Runtime plugin (Apache-2.0) with the TensorRT for RTX runtime (NVIDIA licence), downloaded only when the
# user asks, from NVIDIA's GitHub release, pinned by SHA-256. It plugs into the ONNX Runtime Octane already ships (no CUDA
# install, no second runtime) and needs an RTX 30-series or newer GPU. The FP16 enlarge model and the FP32 subject-mask
# model are compiled for the GPU on first use (or at install) and saved as EP-context models, so later sessions start in
# about a second.
RTX_EP = 'NvTensorRTRTXExecutionProvider'
_RTX_REL = 'v0.4.2'
RUNTIMES = {
    'tensorrt': dict(
        title='NVIDIA TensorRT for RTX', name='TensorRT for RTX 1.6 (ONNX Runtime plugin 0.4.2)', folder='tensorrt-rtx-0.4.2',
        url=f'https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/releases/download/{_RTX_REL}/TensorRT-RTX-EP-ABI-{_RTX_REL}-cu13.zip',
        bytes=104668430, sha256='1dbc8f927c63bb9d3b885f51f1e3786f78308a2de2a1965d42bbba03383d3b6a',
        license='Apache-2.0 plugin · NVIDIA TensorRT for RTX licence',
        files={'onnxruntime_providers_nv_tensorrt_rtx.dll': 2324080, 'tensorrt_rtx_1_6.dll': 229530736,
               'tensorrt_onnxparser_rtx_1_6.dll': 2306672, 'tensorrt_plugins.dll': 48753264, 'LICENSE': 14101,
               'ThirdPartyNotices.txt': 333797, 'TRT_RTX_Acknowledgements.txt': 107164, 'TRT_RTX_README.txt': 1484,
               'Privacy.md': 1399},
        about='Runs AI enlarge and the AI subject mask on NVIDIA RTX 30-series or newer GPUs with the same models and look. '
              'Downloaded from NVIDIA\'s GitHub release.'),
}
_rtx = {'registered': False, 'dll_dir': None, 'failed': {}}  # failed: model id -> why it stays on DirectML this session


def runtime_dir(runtime_id):
    return RUNTIMES_DIR / RUNTIMES[runtime_id]['folder']


def _removal_marker(runtime_id):
    return RUNTIMES_DIR / (RUNTIMES[runtime_id]['folder'] + '.remove')


def is_runtime_installed(runtime_id):
    folder = runtime_dir(runtime_id)
    try:
        return not _removal_marker(runtime_id).exists() and all(
            (folder / f).stat().st_size == size for f, size in RUNTIMES[runtime_id]['files'].items())
    except OSError:
        return False


def _purge_removed_runtimes():
    """A runtime removed while its DLLs were loaded is deleted on the next start."""
    for runtime_id in RUNTIMES:
        if _removal_marker(runtime_id).exists():
            shutil.rmtree(runtime_dir(runtime_id), ignore_errors=True)
            if not runtime_dir(runtime_id).exists():
                _removal_marker(runtime_id).unlink(missing_ok=True)


_purge_removed_runtimes()


def nvidia_gpu():
    return any('NVIDIA' in name.upper() for name in _gpu_cache)


def install_runtime(runtime_id, job):
    spec = RUNTIMES[runtime_id]
    folder, archive = runtime_dir(runtime_id), RUNTIMES_DIR / (spec['folder'] + '.zip')
    staging = RUNTIMES_DIR / (spec['folder'] + '.unpack')
    if _removal_marker(runtime_id).exists():
        raise AiError(f"{spec['title']} was removed while in use. Restart Octane, then install it again.")
    if not is_runtime_installed(runtime_id):
        RUNTIMES_DIR.mkdir(parents=True, exist_ok=True)
        try:
            _download(spec, archive, job)
            job.message = f"Unpacking {spec['title']}…"
            shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir()
            with zipfile.ZipFile(archive) as z:
                entries = {i.filename: i for i in z.infolist()}
                for name, size in spec['files'].items():  # only the expected top-level files are written
                    entry = entries.get(name)
                    if entry is None or entry.file_size != size:
                        raise AiError(f"{spec['title']} download has unexpected contents; nothing was installed.")
                    with z.open(entry) as src, open(staging / name, 'wb') as out:
                        shutil.copyfileobj(src, out, 1 << 20)
            shutil.rmtree(folder, ignore_errors=True)
            staging.replace(folder)
        except (OSError, zipfile.BadZipFile) as e:
            raise AiError(f"Could not install {spec['title']}: {e}")
        finally:
            archive.unlink(missing_ok=True)
            shutil.rmtree(staging, ignore_errors=True)
    _rtx['failed'].clear()
    if is_installed('enhance'):
        try:
            _rtx_engine(job)  # compile for this GPU now, so the first enlarge starts quickly and a problem shows here
        except AiError as e:
            raise AiError(f"{spec['title']} is installed but cannot run on this PC. {e} AI enlarge keeps using DirectML.")
    for model_id in MODELS:
        if MODELS[model_id].get('rtx') and is_installed(model_id):
            _prepare_rtx(model_id, job)
    return status()


def _prepare_rtx(model_id, job):
    """Compile a mask model for TensorRT ahead of its first mask (about a minute); if that fails it stays on DirectML."""
    try:
        _rtx_engine(job, model_id)
    except Exception as e:
        _rtx['failed'][model_id] = str(e)


def remove_runtime(runtime_id):
    """Callers hold _busy. The plugin pins its DLLs for the life of the process, so a runtime used this session is
    deleted when Octane next starts."""
    with _session_lock:
        for key in [k for k in _sessions if k.endswith('@' + runtime_id)]:
            _sessions.pop(key)
            _provider_used.pop(key, None)
        if _rtx['registered']:
            try:
                _ort().unregister_execution_provider_library(RTX_EP)
            except Exception:
                pass
            _rtx['registered'] = False
    shutil.rmtree(runtime_dir(runtime_id), ignore_errors=True)
    if runtime_dir(runtime_id).exists():
        RUNTIMES_DIR.mkdir(parents=True, exist_ok=True)
        _removal_marker(runtime_id).touch()


def _rtx_engine(job=None, model_id='enhance'):
    """(session, label) for a model on TensorRT for RTX, built once per process: an enlarge model's FP16 copy at
    Octane's tile shape, or a mask model at its square input in FP32 (FP16 moved BiRefNet's edges by up to 24/255)."""
    key = model_id + '@tensorrt'
    with _session_lock:
        if key in _sessions:
            return _sessions[key]
        if not is_runtime_installed('tensorrt'):
            raise AiError('NVIDIA TensorRT for RTX is not installed.')
        ort, folder = _ort(), runtime_dir('tensorrt')
        if not _rtx['registered']:
            _rtx['dll_dir'] = _rtx['dll_dir'] or os.add_dll_directory(str(folder))  # tensorrt_rtx_*.dll next to the plugin
            try:
                ort.register_execution_provider_library(RTX_EP, str(folder / 'onnxruntime_providers_nv_tensorrt_rtx.dll'))
            except Exception as e:
                raise AiError(f'NVIDIA TensorRT for RTX could not load: {e}')
            _rtx['registered'] = True
        device = next((d for d in ort.get_ep_devices() if d.ep_name == RTX_EP), None)
        if device is None:
            raise AiError('NVIDIA TensorRT for RTX needs an RTX 30-series or newer GPU with a current driver.')
        gpu = dict(device.device.metadata).get('Description') or 'NVIDIA GPU'
        spec = MODELS[model_id]
        src = ensure_fp16(model_id) if spec.get('fp16') else model_path(model_id)
        cache = folder / 'cache'
        cache.mkdir(exist_ok=True)
        ctx = cache / f"{src.stem}.{hashlib.sha256(gpu.encode()).hexdigest()[:8]}.ctx.onnx"
        side = spec.get('mask_input') or TILE + 2 * PAD  # the model's one input shape (Octane's tile for enlarge)
        shape = '%s:1x3x%dx%d' % (onnx_input_name(src), side, side)

        def options(compile_to=None):
            o = ort.SessionOptions()
            o.log_severity_level = 3
            o.add_provider_for_devices([device], {'nv_runtime_cache_path': str(cache), 'nv_profile_min_shapes': shape,
                                                  'nv_profile_opt_shapes': shape, 'nv_profile_max_shapes': shape})
            if compile_to:
                o.add_session_config_entry('ep.context_enable', '1')
                o.add_session_config_entry('ep.context_embed_mode', '1')
                o.add_session_config_entry('ep.context_file_path', str(compile_to))
            return o
        session = None
        if ctx.is_file():
            try:
                session = ort.InferenceSession(str(ctx), sess_options=options())
            except Exception:
                ctx.unlink(missing_ok=True)  # e.g. after a driver or runtime change: compile again
        if session is None:
            if job:  # Real-ESRGAN takes seconds; BiRefNet about a minute; the larger DAT transformer a few minutes
                job.message = 'Preparing NVIDIA TensorRT for this GPU (first use only, up to a few minutes)…'
            tmp = ctx.with_name(ctx.stem + '.tmp.onnx')
            try:
                session = ort.InferenceSession(str(src), sess_options=options(tmp))
                tmp.replace(ctx)
            except OSError:
                pass  # works without the saved engine; the next start compiles again
            except Exception as e:
                raise AiError(f'NVIDIA TensorRT for RTX could not prepare the model: {e}')
            finally:
                tmp.unlink(missing_ok=True)
        _sessions[key] = (session, 'NVIDIA TensorRT · ' + gpu)
        _provider_used[key] = _sessions[key][1]
        return _sessions[key]


def _rtx_tiled_enlarge(model_id, srgb, scale, max_edge, job):
    try:
        engine = _rtx_engine(job, model_id)
    except Exception as e:  # DirectML is the fallback
        out = _tiled_enlarge(model_id, srgb, scale, max_edge, job)
        job.provider += f' (TensorRT unavailable: {e})'
        return out
    return _tiled_enlarge(model_id, srgb, scale, max_edge, job, engine)


def _rtx_enlarge(srgb, scale, max_edge, job):
    return _rtx_tiled_enlarge('enhance', srgb, scale, max_edge, job)


def _rtx_faithful_enlarge(srgb, scale, max_edge, job):
    return _rtx_tiled_enlarge('faithful', srgb, scale, max_edge, job)


register_enlarge_backend('realesrgan-tensorrt', 'Real-ESRGAN x4plus · NVIDIA TensorRT', _rtx_enlarge,
                         lambda: is_installed('enhance') and is_runtime_installed('tensorrt'),
                         'FP16 on NVIDIA TensorRT for RTX (RTX 30-series or newer); falls back to DirectML',
                         visible=lambda: nvidia_gpu() or is_runtime_installed('tensorrt'))
# Nomos2 (DAT) keeps the photo's real texture where Real-ESRGAN paints new detail; as a transformer it is slower.
register_enlarge_backend('nomos2', 'Faithful · 4xNomos2 DAT2', _faithful_enlarge, lambda: is_installed('faithful'),
                         'Keeps real skin, hair and fabric detail; several times slower (DirectML, FP16)')
register_enlarge_backend('nomos2-tensorrt', 'Faithful · 4xNomos2 DAT2 · NVIDIA TensorRT', _rtx_faithful_enlarge,
                         lambda: is_installed('faithful') and is_runtime_installed('tensorrt'),
                         'FP16 on NVIDIA TensorRT for RTX; first use takes a few minutes; falls back to DirectML',
                         visible=lambda: is_installed('faithful') and (nvidia_gpu() or is_runtime_installed('tensorrt')))


def status():
    s = load_settings()
    providers = available_providers()
    if not _gpu_cache:
        _gpu_cache.extend(gpu_names())
    models = {}
    for model_id, spec in MODELS.items():
        models[model_id] = {k: spec[k] for k in ('title', 'name', 'license', 'about', 'bytes')}
        models[model_id]['installed'] = is_installed(model_id)
        models[model_id]['optional'] = bool(spec.get('optional'))
    active = None
    for model_id, (_s, provider) in list(_sessions.items()):
        active = provider
    return {'runtime': bool(providers), 'directml': 'DmlExecutionProvider' in providers, 'device': s['device'],
            'dmlDevice': s['dmlDevice'], 'calibration': s['calibration'], 'gpus': list(_gpu_cache), 'active': active,
            'models': models, 'folder': str(MODELS_DIR), 'ready': all(is_installed(m) for m in STANDARD_MODELS),
            'runtimes': {k: {**{f: r[f] for f in ('title', 'name', 'license', 'about', 'bytes')},
                             'installed': is_runtime_installed(k), 'removing': _removal_marker(k).exists(),
                             'supported': nvidia_gpu()} for k, r in RUNTIMES.items()},
            'enlargeBackends': [{'name': k, 'label': b['label'], 'note': b['note'], 'available': bool(b['available']())}
                                for k, b in ENLARGE_BACKENDS.items() if b['visible']()]}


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


def reduce_to(img, max_edge):
    """Shrink an H x W x 3 picture (uint16, or float32 in [0, 1]) to max_edge px on the long edge with an antialiased
    Lanczos-3 filter (Pillow, one channel per thread; it releases the GIL): crisper than OpenCV's area average, and
    unlike OpenCV's Lanczos it widens the kernel when shrinking, so fine patterns do not alias."""
    from PIL import Image
    h, w = img.shape[:2]
    k = max_edge / max(h, w)
    size = (max(1, round(w * k)), max(1, round(h * k)))
    out = np.empty((size[1], size[0], img.shape[2]), img.dtype)
    top = 65535.0 if img.dtype == np.uint16 else 1.0

    def plane(c):
        small = Image.fromarray(np.ascontiguousarray(img[..., c], np.float32)).resize(size, Image.Resampling.LANCZOS, reducing_gap=3.0)
        v = np.clip(np.asarray(small), 0.0, top)  # Lanczos rings slightly past black and white
        out[..., c] = np.rint(v) if img.dtype == np.uint16 else v

    with ThreadPoolExecutor(img.shape[2]) as pool:
        list(pool.map(plane, range(img.shape[2])))
    return out


# ------------------------------------------------------------------ face texture (pores, lashes)
FACE_SCORE = 0.7          # YuNet confidence to accept a face
FACE_DETECT_EDGE = 1600   # faces are found on a copy at most this long (px)
PORE_SPACING = 1 / 180    # pore spacing as a fraction of the face width (about 0.8 mm on a 14 cm face)
PORE_MIN_PX = 1.6         # below this spacing pores are finer than the grain natural texture already adds
PORE_DEPTH = 0.07         # how much darker a pore centre is, at full strength (fraction of luminance)
LASH_MIN_PX = 30          # eye width (final px) below which lashes are not drawn
LASH_OPACITY = 0.45       # lash darkening at full strength (lines are anti-aliased, so thin ones stay lighter)


def detect_faces(src, base_ev=0.0):
    """Faces in a float32 sRGB picture with YuNet (OpenCV): [(x, y, w, h), landmarks (5 x 2: two eyes, nose tip,
    two mouth corners), score] in source pixels. [] when the face model is not installed. A RAW photo's base is
    shown base_ev brighter in the editor, so the detector sees it at that exposure."""
    if not is_installed('face'):
        return []
    h, w = src.shape[:2]
    k = min(1.0, FACE_DETECT_EDGE / max(h, w))
    small = cv2.resize(src, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA) if k < 1 else src
    if base_ev:
        lin = np.where(small <= 0.04045, small / 12.92, ((small + 0.055) / 1.055) ** 2.4) * 2.0 ** base_ev
        small = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.minimum(lin, 1.0), 1 / 2.4) - 0.055)
    bgr = np.ascontiguousarray(np.clip(small[..., ::-1] * 255 + 0.5, 0, 255).astype(np.uint8))
    level = cv2.utils.logging.getLogLevel()
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)   # its DNN notes unsupported targets on every call
    try:
        det = cv2.FaceDetectorYN.create(str(model_path('face')), '', (bgr.shape[1], bgr.shape[0]), FACE_SCORE, 0.3, 50)
        _n, found = det.detect(bgr)
    finally:
        cv2.utils.logging.setLogLevel(level)
    if found is None:
        return []
    return [(f[:4] / k, f[4:14].reshape(5, 2) / k, float(f[14])) for f in found]


def _soft_ellipse(shape, centre, axes, angle, feather):
    m = np.zeros(shape, np.float32)
    cv2.ellipse(m, (round(centre[0]), round(centre[1])), (max(1, round(axes[0])), max(1, round(axes[1]))), angle, 0, 360, 1.0, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(m, (0, 0), max(0.5, feather)) if feather > 0 else m


def _pore_field(shape, p, rng):
    """Zero-mean pore texture: sparse dark dots (random depth) about p px apart, plus faint skin relief at that scale."""
    hh, ww = shape
    n = int(hh * ww / (p * p))
    dots = np.zeros(shape, np.float32)
    ys, xs = rng.integers(0, hh, n), rng.integers(0, ww, n)
    np.add.at(dots, (ys, xs), rng.uniform(0.35, 1.0, n).astype(np.float32))
    sig = max(0.45, 0.2 * p)
    dots = cv2.GaussianBlur(dots, (0, 0), sig) * np.float32(2 * np.pi * sig * sig)   # each dot peaks at its depth
    relief = rng.standard_normal(shape, dtype=np.float32)
    relief = cv2.GaussianBlur(relief, (0, 0), 0.5 * p) - cv2.GaussianBlur(relief, (0, 0), 2.0 * p)
    relief /= float(relief.std()) + 1e-6
    t = -dots + 0.08 * relief
    return t - float(t.mean())


def _lashes(lum, centre, ew, outer, up, rng):
    """Anti-aliased lash strands along one upper lid, as a coverage mask the size of `lum` (0 = none). The lid arc is
    snapped to the darkest line near where it should be; None when no clear lid line is there."""
    hh, ww = lum.shape
    # The lash line is a thin dark line, so a black-hat (closing minus picture) lights it up and leaves the large dark
    # iris out. The lid is the best smooth path through it from corner to corner (dynamic programming), searched
    # from 0.3 eye widths below YuNet's eye point to 0.36 above (the point can sit off the pupil).
    k = max(3, int(0.08 * ew) | 1)
    ridge = cv2.morphologyEx(lum, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    t = np.linspace(-0.95, 0.95, 58)
    heights = np.linspace(-0.3 * ew, 0.36 * ew, 67)
    gx = centre[0] + outer[0] * 0.5 * ew * t[None] + up[0] * heights[:, None]
    gy = centre[1] + outer[1] * 0.5 * ew * t[None] + up[1] * heights[:, None]
    r = cv2.remap(ridge, np.clip(gx, 0, ww - 1).astype(np.float32), np.clip(gy, 0, hh - 1).astype(np.float32), cv2.INTER_LINEAR)
    cost = r.copy()   # best total ridge strength of a path ending at (row, column)
    back = np.zeros(r.shape, np.int32)
    for c in range(1, len(t)):
        prev = np.stack([np.roll(cost[:, c - 1], d) for d in (-1, 0, 1)])   # one row per column step at most
        prev[0, -1] = prev[2, 0] = -np.inf
        j = np.argmax(prev, 0)
        cost[:, c] += prev[j, np.arange(len(heights))]
        back[:, c] = j - 1
    row = int(np.argmax(cost[:, -1]))
    path = np.empty(len(t), np.int32)
    for c in range(len(t) - 1, -1, -1):
        path[c] = row
        row = int(np.clip(row - back[row, c], 0, len(heights) - 1))
    h = cv2.GaussianBlur(heights[path].astype(np.float32)[None], (0, 0), 2.0)[0]
    strength = float(r[path, np.arange(len(t))].mean())
    band = float(np.median(r))
    middle, ends = float(h[20:38].mean()), 0.5 * float(h[:6].mean() + h[-6:].mean())
    level = float(np.median(cv2.remap(lum, np.clip(gx, 0, ww - 1).astype(np.float32), np.clip(gy, 0, hh - 1).astype(np.float32), cv2.INTER_LINEAR)))
    # no clear lash line (closed eye, glasses, hair, a profile), or one that does not arch over the eye
    if strength < max(0.04 * level, 3.0 * band) or middle - ends < 0.02 * ew:
        return None
    lid = centre[None] + outer[None] * (0.5 * ew * t)[:, None] + up[None] * h[:, None]
    ss = 4   # drawn at 4x, then reduced: sub-pixel, tapering strand widths
    m = np.zeros((hh * ss, ww * ss), np.float32)
    n = int(np.clip(ew * 0.45, 16, 80))
    root_w = max(0.5, 0.0055 * ew) * ss   # strand width at the root, in drawing pixels
    for _ in range(n):
        u = float(np.clip(rng.beta(2.2, 1.4) * 1.9 - 0.95, -0.85, 0.95))   # more strands toward the outer corner
        i = (u / 0.95 + 1) / 2 * (len(t) - 1)
        i0 = int(min(len(t) - 2, i))
        root = lid[i0] + (lid[i0 + 1] - lid[i0]) * (i - i0)
        tangent = lid[i0 + 1] - lid[i0]
        tangent /= np.linalg.norm(tangent) + 1e-6
        normal = np.array([tangent[1], -tangent[0]])
        if normal @ up < 0:
            normal = -normal
        w_out = (u + 1) / 2
        length = ew * (0.06 + 0.11 * min(1.0, 1.4 * w_out)) * rng.uniform(0.6, 1.2)
        tilt = np.deg2rad(5 + 32 * w_out + rng.normal(0, 9))          # leans toward the outer corner
        d0 = np.cos(tilt) * normal + np.sin(tilt) * outer
        curl = rng.uniform(0.35, 0.85)                                 # tips curl up
        pts, p = [root.copy()], root.copy()
        for k in range(6):
            d = d0 + curl * (k + 1) / 6 * up
            p = p + d / (np.linalg.norm(d) + 1e-6) * length / 6
            pts.append(p.copy())
        dark = rng.uniform(0.35, 0.9)
        for k in range(6):   # taper: thinner and lighter toward the tip
            q0, q1 = pts[k] * ss, pts[k + 1] * ss
            width = max(1, int(round(root_w * (1 - 0.14 * k))))
            cv2.line(m, (int(q0[0] * 16), int(q0[1] * 16)), (int(q1[0] * 16), int(q1[1] * 16)), float(dark * (1.0 - 0.12 * k)),
                     width, cv2.LINE_AA, 4)
    return np.clip(cv2.resize(m, (ww, hh), interpolation=cv2.INTER_AREA), 0, 1)


def add_face_texture(out, src, amount, job, faces=None, final_scale=1.0):
    """Pores and lashes sized to each face: GAN enlargement leaves skin waxy and eyes bald, and a fixed grain cannot
    fit both a face across the frame and one in a crowd. Pores sit about PORE_SPACING of the face width apart, on
    smooth skin only (not eyes, brows, mouth, nostrils, hair); faces too small for visible pores get none. Lashes are
    drawn along each upper lid when the eye is at least LASH_MIN_PX wide. Changes luminance only (RGB scaled by
    Y'/Y), in each face's box, in place. faces: from detect_faces(src) (source pixels); amount 0-1; final_scale: how
    much a size limit will shrink `out` afterwards (sizes are judged in the final picture)."""
    if amount <= 0:
        return out
    if faces is None:
        faces = detect_faces(src, getattr(job, 'base_ev', 0.0))
    if not faces:
        return out
    job.message = 'Adding face texture…'
    sh, sw = src.shape[:2]
    oh, ow = out.shape[:2]
    s = ow / sw
    is_int = out.dtype == np.uint16
    for idx, (box, lm, _score) in enumerate(faces):
        x, y, w, h = box * s
        F = w
        lm = lm * s
        x0, y0 = max(0, int(x - 0.2 * w)), max(0, int(y - 0.25 * h))
        x1, y1 = min(ow, int(x + 1.2 * w) + 1), min(oh, int(y + 1.15 * h) + 1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        rng = np.random.default_rng([20241020, idx, int(x), int(y)])
        roi = out[y0:y1, x0:x1].astype(np.float32)
        if is_int:
            roi /= 65535.0
        lum = roi @ np.float32([0.2126, 0.7152, 0.0722])
        o = np.array([x0, y0], np.float32)
        eyes = lm[:2] - o
        eye_axis = eyes[1] - eyes[0]
        roll = float(np.degrees(np.arctan2(eye_axis[1], eye_axis[0])))
        uaxis = eye_axis / (np.linalg.norm(eye_axis) + 1e-6)
        up = np.array([uaxis[1], -uaxis[0]], np.float32)
        if up[1] > 0:
            up = -up
        factor = np.ones_like(lum)
        p = F * PORE_SPACING
        if p * final_scale >= PORE_MIN_PX:
            shape = lum.shape
            centre = np.array([x + 0.5 * w, y + 0.55 * h]) - o
            skin = _soft_ellipse(shape, centre, (0.47 * w, 0.55 * h), roll, 0.05 * F)
            cut = np.zeros(shape, np.float32)
            for e in eyes:
                cut = np.maximum(cut, _soft_ellipse(shape, e, (0.17 * F, 0.12 * F), roll, 0.03 * F))
                cut = np.maximum(cut, _soft_ellipse(shape, e + up * 0.17 * F, (0.18 * F, 0.07 * F), roll, 0.03 * F))   # brow
            mouth = lm[3:5] - o
            cut = np.maximum(cut, _soft_ellipse(shape, mouth.mean(0), (0.5 * np.linalg.norm(mouth[1] - mouth[0]) + 0.06 * F, 0.1 * F), roll, 0.03 * F))
            cut = np.maximum(cut, _soft_ellipse(shape, lm[2] - o - up * 0.03 * F, (0.12 * F, 0.07 * F), roll, 0.02 * F))   # nostrils
            # smooth skin only: not hair over the face, not edges (relative gradient at a few pores' scale)
            yb = cv2.GaussianBlur(lum, (0, 0), 1.5 * p)
            gx, gy = cv2.Sobel(yb, cv2.CV_32F, 1, 0), cv2.Sobel(yb, cv2.CV_32F, 0, 1)
            grad = np.sqrt(gx * gx + gy * gy) * (1.5 * p) / (yb + 0.03)
            smooth = np.clip(1.0 - grad / 0.35, 0.0, 1.0)
            mask = skin * (1 - cut) * smooth
            factor += np.float32(PORE_DEPTH * amount) * _pore_field(shape, p, rng) * mask
        ew = 0.46 * float(np.linalg.norm(eye_axis))   # eye width from the distance between the pupils
        if ew * final_scale >= LASH_MIN_PX:
            centre_x = x + 0.5 * w - o[0]
            for e in eyes:
                outer = uaxis * np.sign((e[0] - centre_x) * uaxis[0] + 1e-6)
                lash = _lashes(lum, e, ew, outer, up, rng)
                if lash is not None:
                    factor *= 1.0 - np.float32(LASH_OPACITY * amount) * np.clip(lash, 0, 1)
        roi *= factor[..., None]
        if is_int:
            np.clip(roi, 0.0, 1.0, out=roi)
            roi *= 65535
            roi += 0.5
        out[y0:y1, x0:x1] = roi
    return out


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
    # the editor shows a RAW photo's base layer BASELINE_EV brighter, a JPEG's as it is
    job.base_ev = engine.BASELINE_EV if Path(original).suffix.lower().lstrip('.') in engine.RAW_EXT else 0.0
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
        # With a size limit, the full 2x / 4x result is made first (as large as MAX_OUTPUT_MP allows), natural texture
        # is matched at that size, and only the finished picture is reduced to the limit, below. Enlarging straight
        # to the limit shrank every tile while the model ran and matched texture and grain at the small size: softer.
        big = min(scale, 0.999 * math.sqrt(MAX_OUTPUT_MP * 1e6 / (h * w))) if max_edge else scale
        out = restore_texture(suppress_halos(backend['run'](srgb, max(1.0, big), 0, job), srgb, job), srgb, strength, job)
        if params.get('faceTexture', True):
            if not is_installed('face'):
                try:
                    download_model('face', job)   # 0.2 MB, the first time
                except AiError:
                    pass                           # offline: enlarge without face texture
            final = min(1.0, max_edge / max(out.shape[:2])) if max_edge else 1.0
            out = add_face_texture(out, srgb, strength, job, final_scale=final)
    elif op == 'remove':
        if not mask_png:
            raise AiError('Paint over the area you want removed first.')
        mask = _mask_from_png(mask_png, (h, w), params.get('crop'))
        out, _n = inpaint(srgb, mask, job)
    else:
        raise AiError('Unknown AI tool.')
    if max_edge and max(out.shape[:2]) > max_edge:
        job.message = f'Reducing to {max_edge} px long edge…'
        out = reduce_to(out, max_edge)
    job.message = 'Saving result…'
    new_w, new_h = engine.write_base(photo_dir, out)
    return {'op': op, 'width': new_w, 'height': new_h, 'originalWidth': w, 'originalHeight': h,
            'provider': getattr(job, 'provider', None) or next(iter(_provider_used.values()), 'CPU')}

# ------------------------------------------------------------------ AI masks (subject, sky, person)
MASK_MODELS = {'subject': 'maskSubject', 'sky': 'maskSky', 'person': 'maskPerson'}
MASK_EDGE = 2048   # long edge of a stored mask raster (pixels); develop.wgsl samples it bilinearly at any size
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
# Linear Rec.2020 -> Rec.709, row-major (M2020_TO_709 in develop.wgsl).
_M2020_TO_709 = np.array([[1.660490809, -0.587640989, -0.072849820], [-0.124550420, 1.132899854, -0.008349433],
                          [-0.018150730, -0.100578919, 1.118729649]], np.float32)


def mask_view(img, exposure):
    """An unframed base (linear Rec.2020) roughly as the editor shows it, sRGB in [0, 1]: the photo's Exposure and
    develop.wgsl's standard view (a soft shoulder above 0.82). The segmentation models expect ordinary photos."""
    import engine
    v = np.maximum(img.reshape(-1, 3) @ _M2020_TO_709.T, 0.0).reshape(img.shape) * np.float32(2.0 ** exposure)
    v = np.where(v > 0.82, 0.82 + 0.18 * (1.0 - np.exp(-(v - 0.82) / 0.18)), v)
    return engine.srgb_encode(v)


def _run_mask_model(model_id, blob, job):
    """One forward pass -> (outputs, provider). NVIDIA TensorRT for RTX first where the model allows it, the runtime is
    installed and AI setup is not set to the CPU (if it cannot start or run, DirectML for the rest of the session), then
    the DirectML or CPU session; a DirectML session that fails at run time (an operator it cannot run) is retried on
    the CPU."""
    note = ''
    if (MODELS[model_id].get('rtx') and model_id not in _rtx['failed'] and is_runtime_installed('tensorrt')
            and load_settings()['device'] != 'cpu'):
        try:
            session, provider = _rtx_engine(job, model_id)
            return session.run(None, {session.get_inputs()[0].name: blob}), provider
        except Exception as e:
            _rtx['failed'][model_id] = str(e)
            note = f' (TensorRT unavailable: {e})'
    session = get_session(model_id)
    feed = {session.get_inputs()[0].name: blob}
    try:
        return session.run(None, feed), _provider_used.get(model_id, 'CPU') + note
    except Exception:
        if not _provider_used.get(model_id, '').startswith('DirectML'):
            raise
    with _session_lock:
        options = _ort().SessionOptions()
        options.log_severity_level = 3
        _sessions[model_id] = (_ort().InferenceSession(str(model_path(model_id)), options, providers=['CPUExecutionProvider']), 'CPU')
        _provider_used[model_id] = 'CPU'
    return _sessions[model_id][0].run(None, feed), 'CPU' + note


def segment(img, kind, exposure, job):
    """AI selection of the subject, the sky or people in an unframed base (linear Rec.2020, H x W x 3 float32):
    coverage as H x W uint8 (0..255). The model sees the photo squeezed to its square input; its answer is scaled
    back up and its edges snapped to the photo's own edges with a guided filter."""
    import engine
    model_id = MASK_MODELS[kind]
    spec = MODELS[model_id]
    view = mask_view(img, exposure)
    h, w = view.shape[:2]
    n = spec['mask_input']
    job.message, job.progress = 'Finding the %s…' % kind, 0.15
    x = (cv2.resize(view, (n, n), interpolation=cv2.INTER_AREA) - _IMAGENET_MEAN) / _IMAGENET_STD
    out, provider = _run_mask_model(model_id, np.ascontiguousarray(x.transpose(2, 0, 1)[None], np.float32), job)
    if job.cancel.is_set():
        raise AiError('Cancelled')
    prob = np.asarray(out[0], np.float32).reshape(n, n)
    if spec.get('logits'):
        prob = 1.0 / (1.0 + np.exp(-prob))
    job.message, job.progress = 'Refining the edges…', 0.75
    prob = np.clip(cv2.resize(prob, (w, h), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
    # Guided filter against the photo's luminance: the model's coarse edge follows the real one (hair, branches).
    guide = np.ascontiguousarray(engine.luma(view), np.float32)
    r = max(2, round(1.5 * max(h, w) / n))
    prob = engine.guided(guide, prob, r, 1e-3)
    if n < 512:
        # A 320 px model's edge spans several photo pixels and the filter leaves grey halos in narrow gaps (between
        # an arm and a body): steepen it, then snap it to the photo's edges again at a finer radius.
        t = np.clip((prob - 0.2) / 0.6, 0.0, 1.0)
        prob = engine.guided(guide, t * t * (3.0 - 2.0 * t), max(2, r // 3), 2e-4)
    job.provider = provider
    return (np.clip(prob, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
