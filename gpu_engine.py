"""GPU develop stage for renders and exports.

Runs develop.wgsl on the RTX 5080 through wgpu-native. The editor's live preview runs the same shader file in
WebGPU (gpu-preview.html), so an export is the picture you saw while editing. Images are processed in tiles,
so sensor size is not limited by GPU buffer limits.
"""
import re
import struct
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import wgpu

import local_edits

ROOT = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))
SHADER = ROOT / 'develop.wgsl'
PARAM_RE = re.compile(r'const\s+I_\w+\s*:\s*u32\s*=\s*(\d+)u;[ \t]*//[ \t]*@param[ \t]+(\w+)((?:[ \t]+[^\s]+)*)')
SLOTS_RE = re.compile(r'var<uniform>\s+P\s*:\s*array<vec4<f32>,\s*(\d+)>')
VIEWS = {'standard': 0, 'agx': 1, 'agxPunchy': 2}
DETAIL_KEYS = ('texture', 'clarity', 'midDetail', 'dehaze', 'fringePurple', 'fringeGreen')
FLAG_DITHER = 16
TILE = 2048
MARGIN = 8  # source pixels around each tile, for sharpening's neighbourhood
BLUR_EDGE = 128
FRAME_BYTES = 176  # struct Frame in develop.wgsl
NO_GEOMETRY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0]  # identity framing, square source

# Oklab from linear Rec.2020: OK_M1 / OK_M2 of develop.wgsl written as row-major matrices (lms = OK_M1 @ rgb).
OK_M1 = np.array([[0.616755738, 0.360198437, 0.023045825],
                  [0.265133064, 0.635839364, 0.099027572],
                  [0.100102653, 0.203906507, 0.695990839]], np.float32)
OK_M2 = np.array([[0.210454255, 0.793617785, -0.004072047],
                  [1.977998495, -2.428592205, 0.450593710],
                  [0.025904037, 0.782771766, -0.808675766]], np.float32)


class GpuError(Exception):
    pass


def resolve_view(recipe, fmt):
    view = recipe.get('view', 'auto')
    if view not in VIEWS:
        view = 'standard' if fmt == 'JPEG' else 'agx'
    return view


def parse_layout(source):
    """`// @param <key> [length] [curve] [=default]` -> [(slot, key, length, kind, default)]."""
    layout = []
    for index, key, rest in PARAM_RE.findall(source):
        n, kind, default = 1, 'scalar', 0.0
        for token in rest.split():
            if token.isdigit():
                n = int(token)
            elif token.startswith('='):
                default = float(token[1:])
            else:
                kind = token
        layout.append((int(index), key, n, kind, default))
    return layout, int(SLOTS_RE.search(source)[1]) * 4


def curve_points(value):
    """Point curve as (x, y) pairs; old five-value curves (fixed x = 0, .25, .5, .75, 1) are converted."""
    value = list(value or [])
    if len(value) == 5:
        value = [v for i, y in enumerate(value) for v in (i / 4, y)]
    if len(value) < 4 or len(value) % 2:
        value = [0.0, 0.0, 1.0, 1.0]
    return value


def build_params(recipe, fmt, layout, slots):
    """Recipe -> parameter slots. Mirrors buildParams() in gpu-preview.html; the shader does all scaling."""
    out = np.zeros(slots, np.float32)
    for index, key, n, kind, default in layout:
        if key == 'view':
            value = [VIEWS[resolve_view(recipe, fmt)]]
        elif key == 'bwOn':
            value = [1.0 if len(recipe.get('bwMix') or []) == 8 else 0.0]
        elif kind == 'curve':
            value = (curve_points(recipe.get(key)) + [-1.0] * n)[:n]
        elif n > 1:
            value = recipe.get(key) or []
            if len(value) != n:
                value = [0.0] * n
        else:
            v = recipe.get(key, default)
            value = [float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else default]
        out[index:index + n] = value
    return out


def needs_detail(recipe):
    return any(recipe.get(k) for k in DETAIL_KEYS) or local_edits.needs_detail(recipe)


def needs_blur(recipe):
    return bool(recipe.get('skinSatU') or recipe.get('skinLightU'))


def oklab_blur(img):
    """Low-resolution Oklab local means of the unedited base, for skin uniformity. Same steps as
    oklabBlur() in gpu-preview.html: area average to a 128 px long edge, Oklab, two 5x5 box blurs."""
    h, w = img.shape[:2]
    s = min(1.0, BLUR_EDGE / max(h, w))
    bw, bh = max(2, round(w * s)), max(2, round(h * s))
    small = cv2.resize(img, (bw, bh), interpolation=cv2.INTER_AREA).reshape(-1, 3) @ OK_M1.T
    lab = (np.cbrt(small) @ OK_M2.T).reshape(bh, bw, 3).astype(np.float32)
    for _ in range(2):
        lab = cv2.blur(lab, (5, 5), borderType=cv2.BORDER_REPLICATE)
    out = np.zeros((bh, bw, 4), np.float32)
    out[..., :3] = lab
    return out, bw, bh


def pick_adapter():
    """The RTX 5080: discrete NVIDIA, preferring the D3D12 backend (what WebView2's WebGPU uses)."""
    def score(adapter):
        info = adapter.info
        return (info['adapter_type'] == 'DiscreteGPU', 'nvidia' in info['vendor'].lower(), info['backend_type'] == 'D3D12')
    adapters = wgpu.gpu.enumerate_adapters_sync()
    if not adapters:
        raise GpuError('No GPU adapter found.')
    best = max(adapters, key=score)
    if not score(best)[0]:
        raise GpuError('No discrete GPU found; Octane renders on the RTX 5080.')
    return best


class GpuDevelop:
    def __init__(self):
        self.lock = threading.Lock()
        self.device = None
        self.info = None
        self._buffers = {}

    def _ensure(self):
        if self.device is not None:
            return
        adapter = pick_adapter()
        self.info = dict(adapter.info)
        limit = 1 << 30
        device = adapter.request_device_sync(required_limits={
            'max-storage-buffer-binding-size': min(adapter.limits['max-storage-buffer-binding-size'], limit),
            'max-buffer-size': min(adapter.limits['max-buffer-size'], limit)})
        source = SHADER.read_text(encoding='utf-8')
        self.layout, self.slots = parse_layout(source)
        self.pipeline = device.create_compute_pipeline(
            layout='auto', compute={'module': device.create_shader_module(code=source), 'entry_point': 'main_buf'})
        u = wgpu.BufferUsage
        self.params_buf = device.create_buffer(size=self.slots * 4, usage=u.UNIFORM | u.COPY_DST)
        self.frame_buf = device.create_buffer(size=FRAME_BYTES, usage=u.UNIFORM | u.COPY_DST)
        self.no_blur = device.create_buffer_with_data(data=np.zeros(8, np.float32), usage=u.STORAGE)
        self.device = device

    def warm_up(self):
        with self.lock:
            self._ensure()
        return self.info

    def _buffer(self, name, size, usage):
        buf = self._buffers.get(name)
        if buf is None or buf.size < size:
            if buf is not None:
                buf.destroy()
            buf = self._buffers[name] = self.device.create_buffer(size=size, usage=usage)
        return buf

    def develop(self, img, recipe, fmt, dither=False, aux=None, airlight=None, scale=1.0, geometry=None, rasters=None):
        """Scene-referred linear Rec.2020 (H x W x 3 float32) -> display-encoded sRGB floats in [0, 1].
        aux is the engine's detail_layers() output (H x W x 4), needed for texture, clarity, dehaze, defringe.
        scale is base pixels per full-resolution pixel (sizes the sharpening radius). geometry is the framing as
        engine.geometry_params() gives it, so masks land where they were drawn. rasters: the AI masks' rasters
        (local_edits.load_rasters)."""
        h, w = img.shape[:2]
        air = list(airlight or (0.0, 0.0, 0.0)) + [1.0 if aux is not None else 0.0]
        geom = list(geometry or NO_GEOMETRY)
        masks = local_edits.pack_masks(recipe.get('masks'), rasters)
        out = np.empty((h, w, 3), np.float32)
        blur = oklab_blur(img) if needs_blur(recipe) else None
        # Every pixel's base data (RGB + detail layers), padded by MARGIN so tiles can read their neighbours.
        px_all = np.zeros((h, w, 8), np.float32)
        px_all[..., :3] = img
        if aux is None:
            px_all[..., 6] = 1.0
        else:
            px_all[..., 3] = aux[..., 0]
            px_all[..., 4:7] = aux[..., 1:4]
        m = MARGIN
        px_all = np.pad(px_all, ((m, m), (m, m), (0, 0)), mode='edge')
        with self.lock:
            self._ensure()
            dev, u = self.device, wgpu.BufferUsage
            dev.queue.write_buffer(self.params_buf, 0, build_params(recipe, fmt, self.layout, self.slots).tobytes())
            if blur is None:
                blur_buf, bw, bh = self.no_blur, 0, 0
            else:
                data, bw, bh = blur
                blur_buf = self._buffer('blur', data.nbytes, u.STORAGE | u.COPY_DST)
                dev.queue.write_buffer(blur_buf, 0, data.tobytes())
            tw, th = min(TILE, w), min(TILE, h)
            src_buf = self._buffer('src', (tw + 2 * m) * (th + 2 * m) * 32, u.STORAGE | u.COPY_DST)
            out_buf = self._buffer('out', tw * th * 16, u.STORAGE | u.COPY_SRC)
            mask_buf = self._buffer('masks', masks.nbytes, u.STORAGE | u.COPY_DST)
            dev.queue.write_buffer(mask_buf, 0, masks.tobytes())
            group = dev.create_bind_group(layout=self.pipeline.get_bind_group_layout(0), entries=[
                {'binding': 0, 'resource': {'buffer': self.params_buf, 'offset': 0, 'size': self.params_buf.size}},
                {'binding': 1, 'resource': {'buffer': self.frame_buf, 'offset': 0, 'size': FRAME_BYTES}},
                {'binding': 2, 'resource': {'buffer': src_buf, 'offset': 0, 'size': src_buf.size}},
                {'binding': 3, 'resource': {'buffer': blur_buf, 'offset': 0, 'size': blur_buf.size}},
                {'binding': 5, 'resource': {'buffer': out_buf, 'offset': 0, 'size': out_buf.size}},
                {'binding': 8, 'resource': {'buffer': mask_buf, 'offset': 0, 'size': mask_buf.size}}])
            flags = FLAG_DITHER if dither else 0
            for y0 in range(0, h, th):
                for x0 in range(0, w, tw):
                    ch, cw = min(th, h - y0), min(tw, w - x0)
                    tile = np.ascontiguousarray(px_all[y0:y0 + ch + 2 * m, x0:x0 + cw + 2 * m])
                    dev.queue.write_buffer(src_buf, 0, tile.tobytes())
                    dev.queue.write_buffer(self.frame_buf, 0, struct.pack(
                        '<4f12I8f20f', w, h, x0, y0, cw, ch, bw, bh, 0, 0, flags, ch + 2 * m, 0, 0, m, cw + 2 * m, *air, scale, 0, 0, 0, *geom))
                    encoder = dev.create_command_encoder()
                    compute = encoder.begin_compute_pass()
                    compute.set_pipeline(self.pipeline)
                    compute.set_bind_group(0, group)
                    compute.dispatch_workgroups((cw + 15) // 16, (ch + 15) // 16)
                    compute.end()
                    dev.queue.submit([encoder.finish()])
                    data = dev.queue.read_buffer(out_buf, 0, cw * ch * 16)
                    out[y0:y0 + ch, x0:x0 + cw] = np.frombuffer(data, np.float32).reshape(ch, cw, 4)[..., :3]
        return out


GPU = GpuDevelop()
