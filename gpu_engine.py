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
FILM_EDGE_RE = re.compile(r'const\s+FILM_EDGE\s*:\s*u32\s*=\s*(\d+)u;')
VIEWS = {'standard': 0, 'agx': 1, 'agxPunchy': 2}
DISPLAY_FORMATS = {'JPEG', 'PNG', 'TIFF', 'GIF', 'PDF'}  # display-referred sources: standard view, no baseline exposure
DETAIL_KEYS = ('texture', 'clarity', 'midDetail', 'dehaze', 'fringePurple', 'fringeGreen')
FLAG_DITHER = 16
FLAG_HDR = 128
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
        view = 'standard' if fmt in DISPLAY_FORMATS else 'agx'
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


def build_params(recipe, fmt, layout, slots, lut_loaded=False):
    """Recipe -> parameter slots. Mirrors buildParams() in gpu-preview.html; the shader does all scaling.
    lut_loaded: the recipe's LUT (recipe['lut']) was found and is bound, so lutMode can switch it on."""
    out = np.zeros(slots, np.float32)
    for index, key, n, kind, default in layout:
        if key == 'view':
            value = [VIEWS[resolve_view(recipe, fmt)]]
        elif key == 'bwOn':
            value = [1.0 if len(recipe.get('bwMix') or []) == 8 else 0.0]
        elif key == 'lutMode':
            value = [(2.0 if recipe.get('lutSpace') == 'slog3' else 1.0) if lut_loaded and recipe.get('lut') else 0.0]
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


def film_on(recipe):
    """Halation or glow is on (film_on() in develop.wgsl), so the render needs a film map."""
    return any(isinstance(recipe.get(k), (int, float)) and recipe.get(k) > 0 for k in ('halAmount', 'glowAmount'))


def film_plan(w, h, edge):
    """Film map layout for a w x h render (filmPlan() in gpu-preview.html): the halation map's size (`edge` px on
    the long edge, or the photo's own size when smaller), the glow maps' (half that) and the rows of each region
    (film_rows() in develop.wgsl), then two scratch regions."""
    long = min(edge, max(w, h))
    hw, hh = (long, max(1, round(long * h / w))) if w >= h else (max(1, round(long * w / h)), long)
    gw, gh = (hw + 1) // 2, (hh + 1) // 2
    nh, ng = hw * hh, gw * gh
    hal = 1
    glow = hal + nh
    wide = glow + ng
    scene = wide + ng
    temp = scene + nh
    return dict(hw=hw, hh=hh, gw=gw, gh=gh, hal=hal, glow=glow, wide=wide, scene=scene, temp=temp, rows=temp + nh)


def film_steps(m):
    """The film_pass steps after film_scene (filmSteps() in gpu-preview.html): (source row, destination row, width,
    height, source width, source height, kind 0 blur x / 1 blur y / 2 downscale, blur 0 halation / 1 glow / 2 wide)."""
    hw, hh, gw, gh = m['hw'], m['hh'], m['gw'], m['gh']
    return [(m['scene'], m['temp'], hw, hh, hw, hh, 0, 0), (m['temp'], m['hal'], hw, hh, hw, hh, 1, 0),
            (m['scene'], m['temp'], gw, gh, hw, hh, 2, 0),
            (m['temp'], m['wide'], gw, gh, gw, gh, 0, 1), (m['wide'], m['glow'], gw, gh, gw, gh, 1, 1),
            (m['glow'], m['temp'], gw, gh, gw, gh, 0, 2), (m['temp'], m['wide'], gw, gh, gw, gh, 1, 2)]


def pack_lut(lut):
    """A parsed LUT (film.read_lut: size, domain min / max, N^3 x 3 table in .cube order) -> lutData rows."""
    n = int(lut['size'])
    out = np.zeros((3 + n ** 3, 4), np.float32)
    out[0, 0] = n
    out[1, :3] = lut['min']
    out[2, :3] = lut['max']
    out[3:, :3] = lut['table']
    return out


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
        self.film_edge = int(FILM_EDGE_RE.search(source)[1])
        module = device.create_shader_module(code=source)
        make = lambda entry: device.create_compute_pipeline(layout='auto', compute={'module': module, 'entry_point': entry})
        self.pipeline, self.film_scene, self.film_pass = make('main_buf'), make('film_scene'), make('film_pass')
        u = wgpu.BufferUsage
        self.params_buf = device.create_buffer(size=self.slots * 4, usage=u.UNIFORM | u.COPY_DST)
        self.frame_buf = device.create_buffer(size=FRAME_BYTES, usage=u.UNIFORM | u.COPY_DST)
        self.no_blur = device.create_buffer_with_data(data=np.zeros(8, np.float32), usage=u.STORAGE)
        self.no_film = device.create_buffer_with_data(data=np.zeros(16, np.float32), usage=u.STORAGE)  # header 0: no map
        self.no_lut = device.create_buffer_with_data(data=np.zeros(12, np.float32), usage=u.STORAGE)   # size 0: no LUT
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

    @staticmethod
    def _entry(binding, buf, size=None):
        return {'binding': binding, 'resource': {'buffer': buf, 'offset': 0, 'size': buf.size if size is None else size}}

    def _film_map(self, px, w, h, fixed, air, scale, geom):
        """Build the film map (halation and glow light) on the GPU: the whole base `px` (H x W x 8, no margin)
        area-averaged to the map's size (OpenCV INTER_AREA = film_shrink in the preview), developed by film_scene,
        blurred by the film_pass steps. `fixed` = the bind group entries every develop entry point reads
        (parameters, skin blur, masks, LUT). Returns the map's buffer, bound as binding 9 of the render."""
        dev, u = self.device, wgpu.BufferUsage
        m = film_plan(w, h, self.film_edge)
        hw, hh = m['hw'], m['hh']
        small = px if (hw, hh) == (w, h) else np.concatenate([cv2.resize(np.ascontiguousarray(px[..., i:i + 4]), (hw, hh), interpolation=cv2.INTER_AREA)
                                                              for i in (0, 4)], axis=2)  # OpenCV resizes up to 4 channels
        small_buf = self._buffer('film-src', small.nbytes, u.STORAGE | u.COPY_DST)
        dev.queue.write_buffer(small_buf, 0, np.ascontiguousarray(small, np.float32).tobytes())
        film = self._buffer('film', m['rows'] * 16, u.STORAGE | u.COPY_DST)
        dev.queue.write_buffer(film, 0, np.array([hw, hh, m['gw'], m['gh']], np.float32).tobytes())
        frame = self._buffer('film-frame', FRAME_BYTES, u.UNIFORM | u.COPY_DST)
        bw, bh = fixed['blur_size']
        dev.queue.write_buffer(frame, 0, struct.pack('<4f12I8f20f', hw, hh, 0, 0, hw, hh, bw, bh, 0, 0, 0, hh, 0, 0, 0, hw,
                                                     *air, scale * hw / w, 0, 0, 0, *geom))
        steps = [(0, m['scene'], hw, hh, hw, hh, 0, 0)] + film_steps(m)
        uniforms = []
        for i, step in enumerate(steps):
            buf = self._buffer('film-pass-%d' % i, 32, u.UNIFORM | u.COPY_DST)
            dev.queue.write_buffer(buf, 0, struct.pack('<8I', *step))
            uniforms.append(buf)
        encoder = dev.create_command_encoder()
        compute = encoder.begin_compute_pass()
        compute.set_pipeline(self.film_scene)
        compute.set_bind_group(0, dev.create_bind_group(layout=self.film_scene.get_bind_group_layout(0), entries=[
            *fixed['entries'], self._entry(1, frame, FRAME_BYTES), self._entry(2, small_buf), self._entry(5, film),
            self._entry(9, self.no_film), self._entry(12, uniforms[0])]))
        compute.dispatch_workgroups((hw + 15) // 16, (hh + 15) // 16)
        compute.set_pipeline(self.film_pass)
        for step, buf in zip(steps[1:], uniforms[1:]):
            compute.set_bind_group(0, dev.create_bind_group(layout=self.film_pass.get_bind_group_layout(0), entries=[
                fixed['entries'][0], self._entry(5, film), self._entry(12, buf)]))
            compute.dispatch_workgroups((step[2] + 15) // 16, (step[3] + 15) // 16)
        compute.end()
        dev.queue.submit([encoder.finish()])
        return film

    def develop(self, img, recipe, fmt, dither=False, aux=None, airlight=None, scale=1.0, geometry=None, rasters=None,
                lut=None, hdr_stops=0.0):
        """Scene-referred linear Rec.2020 (H x W x 3 float32) -> display-encoded sRGB floats in [0, 1].
        aux is the engine's detail_layers() output (H x W x 4), needed for texture, clarity, dehaze, defringe.
        scale is base pixels per full-resolution pixel (sizes the sharpening radius). geometry is the framing as
        engine.geometry_params() gives it, so masks land where they were drawn. rasters: the AI masks' rasters
        (local_edits.load_rasters). lut: the recipe's LUT (film.read_lut), if it has one. hdr_stops > 0 (HDR
        exports) also returns the HDR gain per pixel (H x W, 0..1 of hdr_stops; hdr_gain() in develop.wgsl)."""
        h, w = img.shape[:2]
        air = list(airlight or (0.0, 0.0, 0.0)) + [1.0 if aux is not None else 0.0]
        geom = list(geometry or NO_GEOMETRY)
        masks = local_edits.pack_masks(recipe.get('masks'), rasters)
        recipe = {**recipe, 'hdrStops': float(hdr_stops)}
        out = np.empty((h, w, 3), np.float32)
        gain = np.empty((h, w), np.float32) if hdr_stops > 0 else None
        blur = oklab_blur(img) if needs_blur(recipe) else None
        # Every pixel's base data (RGB + detail layers), padded by MARGIN so tiles can read their neighbours.
        px = np.zeros((h, w, 8), np.float32)
        px[..., :3] = img
        if aux is None:
            px[..., 6] = 1.0
        else:
            px[..., 3] = aux[..., 0]
            px[..., 4:7] = aux[..., 1:4]
        m = MARGIN
        px_all = np.pad(px, ((m, m), (m, m), (0, 0)), mode='edge')
        lut_rows = pack_lut(lut) if lut is not None and recipe.get('lut') else None
        with self.lock:
            self._ensure()
            dev, u = self.device, wgpu.BufferUsage
            dev.queue.write_buffer(self.params_buf, 0, build_params(recipe, fmt, self.layout, self.slots, lut_rows is not None).tobytes())
            if blur is None:
                blur_buf, bw, bh = self.no_blur, 0, 0
            else:
                data, bw, bh = blur
                blur_buf = self._buffer('blur', data.nbytes, u.STORAGE | u.COPY_DST)
                dev.queue.write_buffer(blur_buf, 0, data.tobytes())
            mask_buf = self._buffer('masks', masks.nbytes, u.STORAGE | u.COPY_DST)
            dev.queue.write_buffer(mask_buf, 0, masks.tobytes())
            lut_buf = self.no_lut
            if lut_rows is not None:
                lut_buf = self._buffer('lut', lut_rows.nbytes, u.STORAGE | u.COPY_DST)
                dev.queue.write_buffer(lut_buf, 0, lut_rows.tobytes())
            fixed = {'blur_size': (bw, bh), 'entries': [self._entry(0, self.params_buf), self._entry(3, blur_buf),
                                                          self._entry(8, mask_buf), self._entry(10, lut_buf)]}
            film = self._film_map(px, w, h, fixed, air, scale, geom) if film_on(recipe) else self.no_film
            del px
            tw, th = min(TILE, w), min(TILE, h)
            src_buf = self._buffer('src', (tw + 2 * m) * (th + 2 * m) * 32, u.STORAGE | u.COPY_DST)
            out_buf = self._buffer('out', tw * th * 16, u.STORAGE | u.COPY_SRC)
            group = dev.create_bind_group(layout=self.pipeline.get_bind_group_layout(0), entries=[
                *fixed['entries'], self._entry(1, self.frame_buf, FRAME_BYTES), self._entry(2, src_buf),
                self._entry(5, out_buf), self._entry(9, film)])
            flags = (FLAG_DITHER if dither else 0) | (FLAG_HDR if gain is not None else 0)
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
                    data = np.frombuffer(dev.queue.read_buffer(out_buf, 0, cw * ch * 16), np.float32).reshape(ch, cw, 4)
                    out[y0:y0 + ch, x0:x0 + cw] = data[..., :3]
                    if gain is not None:
                        gain[y0:y0 + ch, x0:x0 + cw] = data[..., 3]
        return out if gain is None else (out, gain)


GPU = GpuDevelop()
