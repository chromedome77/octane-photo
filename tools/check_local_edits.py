"""Checks for masks and healing (local_edits.py, heal.py, develop.wgsl's mask mapping). No library is touched.

    .venv\\Scripts\\python.exe tools\\check_local_edits.py

1. The shader's output -> source mapping (engine.geometry_params + sensor_pos, mirrored by local_edits.to_source) lands
   where engine._geometry really takes each pixel from, for crop, straighten, perspective and distortion.
2. buildMasks() in gpu-preview.html (run with node) and local_edits.pack_masks() produce identical buffers, AI mask
   rasters included.
3. The recipe schema rejects malformed masks and spots.
4. Heal keeps the source's texture, matches the surroundings' brightness and leaves no seam; clone copies.
5. On the GPU (develop.wgsl through gpu_engine), luminance range, colour range and AI raster components select what a
   NumPy model of them selects, with add / subtract / intersect and invert, and an AI raster stays on the photo
   through crop and straighten. An AI raster survives New photo from crop (reframe_rasters).
"""
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import engine  # noqa: E402
import heal  # noqa: E402
import local_edits  # noqa: E402
import server  # noqa: E402

failures = []


def check(ok, what):
    print(('ok   ' if ok else 'FAIL ') + what)
    if not ok:
        failures.append(what)


def geometry():
    framings = ({'rotation': 6.5, 'crop': {'x': 0.12, 'y': 0.08, 'w': 0.7, 'h': 0.75}},
                {'tfVertical': 30, 'tfHorizontal': -15, 'distortion': 40, 'rotation': -3, 'crop': {'x': 0.2, 'y': 0.1, 'w': 0.5, 'h': 0.6}},
                {'distortion': -60, 'tfAspect': 40, 'tfScale': 120, 'tfOffsetX': 20})
    for w, h in ((1200, 800), (800, 1200), (6000, 4000)):
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        img = np.dstack([(xs + 0.5) / w, (ys + 0.5) / h, np.zeros_like(xs)])   # every pixel holds its own position
        for rec in framings:
            r = engine.Recipe(rec)
            g = engine.geometry_params(r, w, h)
            out = engine.Engine._geometry(img.copy(), r)
            oh, ow = out.shape[:2]
            yy, xx = np.mgrid[0:oh:7, 0:ow:7]
            o = np.column_stack([(xx.ravel() + 0.5) / ow, (yy.ravel() + 0.5) / oh])
            pred = local_edits.to_source(g, o)
            inside = (pred > 0.01).all(1) & (pred < 0.99).all(1)   # the frame border replicates edges
            err = (np.abs(pred[inside] - out[yy.ravel(), xx.ravel(), :2][inside]) * (w, h)).max()
            back = np.abs(local_edits.to_output(g, pred[inside][:400]) - o[inside][:400]).max()
            check(err < 0.01 and back < 1e-9, f'geometry {w}x{h} {sorted(rec)}: {err:.4f} px, round trip {back:.1e}')


RASTER_REFS = ['%016x' % (0x1234 + i) for i in range(4)]   # the last one is never given a raster: a missing file


def random_rasters():
    rng = np.random.default_rng(3)
    return {ref: rng.integers(0, 256, (h, w), dtype=np.uint8) for ref, (w, h) in zip(RASTER_REFS[:3], ((7, 5), (13, 9), (40, 23)))}


def random_masks(n):
    rnd = lambda a, b: round(random.uniform(a, b), 6)
    out = []
    for i in range(n):
        parts = []
        for _ in range(random.randint(0, 4)):
            kind = random.choice(['brush', 'linear', 'radial', 'luminance', 'color', 'ai'])
            mode = random.choice(['add', 'subtract', 'intersect'])
            if kind == 'luminance':
                lo = rnd(0, 100)
                parts.append({'type': kind, 'mode': mode, 'invert': random.random() < 0.3, 'lo': lo, 'hi': rnd(lo, 100),
                              'smooth': random.randint(0, 100)})
                continue
            if kind == 'color':
                parts.append({'type': kind, 'mode': mode, 'invert': random.random() < 0.3, 'refine': random.randint(0, 100),
                              'smooth': random.randint(0, 100),
                              'samples': [[rnd(0, 1.5), rnd(-0.3, 0.3), rnd(-0.3, 0.3), rnd(0, 0.2)] for _ in range(random.randint(0, 5))]})
                continue
            if kind == 'ai':
                parts.append({'type': kind, 'mode': mode, 'invert': random.random() < 0.3, 'kind': random.choice(['subject', 'sky', 'person']),
                              'ref': random.choice(RASTER_REFS)})
                continue
            if kind == 'brush':
                strokes = []
                for _ in range(random.randint(0, 3)):
                    k, auto = random.randint(1, 6), random.random() < 0.4
                    s = {'r': rnd(0.001, 0.1), 'feather': random.randint(0, 100), 'flow': random.randint(1, 100),
                         'density': random.randint(1, 100), 'erase': random.random() < 0.3, 'auto': auto,
                         'pts': [rnd(-0.2, 1.2) for _ in range(2 * k)]}
                    if auto:
                        s['col'] = [rnd(-0.3, 1.2) for _ in range(3 * k)]
                    strokes.append(s)
                parts.append({'type': kind, 'mode': mode, 'invert': random.random() < 0.3, 'strokes': strokes})
            elif kind == 'linear':
                parts.append({'type': kind, 'mode': mode, 'invert': False, **{k: rnd(0, 1) for k in ('x0', 'y0', 'x1', 'y1')}})
            else:
                parts.append({'type': kind, 'mode': mode, 'invert': True, 'cx': rnd(0, 1), 'cy': rnd(0, 1), 'rx': rnd(0.01, 0.5),
                              'ry': rnd(0.01, 0.5), 'angle': rnd(-180, 180), 'feather': random.randint(0, 100)})
        out.append({'id': f'm{i}', 'name': f'Mask {i}', 'on': random.random() < 0.8, 'invert': random.random() < 0.3,
                    'amount': random.randint(0, 200), 'parts': parts,
                    'adjust': {k: rnd(lo, hi) for k, lo, hi in local_edits.ADJUST if random.random() < 0.4}})
    return out


def packers():
    random.seed(7)
    cases = [server.validate_recipe({'masks': random_masks(random.randint(0, 6))})['masks'] for _ in range(80)]
    rasters = random_rasters()
    src = (ROOT / 'gpu-preview.html').read_text(encoding='utf-8')
    js = src[src.index('const MASK_ADJ='):src.index('G.buildMasks=buildMasks;')]
    js += ("\nconst c=JSON.parse(require('fs').readFileSync(0,'utf8'));"
           "const r=Object.fromEntries(Object.entries(c.rasters).map(([k,v])=>[k,{w:v.w,h:v.h,data:Uint8Array.from(v.data)}]));"
           "process.stdout.write(JSON.stringify(c.cases.map(m=>Array.from(buildMasks({masks:m},r).data))));")
    payload = {'cases': cases, 'rasters': {k: {'w': a.shape[1], 'h': a.shape[0], 'data': a.ravel().tolist()} for k, a in rasters.items()}}
    try:
        run = subprocess.run(['node', '-e', js], input=json.dumps(payload), capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        check(False, 'node runs buildMasks() (' + str(e)[:200] + ')')
        return
    js_out = json.loads(run.stdout)
    same = sum(np.array_equal(local_edits.pack_masks(m, rasters).ravel(), np.asarray(j, np.float32)) for m, j in zip(cases, js_out))
    check(same == len(cases), f'buildMasks() and pack_masks() identical in {same}/{len(cases)} random cases')
    kinds = {p['type'] for masks in cases for m in masks for p in m['parts']}
    check(kinds == set(local_edits.PART_TYPES), 'random cases cover every component type: ' + ', '.join(sorted(kinds)))
    # Raster samples come back out of the packing exactly (three per float, as develop.wgsl raster_at() reads them).
    a = rasters[RASTER_REFS[2]]
    v = local_edits.pack_raster(a).ravel().astype(np.uint32)
    back = np.stack([v & 255, (v >> 8) & 255, (v >> 16) & 255], 1).ravel()[:a.size]
    check(np.array_equal(back, a.ravel()), 'raster packing round-trips every 8-bit sample')


def schema():
    bad = [{'masks': [{'id': 'a', 'name': 'x', 'parts': [{'type': 'blob'}]}]}, {'masks': [{'id': 'a b', 'name': 'x'}]},
           {'masks': [{'id': 'a', 'name': 'x', 'adjust': {'exposure': 9}}]},
           {'masks': [{'id': 'a', 'name': 'x', 'parts': [{'type': 'brush', 'strokes': [{'r': 0.01, 'pts': [0.1]}]}]}]},
           {'masks': [{'id': 'a', 'name': 'x', 'parts': [{'type': 'brush', 'strokes': [{'r': 0.01, 'pts': [0.1, 0.2], 'auto': True}]}]}]},
           {'masks': [{'id': 'a', 'name': 'x'}, {'id': 'a', 'name': 'y'}]}, {'masks': [{'id': 'a', 'name': 'x', 'extra': 1}]},
           {'masks': [{'id': 'a', 'name': 'x', 'parts': [{'type': 'luminance', 'lo': 60, 'hi': 40}]}]},
           {'masks': [{'id': 'a', 'name': 'x', 'parts': [{'type': 'luminance', 'lo': 0, 'hi': 120}]}]},
           {'masks': [{'id': 'a', 'name': 'x', 'parts': [{'type': 'color', 'samples': [[0.5, 0, 0]]}]}]},
           {'masks': [{'id': 'a', 'name': 'x', 'parts': [{'type': 'color', 'samples': [[0.5, 0, 0, 0]] * 6}]}]},
           {'masks': [{'id': 'a', 'name': 'x', 'parts': [{'type': 'ai', 'kind': 'cat', 'ref': '0123456789abcdef'}]}]},
           {'masks': [{'id': 'a', 'name': 'x', 'parts': [{'type': 'ai', 'kind': 'sky', 'ref': '../meta.json'}]}]},
           {'spots': [{'mode': 'heal', 'pts': [1.5, 0.2], 'r': 0.01}]}, {'spots': [{'mode': 'smear', 'pts': [0.5, 0.2], 'r': 0.01}]}]
    rejected = 0
    for recipe in bad:
        try:
            server.validate_recipe(recipe)
        except ValueError:
            rejected += 1
    check(rejected == len(bad), f'schema rejects {rejected}/{len(bad)} malformed masks and spots')
    ok = server.validate_recipe({'masks': random_masks(3), 'spots': [{'mode': 'clone', 'pts': [0.4, 0.5, 0.45, 0.5], 'r': 0.01}]})
    check(len(ok['spots']) == 1 and ok['spots'][0]['feather'] == 50, 'schema fills spot defaults')


def healing():
    rng = np.random.default_rng(1)
    h, w = 600, 900
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    grain = np.exp2(rng.normal(0, 0.25, (h, w)).astype(np.float32))
    lum = (0.05 + 0.25 * xs / w) * grain
    img = np.dstack([lum, lum * 0.9, lum * 0.7]).astype(np.float32)
    dist = np.hypot(xs - 450, ys - 300)
    img[dist < 18] *= 0.25                                           # a dark blemish
    spot = {'mode': 'heal', 'pts': [450 / w, 300 / h], 'r': 25 / 900, 'feather': 40, 'opacity': 100, 'dx': -80 / w, 'dy': 0.0}
    out = heal.apply_spots(img, [spot])
    hp = lambda a: (lambda y: y - cv2.GaussianBlur(y, (0, 0), 3))(np.log2(a.mean(axis=2) + 1e-4))
    mean = lambda a, m: float(np.log2(a[m].mean(axis=1)).mean())
    tex_in, tex_src = hp(out)[dist < 12].std(), hp(img)[np.hypot(xs - 370, ys - 300) < 12].std()
    check(abs(tex_in - tex_src) < 0.03, f'heal keeps the source texture ({tex_in:.3f} vs {tex_src:.3f})')
    ring = (dist > 30) & (dist < 40)
    check(abs(mean(out, dist < 12) - mean(img, ring)) < 0.1, f'heal matches the surroundings ({mean(out, dist < 12):.2f} vs {mean(img, ring):.2f} log2)')
    seam = abs(mean(out, (dist > 23) & (dist < 25)) - mean(out, (dist > 25) & (dist < 27)))
    check(seam < 0.05, f'no seam at the spot edge ({seam:.3f} log2)')
    clone = heal.apply_spots(img, [{**spot, 'mode': 'clone', 'feather': 0}])
    check(np.allclose(clone[300, 450], img[300, 370]), 'clone copies the source')
    brushed = heal.apply_spots(img, [{**spot, 'pts': [400 / w, 250 / h, 500 / w, 350 / h], 'r': 12 / 900}])
    check(bool(np.isfinite(brushed).all()) and not np.array_equal(brushed, img), 'brushed spot heals')


# ---------------------------------------------------------------- range and AI components on the GPU
M709_2020 = np.array([[0.627403954, 0.329282997, 0.043313049], [0.069097268, 0.919540411, 0.011362321],
                      [0.016391421, 0.088013317, 0.895595262]])
LUM2020 = np.array([0.2627002, 0.6779981, 0.0593017])


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def oklab(rgb2020):
    from gpu_engine import OK_M1, OK_M2
    return np.cbrt(rgb2020 @ OK_M1.T.astype(np.float64)) @ OK_M2.T.astype(np.float64)


def model_luminance(p, rgb):
    """develop.wgsl luminance_cover() for a JPEG-style photo (standard view, global exposure 0: the key is L* of Y)."""
    y = np.maximum(rgb @ LUM2020, 0)
    k = np.where(y > 0.008856, 1.16 * np.cbrt(y) - 0.16, y * 9.033)
    f = max(p['smooth'] / 100 * 0.3, 0.004)
    return ss(p['lo'] / 100 - f, p['lo'] / 100, k) * (1 - ss(p['hi'] / 100, p['hi'] / 100 + f, k))


def model_color(p, rgb):
    """develop.wgsl color_cover()."""
    lab = oklab(rgb)
    tol, soft = 0.02 + (p['refine'] / 100) ** 2 * 0.22, p['smooth'] / 100 * 0.9
    q = lab[..., 1:] / np.maximum(lab[..., :1], 0.08)
    v = np.zeros(rgb.shape[:-1])
    for L, a, b, spread in p['samples']:
        d = np.hypot(*(q - np.array([a, b]) / max(L, 0.08)).transpose(2, 0, 1)) + 0.25 * np.abs(lab[..., 0] - L)
        t = tol + spread
        v = np.maximum(v, 1 - ss(t * (1 - soft), t * (1 + soft) + 1e-4, d))
    return v


def model_raster(a, geom, w, h):
    """develop.wgsl raster_cover() at every output pixel of a w x h image framed by `geom`."""
    ys, xs = np.mgrid[0:h, 0:w]
    s = local_edits.to_source(geom, np.column_stack([(xs.ravel() + 0.5) / w, (ys.ravel() + 0.5) / h]))
    u = np.clip(s * (a.shape[1], a.shape[0]) - 0.5, 0, (a.shape[1] - 1, a.shape[0] - 1))
    i0 = np.floor(u).astype(int)
    i1 = np.minimum(i0 + 1, (a.shape[1] - 1, a.shape[0] - 1))
    f = u - i0
    at = lambda i, j: a[j, i].astype(np.float64)
    top = at(i0[:, 0], i0[:, 1]) * (1 - f[:, 0]) + at(i1[:, 0], i0[:, 1]) * f[:, 0]
    bottom = at(i0[:, 0], i1[:, 1]) * (1 - f[:, 0]) + at(i1[:, 0], i1[:, 1]) * f[:, 0]
    return ((top * (1 - f[:, 1]) + bottom * f[:, 1]) / 255).reshape(h, w)


def combine(parts_cov, parts, invert=False):
    mv = 0.0
    for v, p in zip(parts_cov, parts):
        v = 1 - v if p.get('invert') else v
        mv = {'add': lambda: np.maximum(mv, v), 'subtract': lambda: mv * (1 - v), 'intersect': lambda: mv * v}[p.get('mode', 'add')]()
    return 1 - mv if invert else mv


def gpu_coverage(img709, parts, geom=None, rasters=None, invert=False):
    """Develop a JPEG-style image with one mask (Exposure +1) and without; the mask's coverage is log2 of the ratio
    (the standard view is linear below its knee, so the picture stays below 0.82 there)."""
    from gpu_engine import GPU
    img = np.ascontiguousarray(img709 @ M709_2020.T, np.float32)
    mask = {'id': 'm', 'name': 'm', 'invert': invert, 'adjust': {'exposure': 1}, 'parts': parts}
    rec = server.validate_recipe({'masks': [mask]})
    plain = GPU.develop(img, server.validate_recipe({}), 'JPEG', geometry=geom)
    out = GPU.develop(img, rec, 'JPEG', geometry=geom, rasters=rasters)
    dec = lambda d: np.where(d <= 0.04045, d / 12.92, ((d + 0.055) / 1.055) ** 2.4)
    return np.log2(np.maximum(dec(out.astype(np.float64)).max(2), 1e-9) / np.maximum(dec(plain.astype(np.float64)).max(2), 1e-9)), img.astype(np.float64)


def ranges_on_gpu():
    try:
        from gpu_engine import GPU
        GPU._ensure()
    except Exception as e:
        check(False, 'GPU available for the shader checks (' + str(e)[:160] + ')')
        return
    h, w = 90, 240
    # A grey ramp (luminance) and a grid of six hues at many brightness levels (colour), all inside sRGB below 0.36.
    ramp = np.repeat(np.geomspace(0.0015, 0.34, w)[None, :, None], h, 0) * np.ones(3)
    hues = np.array([[0.8, 0.2, 0.15], [0.85, 0.55, 0.2], [0.3, 0.7, 0.25], [0.2, 0.55, 0.75], [0.25, 0.3, 0.85], [0.6, 0.25, 0.7]])
    grid = hues[(np.arange(w) // 40) % 6][None, :, :] * np.geomspace(0.01, 0.4, h)[:, None, None]
    lum = {'type': 'luminance', 'mode': 'add', 'lo': 22, 'hi': 48, 'smooth': 30}
    got, rgb = gpu_coverage(ramp, [lum])
    want = model_luminance(server.validate_recipe({'masks': [{'id': 'm', 'name': 'm', 'parts': [lum]}]})['masks'][0]['parts'][0], rgb)
    check(np.abs(got - want).max() < 0.01 and want.max() > 0.99 and want.min() < 0.01,
          f'luminance range on the GPU matches the model (max error {np.abs(got - want).max():.4f})')
    sky = oklab(np.array([0.2, 0.55, 0.75]) * 0.12 @ M709_2020.T)
    col = {'type': 'color', 'mode': 'add', 'refine': 45, 'smooth': 40, 'samples': [[*sky, 0.0]]}
    got, rgb = gpu_coverage(grid, [col])
    want = model_color(server.validate_recipe({'masks': [{'id': 'm', 'name': 'm', 'parts': [col]}]})['masks'][0]['parts'][0], rgb)
    blue = (np.arange(w) // 40) % 6 == 3
    near = np.abs(np.log2(np.geomspace(0.01, 0.4, h) / 0.12)) < 1.5   # rows within 1.5 EV of the sample
    check(np.abs(got - want).max() < 0.01, f'colour range on the GPU matches the model (max error {np.abs(got - want).max():.4f})')
    check(want[near][:, blue].min() > 0.95 and want[:, blue].min() > 0.75 and want[:, ~blue].max() < 0.05,
          'colour range picks one hue in light and shade (%.2f within 1.5 EV, %.2f at 5 EV, %.2f other hues)'
          % (want[near][:, blue].min(), want[:, blue].min(), want[:, ~blue].max()))
    # AI raster: a soft disc in the unframed photo, seen through a straightened crop.
    rh, rw = 48, 72
    yy, xx = np.mgrid[0:rh, 0:rw]
    raster = (255 * np.clip(1.5 - np.hypot(xx - 40, yy - 22) / 6, 0, 1)).astype(np.uint8)
    framing = engine.Recipe({'rotation': 8, 'crop': {'x': 0.15, 'y': 0.1, 'w': 0.7, 'h': 0.75}})
    geom = engine.geometry_params(framing, 3000, 2000)
    ref = '00000000000000aa'
    ai = {'type': 'ai', 'mode': 'add', 'kind': 'subject', 'ref': ref}
    grey = np.full((h, w, 3), 0.1)
    got, _ = gpu_coverage(grey, [ai], geom, {ref: raster})
    want = model_raster(raster, geom, w, h)
    check(np.abs(got - want).max() < 0.01 and want.max() > 0.9,
          f'AI raster on the GPU lands through crop and straighten (max error {np.abs(got - want).max():.4f})')
    got, _ = gpu_coverage(grey, [ai], geom, {})
    check(np.abs(got).max() < 1e-4, 'an AI component whose raster is missing selects nothing')
    # All three together: luminance add, colour intersect (inverted), AI subtract; the whole mask inverted.
    parts = [{**lum, 'lo': 5, 'hi': 70}, {**col, 'mode': 'intersect', 'invert': True}, {**ai, 'mode': 'subtract'}]
    got, rgb = gpu_coverage(grid, parts, geom, {ref: raster}, invert=True)
    valid = server.validate_recipe({'masks': [{'id': 'm', 'name': 'm', 'parts': parts}]})['masks'][0]['parts']
    want = combine([model_luminance(valid[0], rgb), model_color(valid[1], rgb), model_raster(raster, geom, w, h)], valid, invert=True)
    check(np.abs(got - want).max() < 0.01, f'add / intersect / subtract / invert combine as modelled (max error {np.abs(got - want).max():.4f})')


def reframe_check():
    import tempfile
    rh, rw = 400, 600
    yy, xx = np.mgrid[0:rh, 0:rw]
    raster = (255 * (np.hypot(xx - 350, yy - 180) < 60)).astype(np.uint8)
    framing = engine.Recipe({'rotation': -5, 'crop': {'x': 0.2, 'y': 0.15, 'w': 0.6, 'h': 0.7}})
    geom = engine.geometry_params(framing, 3000, 2000)
    x0, y0, x1, y1 = engine.crop_box(3000, 2000, framing.crop)
    with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
        ref = local_edits.save_raster(src, raster)
        masks = [{'id': 'm', 'name': 'm', 'parts': [{'type': 'ai', 'mode': 'add', 'invert': False, 'kind': 'sky', 'ref': ref}]}]
        moved = local_edits.reframe_rasters(masks, geom, src, dst, (x1 - x0) / (y1 - y0))
        new = local_edits.read_raster(dst, moved[0]['parts'][0]['ref'])
        # Where the new photo's pixels came from in the old photo, the old raster's value; the new raster agrees.
        want = (255 * model_raster(raster, geom, new.shape[1], new.shape[0])).round()
        err = np.abs(new.astype(float) - want)
        check(new.shape[1] == rw and err.max() <= 1 and (new > 128).mean() > 0.02,
              f'AI raster follows New photo from crop ({new.shape[1]}x{new.shape[0]}, max error {err.max():.0f} levels)')
        check(local_edits.read_raster(src, ref) is not None and local_edits.load_rasters(src, masks)[ref].shape == raster.shape,
              'AI raster saved and read back by ref')


if __name__ == '__main__':
    geometry()
    packers()
    schema()
    healing()
    ranges_on_gpu()
    reframe_check()
    print('\n' + ('all checks passed' if not failures else f'{len(failures)} failed'))
    sys.exit(1 if failures else 0)
