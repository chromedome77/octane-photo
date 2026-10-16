"""Checks for masks and healing (local_edits.py, heal.py, develop.wgsl's mask mapping). No library is touched.

    .venv\\Scripts\\python.exe tools\\check_local_edits.py

1. The shader's output -> source mapping (engine.geometry_params + sensor_pos, mirrored by local_edits.to_source) lands
   where engine._geometry really takes each pixel from, for crop, straighten, perspective and distortion.
2. buildMasks() in gpu-preview.html (run with node) and local_edits.pack_masks() produce identical buffers.
3. The recipe schema rejects malformed masks and spots.
4. Heal keeps the source's texture, matches the surroundings' brightness and leaves no seam; clone copies.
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


def random_masks(n):
    rnd = lambda a, b: round(random.uniform(a, b), 6)
    out = []
    for i in range(n):
        parts = []
        for _ in range(random.randint(0, 4)):
            kind, mode = random.choice(['brush', 'linear', 'radial']), random.choice(['add', 'subtract', 'intersect'])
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
    cases = [server.validate_recipe({'masks': random_masks(random.randint(0, 6))})['masks'] for _ in range(60)]
    src = (ROOT / 'gpu-preview.html').read_text(encoding='utf-8')
    js = src[src.index('const MASK_ADJ='):src.index('G.buildMasks=buildMasks;')]
    js += "\nconst c=JSON.parse(require('fs').readFileSync(0,'utf8'));process.stdout.write(JSON.stringify(c.map(m=>Array.from(buildMasks({masks:m}).data))));"
    try:
        run = subprocess.run(['node', '-e', js], input=json.dumps(cases), capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        check(False, 'node runs buildMasks() (' + str(e)[:200] + ')')
        return
    js_out = json.loads(run.stdout)
    same = sum(np.array_equal(local_edits.pack_masks(m).ravel(), np.asarray(j, np.float32)) for m, j in zip(cases, js_out))
    check(same == len(cases), f'buildMasks() and pack_masks() identical in {same}/{len(cases)} random cases')


def schema():
    bad = [{'masks': [{'id': 'a', 'name': 'x', 'parts': [{'type': 'blob'}]}]}, {'masks': [{'id': 'a b', 'name': 'x'}]},
           {'masks': [{'id': 'a', 'name': 'x', 'adjust': {'exposure': 9}}]},
           {'masks': [{'id': 'a', 'name': 'x', 'parts': [{'type': 'brush', 'strokes': [{'r': 0.01, 'pts': [0.1]}]}]}]},
           {'masks': [{'id': 'a', 'name': 'x', 'parts': [{'type': 'brush', 'strokes': [{'r': 0.01, 'pts': [0.1, 0.2], 'auto': True}]}]}]},
           {'masks': [{'id': 'a', 'name': 'x'}, {'id': 'a', 'name': 'y'}]}, {'masks': [{'id': 'a', 'name': 'x', 'extra': 1}]},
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


if __name__ == '__main__':
    geometry()
    packers()
    schema()
    healing()
    print('\n' + ('all checks passed' if not failures else f'{len(failures)} failed'))
    sys.exit(1 if failures else 0)
