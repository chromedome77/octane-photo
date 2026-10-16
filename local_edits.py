"""Local edits in the recipe: masks (brush strokes, linear and radial gradients with their own sliders) and healing
spots (Lightroom's Remove tool, heal or clone).

Both are vector data in normalised coordinates of the uncropped, unrotated photo: x and y run 0..1 across its width
and height, and radii are fractions of its long edge. A crop, straighten, perspective or lens change never moves them;
develop.wgsl maps every output pixel back to these coordinates (Frame.g0..g4, from engine.geometry_params).

- validate_masks / validate_spots: the recipe schema (server.validate_recipe).
- pack_masks: masks -> the GPU's maskData rows (mirrors buildMasks() in gpu-preview.html; layout in develop.wgsl).
- needs_detail: whether masks need the base's detail layers on export.
- to_output / reframe: move masks and spots into a new photo's frame (New photo from crop).
"""
import math
import re

import numpy as np

# Mask sliders: (key, low, high). Order = the 16 values per mask in maskData (develop.wgsl masks_local()).
ADJUST = (('exposure', -4, 4), ('contrast', -100, 100), ('highlights', -100, 100), ('shadows', -100, 100),
          ('whites', -100, 100), ('blacks', -100, 100), ('temperature', -100, 100), ('tint', -100, 100),
          ('texture', -100, 100), ('clarity', -100, 100), ('dehaze', -100, 100), ('saturation', -100, 100),
          ('sharpness', -100, 100), ('noise', 0, 100), ('colorHue', 0, 360), ('colorSat', 0, 100))
ADJUST_KEYS = tuple(k for k, _, _ in ADJUST)
PART_TYPES = {'brush': 0, 'linear': 1, 'radial': 2}
MODES = {'add': 0, 'subtract': 1, 'intersect': 2}
MAX_MASKS, MAX_PARTS, MAX_STROKES, MAX_STROKE_POINTS = 32, 16, 2000, 2000
MAX_SPOTS, MAX_SPOT_POINTS = 500, 1000
MAX_POINTS = 120_000          # all strokes and spots of one photo together
POS = (-1.0, 2.0)             # positions may sit a little outside the photo (a gradient line, a brush edge)
ID_RE = re.compile(r'[A-Za-z0-9_-]{1,24}')
# Keys the editor's looks, presets and copy/paste must leave alone: they belong to this photo's pixels.
LOCAL_KEYS = ('masks', 'spots')


def _num(v, low, high, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not low <= v <= high:
        raise ValueError('Invalid ' + what)
    return v


def _flag(v, what):
    if not isinstance(v, bool):
        raise ValueError('Invalid ' + what)
    return v


def _points(v, what, max_points, stride=2, low=POS[0], high=POS[1]):
    if not isinstance(v, list) or not v or len(v) % stride or len(v) // stride > max_points:
        raise ValueError('Invalid ' + what)
    for x in v:
        _num(x, low, high, what)
    return list(v)


def _keys(d, allowed, what):
    if not isinstance(d, dict) or any(k not in allowed for k in d):
        raise ValueError('Invalid ' + what)


def validate_stroke(s):
    _keys(s, {'r', 'feather', 'flow', 'density', 'erase', 'auto', 'pts', 'col'}, 'brush stroke')
    out = {'r': _num(s.get('r'), 0.0001, 0.5, 'brush size'), 'feather': _num(s.get('feather', 50), 0, 100, 'brush feather'),
           'flow': _num(s.get('flow', 100), 1, 100, 'brush flow'), 'density': _num(s.get('density', 100), 1, 100, 'brush density'),
           'erase': _flag(s.get('erase', False), 'erase flag'), 'auto': _flag(s.get('auto', False), 'Auto Mask flag'),
           'pts': _points(s.get('pts'), 'brush stroke points', MAX_STROKE_POINTS)}
    if out['auto']:
        out['col'] = _points(s.get('col'), 'Auto Mask colours', MAX_STROKE_POINTS, 3, -8.0, 8.0)
        if len(out['col']) // 3 != len(out['pts']) // 2:
            raise ValueError('Invalid Auto Mask colours')
    return out


def validate_part(p):
    if not isinstance(p, dict) or p.get('type') not in PART_TYPES:
        raise ValueError('Invalid mask component')
    kind = p['type']
    common = {'type': kind, 'mode': p.get('mode', 'add'), 'invert': _flag(p.get('invert', False), 'component invert')}
    if common['mode'] not in MODES:
        raise ValueError('Invalid mask component mode')
    if kind == 'brush':
        _keys(p, {'type', 'mode', 'invert', 'strokes'}, 'brush component')
        strokes = p.get('strokes', [])
        if not isinstance(strokes, list) or len(strokes) > MAX_STROKES:
            raise ValueError('Invalid brush strokes')
        return {**common, 'strokes': [validate_stroke(s) for s in strokes]}
    if kind == 'linear':
        _keys(p, {'type', 'mode', 'invert', 'x0', 'y0', 'x1', 'y1'}, 'linear gradient')
        return {**common, **{k: _num(p.get(k), *POS, 'linear gradient') for k in ('x0', 'y0', 'x1', 'y1')}}
    _keys(p, {'type', 'mode', 'invert', 'cx', 'cy', 'rx', 'ry', 'angle', 'feather'}, 'radial gradient')
    return {**common, 'cx': _num(p.get('cx'), *POS, 'radial gradient'), 'cy': _num(p.get('cy'), *POS, 'radial gradient'),
            'rx': _num(p.get('rx'), 0.0005, 4, 'radial gradient size'), 'ry': _num(p.get('ry'), 0.0005, 4, 'radial gradient size'),
            'angle': _num(p.get('angle', 0), -360, 360, 'radial gradient angle'),
            'feather': _num(p.get('feather', 50), 0, 100, 'radial gradient feather')}


def validate_mask(m):
    _keys(m, {'id', 'name', 'on', 'invert', 'amount', 'adjust', 'parts'}, 'mask')
    ident, name = m.get('id'), m.get('name', 'Mask')
    if not isinstance(ident, str) or not ID_RE.fullmatch(ident):
        raise ValueError('Invalid mask id')
    if not isinstance(name, str) or not 1 <= len(name) <= 60 or not name.isprintable():
        raise ValueError('Invalid mask name')
    adjust = m.get('adjust', {})
    _keys(adjust, set(ADJUST_KEYS), 'mask adjustments')
    parts = m.get('parts', [])
    if not isinstance(parts, list) or len(parts) > MAX_PARTS:
        raise ValueError('Invalid mask components')
    return {'id': ident, 'name': name, 'on': _flag(m.get('on', True), 'mask visibility'),
            'invert': _flag(m.get('invert', False), 'mask invert'), 'amount': _num(m.get('amount', 100), 0, 200, 'mask amount'),
            'adjust': {k: _num(adjust.get(k, 0), lo, hi, 'mask ' + k) for k, lo, hi in ADJUST},
            'parts': [validate_part(p) for p in parts]}


def validate_spot(s):
    _keys(s, {'mode', 'pts', 'r', 'feather', 'opacity', 'dx', 'dy'}, 'healing spot')
    if s.get('mode', 'heal') not in ('heal', 'clone'):
        raise ValueError('Invalid healing mode')
    return {'mode': s.get('mode', 'heal'), 'pts': _points(s.get('pts'), 'healing spot points', MAX_SPOT_POINTS, 2, 0.0, 1.0),
            'r': _num(s.get('r'), 0.0002, 0.25, 'healing spot size'), 'feather': _num(s.get('feather', 50), 0, 100, 'healing feather'),
            'opacity': _num(s.get('opacity', 100), 0, 100, 'healing opacity'),
            'dx': _num(s.get('dx', 0), -1, 1, 'healing source'), 'dy': _num(s.get('dy', 0), -1, 1, 'healing source')}


def validate_masks(value):
    if not isinstance(value, list) or len(value) > MAX_MASKS:
        raise ValueError('Invalid masks')
    out = [validate_mask(m) for m in value]
    if len({m['id'] for m in out}) != len(out):
        raise ValueError('Duplicate mask id')
    return out


def validate_spots(value):
    if not isinstance(value, list) or len(value) > MAX_SPOTS:
        raise ValueError('Invalid healing spots')
    return [validate_spot(s) for s in value]


def count_points(masks, spots):
    n = sum(len(s['pts']) // 2 for m in masks for p in m['parts'] if p['type'] == 'brush' for s in p['strokes'])
    return n + sum(len(s['pts']) // 2 for s in spots)


def validate(value):
    """(masks, spots) of a recipe dict, validated; raises ValueError."""
    masks, spots = validate_masks(value.get('masks', [])), validate_spots(value.get('spots', []))
    if count_points(masks, spots) > MAX_POINTS:
        raise ValueError('Too many brush points: merge or delete some masks or spots')
    return masks, spots


# ---------------------------------------------------------------- GPU packing
def pack_masks(masks):
    """Visible masks -> float32 rows of 4 (develop.wgsl maskData). Mirrors buildMasks() in gpu-preview.html."""
    rows, count, auto = [[0.0, 0.0, 0.0, 0.0]], 0, 0.0
    for m in masks or []:
        if not m.get('on', True):
            continue
        adj = m.get('adjust', {})
        body = []
        for p in m.get('parts', []):
            kind = PART_TYPES[p['type']]
            data = []
            if kind == 0:
                strokes = p.get('strokes', [])
                data.append([len(strokes), 0, 0, 0])
                for s in strokes:
                    pts = s['pts']
                    xs, ys = pts[0::2], pts[1::2]
                    n = len(xs)
                    data.append([min(xs), min(ys), max(xs), max(ys)])
                    data.append([s['r'], s.get('feather', 50) / 100, s.get('flow', 100) / 100, s.get('density', 100) / 100])
                    data.append([1.0 if s.get('erase') else 0.0, 1.0 if s.get('auto') else 0.0, n, 0])
                    if s.get('auto'):
                        auto = 1.0
                        col = s['col']
                        for i in range(n):
                            data.append([xs[i], ys[i], col[3 * i], col[3 * i + 1]])
                            data.append([col[3 * i + 2], 0, 0, 0])
                    else:
                        data.extend([xs[i], ys[i], 0, 0] for i in range(n))
            elif kind == 1:
                data.append([p['x0'], p['y0'], p['x1'], p['y1']])
            else:
                a = math.radians(p.get('angle', 0))
                data.append([p['cx'], p['cy'], p['rx'], p['ry']])
                data.append([math.cos(a), math.sin(a), p.get('feather', 50) / 100, 0])
            body.append([kind, MODES[p.get('mode', 'add')], 1.0 if p.get('invert') else 0.0, len(data) + 1])
            body.extend(data)
        values = [float(adj.get(k, 0)) for k in ADJUST_KEYS]
        rows.append([m.get('amount', 100) / 100, 1.0 if m.get('invert') else 0.0, len(m.get('parts', [])), len(body) + 5])
        rows.extend(values[i:i + 4] for i in range(0, 16, 4))
        rows.extend(body)
        count += 1
    rows[0] = [count, auto, 0, 0]
    return np.asarray(rows, np.float32).reshape(-1, 4)


def needs_detail(recipe):
    """Masks that use texture, clarity, dehaze or Auto Mask need the base's detail layers."""
    for m in recipe.get('masks') or []:
        if not m.get('on', True):
            continue
        adj = m.get('adjust', {})
        if any(adj.get(k) for k in ('texture', 'clarity', 'dehaze')):
            return True
        if any(s.get('auto') for p in m.get('parts', []) if p.get('type') == 'brush' for s in p.get('strokes', [])):
            return True
    return False


# ---------------------------------------------------------------- moving local edits into a new frame
def to_source(geom, o):
    """develop.wgsl sensor_pos() on N x 2 normalised output positions: output -> source (normalised)."""
    g = np.asarray(geom, np.float64)
    H, crop, s = g[:12].reshape(3, 4)[:, :3], g[12:16], g[16]
    o = np.atleast_2d(np.asarray(o, np.float64))
    q = np.column_stack([crop[0] + o[:, 0] * crop[2], crop[1] + o[:, 1] * crop[3], np.ones(len(o))])
    h = q @ H.T
    t = h[:, :2] / h[:, 2:3]
    if s:
        pp = t * 2 - 1
        t = 0.5 + 0.5 * pp * ((1 + s * (pp * pp).sum(axis=1, keepdims=True) * 0.5) / (1 + max(s, 0.0)))
    return t


def to_output(geom, src, iterations=24):
    """Inverse of to_source(): source positions -> normalised output positions, by Newton's method."""
    src = np.atleast_2d(np.asarray(src, np.float64))
    o = src.copy()
    e = 1e-6
    for _ in range(iterations):
        f = to_source(geom, o) - src
        jx = (to_source(geom, o + [e, 0]) - to_source(geom, o)) / e
        jy = (to_source(geom, o + [0, e]) - to_source(geom, o)) / e
        det = jx[:, 0] * jy[:, 1] - jy[:, 0] * jx[:, 1]
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        o = o - np.column_stack([(jy[:, 1] * f[:, 0] - jy[:, 0] * f[:, 1]) / det, (jx[:, 0] * f[:, 1] - jx[:, 1] * f[:, 0]) / det])
        if np.abs(f).max() < 1e-9:
            break
    return o


def reframe_masks(masks, geom):
    """Masks moved into the frame of a new photo made from this photo's framing (New photo from crop): positions go
    through the framing, sizes are rescaled from the source's long edge to the framed photo's, and radial gradients
    turn with the straighten angle."""
    aspect = np.asarray(geom[17:19], np.float64)   # source width, height over its long edge
    # The framed photo's width and height measured in source long edges, and the tilt of its x axis in the source.
    c = to_source(geom, [[0, 0.5], [1, 0.5], [0.5, 0], [0.5, 1]])
    across, down = (c[1] - c[0]) * aspect, (c[3] - c[2]) * aspect
    k = 1.0 / max(np.hypot(*across), np.hypot(*down), 1e-9)
    tilt = math.degrees(math.atan2(across[1], across[0]))
    clip = lambda v: min(POS[1], max(POS[0], float(v)))
    out = []
    for m in masks:
        parts = []
        for p in m['parts']:
            p = dict(p)
            if p['type'] == 'brush':
                p['strokes'] = [{**s, 'r': min(0.5, max(0.0001, s['r'] * k)),
                                 'pts': [round(clip(v), 6) for v in to_output(geom, np.reshape(s['pts'], (-1, 2))).ravel()]}
                                for s in p['strokes']]
            elif p['type'] == 'linear':
                a, b = to_output(geom, [[p['x0'], p['y0']], [p['x1'], p['y1']]])
                p.update(x0=clip(a[0]), y0=clip(a[1]), x1=clip(b[0]), y1=clip(b[1]))
            else:
                (cx, cy), = to_output(geom, [[p['cx'], p['cy']]])
                p.update(cx=clip(cx), cy=clip(cy), rx=min(4.0, p['rx'] * k), ry=min(4.0, p['ry'] * k),
                         angle=round(((p.get('angle', 0) - tilt + 180) % 360) - 180, 4))
            parts.append(p)
        out.append({**m, 'parts': parts})
    return out
