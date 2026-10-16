"""Healing spots (Lightroom's Remove tool, heal and clone modes), applied in the base stage before framing.

A spot is a destination shape and a source offset (local_edits.validate_spot): one point is a circle, more points are
a brushed stroke of radius r; positions are normalised to the uncropped, unrotated photo, r is a fraction of its long
edge and (dx, dy) moves the shape onto the source. Spots apply in order, so a later spot can sample an earlier one.

- Clone copies the source over the destination through the feathered shape.
- Heal is gradient-domain (Poisson) blending: inside the shape the result has the source's gradients (its texture)
  and matches the destination along the edge (its colour and brightness). It is solved as source + membrane, where
  the membrane is the harmonic (Laplace) interpolation of destination - source from just outside the shape, in a
  soft log space so the blend is a brightness ratio. The membrane is smooth, so it is solved on a grid of at most
  64 px and resized, which also keeps the result the same at preview and full resolution.

Content-aware removal (filling from the whole photo) is the LaMa "Remove area" AI tool (ai.py), not this.
"""
import math

import cv2
import numpy as np

SOFT = 0.002      # soft log floor: log2(x + SOFT), so deep-shadow noise does not dominate the blend
WORK = 64         # membrane grid, px on the long side
SWEEPS = 24       # SOR sweeps per pyramid level (within 0.5 % of a converged solve, coarse to fine)


def _shape(pts, radius, feather, box):
    """Destination coverage over box (x0, y0, x1, y1): 1 inside radius * (1 - feather) of the path through `pts`
    (pixel coordinates), falling smoothly to 0 at `radius`. Also returns the hard region (distance < radius)."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if len(pts) == 1:
        ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32) + 0.5
        d = np.hypot(xs - pts[0][0], ys - pts[0][1])
    else:
        # Distance to the polyline: draw it with 8 bits of sub-pixel precision, then a Euclidean distance transform.
        canvas = np.full((h, w), 255, np.uint8)
        poly = np.round((np.asarray(pts, np.float64) - (x0 + 0.5, y0 + 0.5)) * 256).astype(np.int32)
        cv2.polylines(canvas, [poly.reshape(-1, 1, 2)], False, 0, 1, cv2.LINE_8, 8)
        d = cv2.distanceTransform(canvas, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    inner = radius * (1.0 - feather)
    t = np.clip((d - inner) / max(radius - inner, 1e-6), 0.0, 1.0)
    return (1.0 - t * t * (3.0 - 2.0 * t)).astype(np.float32), d < radius


def _sor(val, fixed, sweeps):
    """Red-black successive over-relaxation of Laplace's equation: cells not `fixed` become the average of their four
    neighbours (edges replicate, i.e. no flow across the box border). Works in one edge-padded buffer, in place."""
    h, w = fixed.shape
    p = np.pad(val, ((1, 1), (1, 1), (0, 0)), mode='edge')
    inner = p[1:-1, 1:-1]
    yy, xx = np.mgrid[0:h, 0:w]
    omega = 2.0 / (1.0 + math.sin(math.pi / max(h, w)))
    steps = [(omega * (((yy + xx) % 2 == c) & ~fixed)).astype(np.float32)[..., None] for c in (0, 1)]
    for _ in range(sweeps):
        for step in steps:
            avg = p[:-2, 1:-1] + p[2:, 1:-1]
            avg += p[1:-1, :-2]
            avg += p[1:-1, 2:]
            avg *= 0.25
            avg -= inner
            avg *= step
            inner += avg
            p[0, 1:-1], p[-1, 1:-1] = p[1, 1:-1], p[-2, 1:-1]
            p[:, 0], p[:, -1] = p[:, 1], p[:, -2]
    return np.ascontiguousarray(inner)


def membrane(diff, known):
    """Harmonic interpolation of diff (H x W x 3) into the cells where `known` is False, on a grid of at most WORK px,
    coarse to fine (each level starts from the one below), resized back to H x W."""
    h, w = known.shape
    s = min(1.0, WORK / max(h, w))
    size = (max(2, round(w * s)), max(2, round(h * s)))
    weight = known.astype(np.float32)
    num = cv2.resize(diff * weight[..., None], size, interpolation=cv2.INTER_AREA)
    den = cv2.resize(weight, size, interpolation=cv2.INTER_AREA)

    def solve(num, den):
        fixed = den > 0.2
        val = np.where(fixed[..., None], num / np.maximum(den, 1e-6)[..., None], 0.0).astype(np.float32)
        if fixed.all():
            return val
        if min(den.shape) > 4:
            small = (max(2, den.shape[1] // 2), max(2, den.shape[0] // 2))
            coarse = solve(cv2.resize(num, small, interpolation=cv2.INTER_AREA), cv2.resize(den, small, interpolation=cv2.INTER_AREA))
            start = cv2.resize(coarse, (den.shape[1], den.shape[0]), interpolation=cv2.INTER_LINEAR)
        else:
            start = np.broadcast_to(val[fixed].mean(axis=0) if fixed.any() else 0.0, val.shape)
        val = np.where(fixed[..., None], val, start).astype(np.float32)
        return _sor(val, fixed, SWEEPS)

    out = solve(num.reshape(size[1], size[0], -1), den)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR).reshape(h, w, -1)


def _soft_log(x):
    return np.log2(np.maximum(x, 0.0) + SOFT)


def heal_patch(dest, src, alpha, inside, mode, opacity):
    """Blend source pixels into destination pixels (same-size H x W x 3 patches) through alpha."""
    if mode == 'clone':
        result = src
    else:
        known = ~inside
        if not known.any():
            result = src  # the shape covers the whole box (photo edge to edge): nothing to match, copy
        else:
            m = membrane((_soft_log(dest) - _soft_log(src)).astype(np.float32), known)
            result = np.exp2(_soft_log(src) + m) - SOFT
    a = (alpha * opacity)[..., None]
    return dest + a * (result - dest)


def apply_spots(img, spots, inplace=False):
    """Heal / clone every spot into img (H x W x 3 float32, scene-linear): a copy, or img itself with inplace=True."""
    h, w = img.shape[:2]
    L = max(w, h)
    out = img if inplace and img.dtype == np.float32 and img.flags.writeable else np.array(img, np.float32, copy=True)
    for s in spots:
        pts = np.reshape(np.asarray(s['pts'], np.float64), (-1, 2)) * (w, h)
        radius = max(0.75, float(s['r']) * L)
        feather = float(s.get('feather', 50)) / 100.0
        opacity = float(s.get('opacity', 100)) / 100.0
        if opacity <= 0:
            continue
        dx, dy = float(s.get('dx', 0)) * w, float(s.get('dy', 0)) * h
        margin = max(3.0, 0.2 * radius)
        x0 = max(0, int(math.floor(pts[:, 0].min() - radius - margin)))
        y0 = max(0, int(math.floor(pts[:, 1].min() - radius - margin)))
        x1 = min(w, int(math.ceil(pts[:, 0].max() + radius + margin)))
        y1 = min(h, int(math.ceil(pts[:, 1].max() + radius + margin)))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        alpha, inside = _shape(pts, radius, feather, (x0, y0, x1, y1))
        if not alpha.any():
            continue
        dest = out[y0:y1, x0:x1]
        # The source box, shifted by whole pixels (resampling would soften the texture it brings); outside the photo
        # it repeats the edge.
        rows = np.clip(np.arange(y0, y1) + int(round(dy)), 0, h - 1)
        cols = np.clip(np.arange(x0, x1) + int(round(dx)), 0, w - 1)
        src = out[np.ix_(rows, cols)]
        out[y0:y1, x0:x1] = heal_patch(dest, src, alpha, inside, s.get('mode', 'heal'), opacity)
    return out
