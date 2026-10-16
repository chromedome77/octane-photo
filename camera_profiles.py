"""Camera profiles: how white-balanced camera RGB becomes scene-referred linear Rec.2020.

A profile holds one or two calibrations, like a DNG profile's ColorMatrix1/ColorMatrix2. Each calibration has the
colour temperature it was measured at, a forward matrix (white-balanced camera RGB -> linear Rec.2020, D65 white,
neutral preserving) and an optional hue/sat map. With two calibrations the render interpolates matrix and map by the
shot's colour temperature in inverse-kelvin (mired) space, the way DNG interpolates ColorMatrix1/2.

The shot's colour temperature comes from its as-shot white balance: camera neutral -> XYZ through the body's colour
matrix -> CIE xy -> CCT. Calibrations measure their chart the same way, so both use one yardstick.

The hue/sat map works in Oklab LCh (like the editor's colour tools): per hue a hue shift, a chroma scale and a
lightness scale, faded in by relative chroma so neutrals are never touched. It is exposure-invariant.

Built-in profile per body: 'Octane Standard', from the body's Adobe D65 colour matrix. Sony bodies listed in
SONY_BODIES have that matrix pinned here, so a decoder update cannot silently change how they render; other bodies
use LibRaw's copy. The built-in has one calibration (no measured second illuminant ships for any body); a
ColorChecker shot under tungsten added to a profile makes it dual-illuminant.

The ColorChecker builder samples the 24 patches of a ColorChecker Classic in camera space, balances on the neutral
patches, fits the forward matrix by minimising CIEDE2000 against X-Rite's reference values, optionally fits a hue/sat
map to the residuals, and reports delta E 2000 per patch.
"""
import json
import math
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------- colour constants
SRGB_TO_XYZ = np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])
M709_TO_2020 = np.array([[0.627403954, 0.329282997, 0.043313049],
                         [0.069097268, 0.919540411, 0.011362321],
                         [0.016391421, 0.088013317, 0.895595262]])
M2020_TO_XYZ = np.array([[0.636958048, 0.144616904, 0.168880975],
                         [0.262700212, 0.677998072, 0.059301716],
                         [0.000000000, 0.028072693, 1.060985058]])
XYZ_TO_2020 = np.linalg.inv(M2020_TO_XYZ)
XYZ_TO_SRGB = np.linalg.inv(SRGB_TO_XYZ)
BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
D50 = np.array([0.96422, 1.0, 0.82521])
D65 = np.array([0.95047, 1.0, 1.08883])
# Oklab from linear Rec.2020 (OK_M1 / OK_M2 of develop.wgsl, row-major: lms = OK_M1 @ rgb).
OK_M1 = np.array([[0.616755738, 0.360198437, 0.023045825],
                  [0.265133064, 0.635839364, 0.099027572],
                  [0.100102653, 0.203906507, 0.695990839]])
OK_M2 = np.array([[0.210454255, 0.793617785, -0.004072047],
                  [1.977998495, -2.428592205, 0.450593710],
                  [0.025904037, 0.782771766, -0.808675766]])
OK_M1_INV, OK_M2_INV = np.linalg.inv(OK_M1), np.linalg.inv(OK_M2)

HS_NODES = 36             # hue/sat map: one node every 10 degrees of Oklab hue
HS_RAMP = (0.02, 0.06)    # relative chroma (C / L) over which the map fades in; neutrals stay untouched
HS_LIMITS = {'hue': 20.0, 'chroma': (0.7, 1.4), 'light': (0.85, 1.15)}
MIRED_SAME = 25.0         # calibrations closer than this (in mired) replace each other instead of pairing

# Adobe ColorMatrix for D65 (XYZ -> camera), x10000, as LibRaw ships it. Pinned for the Sony bodies we shoot.
SONY_BODIES = {
    'ILCE-7C': {'matrix': ((7374, -2389, -551), (-5435, 13162, 2519), (-1006, 1795, 6552)),
                'sensor': '24 MP full-frame BSI (A7 III family)'},
}

# X-Rite / Calibrite ColorChecker Classic, formulation after November 2014. CIELAB, D50, 2 degree observer.
# Order: top-left (dark skin) across, row by row; the neutral row is last.
CHECKER_CLASSIC = (
    ('Dark skin', 37.54, 14.37, 14.92), ('Light skin', 64.66, 19.27, 17.50), ('Blue sky', 49.32, -3.82, -22.54),
    ('Foliage', 43.46, -12.74, 22.72), ('Blue flower', 54.94, 9.61, -24.79), ('Bluish green', 70.48, -32.26, -0.37),
    ('Orange', 62.73, 35.83, 56.50), ('Purplish blue', 39.43, 10.75, -45.17), ('Moderate red', 50.57, 48.64, 16.67),
    ('Purple', 30.10, 22.54, -20.87), ('Yellow green', 71.77, -24.13, 58.19), ('Orange yellow', 71.51, 18.24, 67.37),
    ('Blue', 28.37, 15.42, -49.80), ('Green', 54.38, -39.72, 32.27), ('Red', 42.43, 51.05, 28.62),
    ('Yellow', 81.80, 2.67, 80.41), ('Magenta', 50.63, 51.28, -14.12), ('Cyan', 49.57, -29.71, -28.32),
    ('White 9.5', 95.19, -1.03, 2.93), ('Neutral 8', 81.29, -0.57, 0.44), ('Neutral 6.5', 66.89, -0.75, -0.06),
    ('Neutral 5', 50.76, -0.13, 0.14), ('Neutral 3.5', 35.63, -0.46, -0.48), ('Black 2', 20.64, 0.07, -0.46))
CHECKER_COLS, CHECKER_ROWS = 6, 4
NEUTRALS = range(18, 24)
WB_PATCHES = (19, 20, 21, 22)   # neutral 8 .. neutral 3.5: white may clip, black is noisy


class ProfileError(Exception):
    pass


# ---------------------------------------------------------------- colour math
def bradford(src_white, dst_white):
    s, d = BRADFORD @ src_white, BRADFORD @ dst_white
    return np.linalg.inv(BRADFORD) @ np.diag(d / s) @ BRADFORD


D65_TO_D50, D50_TO_D65 = bradford(D65, D50), bradford(D50, D65)
REC2020_TO_XYZ50 = D65_TO_D50 @ M2020_TO_XYZ


def _f(t):
    return np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)


def _f_inv(t):
    return np.where(t > 6 / 29, t ** 3, 3 * (6 / 29) ** 2 * (t - 4 / 29))


def xyz_to_lab(xyz, white=D50):
    f = _f(np.asarray(xyz, np.float64) / white)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab_to_xyz(lab, white=D50):
    lab = np.asarray(lab, np.float64)
    fy = (lab[..., 0] + 16) / 116
    return np.stack([_f_inv(fy + lab[..., 1] / 500), _f_inv(fy), _f_inv(fy - lab[..., 2] / 200)], -1) * white


def rec2020_to_lab(rgb):
    """Linear Rec.2020 (D65) -> CIELAB D50, the space of the chart references."""
    return xyz_to_lab(np.asarray(rgb, np.float64) @ REC2020_TO_XYZ50.T)


def lab_to_rec2020(lab):
    return lab_to_xyz(lab) @ np.linalg.inv(REC2020_TO_XYZ50).T


def lab_to_srgb8(lab):
    """CIELAB D50 -> 8-bit sRGB for swatches (clipped)."""
    lin = (lab_to_xyz(lab) @ D50_TO_D65.T) @ XYZ_TO_SRGB.T
    lin = np.clip(lin, 0, 1)
    enc = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return np.round(enc * 255).astype(int)


def delta_e_2000(lab1, lab2):
    """CIEDE2000 (Sharma, Wu and Dalal 2005), vectorised."""
    lab1, lab2 = np.asarray(lab1, np.float64), np.asarray(lab2, np.float64)
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    cb7 = ((np.hypot(a1, b1) + np.hypot(a2, b2)) / 2) ** 7
    g = 0.5 * (1 - np.sqrt(cb7 / (cb7 + 25.0 ** 7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p, h2p = np.degrees(np.arctan2(b1, a1p)) % 360, np.degrees(np.arctan2(b2, a2p)) % 360
    zero = c1p * c2p == 0
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(zero, 0, dh)
    dL, dC = L2 - L1, c2p - c1p
    dH = 2 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh / 2))
    Lb, Cb = (L1 + L2) / 2, (c1p + c2p) / 2
    hs = h1p + h2p
    hb = np.where(zero, hs, np.where(np.abs(h1p - h2p) <= 180, hs / 2, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)))
    t = (1 - 0.17 * np.cos(np.radians(hb - 30)) + 0.24 * np.cos(np.radians(2 * hb))
         + 0.32 * np.cos(np.radians(3 * hb + 6)) - 0.20 * np.cos(np.radians(4 * hb - 63)))
    rc = 2 * np.sqrt(Cb ** 7 / (Cb ** 7 + 25.0 ** 7))
    sl = 1 + 0.015 * (Lb - 50) ** 2 / np.sqrt(20 + (Lb - 50) ** 2)
    sc, sh = 1 + 0.045 * Cb, 1 + 0.015 * Cb * t
    rt = -np.sin(np.radians(60 * np.exp(-((hb - 275) / 25) ** 2))) * rc
    return np.sqrt((dL / sl) ** 2 + (dC / sc) ** 2 + (dH / sh) ** 2 + rt * (dC / sc) * (dH / sh))


def oklab(rgb):
    return np.cbrt(np.asarray(rgb, np.float64) @ OK_M1.T) @ OK_M2.T


def oklab_to_rgb(lab):
    return (np.asarray(lab, np.float64) @ OK_M2_INV.T) ** 3 @ OK_M1_INV.T


def cct_from_xy(x, y):
    """McCamy's approximation; within a few kelvin of Robertson's method between 2850 K and 6500 K."""
    n = (x - 0.3320) / (0.1858 - y)
    return float(449 * n ** 3 + 3525 * n ** 2 + 6823.3 * n + 5520.33)


def neutral_cct(color_matrix, neutral):
    """CCT of the light whose camera-native neutral is `neutral`, via the colour matrix (XYZ -> camera)."""
    xyz = np.linalg.solve(np.asarray(color_matrix, np.float64), np.asarray(neutral, np.float64))
    s = xyz.sum()
    if not np.isfinite(s) or s <= 0:
        return 5000.0
    return min(12000.0, max(2000.0, cct_from_xy(xyz[0] / s, xyz[1] / s)))


def wb_neutral(multipliers):
    """Camera-native neutral (G = 1) from LibRaw white-balance multipliers."""
    m = np.asarray(multipliers, np.float64)[:3]
    if not (m > 0).all():
        return None
    n = 1.0 / m
    return n / n[1]


def forward_from_color_matrix(cm):
    """White-balanced camera RGB -> linear Rec.2020 from a D65 colour matrix (XYZ -> camera), built the way LibRaw
    builds its own sRGB conversion but without clamping. This is Octane's long-standing default rendering."""
    cam_rgb = np.asarray(cm, np.float64) @ SRGB_TO_XYZ
    cam_rgb /= cam_rgb.sum(axis=1, keepdims=True)
    return M709_TO_2020 @ np.linalg.inv(cam_rgb)


def body_color_matrix(camera, libraw_matrix):
    body = SONY_BODIES.get(camera or '')
    if body:
        return np.asarray(body['matrix'], np.float64) / 10000.0
    cm = np.asarray(libraw_matrix, np.float64)[:3]
    if not np.abs(cm).sum():
        raise ProfileError('LibRaw has no colour matrix for this camera; update the decoder (pip install -U rawpy).')
    return cm


def standard_profile(camera, cm):
    pinned = (camera or '') in SONY_BODIES
    return {'id': 'standard', 'name': 'Octane Standard', 'camera': camera, 'builtin': True,
            'detail': ('Adobe D65 matrix, pinned for the ' + camera) if pinned else 'Adobe D65 matrix from LibRaw',
            'calibrations': [{'cct': 6504.0, 'matrix': forward_from_color_matrix(cm).tolist(), 'hueSat': None}]}


# ---------------------------------------------------------------- hue/sat map
def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _table(hs, key, n, default):
    if not hs:
        return np.full(n, default)
    return np.asarray(hs[key], np.float64)


def _lookup(table, h):
    """Periodic linear interpolation of a node table at hue angles h (radians)."""
    n = table.shape[0]
    pos = (h % (2 * math.pi)) / (2 * math.pi) * n
    i0 = np.floor(pos).astype(np.int64) % n
    f = pos - np.floor(pos)
    return table[i0] * (1 - f) + table[(i0 + 1) % n] * f


def hue_sat_lab(lab, hs):
    """Apply a hue/sat map to Oklab values (N x 3)."""
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    C, h = np.hypot(a, b), np.arctan2(b, a)
    w = np.where(L > 1e-4, _smoothstep(HS_RAMP[0], HS_RAMP[1], C / np.maximum(L, 1e-4)), 0.0)
    h2 = h + w * np.radians(_lookup(np.asarray(hs['hue'], np.float64), h))
    C2 = C * (1 + w * (_lookup(np.asarray(hs['chroma'], np.float64), h) - 1))
    L2 = L * (1 + w * (_lookup(np.asarray(hs['light'], np.float64), h) - 1))
    return np.stack([L2, C2 * np.cos(h2), C2 * np.sin(h2)], -1)


_POOL = ThreadPoolExecutor(8, thread_name_prefix='hue-sat')
_M32 = tuple(m.astype(np.float32) for m in (OK_M1, OK_M2, OK_M2_INV, OK_M1_INV))


def _hue_sat_chunk(src, dst, tab, nxt):
    m1, m2, m2i, m1i = _M32
    n = HS_NODES
    lab = cv2.transform(np.cbrt(cv2.transform(src, m1)), m2)
    L, a, b = lab[:, 0, 0].copy(), lab[:, 0, 1].copy(), lab[:, 0, 2].copy()
    pos = np.arctan2(b, a) * np.float32(n / (2 * math.pi)) % n
    i0 = np.minimum(pos.astype(np.int32), n - 1)
    f = pos - i0
    t = np.clip((np.hypot(a, b) / np.maximum(L, np.float32(1e-4)) - np.float32(HS_RAMP[0]))
                / np.float32(HS_RAMP[1] - HS_RAMP[0]), 0, 1)
    w = t * t * (3 - 2 * t) * (L > 1e-4)
    d = w * (tab[0, i0] + nxt[0, i0] * f)
    k = 1 + w * (tab[1, i0] + nxt[1, i0] * f)
    d2 = d * d
    cs, sn = (1 - d2 * (0.5 - d2 / 24)) * k, d * (1 - d2 / 6) * k
    lab[:, 0, 0] = L * (1 + w * (tab[2, i0] + nxt[2, i0] * f))
    lab[:, 0, 1] = a * cs - b * sn
    lab[:, 0, 2] = a * sn + b * cs
    lms = cv2.transform(lab, m2i)
    dst[:] = cv2.transform(lms * lms * lms, m1i)


def apply_hue_sat(img, hs, chunk=1 << 19):
    """Linear Rec.2020 image (H x W x 3 float32) through a hue/sat map: hue_sat_lab in float32, chunks spread over
    8 threads (NumPy and OpenCV release the GIL). The hue shift is a rotation of (a, b) by a small angle (at most
    HS_LIMITS['hue']), so it uses short Taylor series instead of two more trig calls per pixel (error under 1e-5)."""
    tab = np.stack([np.radians(np.asarray(hs['hue'], np.float64)), np.asarray(hs['chroma']) - 1,
                    np.asarray(hs['light']) - 1]).astype(np.float32)
    nxt = np.roll(tab, -1, axis=1) - tab
    flat = np.ascontiguousarray(img, np.float32).reshape(-1, 1, 3)
    out = np.empty_like(flat)
    jobs = [_POOL.submit(_hue_sat_chunk, flat[s:s + chunk], out[s:s + chunk], tab, nxt) for s in range(0, flat.shape[0], chunk)]
    for job in jobs:
        job.result()
    return out.reshape(img.shape)


# ---------------------------------------------------------------- rendering with a profile
def interpolate(profile, cct):
    """(forward matrix, hue/sat map or None, weight of the low-CCT calibration) for a shot at `cct` kelvin."""
    cals = sorted(profile['calibrations'], key=lambda c: c['cct'])
    if len(cals) == 1:
        return np.asarray(cals[0]['matrix'], np.float64), cals[0].get('hueSat'), 1.0
    lo, hi = cals[0], cals[-1]
    w = (1 / cct - 1 / hi['cct']) / (1 / lo['cct'] - 1 / hi['cct'])
    w = float(min(1.0, max(0.0, w)))
    m = w * np.asarray(lo['matrix'], np.float64) + (1 - w) * np.asarray(hi['matrix'], np.float64)
    hs = None
    if lo.get('hueSat') or hi.get('hueSat'):
        hs = {k: (w * _table(lo.get('hueSat'), k, HS_NODES, d) + (1 - w) * _table(hi.get('hueSat'), k, HS_NODES, d)).tolist()
              for k, d in (('hue', 0.0), ('chroma', 1.0), ('light', 1.0))}
    return m, hs, w


def render(img, profile, cct):
    """White-balanced camera RGB -> linear Rec.2020 with `profile` at the shot's colour temperature."""
    m, hs, w = interpolate(profile, cct)
    out = cv2.transform(np.ascontiguousarray(img, np.float32), m.astype(np.float32))
    if hs:
        out = apply_hue_sat(out, hs)
    return out, w


def label(profile, cct, weight):
    cals = profile['calibrations']
    text = profile['name']
    if profile.get('builtin'):
        text += ' · ' + profile['detail']
    if len(cals) == 2:
        lo, hi = sorted(round(c['cct']) for c in cals)
        text += ' · dual %d K / %d K, %d%% / %d%% at %d K' % (lo, hi, round(weight * 100), round((1 - weight) * 100), round(cct))
    return text


# ---------------------------------------------------------------- ColorChecker sampling
def homography(corners):
    """3 x 3 map from the unit square (u right, v down) to image pixels; corners are TL, TR, BR, BL."""
    src = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    return cv2.getPerspectiveTransform(src, np.float32(corners))


def patch_points(H, col, row, cols, rows, window, steps=17):
    us = (col + 0.5 + (np.linspace(-0.5, 0.5, steps) * window)) / cols
    vs = (row + 0.5 + (np.linspace(-0.5, 0.5, steps) * window)) / rows
    uu, vv = np.meshgrid(us, vs)
    p = np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)])
    q = H @ p
    return q[0] / q[2], q[1] / q[2]


def sample_chart(img, corners, window=0.45):
    """Robust means (24 x 3), relative spread and outline polygons of every patch for one corner assignment.
    Patch k is logical patch k: row-major from dark skin, with the logical chart mapped onto `corners`."""
    h, w = img.shape[:2]
    H = homography(corners)
    means, spread = np.zeros((24, 3)), np.zeros(24)
    for k in range(24):
        col, row = k % CHECKER_COLS, k // CHECKER_COLS
        xs, ys = patch_points(H, col, row, CHECKER_COLS, CHECKER_ROWS, window)
        xi = np.clip(np.round(xs).astype(int), 0, w - 1)
        yi = np.clip(np.round(ys).astype(int), 0, h - 1)
        px = img[yi, xi].astype(np.float64)
        lum = px.sum(axis=1)
        keep = np.argsort(lum)[int(len(lum) * 0.1):max(int(len(lum) * 0.9), int(len(lum) * 0.1) + 1)]
        means[k] = px[keep].mean(axis=0)
        spread[k] = float(px[keep].std(axis=0).max() / max(means[k].max(), 1e-6))
    return means, spread


def corner_orders(corners):
    """The 8 ways a 6 x 4 chart can sit under four dragged corners (4 rotations, mirrored or not)."""
    c = [tuple(p) for p in corners]
    out = []
    for mirror in (False, True):
        base = [c[1], c[0], c[3], c[2]] if mirror else c
        for k in range(4):
            out.append((base[k:] + base[:k], k * 90, mirror))
    return out


# ---------------------------------------------------------------- ColorChecker fitting
REF_LAB = np.array([p[1:] for p in CHECKER_CLASSIC], np.float64)
REF_2020 = lab_to_rec2020(REF_LAB)


def _matrix(theta):
    """Six free parameters -> forward matrix whose rows sum to 1 (balanced neutral -> D65 white)."""
    m = np.empty((3, 3))
    for r in range(3):
        a, b = theta[2 * r], theta[2 * r + 1]
        m[r] = (a, b, 1 - a - b)
    return m


def _theta(m):
    return np.array([m[0, 0], m[0, 1], m[1, 0], m[1, 1], m[2, 0], m[2, 1]])


def _lm(fun, x0, iterations=80):
    """Levenberg-Marquardt with a forward-difference Jacobian (small problems only)."""
    x = np.asarray(x0, np.float64).copy()
    r = fun(x)
    cost, lam = r @ r, 1e-3
    for _ in range(iterations):
        J = np.empty((r.size, x.size))
        for j in range(x.size):
            step = 1e-6 * max(1.0, abs(x[j]))
            xj = x.copy()
            xj[j] += step
            J[:, j] = (fun(xj) - r) / step
        A, g = J.T @ J, J.T @ r
        while True:
            dx = np.linalg.solve(A + lam * (np.diag(np.diag(A)) + 1e-12 * np.eye(x.size)), -g)
            r2 = fun(x + dx)
            c2 = r2 @ r2
            if c2 < cost:
                gain = cost - c2
                x, r, cost, lam = x + dx, r2, c2, max(lam / 3, 1e-9)
                break
            lam *= 4
            if lam > 1e9:
                return x
        if gain < 1e-10 * max(cost, 1e-12):
            break
    return x


def _balance(samples, valid):
    """Camera-space white balance from the chart's neutral patches: ratios to green, luminance weighted."""
    idx = [k for k in WB_PATCHES if valid[k]]
    if len(idx) < 2:
        raise ProfileError('At least two of the grey patches (Neutral 8 to Neutral 3.5) must be unclipped and inside the grid.')
    s = samples[idx]
    w = s[:, 1]
    return np.array([(s[:, 0] / s[:, 1] * w).sum() / w.sum(), 1.0, (s[:, 2] / s[:, 1] * w).sum() / w.sum()])


def _initial_fit(bal, valid):
    """Exposure scale from the neutrals, then a least-squares matrix in relative linear RGB."""
    n = [k for k in NEUTRALS if valid[k]]
    v = bal[n].mean(axis=1)
    y = REF_2020[n] @ np.array([0.2627002, 0.6779981, 0.0593017])
    k = float((v * y).sum() / (y * y).sum())
    idx = np.flatnonzero(valid)
    c, t = bal[idx], REF_2020[idx] * k
    wgt = 1.0 / np.maximum(t @ np.array([0.2627002, 0.6779981, 0.0593017]), 0.02 * k)
    m = np.empty((3, 3))
    for r in range(3):
        A = np.stack([c[:, 0] - c[:, 2], c[:, 1] - c[:, 2]], 1) * wgt[:, None]
        rhs = (t[:, r] - c[:, 2]) * wgt
        a, b = np.linalg.lstsq(A, rhs, rcond=None)[0]
        m[r] = (a, b, 1 - a - b)
    return m, k


def _fit_lab(m, k, bal):
    return rec2020_to_lab(bal @ m.T / k)


def _hue_residuals(fit_lab_ok, ref_ok, valid):
    """Per chromatic patch: (hue, weight, needed hue shift deg, chroma ratio, lightness ratio) in Oklab."""
    out = []
    for i in range(18):
        if not valid[i]:
            continue
        L, a, b = fit_lab_ok[i]
        Lr, ar, br = ref_ok[i]
        C, Cr = math.hypot(a, b), math.hypot(ar, br)
        if L <= 1e-4 or C <= 1e-5:
            continue
        w = float(_smoothstep(HS_RAMP[0], HS_RAMP[1], C / L))
        if w < 0.2:
            continue
        dh = math.degrees(math.atan2(br, ar) - math.atan2(b, a))
        dh = (dh + 180) % 360 - 180
        out.append((math.atan2(b, a), w, dh / w, (Cr / C - 1) / w + 1, (Lr / L - 1) / w + 1))
    return out


def _fit_hue_sat(m, k, bal, valid, rounds=4, sigma=math.radians(16)):
    """Smooth Oklab hue/sat map for the residuals left by the matrix (Gaussian kernel regression on the hue circle,
    shrunk toward identity away from the chart's patches)."""
    nodes = np.arange(HS_NODES) / HS_NODES * 2 * math.pi
    hs = {'hue': np.zeros(HS_NODES), 'chroma': np.ones(HS_NODES), 'light': np.ones(HS_NODES)}
    ref_ok = oklab(REF_2020)
    lin = bal @ m.T / k
    for _ in range(rounds):
        cur = hue_sat_lab(oklab(lin), {kk: v.tolist() for kk, v in hs.items()})
        res = _hue_residuals(cur, ref_ok, valid)
        if not res:
            break
        hues = np.array([r[0] for r in res])
        wts = np.array([r[1] for r in res])
        d = (nodes[:, None] - hues[None, :] + math.pi) % (2 * math.pi) - math.pi
        K = np.exp(-0.5 * (d / sigma) ** 2) * wts[None, :]
        den = K.sum(axis=1) + 0.35
        for key, col, ident in (('hue', 2, 0.0), ('chroma', 3, 1.0), ('light', 4, 1.0)):
            vals = np.array([r[col] for r in res]) - ident
            hs[key] = hs[key] + (K @ vals) / den * 0.8
        hs['hue'] = np.clip(hs['hue'], -HS_LIMITS['hue'], HS_LIMITS['hue'])
        hs['chroma'] = np.clip(hs['chroma'], *HS_LIMITS['chroma'])
        hs['light'] = np.clip(hs['light'], *HS_LIMITS['light'])
    return {kk: [round(float(x), 5) for x in v] for kk, v in hs.items()}


def fit_chart(img, corners, ceiling, color_matrix, as_shot, hue_sat=True):
    """Fit a calibration to a ColorChecker Classic.

    img: white-balanced camera RGB (as-shot multipliers applied), H x W x 3; corners: 4 (x, y) pixel positions of the
    patch area's outer corners, any order around the chart; ceiling: per-channel clip level in img; color_matrix:
    the body's D65 matrix (XYZ -> camera native); as_shot: the shot's camera-native neutral (G = 1)."""
    best = None
    for order, rotation, mirror in corner_orders(corners):
        samples, spread = sample_chart(img, order)
        clipped = (samples >= np.asarray(ceiling) * 0.97).any(axis=1)
        valid = ~clipped & (samples.min(axis=1) > 0)
        try:
            n = _balance(samples, valid)
            bal = samples / n
            m, k = _initial_fit(bal, valid)
        except (ProfileError, np.linalg.LinAlgError):
            continue
        err = float(delta_e_2000(_fit_lab(m, k, bal)[valid], REF_LAB[valid]).mean())
        if best is None or err < best['err']:
            best = dict(err=err, order=order, rotation=rotation, mirror=mirror, samples=samples, spread=spread,
                        clipped=clipped, valid=valid, n=n, bal=bal, m=m, k=k)
    if best is None:
        raise ProfileError('The grid does not cover a usable ColorChecker: two grey patches must be unclipped.')
    if best['err'] > 14:
        raise ProfileError('No ColorChecker Classic found under the grid (best mean delta E %.1f). Drag the four corners '
                           'onto the outer corners of the 24 patches.' % best['err'])
    valid, samples = best['valid'], best['samples']
    idx = np.flatnonzero(valid)

    # The grey patches are not perfectly neutral (White 9.5 is b* +2.9), so the illuminant's camera neutral is fitted
    # with the matrix (two gains on the grey-patch balance) instead of being read off the greys alone.
    def unpack(theta):
        g = best['n'] * np.array([math.exp(theta[7]), 1.0, math.exp(theta[8])])
        return _matrix(theta[:6]), math.exp(theta[6]), samples / g, g

    def residual(theta):
        m, k, bal, _ = unpack(theta)
        return delta_e_2000(_fit_lab(m, k, bal[idx]), REF_LAB[idx])

    theta = _lm(residual, np.concatenate([_theta(best['m']), [math.log(best['k']), 0.0, 0.0]]))
    m, k, bal, white = unpack(theta)
    lab_m = _fit_lab(m, k, bal)
    de_m = delta_e_2000(lab_m, REF_LAB)
    hs, lab_f, de_f = None, lab_m, de_m
    if hue_sat:
        cand = _fit_hue_sat(m, k, bal, valid)
        lab_c = rec2020_to_lab(oklab_to_rgb(hue_sat_lab(oklab(bal @ m.T / k), cand)))
        de_c = delta_e_2000(lab_c, REF_LAB)
        if de_c[valid].mean() < de_m[valid].mean() * 0.97:
            hs, lab_f, de_f = cand, lab_c, de_c
    # Chart illuminant: the balanced neutral in camera-native units, measured like a shot's as-shot neutral.
    neutral = np.asarray(as_shot, np.float64) * white
    neutral = neutral / neutral[1]
    cct = neutral_cct(color_matrix, neutral)
    patches = []
    for i, (name, *_ref) in enumerate(CHECKER_CLASSIC):
        patches.append({'name': name, 'ref': [round(float(v), 2) for v in REF_LAB[i]],
                        'lab': [round(float(v), 2) for v in lab_f[i]],
                        'deMatrix': round(float(de_m[i]), 2), 'de': round(float(de_f[i]), 2),
                        'refRGB': lab_to_srgb8(REF_LAB[i]).tolist(), 'rgb': lab_to_srgb8(lab_f[i]).tolist(),
                        'used': bool(valid[i]), 'clipped': bool(best['clipped'][i]),
                        'uneven': bool(best['spread'][i] > 0.12)})
    used = de_f[valid]
    worst = int(np.flatnonzero(valid)[np.argmax(used)])
    report = {'patches': patches, 'mean': round(float(used.mean()), 2), 'median': round(float(np.median(used)), 2),
              'max': round(float(used.max()), 2), 'worst': CHECKER_CLASSIC[worst][0],
              'meanMatrix': round(float(de_m[valid].mean()), 2), 'maxMatrix': round(float(de_m[valid].max()), 2),
              'used': int(valid.sum()), 'cct': round(cct), 'rotation': best['rotation'], 'mirrored': best['mirror'],
              'chart': 'ColorChecker Classic (X-Rite / Calibrite, after Nov 2014)', 'metric': 'CIEDE2000, D50'}
    corners_out = [[float(x), float(y)] for x, y in best['order']]
    return {'cct': round(cct, 1), 'matrix': [[round(float(v), 6) for v in row] for row in m], 'hueSat': hs,
            'fit': report, 'corners': corners_out}


# ---------------------------------------------------------------- profile store
ID_RE = re.compile(r'[a-f0-9]{32}')
CAMERA_RE = re.compile(r'[A-Za-z0-9 _.\-]{1,48}')


def valid_name(name):
    return isinstance(name, str) and 1 <= len(name.strip()) <= 60 and all(ch.isprintable() for ch in name)


class ProfileStore:
    """Profiles as JSON files in <library>/profiles, plus defaults.json (camera model -> profile id)."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.cache = {}
        self.drafts = {}

    def _path(self, ident):
        if not isinstance(ident, str) or not ID_RE.fullmatch(ident):
            raise ProfileError('Invalid profile ID')
        return self.root / (ident + '.json')

    def _write(self, path, value):
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
        tmp.replace(path)

    def get(self, ident):
        path = self._path(ident)
        with self.lock:
            try:
                stamp = path.stat().st_mtime_ns
            except FileNotFoundError:
                return None
            hit = self.cache.get(ident)
            if hit and hit[0] == stamp:
                return hit[1]
            profile = json.loads(path.read_text(encoding='utf-8'))
            self.cache[ident] = (stamp, profile)
            return profile

    def all(self, camera=None):
        out = []
        for path in sorted(self.root.glob('*.json')):
            if ID_RE.fullmatch(path.stem):
                p = self.get(path.stem)
                if p and (camera is None or p['camera'] == camera):
                    out.append(p)
        return sorted(out, key=lambda p: p['created'])

    def defaults(self):
        try:
            d = json.loads((self.root / 'defaults.json').read_text(encoding='utf-8'))
            return d if isinstance(d, dict) else {}
        except (FileNotFoundError, ValueError):
            return {}

    def set_default(self, camera, ident):
        if not isinstance(camera, str) or not CAMERA_RE.fullmatch(camera):
            raise ProfileError('Invalid camera model')
        with self.lock:
            d = self.defaults()
            if ident in (None, 'standard'):
                d.pop(camera, None)
            else:
                p = self.get(ident)
                if not p:
                    raise ProfileError('Profile not found')
                if p['camera'] != camera:
                    raise ProfileError('"%s" was made for the %s, not the %s.' % (p['name'], p['camera'], camera))
                d[camera] = ident
            self._write(self.root / 'defaults.json', d)
            return d

    def delete(self, ident):
        path = self._path(ident)
        with self.lock:
            p = self.get(ident)
            if not p:
                raise ProfileError('Profile not found')
            path.unlink()
            self.cache.pop(ident, None)
            d = self.defaults()
            if d.get(p['camera']) == ident:
                d.pop(p['camera'])
                self._write(self.root / 'defaults.json', d)
            return p

    def add_draft(self, draft):
        with self.lock:
            now = time.time()
            for key in [k for k, v in self.drafts.items() if v['expires'] < now]:
                del self.drafts[key]
            ident = uuid.uuid4().hex
            self.drafts[ident] = {**draft, 'expires': now + 3600}
            return ident

    def save_draft(self, draft_id, name, target='new'):
        """Store a fitted calibration as a new profile, or add it to an existing profile of the same camera. A
        calibration more than 25 mired from the profile's only one pairs with it (dual illuminant); otherwise it
        replaces the nearest one."""
        if not valid_name(name):
            raise ProfileError('Profile names are 1 to 60 printable characters.')
        with self.lock:
            draft = self.drafts.get(draft_id) if isinstance(draft_id, str) else None
            if not draft:
                raise ProfileError('This fit expired; measure the chart again.')
            cal = {k: draft[k] for k in ('cct', 'matrix', 'hueSat', 'fit')}
            cal['shot'] = draft['shot']
            now = time.time()
            if target == 'new':
                profile = {'id': uuid.uuid4().hex, 'name': name.strip(), 'camera': draft['camera'], 'created': now,
                           'source': 'colorchecker', 'calibrations': [cal]}
            else:
                profile = self.get(target)
                if not profile:
                    raise ProfileError('Profile not found')
                if profile['camera'] != draft['camera']:
                    raise ProfileError('"%s" is for the %s; this chart is from the %s.' % (profile['name'], profile['camera'], draft['camera']))
                profile = json.loads(json.dumps(profile))
                profile['name'] = name.strip()
                mired = lambda c: 1e6 / c['cct']
                cals = profile['calibrations']
                near = min(range(len(cals)), key=lambda i: abs(mired(cals[i]) - mired(cal)))
                if len(cals) == 1 and abs(mired(cals[0]) - mired(cal)) >= MIRED_SAME:
                    cals.append(cal)
                else:
                    cals[near] = cal
                cals.sort(key=lambda c: c['cct'])
            profile['modified'] = now
            self._write(self._path(profile['id']), profile)
            self.drafts.pop(draft_id, None)
            return profile

    def resolve(self, value, camera):
        """Recipe value ('auto', 'standard' or a profile id) -> stored profile, or None for the built-in."""
        if value in (None, '', 'standard'):
            return None
        if value == 'auto':
            ident = self.defaults().get(camera or '')
            p = self.get(ident) if ident else None
            return p if p and p['camera'] == camera else None
        p = self.get(value)
        if not p:
            raise ProfileError('The camera profile chosen for this photo was deleted. Pick another under RAW > Camera Profile.')
        if p['camera'] != camera:
            raise ProfileError('"%s" was made for the %s; this photo is from the %s.' % (p['name'], p['camera'], camera or 'an unknown camera'))
        return p


STORE = None


def open_store(root):
    global STORE
    STORE = ProfileStore(root)
    return STORE


def resolve(value, camera):
    if STORE is None:
        if value not in (None, '', 'auto', 'standard'):
            raise ProfileError('Camera profiles are not available here.')
        return None
    return STORE.resolve(value, camera)


def summary(profile):
    """What the profile list in the editor needs (no matrices)."""
    cals = sorted(profile['calibrations'], key=lambda c: c['cct'])
    return {'id': profile['id'], 'name': profile['name'], 'camera': profile['camera'], 'created': profile.get('created'),
            'modified': profile.get('modified'), 'builtin': bool(profile.get('builtin')), 'detail': profile.get('detail'),
            'calibrations': [{'cct': round(c['cct']), 'hueSat': bool(c.get('hueSat')), 'shot': c.get('shot'),
                              'mean': (c.get('fit') or {}).get('mean'), 'max': (c.get('fit') or {}).get('max')} for c in cals]}
