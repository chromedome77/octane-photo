"""Octane Windows RAW engine.

Two stages:
  base (CPU, cached): LibRaw decode in white-balanced camera space -> hue-preserving highlight reconstruction
      -> camera profile (camera_profiles.py) to linear Rec.2020 (32-bit float, unclipped, scene-referred) -> baseline exposure
      -> [JPEG/AI-layer noise fallback] -> healing spots (heal.py) -> lens distortion -> rotate -> crop -> scale
  develop (GPU): develop.wgsl on the RTX 5080 (gpu_engine.py) -> 8/16-bit encode

The editor fetches the base once per geometry change and runs develop.wgsl itself in WebGPU, so every colour
and tone slider is a GPU-only update. The recipe schema and request/response protocol are unchanged.
"""
import io
import json
import math
import mmap
import os
import re
import struct
import subprocess
import sys
import threading
import uuid
import zlib
from collections import OrderedDict, deque
from pathlib import Path

import cv2
import numpy as np
import rawpy
from PIL import Image, ImageOps

import camera_profiles as profiles
import film
import heal
import local_edits
from gpu_engine import DISPLAY_FORMATS, GPU, GpuError, needs_detail

cv2.setNumThreads(0)  # let OpenCV pick; avoids oversubscription with the server's worker threads

RAW_EXT = {'arw', 'arq', 'sr2', 'srf', 'dng', 'nef', 'nrw', 'cr2', 'cr3', 'crw', 'raf', 'orf', 'rw2', 'pef', 'rwl', 'raw'}
JPEG_EXT = {'jpg', 'jpeg', 'jpe'}
# Display-referred like JPEG: PNG, TIFF, GIF (first frame) and PDF (first page, drawn by Windows' PDF engine).
RASTER_FORMATS = {'png': 'PNG', 'tif': 'TIFF', 'tiff': 'TIFF', 'gif': 'GIF', 'pdf': 'PDF'}
IMAGE_EXT = JPEG_EXT | set(RASTER_FORMATS)
PDF_PAGE = 'pdf_page.png'  # a PDF's first page, drawn once and kept beside the original
MAX_PIXELS = 160_000_000
LUM2020 = np.array([0.2627002, 0.6779981, 0.0593017], np.float32)
# LibRaw output is normalised to the largest white-balance multiplier, which leaves mid grey dark; +1.75 EV puts
# the median of default renders within ~10% of Core Image's default RAW rendering (measured on A7C ARWs).
BASELINE_EV = 1.75
AI_BASE, AI_PROXY = 'ai_base.png', 'ai_proxy.png'  # neural-edited base layer stored beside the original
PROXY_EDGE = 3072
WORKING_SPACE = 'Linear Rec.2020, 32-bit float'

SRGB_TO_XYZ = np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])
M709_TO_2020 = np.array([[0.627403954, 0.329282997, 0.043313049],
                         [0.069097268, 0.919540411, 0.011362321],
                         [0.016391421, 0.088013317, 0.895595262]], np.float32)
M2020_TO_709 = np.linalg.inv(M709_TO_2020).astype(np.float32)


class EngineError(Exception):
    pass


# ---------------------------------------------------------------- colour helpers
def srgb_encode(x):
    x = np.clip(x, 0.0, 1.0)
    # np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055), the same operations with fewer temporaries
    out = np.power(x, 1 / 2.4, out=np.empty(np.shape(x), x.dtype))
    out *= 1.055
    out -= 0.055
    np.multiply(x, 12.92, out=out, where=x <= 0.0031308)
    return out.astype(np.float32, copy=False)


def srgb_encode_bands(img):
    """np.clip(srgb_encode(img), 0, 1) over row bands on the pool, for full-resolution images."""
    out = np.empty(img.shape, np.float32)
    in_bands(lambda a, b: np.clip(srgb_encode(img[a:b]), 0.0, 1.0, out=out[a:b]), len(img), len(img))
    return out


def srgb_decode(x):
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def luma(img):
    return img @ LUM2020


def transform(img, m):
    return cv2.transform(np.ascontiguousarray(img, np.float32), np.asarray(m, np.float32))


# ---------------------------------------------------------------- recipe
class Recipe:
    """Base-stage settings. Colour and tone settings go to the GPU stage as the raw recipe dict."""
    FIELDS = {'rotation': 0, 'distortion': 0, 'sharpness': 0, 'noise': 0, 'sharpRadius': 1.0, 'sharpDetail': 25,
              'sharpMasking': 0, 'nrDetail': 50, 'nrContrast': 0, 'colorNR': 0, 'colorNRDetail': 50, 'colorNRSmooth': 50,
              'caRed': 0, 'caBlue': 0, 'lensVignette': 0, 'lensVigMid': 50, 'tfVertical': 0, 'tfHorizontal': 0,
              'tfAspect': 0, 'tfScale': 100, 'tfOffsetX': 0, 'tfOffsetY': 0}

    def __init__(self, d=None):
        d = d or {}
        for k, default in self.FIELDS.items():
            v = d.get(k, default)
            setattr(self, k, float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else float(default))
        hl = d.get('hlRecon', 100)
        self.hlRecon = float(hl) if isinstance(hl, (int, float)) and not isinstance(hl, bool) else 100.0
        self.noiseMode = d.get('noiseMode', 'manual')
        self.lensCorrection = d.get('lensCorrection', True)
        self.cameraProfile = d.get('cameraProfile', 'auto')
        c = d.get('crop')
        self.crop = tuple(float(c[k]) for k in ('x', 'y', 'w', 'h')) if isinstance(c, dict) else None
        spots = d.get('spots')
        self.spots = spots if isinstance(spots, list) else []  # healing (heal.py), validated by server.validate_recipe


# ---------------------------------------------------------------- RAW colour
def channel_ceilings(raw):
    """Per-channel clip level of LibRaw's white-balanced output (highlight mode Ignore normalises the
    multipliers to their maximum, so channel c saturates at mult_c / max(mult))."""
    wb = np.asarray(raw.camera_whitebalance, np.float64)[:3]
    if not (wb > 0).all():
        wb = np.asarray(raw.daylight_whitebalance, np.float64)[:3]
    if not (wb > 0).all():
        wb = np.ones(3)
    return (wb / wb.max()).astype(np.float32)


def _fill_holes(num, den):
    """Pull-push: weighted means pulled down an image pyramid, then pushed back up where data is sparse."""
    levels = [(num, den)]
    while min(levels[-1][1].shape) > 2:
        n, d = levels[-1]
        size = (max(1, d.shape[1] // 2), max(1, d.shape[0] // 2))
        levels.append((cv2.resize(n, size, interpolation=cv2.INTER_AREA), cv2.resize(d, size, interpolation=cv2.INTER_AREA)))
    n, d = levels[-1]
    est = np.where(d[..., None] > 1e-6, n / np.maximum(d, 1e-6)[..., None], 1.0 / 3.0).astype(np.float32)
    for n, d in reversed(levels[:-1]):
        up = cv2.resize(est, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_LINEAR).reshape(d.shape + (3,))
        own = np.where(d[..., None] > 1e-6, n / np.maximum(d, 1e-6)[..., None], up)
        alpha = np.clip(d * 4.0, 0.0, 1.0)[..., None]
        est = (own * alpha + up * (1.0 - alpha)).astype(np.float32)
    return est


def _sample(small, ys, xs, shape):
    """Bilinear lookup of a low-res map at full-resolution pixel coordinates."""
    sh, sw = small.shape[:2]
    fy = np.clip((ys + 0.5) * sh / shape[0] - 0.5, 0, sh - 1)
    fx = np.clip((xs + 0.5) * sw / shape[1] - 0.5, 0, sw - 1)
    y0, x0 = fy.astype(np.int32), fx.astype(np.int32)
    y1, x1 = np.minimum(y0 + 1, sh - 1), np.minimum(x0 + 1, sw - 1)
    ty, tx = (fy - y0)[:, None], (fx - x0)[:, None]
    top = small[y0, x0] * (1 - tx) + small[y0, x1] * tx
    return top * (1 - ty) + (small[y1, x0] * (1 - tx) + small[y1, x1] * tx) * ty


def reconstruct_highlights(img, ceiling, strength):
    """Hue-preserving highlight reconstruction in white-balanced camera space. A channel that hit its ceiling
    is rebuilt from the chroma of nearby unclipped bright pixels, so clipped Sony highlights keep their hue
    instead of turning magenta or cyan. Strength 0 clips every channel at the lowest ceiling (neutral white)."""
    if strength <= 0:
        return np.minimum(img, ceiling.min())
    lo, hi = ceiling * 0.90, ceiling * 0.985
    near = np.empty(img.shape[:2], bool)
    in_bands(lambda a, b: np.any(img[a:b] >= lo, axis=2, out=near[a:b]), len(img))
    if not near.any():
        return img
    h, w = near.shape
    s = min(1.0, 512 / max(h, w))
    size = (max(1, round(w * s)), max(1, round(h * s)))
    small = _pool().submit(cv2.resize, img, size, interpolation=cv2.INTER_AREA)  # OpenCV runs single-threaded here
    clipped = cv2.resize(near.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    small = small.result()
    total = small.sum(axis=2)
    ratio = small / np.maximum(total, 1e-6)[..., None]
    bright = np.clip((small / ceiling).max(axis=2) / 0.6, 0.0, 1.0)
    weight = ((1.0 - clipped) ** 4 * bright * (total > 1e-4)).astype(np.float32)
    chroma = _fill_holes((ratio * weight[..., None]).astype(np.float32), weight)

    ys, xs = np.nonzero(near)
    v = img[ys, xs]
    t = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    m = t * t * (3.0 - 2.0 * t)
    rho = np.maximum(_sample(chroma, ys, xs, (h, w)), 0.02)
    k = (v / rho).max(axis=1, keepdims=True)
    rebuilt = np.maximum(v, k * rho)
    out = np.empty_like(img)
    in_bands(lambda a, b: np.copyto(out[a:b], img[a:b]), len(img))
    out[ys, xs] = v + m * (rebuilt - v) * min(1.0, strength / 100.0)
    return out


# ---------------------------------------------------------------- base-stage geometry
def apply_noise_fallback(img, strength):
    """Image-space luminance/colour smoothing for JPEGs and AI layers (RAWs are denoised in the decoder).
    Runs on display-range linear sRGB before the working-space conversion."""
    disp = srgb_encode(img)
    sigma = 0.015 + strength / 100 * 0.10
    return srgb_decode(cv2.bilateralFilter(disp, 0, sigma, 2.5))


def apply_sharpen(img, amount, radius=1.0, detail=25.0, masking=0.0, scale=1.0):
    """Luminance unsharp mask. Radius is in full-resolution pixels; Detail limits halos (low = gentle edges,
    high = full texture); Masking restricts sharpening to edges."""
    y = luma(img)
    blur = cv2.GaussianBlur(y, (0, 0), max(0.5, radius * scale))
    d = y - blur
    lim = (0.02 + detail / 100 * 0.4) * np.maximum(blur, 1e-3)
    d = lim * np.tanh(d / lim)
    if masking > 0:
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        edge = np.sqrt(gx * gx + gy * gy) / np.maximum(blur, 1e-3)
        lo = masking / 100 * 0.6
        d = d * np.clip((edge - lo) / (lo * 0.5 + 0.05), 0.0, 1.0)
    return img + (d * (amount / 100 * 1.6))[..., None]


def box(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided(guide, src, r, eps):
    """Guided filter (He et al.): edge-aware smoothing of src following the structure of guide."""
    mg, ms = box(guide, r), box(src, r)
    a = (box(guide * src, r) - mg * ms) / (box(guide * guide, r) - mg * mg + eps)
    return box(a, r) * guide + box(ms - a * mg, r)


def fast_guided(p, radius_frac, eps, work=768):
    """Self-guided edge-aware smoothing with a radius relative to the image, solved at <= 768 px and applied
    at full resolution, so preview and export see the same structure."""
    h, w = p.shape[:2]
    s = min(1.0, work / max(h, w))
    small = cv2.resize(p, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else p
    r = max(1, round(radius_frac * max(h, w) * s))
    m = box(small, r)
    a = (box(small * small, r) - m * m)
    a = a / (a + eps)
    b = m - a * m
    a, b = box(a, r), box(b, r)
    if s < 1:
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        b = cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
    return a * p + b


OK_M1 = np.array([[0.616755738, 0.360198437, 0.023045825], [0.265133064, 0.635839364, 0.099027572],
                  [0.100102653, 0.203906507, 0.695990839]], np.float32)
OK_M2 = np.array([[0.210454255, 0.793617785, -0.004072047], [1.977998495, -2.428592205, 0.450593710],
                  [0.025904037, 0.782771766, -0.808675766]], np.float32)


def to_oklab(img):
    return transform(np.cbrt(transform(img, OK_M1)), OK_M2)


def from_oklab(lab):
    lms = transform(lab, np.linalg.inv(OK_M2))
    return transform(lms * lms * lms, np.linalg.inv(OK_M1))


# ---------------------------------------------------------------- auto exposure helpers (mirror develop.wgsl)
SOS_GREY = 0.461   # sRGB code value of 18% grey: ISO 12232 standard output sensitivity (sRGB 118 of 255)
VIEW_NAMES = ('standard', 'agx', 'agxPunchy')
BW_CENTRES = np.array([29.234, 52.776, 109.769, 142.495, 194.769, 264.052, 293.774, 328.363, 389.234], np.float32)


def bw_luma(img, mix):
    """develop.wgsl step 5, the black & white mixer: Rec.2020 luminance shifted by colour per Oklab hue band."""
    lab = to_oklab(img)
    h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    h = np.where(h < BW_CENTRES[0], h + 360.0, h)
    k = np.clip(np.searchsorted(BW_CENTRES[1:], h, side='right'), 0, 7)
    t = np.clip((h - BW_CENTRES[k]) / (BW_CENTRES[k + 1] - BW_CENTRES[k]), 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    m = np.asarray(mix, np.float32)
    amt = (m[k] * (1.0 - t) + m[(k + 1) % 8] * t) / 100.0
    chroma = np.minimum(np.hypot(lab[..., 1], lab[..., 2]) / 0.15, 1.0)
    return np.maximum(luma(img), 0.0) * np.exp2(amt * chroma * 2.0)


def _agx_curve(x):
    x2 = x * x
    x4 = x2 * x2
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232


def view_neutral(y, view, white_ev=5.0):
    """sRGB display value (0..1) of a neutral scene luminance through develop.wgsl's view transform."""
    if view == 'standard':
        v = max(y, 0.0)
        if v > 0.82:
            v = 0.82 + 0.18 * (1.0 - math.exp(-(v - 0.82) / 0.18))
        return float(srgb_encode(np.float32(v)))
    lo, hi = math.log2(0.18) - white_ev * (10.0 / 6.5), math.log2(0.18) + white_ev
    v = _agx_curve(min(1.0, max(0.0, (math.log2(max(y, 1e-10)) - lo) / (hi - lo))))
    if view == 'agxPunchy':
        v = max(v, 0.0) ** 1.35
    return float(srgb_encode(np.float32(min(1.0, max(0.0, v)) ** 2.2)))


def exposure_for(display_at, target, lo=-6.0, hi=6.0):
    """The exposure (EV) at which display_at(ev), increasing in ev, reaches target."""
    if display_at(lo) >= target:
        return lo
    if display_at(hi) <= target:
        return hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if display_at(mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def apply_color_nr(img, amount, detail, smooth):
    """Colour noise reduction: Oklab chroma smoothed by a guided filter that follows lightness edges."""
    h, w = img.shape[:2]
    lab = to_oklab(img)
    # Chroma noise is low-frequency: filter it at <= 2000 px and bring it back up (lightness stays full size).
    s = min(1.0, 2000 / max(h, w))
    small = cv2.resize(lab, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else lab
    L = np.ascontiguousarray(small[..., 0])
    r = max(2, round(amount / 100 * 0.006 * max(h, w) * s))
    eps = (1.0 - detail / 100) * 0.004 + 1e-5
    ab = np.empty(small.shape[:2] + (2,), np.float32)
    for i, c in enumerate((1, 2)):
        ch = np.ascontiguousarray(small[..., c])
        out = guided(L, ch, r, eps)
        if smooth > 0:
            out = out + (guided(L, out, r * 3, eps * 4) - out) * (smooth / 100 * 0.6)
        ab[..., i] = out - ch  # the correction, so full-resolution chroma detail outside noise is kept
    if s < 1:
        ab = cv2.resize(ab, (w, h), interpolation=cv2.INTER_LINEAR)
    lab[..., 1:] += ab
    return from_oklab(lab)


def apply_luma_detail(img, detail, contrast, scale):
    """Luminance noise reduction Detail and Contrast: restore fine detail and local contrast after the
    decoder's denoise (Detail 50 and Contrast 0 leave the image unchanged)."""
    y = np.maximum(luma(img), 1e-6)
    ly = np.log2(y)
    gain = np.zeros_like(ly)
    if detail != 50:
        gain += (ly - cv2.GaussianBlur(ly, (0, 0), max(0.5, 0.8 * scale))) * ((detail - 50) / 50 * 0.6)
    if contrast > 0:
        gain += (ly - cv2.GaussianBlur(ly, (0, 0), max(1.0, 4.0 * scale))) * (contrast / 100 * 0.5)
    return img * np.exp2(gain)[..., None]


def apply_ca(img, red, blue):
    """Lateral chromatic aberration: scale the red and blue planes about the centre (up to +-0.2 %)."""
    if not red and not blue:
        return img
    h, w = img.shape[:2]
    out = np.empty(img.shape, img.dtype)
    in_bands(lambda a, b: np.copyto(out[a:b], img[a:b]), h)
    for c, m in ca_matrices(w, h, red, blue):
        plane = np.empty((h, w), img.dtype)
        in_bands(lambda a, b: np.copyto(plane[a:b], img[a:b, :, c]), h)
        plane = warp(plane, m, (w, h))
        in_bands(lambda a, b: np.copyto(out[a:b, :, c], plane[a:b]), h)
    return out


def ca_matrices(w, h, red, blue):
    """apply_ca's warps of a w x h image: (channel, 2x3 matrix) for each plane it scales."""
    out = []
    for c, amount in ((0, red), (2, blue)):
        if amount:
            s = 1 + amount / 100 * 0.002
            out.append((c, np.float32([[s, 0, (1 - s) * w / 2], [0, s, (1 - s) * h / 2]])))
    return out


def apply_lens_vignette(img, amount, midpoint):
    """Lens vignetting correction, relative to the full uncropped frame (positive brightens the corners)."""
    if not amount:
        return img
    h, w = img.shape[:2]
    gain = vignette_gain(w, h, amount, midpoint)
    out = np.empty(img.shape, np.result_type(img.dtype, np.float32))
    # 32-row bands keep the temporaries small
    in_bands(lambda a, b: np.multiply(img[a:b], gain(a, b)[..., None], out=out[a:b]), h, h)
    return out


def vignette_gain(w, h, amount, midpoint):
    """apply_lens_vignette's gain for a w x h image: gain(a, b) for rows a..b-1."""
    ys = (np.arange(h, dtype=np.float32) + 0.5 - h / 2) / (h / 2)
    xs = (np.arange(w, dtype=np.float32) + 0.5 - w / 2) / (w / 2)
    xx = xs[None, :] ** 2 * (w * w)
    lo = 0.1 + midpoint / 100 * 0.6

    def gain(a, b):
        r = np.sqrt(xx + ys[a:b, None] ** 2 * (h * h)) / math.hypot(w, h)
        t = np.clip((r - lo) / (1.05 - lo), 0.0, 1.0)
        return np.exp2(amount / 100 * 1.5 * t * t * (3 - 2 * t))
    return gain


def apply_transform(img, vertical, horizontal, aspect, scale, offset_x, offset_y):
    """Perspective (keystone) correction as a camera rotation, then aspect, scale and offset."""
    h, w = img.shape[:2]
    M = transform_matrix(w, h, vertical, horizontal, aspect, scale, offset_x, offset_y)
    if M is None:
        return img
    return warp(img, M, (w, h))


def transform_matrix(w, h, vertical, horizontal, aspect, scale, offset_x, offset_y):
    """apply_transform's homography (source -> output pixel indices) for a w x h image, or None for no transform."""
    if not (vertical or horizontal or aspect or scale != 100 or offset_x or offset_y):
        return None
    f = math.hypot(w, h)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)
    av, ah = math.radians(vertical / 100 * 20), math.radians(horizontal / 100 * 20)
    rx = np.array([[1, 0, 0], [0, math.cos(av), -math.sin(av)], [0, math.sin(av), math.cos(av)]])
    ry = np.array([[math.cos(ah), 0, math.sin(ah)], [0, 1, 0], [-math.sin(ah), 0, math.cos(ah)]])
    H = K @ rx @ ry @ np.linalg.inv(K)
    sx = scale / 100 * 2 ** (aspect / 100 * 0.5)
    sy = scale / 100 * 2 ** (-aspect / 100 * 0.5)
    S = np.array([[sx, 0, w / 2 * (1 - sx) + offset_x / 100 * w * 0.5],
                  [0, sy, h / 2 * (1 - sy) + offset_y / 100 * h * 0.5], [0, 0, 1]])
    M = S @ H
    # Constrain to the frame: zoom just enough that no output pixel samples outside the photo.
    edge = np.array([[0, 0, 1], [w / 2, 0, 1], [w, 0, 1], [w, h / 2, 1], [w, h, 1], [w / 2, h, 1], [0, h, 1], [0, h / 2, 1]], np.float64).T

    def inside(z):
        Z = np.array([[z, 0, w / 2 * (1 - z)], [0, z, h / 2 * (1 - z)], [0, 0, 1]])
        q = np.linalg.inv(Z @ M) @ edge
        q = q[:2] / q[2]
        return (q[0] >= -0.5).all() and (q[0] <= w - 0.5).all() and (q[1] >= -0.5).all() and (q[1] <= h - 0.5).all()

    lo, hi = 1.0, 4.0
    if not inside(lo):
        for _ in range(24):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if inside(mid) else (mid, hi)
        z = hi
        M = np.array([[z, 0, w / 2 * (1 - z)], [0, z, h / 2 * (1 - z)], [0, 0, 1]]) @ M
    return M


def haze_map(img):
    """Dark-channel-prior haze transmission (He et al.) and airlight, solved at <= 384 px."""
    h, w = img.shape[:2]
    s = min(1.0, 384 / max(h, w))
    small = np.maximum(cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA), 0.0)
    white = max(float(np.percentile(small.max(axis=2), 99.5)), 1e-3)
    n = small / white
    k = 2 * max(1, round(0.015 * min(n.shape[:2]))) + 1
    kernel = np.ones((k, k), np.uint8)
    dark = cv2.erode(np.ascontiguousarray(n.min(axis=2)), kernel)
    top = np.argsort(dark.ravel())[-max(1, dark.size // 1000):]
    air = np.maximum(n.reshape(-1, 3)[top].mean(axis=0), 1e-3)
    t = 1.0 - 0.95 * cv2.erode(np.ascontiguousarray((n / air).min(axis=2)), kernel)
    t = guided(np.ascontiguousarray(luma(n)), t.astype(np.float32), 2 * k, 1e-3)
    t = cv2.resize(np.clip(t, 0.05, 1.0).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return t, [float(v) for v in air * white]


def detail_parts(img):
    """Resolution-independent structure of the base for the GPU: fine, medium and large detail in log2
    luminance (Texture, Clarity, Midtone Detail, defringe) and the haze transmission map (Dehaze).
    Returns the four H x W float32 layers and the scene airlight."""
    h, w = img.shape[:2]
    ly = np.log2(np.maximum(luma(img), 1e-6)).astype(np.float32)
    fine = ly - cv2.GaussianBlur(ly, (0, 0), max(0.8, 0.0009 * max(h, w)))
    mid = ly - fast_guided(ly, 0.012, 0.3)
    large = ly - fast_guided(ly, 0.045, 0.5)
    t, air = haze_map(img)
    return [fine, mid, large, t.astype(np.float32)], air


def detail_layers(img):
    """detail_parts() as one H x W x 4 float32 array (the export path's aux input)."""
    parts, air = detail_parts(img)
    return np.dstack(parts).astype(np.float32), air


_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        import os
        _POOL = ThreadPoolExecutor(min(16, os.cpu_count() or 4), thread_name_prefix='octane-bands')
    return _POOL


def in_bands(fn, rows, bands=16):
    """fn(a, b) over row bands [a, b) on a thread pool. NumPy releases the GIL while casting and copying, so
    float16 conversions of a 24 MP base run ~7x faster than in one pass."""
    step = max(32, -(-rows // bands))
    list(_pool().map(lambda a: fn(a, min(rows, a + step)), range(0, rows, step)))
    return _POOL


def band_max(img):
    """Per-channel maximum of an H x W x C image over row bands (exact: a maximum does not depend on order)."""
    step = max(32, -(-len(img) // 16))
    parts = _pool().map(lambda a: img[a:a + step].reshape(-1, img.shape[2]).max(axis=0), range(0, len(img), step))
    return np.max(list(parts), axis=0)


# ---------------------------------------------------------------- banded warps
# OpenCV runs each warp on one core here (cv2.setNumThreads(0)), and a warp's rows cannot be split by translating its
# matrix: OpenCV 5 maps every output pixel to float32 source coordinates, which a shifted origin rounds differently.
# warp() computes those coordinates exactly as OpenCV's kernel does and remaps row bands on the pool instead; cv2.remap
# shares the warp kernels' interpolation code, so the pixels are identical. _warp_lanes() checks this against cv2
# once per process, and an OpenCV build it does not reproduce gets the plain cv2 call.
_LANES = None


def _fma32(a, xs, c, out):
    """out = float32 a * xs + c with one rounding, like OpenCV's v_fma, for float32 a, integer xs (a float64 row) and
    float32 c (a column). a * xs is exact in float64, and so is the sum wherever its bits fit in 53. In other rows
    (|c| far below |a|, which barely happens), a sum that float64 rounds onto a float32 halfway point is settled by
    its exact error."""
    p = np.float64(a) * xs
    np.add(p, c.astype(np.float64)[:, None], out=out, casting='same_kind')
    if not a or not len(xs):
        return
    # a * x + c is a multiple of the lowest bit a float32 a or c can have (24 significant bits) and below 2^hi
    ea, (mc, ec) = np.frexp(a)[1], np.frexp(c)
    lo = np.minimum(ea - 24, np.where(mc != 0, ec - 24, ea - 24))
    hi = np.frexp(abs(float(a)) * xs[-1] + np.abs(c.astype(np.float64)))[1]
    for r in np.nonzero(hi - lo > 53)[0]:
        cr = np.float64(c[r])
        s = p + cr
        j = np.nonzero((s.view(np.uint64) & np.uint64(0x1FFFFFFF)) == np.uint64(0x10000000))[0]
        if len(j):
            s, pj = s[j], p[j]
            e = (pj - (s - (s - pj))) + (cr - (s - pj))  # two-sum error of p + c
            k = e != 0
            out[r, j[k]] = np.nextafter(s[k], np.copysign(np.inf, e[k])).astype(np.float32)


def _warp_maps(m, a, b, w, lanes):
    """Source coordinates of output rows a..b-1, as OpenCV's float32 warp kernel computes them from its matrix m
    (6 or 9 float32): fused multiply-adds in the vector loop (x < w - w % lanes), plain float32 arithmetic in the
    scalar loop for the last columns, then the perspective divide."""
    y = np.arange(a, b, dtype=np.float32)
    v = w - w % lanes
    xs, xt = np.arange(v, dtype=np.float64), np.arange(v, w, dtype=np.float32)[None, :]

    def coord(i):
        out = np.empty((b - a, w), np.float32)
        _fma32(m[i], xs, y * m[i + 1] + m[i + 2], out[:, :v])
        out[:, v:] = xt * m[i] + (y * m[i + 1])[:, None] + m[i + 2]
        return out

    sx, sy = coord(0), coord(3)
    if len(m) == 9:
        sw = coord(6)
        sx /= sw
        sy /= sw
    return sx, sy


def _warp_matrix(M):
    """The float32 output-to-source matrix OpenCV's warp kernels run on: warpAffine inverts its 2x3 matrix inline in
    double, warpPerspective calls cv::invert."""
    M = np.asarray(M, np.float64)
    if M.shape == (3, 3):
        return [np.float32(v) for v in cv2.invert(M)[1].ravel()]
    m0, m1, m2, m3, m4, m5 = (float(v) for v in M.ravel())
    d = m0 * m4 - m1 * m3
    d = 1.0 / d if d != 0 else 0.0
    a11, a12, a21, a22 = m4 * d, m1 * -d, m3 * -d, m0 * d
    return [np.float32(v) for v in (a11, a12, -a11 * m2 - a12 * m5, a21, a22, -a21 * m2 - a22 * m5)]


def _remap_warp(img, M, size, lanes):
    w, h = size
    m = _warp_matrix(M)
    out = np.empty((h, w) + img.shape[2:], np.float32)

    def band(a, b):
        sx, sy = _warp_maps(m, a, b, w, lanes)
        cv2.remap(img, sx, sy, cv2.INTER_LINEAR, dst=out[a:b], borderMode=cv2.BORDER_REPLICATE)

    in_bands(band, h, h)
    return out


def _warp_lanes():
    """Columns per step of OpenCV's vector warp loop (16 with AVX2), found by reproducing cv2's warps of a small
    random image whose 61 columns leave each candidate a different scalar tail; 0 if none reproduces them."""
    global _LANES
    if _LANES is None:
        img = np.random.default_rng(0).random((29, 61, 3), np.float32) * 4
        mats = (cv2.getRotationMatrix2D((30.5, 14.5), -3.0, 1.1),
                np.float32([[1.0006, 0, -0.0183], [0, 1.0006, -0.0087]]),
                np.array([[1.02, 0.05, -1.5], [0.01, 0.97, 0.8], [1e-4, -2e-4, 1.0]]))

        def same(lanes):
            for M in mats:
                fn = cv2.warpPerspective if M.shape == (3, 3) else cv2.warpAffine
                for src in (img, np.ascontiguousarray(img[..., 1])):
                    want = fn(src, M, (61, 29), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    if not np.array_equal(_remap_warp(src, M, (61, 29), lanes), want):
                        return False
            return True

        _LANES = next((n for n in (16, 8, 32, 4, 64) if same(n)), 0)
    return _LANES


def warp(img, M, size):
    """cv2.warpAffine (2x3 M) or cv2.warpPerspective (3x3 M) to `size` (w, h), bilinear with replicated borders: the
    same pixels, with float32 images remapped in row bands on the pool."""
    # float32 with 1 or 3 channels, and sizes below 32767 (cv2.remap's limit)
    fits = img.dtype == np.float32 and (img.ndim == 2 or img.shape[2] == 3) and max(img.shape[:2] + tuple(size)) < 32767
    if fits and _warp_lanes():
        return _remap_warp(img, M, size, _warp_lanes())
    fn = cv2.warpPerspective if np.shape(M) == (3, 3) else cv2.warpAffine
    return fn(img, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def pack_base(img, layers):
    """H x W x 8 float16 base for the GPU: linear Rec.2020 RGB, the four detail_parts() layers, 0."""
    out = np.empty(img.shape[:2] + (8,), np.float16)

    def band(a, b):
        out[a:b, :, :3] = np.clip(img[a:b], -60000.0, 60000.0)
        for i, layer in enumerate(layers):
            out[a:b, :, 3 + i] = layer[a:b]
        out[a:b, :, 7] = 0

    in_bands(band, img.shape[0])
    return out


def resize_base(base, size):
    """Area-downscale an H x W x 8 float16 base to `size` (w, h): float32 conversion in bands, the two 4-channel
    halves resized in parallel (OpenCV has no float16 resize)."""
    f = np.empty(base.shape, np.float32)
    pool = in_bands(lambda a, b: f.__setitem__(slice(a, b), base[a:b]), base.shape[0])
    halves = list(pool.map(lambda i: cv2.resize(np.ascontiguousarray(f[..., i:i + 4]), size, interpolation=cv2.INTER_AREA), (0, 4)))
    del f
    out = np.empty((size[1], size[0], 8), np.float16)

    def band(a, b):
        out[a:b, :, :4] = halves[0][a:b]
        out[a:b, :, 4:] = halves[1][a:b]

    in_bands(band, size[1])
    return out


def apply_distortion(img, distortion):
    if not distortion:
        return img
    h, w = img.shape[:2]
    maps = distortion_maps(w, h, distortion)
    out = np.empty(img.shape, img.dtype)

    def band(a, b):  # output rows only read their own rows of the maps
        map_x, map_y = maps(a, b)
        cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, dst=out[a:b], borderMode=cv2.BORDER_REPLICATE)

    in_bands(band, h, h)
    return out


def distortion_maps(w, h, distortion):
    """apply_distortion's remap of a w x h image: maps(a, b) gives the source coordinates of output rows a..b-1."""
    s = distortion / 100 * 0.35
    cx, cy, hx, hy = w / 2, h / 2, w / 2, h / 2
    xs = (np.arange(w, dtype=np.float32) + 0.5 - cx) / hx
    ys = (np.arange(h, dtype=np.float32) + 0.5 - cy) / hy

    def maps(a, b):
        px, py = np.meshgrid(xs, ys[a:b])
        r2 = (px * px + py * py) * 0.5
        k = (1 + s * r2) / (1 + max(s, 0.0))
        return (cx + hx * px * k - 0.5).astype(np.float32), (cy + hy * py * k - 0.5).astype(np.float32)
    return maps


def apply_rotation(img, degrees):
    if abs(degrees) <= 0.0001:
        return img
    h, w = img.shape[:2]
    return warp(img, rotation_matrix(w, h, degrees), (w, h))


def rotation_matrix(w, h, degrees):
    """apply_rotation's affine (source -> output pixel indices): straighten about the centre, zoomed to fill."""
    a = -degrees * math.pi / 180
    c, s = abs(math.cos(a)), abs(math.sin(a))
    scale = max(c + h / w * s, c + w / h * s)
    return cv2.getRotationMatrix2D((w / 2, h / 2), -degrees, scale)


def crop_box(w, h, crop):
    """apply_crop's pixel box (x0, y0, x1, y1) in a w x h image."""
    x, y, cw, ch = crop
    x0, y0 = max(0, int(round(w * x))), max(0, int(round(h * y)))
    x1, y1 = min(w, int(round(w * (x + cw)))), min(h, int(round(h * (y + ch))))
    if x1 - x0 < 1 or y1 - y0 < 1:
        raise EngineError('Invalid crop')
    return x0, y0, x1, y1


def apply_crop(img, crop):
    if not crop:
        return img
    x0, y0, x1, y1 = crop_box(img.shape[1], img.shape[0], crop)
    return np.ascontiguousarray(img[y0:y1, x0:x1])


# ---------------------------------------------------------------- crop-aware framing
# With a crop, Engine._geometry works back from the crop box to the rows each stage reads, then runs each stage on
# those rows alone. Rows stay full width: a row's warp coordinates and its remap do not depend on the other rows, but
# a narrower remap would move OpenCV's scalar-tail columns. A stage remaps from a cut of its source rows with the maps
# shifted onto the cut. That is exact: the shift is an integer no larger than any coordinate, so each float32
# coordinate keeps its fraction, and the cut holds every tap and reaches the frame edge wherever a tap is clamped.
def _tap_rows(lo, hi, h):
    """Source rows [s0, s1) of an h-row frame that bilinear taps at y coordinates lo..hi read, plus a row each side,
    clamped to the frame. Non-finite or huge coordinates (OpenCV's integer conversion saturates them) take the whole
    frame."""
    if not (abs(lo) < 2 ** 20 and abs(hi) < 2 ** 20):
        return 0, h
    return min(max(math.floor(lo) - 1, 0), h - 1), min(max(math.floor(hi) + 2, 0), h - 1) + 1


def _remap_stage(maps, h, bounded):
    """A remap of an h-row frame as a row stage: need(a, b) gives the source rows [s0, s1) that output rows a..b-1
    read, run(src, s0, a, b) computes those output rows from src, which holds source rows s0... maps(a, b) gives the
    float32 source coordinates of output rows a..b-1. bounded: rows a and b - 1 bound the y coordinates of the rows
    between them, up to rounding that the margin row covers; otherwise the stage reads the whole frame."""
    def need(a, b):
        if not bounded:
            return 0, h
        sy = np.concatenate([maps(y, y + 1)[1] for y in (a, b - 1)])
        return _tap_rows(sy.min(), sy.max(), h)

    def run(src, s0, a, b):
        out = np.empty((b - a,) + src.shape[1:], np.float32)

        def band(i, j):
            sx, sy = maps(a + i, a + j)
            if s0:
                sy -= np.float32(s0)
            cv2.remap(src, sx, sy, cv2.INTER_LINEAR, dst=out[i:j], borderMode=cv2.BORDER_REPLICATE)

        in_bands(band, b - a, b - a)
        return out
    return need, run


def _warp_stage(M, w, h, lanes):
    """warp(img, M, (w, h)) of a w x h image as a row stage. Down each column, OpenCV's float32 coordinates are
    monotone for an affine map, and within rounding of monotone for a perspective one whose divisor keeps its sign
    over the frame."""
    m = _warp_matrix(M)
    bounded = True
    if len(m) == 9:  # the divisor is linear, so its sign at the frame's corners holds everywhere between them
        ws = [float(m[6]) * x + float(m[7]) * y + float(m[8]) for x in (0, w - 1) for y in (0, h - 1)]
        bounded = min(ws) > 0 or max(ws) < 0
    return _remap_stage(lambda a, b: _warp_maps(m, a, b, w, lanes), h, bounded)


def _ca_stage(w, h, red, blue, lanes):
    """apply_ca as a row stage: green keeps its rows, red and blue are warps."""
    planes = [(c, _warp_stage(M, w, h, lanes)) for c, M in ca_matrices(w, h, red, blue)]

    def need(a, b):
        rows = [(a, b)] + [stage[0](a, b) for _, stage in planes]
        return min(s0 for s0, _ in rows), max(s1 for _, s1 in rows)

    def run(src, s0, a, b):
        out = np.empty((b - a,) + src.shape[1:], src.dtype)
        in_bands(lambda i, j: np.copyto(out[i:j], src[a - s0 + i:a - s0 + j]), b - a)
        for c, (plane_need, plane_run) in planes:
            p0, p1 = plane_need(a, b)
            plane = np.empty((p1 - p0, w), src.dtype)
            in_bands(lambda i, j: np.copyto(plane[i:j], src[p0 - s0 + i:p0 - s0 + j, :, c]), p1 - p0)
            plane = plane_run(plane, p0, a, b)
            in_bands(lambda i, j: np.copyto(out[i:j, :, c], plane[i:j]), b - a)
        return out
    return need, run


def _vignette_stage(w, h, amount, midpoint):
    """apply_lens_vignette as a row stage: per pixel, so each output row reads its own row."""
    gain = vignette_gain(w, h, amount, midpoint)

    def run(src, s0, a, b):
        out = np.empty((b - a,) + src.shape[1:], np.result_type(src.dtype, np.float32))
        in_bands(lambda i, j: np.multiply(src[a - s0 + i:a - s0 + j], gain(a + i, a + j)[..., None], out=out[i:j]),
                 b - a, b - a)
        return out
    return (lambda a, b: (a, b)), run


def crop_framing_fits(img):
    """crop_framing handles float32 RGB images that warp() remaps in bands."""
    return (img.dtype == np.float32 and img.ndim == 3 and img.shape[2] == 3 and img.flags.c_contiguous
            and max(img.shape[:2]) < 32767 and _warp_lanes() > 0)


def crop_framing(img, r):
    """Engine._geometry for a recipe with a crop: the same pixels, from only the rows of each stage that the crop
    needs."""
    h, w = img.shape[:2]
    lanes = _warp_lanes()
    stages = []
    if r.caRed or r.caBlue:
        stages.append(_ca_stage(w, h, r.caRed, r.caBlue, lanes))
    if r.lensVignette:
        stages.append(_vignette_stage(w, h, r.lensVignette, r.lensVigMid))
    if r.distortion:
        # Down each column the distortion map follows py * (1 + s (px^2 + py^2) / 2) with |px|, |py| < 1, whose slope
        # 1 + s px^2 / 2 + 3 s py^2 / 2 stays positive for s = distortion / 100 * 0.35 > -0.5.
        stages.append(_remap_stage(distortion_maps(w, h, r.distortion), h, r.distortion / 100 * 0.35 > -0.5))
    M = transform_matrix(w, h, r.tfVertical, r.tfHorizontal, r.tfAspect, r.tfScale, r.tfOffsetX, r.tfOffsetY)
    if M is not None:
        stages.append(_warp_stage(M, w, h, lanes))
    if abs(r.rotation) > 0.0001:
        stages.append(_warp_stage(rotation_matrix(w, h, r.rotation), w, h, lanes))
    x0, y0, x1, y1 = crop_box(w, h, r.crop)
    rows = [(y0, y1)]  # the output rows each stage computes, last stage first, then the source rows the first reads
    for need, _ in reversed(stages):
        rows.append(need(*rows[-1]))
    s0, s1 = rows.pop()
    out = img[s0:s1]
    for (_, run), (a, b) in zip(stages, reversed(rows)):
        out, s0 = run(out, s0, a, b), a
    return np.ascontiguousarray(out[y0 - s0:y1 - s0, x0:x1])


def geometry_params(r, w, h):
    """The framing that Engine._geometry applies to a w x h image, inverted for the GPU (develop.wgsl Frame.g0..g4,
    sensor_pos()): 20 floats taking a normalised output position back to the normalised source position.
    Rows g0..g2: homography from the straightened frame to the source frame before perspective and straighten
    (both are pixel-index maps, so they are wrapped in index <-> normalised conversions); g3: the crop box in the
    straightened frame; g4: lens distortion strength, then the source's width and height over its long edge."""
    N = np.array([[w, 0, -0.5], [0, h, -0.5], [0, 0, 1]], np.float64)   # normalised (pixel centres at i + 0.5) -> index
    H = np.eye(3)
    if abs(r.rotation) > 0.0001:
        H = np.linalg.inv(np.vstack([rotation_matrix(w, h, r.rotation), [0, 0, 1]])) @ H
    M = transform_matrix(w, h, r.tfVertical, r.tfHorizontal, r.tfAspect, r.tfScale, r.tfOffsetX, r.tfOffsetY)
    if M is not None:
        H = np.linalg.inv(M) @ H
    H = np.linalg.inv(N) @ H @ N
    crop = (0.0, 0.0, 1.0, 1.0)
    if r.crop:
        x0, y0, x1, y1 = crop_box(w, h, r.crop)
        crop = (x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h)
    L = max(w, h)
    return [*H[0], 0.0, *H[1], 0.0, *H[2], 0.0, *crop, r.distortion / 100 * 0.35 if r.distortion else 0.0, w / L, h / L, 0.0]


# The editor's decorative frames (Frame section; framedPhotoCanvas() in Octane.html draws the same), in display-encoded
# colours: a border of `size`% of the photo's width on every side. Paper adds faint fibres, instant a thin line.
FRAME_COLORS = {'white': (1.0, 1.0, 1.0), 'paper': (0xf2 / 255, 0xee / 255, 0xe4 / 255), 'instant': (0xf3 / 255, 0xf0 / 255, 0xe9 / 255)}


# Fine JPEG exports: quality per kind inside the 85-92 range, where higher quality costs size without visible gain.
FINE_JPEG_QUALITY = {'color': 92, 'gray': 90}

# Instagram export: an sRGB JPEG exactly 1080 px wide (Instagram ignores most colour management and resizes any other
# width). A height within 2 px of one of its post sizes snaps to it: a 16:9 crop is 1080 x 607.5, Instagram's 608.
INSTAGRAM_WIDTH = 1080
INSTAGRAM_HEIGHTS = (1080, 1350, 608, 566)  # 1:1, 4:5, 16:9, and 1.91:1, the widest an Instagram Original may be


def instagram_size(w, h):
    """(width, height) of the Instagram export of a w x h picture."""
    out = max(1, round(INSTAGRAM_WIDTH * h / w))
    snap = min(INSTAGRAM_HEIGHTS, key=lambda t: abs(t - out))
    return INSTAGRAM_WIDTH, snap if abs(snap - out) <= 2 else out


def fine_grain(disp, sigma=0.8, seed=20261018):
    """Faint luminance grain (sigma in 8-bit levels, ~0.7 px) only where the picture is smooth (skies, backdrops, fog),
    so an 8-bit JPEG keeps no bands. Measured on a gradient: a plain 8-bit JPEG leaves a 0.3-level staircase, the
    output dither does not survive JPEG at q85-90, and 0.8-level grain cuts the staircase to 0.03 while staying below
    visibility. Textured areas get none (they break up banding themselves), which keeps the file small."""
    L = disp if disp.ndim == 2 else disp[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    L8 = L.astype(np.float32) * 255
    spread = np.sqrt(np.maximum(cv2.blur(L8 * L8, (9, 9)) - cv2.blur(L8, (9, 9)) ** 2, 0))
    weight = np.clip((2.0 - spread) / 1.4, 0, 1)          # full grain below ~0.6 level of local spread, none above 2
    n = cv2.GaussianBlur(np.random.default_rng(seed).standard_normal(L.shape).astype(np.float32), (0, 0), 0.7)
    n *= sigma / 255 / (n.std() + 1e-6) * weight
    return disp + (n if disp.ndim == 2 else n[..., None])


def add_frame(disp, frame):
    """A developed image (H x W x 3, 0-1) inside the photo's frame; unchanged when the frame style is none."""
    style = (frame or {}).get('style')
    if style not in FRAME_COLORS:
        return disp
    h, w = disp.shape[:2]
    size = max(1.0, min(12.0, float((frame or {}).get('size', 5) or 5)))
    edge = max(1, round(w * size / 100))
    H, W = h + 2 * edge, w + 2 * edge
    out = np.empty((H, W, 3), np.float32)
    out[:] = FRAME_COLORS[style]
    if style == 'paper':
        rng = np.random.default_rng(2166136261)
        n, dot = min(1800, (W + H) // 4), max(1, round(W / 2400))
        xs, ys = (rng.random(n) * W).astype(int), (rng.random(n) * H).astype(int)
        for i in range(n):
            x, y = xs[i], ys[i]
            if edge <= x < edge + w and edge <= y < edge + h:
                continue
            ink, alpha = ((0x6d / 255, 0x66 / 255, 0x51 / 255), 0x11 / 255) if i % 3 else ((1.0, 1.0, 1.0), 0x50 / 255)
            patch = out[y:y + dot, x:x + dot]
            patch[:] = patch * (1 - alpha) + np.array(ink, np.float32) * alpha
    if style == 'instant':
        line = max(1, round(max(1, edge / 18) / 2))  # the half of the canvas stroke that shows outside the photo
        out[edge - line:edge + h + line, edge - line:edge + w + line] = (0xd5 / 255, 0xd0 / 255, 0xc6 / 255)
    out[edge:edge + h, edge:edge + w] = disp
    return out


def resize_to(img, limit):
    h, w = img.shape[:2]
    scale = min(1.0, limit / max(w, h))
    if scale >= 1.0:
        return img
    return cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- PNG, TIFF, GIF and PDF sources
# Display-referred like JPEG (standard view, no baseline exposure) and decoded at full resolution, so the zoomed editor
# shows their own pixels. 16-bit PNG and TIFF keep 16 bits (OpenCV; Pillow would cut them to 8), a 32-bit float TIFF
# is read as linear light, an embedded matrix/TRC ICC profile (Adobe RGB, ProPhoto, Display P3, a grey gamma) is
# converted exactly, and transparent areas are shown on white.
BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
D50_WHITE = np.array([0.9642, 1.0, 0.8249])  # the ICC profile connection space white


def _icc_tags(icc):
    count = struct.unpack('>I', icc[128:132])[0]
    tags = {}
    for i in range(min(count, 256)):
        sig, off, size = struct.unpack('>4sII', icc[132 + 12 * i:144 + 12 * i])
        tags[sig] = icc[off:off + size]
    return tags


def icc_name(icc):
    """An ICC profile's description ('Adobe RGB (1998)'), or None."""
    try:
        d = _icc_tags(icc).get(b'desc', b'')
        if d[:4] == b'desc':
            n = struct.unpack('>I', d[8:12])[0]
            text = d[12:12 + n].split(b'\0')[0].decode('latin-1')
        elif d[:4] == b'mluc':
            n, off = struct.unpack('>II', d[20:28])
            text = d[off:off + n].decode('utf-16-be')
        else:
            return None
        return text.strip('\x00 ').strip() or None
    except (struct.error, UnicodeDecodeError):
        return None


def _icc_curve(d):
    """An ICC curv / para tag -> transfer function from code values to linear light on [0, 1], or None."""
    if d[:4] == b'curv':
        n = struct.unpack('>I', d[8:12])[0]
        if n == 0:
            return lambda x: np.asarray(x, np.float32)
        if n == 1:
            g = struct.unpack('>H', d[12:14])[0] / 256
            return lambda x: np.power(np.maximum(x, 0), g).astype(np.float32)
        table = np.frombuffer(d[12:12 + 2 * n], '>u2').astype(np.float32) / 65535
        grid = np.linspace(0, 1, n, dtype=np.float32)
        return lambda x: np.interp(x, grid, table).astype(np.float32)
    if d[:4] == b'para':
        kind = struct.unpack('>H', d[8:10])[0]
        n = {0: 1, 1: 3, 2: 4, 3: 5, 4: 7}.get(kind)
        if n is None:
            return None
        p = [struct.unpack('>i', d[12 + 4 * k:16 + 4 * k])[0] / 65536 for k in range(n)] + [0.0] * (7 - n)
        g, a, b = p[0], (p[1] if n > 1 else 1.0), p[2]
        zero = -b / a if a else -np.inf
        # ICC parametric curves 0-4: (a x + b)^g + e from the break on, c x + f below it
        c, brk, e, f = {0: (0, -np.inf, 0, 0), 1: (0, zero, 0, 0), 2: (0, zero, p[3], p[3]),
                        3: (p[3], p[4], 0, 0), 4: (p[3], p[4], p[5], p[6])}[kind]
        return lambda x: np.where(x >= brk, np.power(np.maximum(a * x + b, 0), g) + e, c * x + f).astype(np.float32)
    return None


def icc_transform(icc):
    """An embedded ICC profile -> (state, curves, matrix). 'converted': a matrix/TRC profile, with per-channel
    transfer functions to linear light and the 3 x 3 from its primaries to linear sRGB primaries (D50 connection
    space adapted to D65 by Bradford; None when they are sRGB's). 'srgb': sRGB itself, read exactly like a JPEG.
    'unread': a profile this reader does not follow (LUT-based), read as sRGB."""
    try:
        tags = _icc_tags(icc)
        if icc[16:20] == b'GRAY':
            curves, m = [_icc_curve(tags[b'kTRC'])] * 3, np.eye(3)
        elif icc[16:20] == b'RGB ':
            if any(tags[t][:4] != b'XYZ ' for t in (b'rXYZ', b'gXYZ', b'bXYZ')):
                return 'unread', None, None
            primaries = np.array([struct.unpack('>3i', tags[t][8:20]) for t in (b'rXYZ', b'gXYZ', b'bXYZ')], np.float64).T / 65536
            curves = [_icc_curve(tags[t]) for t in (b'rTRC', b'gTRC', b'bTRC')]
            d65 = SRGB_TO_XYZ.sum(axis=1)
            adapt = np.linalg.inv(BRADFORD) @ np.diag((BRADFORD @ d65) / (BRADFORD @ D50_WHITE)) @ BRADFORD
            m = np.linalg.inv(SRGB_TO_XYZ) @ adapt @ primaries
        else:
            return 'unread', None, None
    except (KeyError, struct.error, ValueError, np.linalg.LinAlgError):
        return 'unread', None, None
    if any(c is None for c in curves):
        return 'unread', None, None
    x = np.linspace(0, 1, 65, dtype=np.float32)
    if np.abs(m - np.eye(3)).max() < 0.01 and all(np.abs(c(x) - srgb_decode(x)).max() < 0.004 for c in curves):
        return 'srgb', None, None
    return 'converted', curves, None if np.abs(m - np.eye(3)).max() < 1e-6 else m.astype(np.float32)


# Adobe RGB (1998) by its specification (primaries, D65 white, gamma 563/256), for camera JPEGs that carry no profile.
_ADOBE_XY = np.array([[0.64, 0.33], [0.21, 0.71], [0.15, 0.06]])
_ADOBE_XYZ = np.stack([_ADOBE_XY[:, 0] / _ADOBE_XY[:, 1], np.ones(3), (1 - _ADOBE_XY.sum(axis=1)) / _ADOBE_XY[:, 1]])
_ADOBE_XYZ = _ADOBE_XYZ * np.linalg.solve(_ADOBE_XYZ, SRGB_TO_XYZ.sum(axis=1))  # scaled so white is sRGB's D65
ADOBE_RGB = ([lambda x: np.power(np.maximum(x, 0), 563 / 256).astype(np.float32)] * 3,
             (np.linalg.inv(SRGB_TO_XYZ) @ _ADOBE_XYZ).astype(np.float32))


def exif_adobe_rgb(im):
    """True when a JPEG's EXIF marks it Adobe RGB the DCF 2.0 way, as cameras in Adobe RGB mode do instead of embedding
    a profile: ColorSpace 0xFFFF (Uncalibrated) and InteropIndex 'R03' (an option file, usually named _DSC....JPG)."""
    try:
        ex = im.getexif()
        exif = ex.get_ifd(0x8769)
        if exif.get(0xA001) != 0xFFFF or 0xA005 not in exif:
            return False
        index = ex.get_ifd(0xA005).get(0x0001)
        return (index.decode('latin-1') if isinstance(index, bytes) else str(index)).strip('\x00 ') == 'R03'
    except Exception:
        return False


def orient(arr, o):
    """EXIF orientation 1-8 applied to an H x W (x C) array, as ImageOps.exif_transpose does."""
    arr = {2: lambda a: a[:, ::-1], 3: lambda a: a[::-1, ::-1], 4: lambda a: a[::-1], 5: lambda a: a.swapaxes(0, 1),
           6: lambda a: np.rot90(a, -1), 7: lambda a: a.swapaxes(0, 1)[::-1, ::-1], 8: lambda a: np.rot90(a, 1)}.get(o, lambda a: a)(arr)
    return np.ascontiguousarray(arr)


class Raster:
    """Decoded PNG / TIFF / GIF / PDF pixels at full resolution: H x W x 3 code values (uint8 or uint16), or float32
    linear light (32-bit TIFF), with the embedded profile's transfer curves and matrix (None = sRGB)."""

    def __init__(self, pixels, curves=None, matrix=None):
        self.pixels, self.curves, self.matrix = pixels, curves, matrix

    def linear(self, arr):
        """`arr` (these pixels, possibly resized) -> linear sRGB-primaries float32."""
        if arr.dtype == np.float32:
            out = arr if self.curves is None else np.stack([c(np.maximum(arr[..., i], 0)) for i, c in enumerate(self.curves)], -1)
        else:
            top = 65535 if arr.dtype == np.uint16 else 255
            grid = np.arange(top + 1, dtype=np.float32) / np.float32(top)
            if self.curves is None:
                out = srgb_decode(grid)[arr]
            else:
                out = np.stack([c(grid)[arr[..., i]] for i, c in enumerate(self.curves)], -1)
        out = np.ascontiguousarray(out, np.float32)
        return out if self.matrix is None else transform(out, self.matrix)


# A PDF's first page drawn by Windows' own PDF engine (Windows.Data.Pdf, part of Windows 10 / 11) into a PNG: at
# OCTANE_DPI, or at OCTANE_IMAGE px on the long edge when that is more, within OCTANE_EDGE px and OCTANE_PIXELS.
_PDF_SCRIPT = r"""$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null=[Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]
$null=[Windows.Data.Pdf.PdfDocument,Windows.Data.Pdf,ContentType=WindowsRuntime]
$null=[Windows.Graphics.Imaging.BitmapEncoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$tasks=[System.WindowsRuntimeSystemExtensions].GetMethods()|Where-Object{$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1}
$asOp=$tasks|Where-Object{$_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'}|Select-Object -First 1
$asAction=$tasks|Where-Object{$_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction'}|Select-Object -First 1
function Wait($x,[Type]$t){$k=$asOp.MakeGenericMethod($t).Invoke($null,@($x));$k.Wait()|Out-Null;$k.Result}
$file=Wait ([Windows.Storage.StorageFile]::GetFileFromPathAsync($env:OCTANE_PDF)) ([Windows.Storage.StorageFile])
$doc=Wait ([Windows.Data.Pdf.PdfDocument]::LoadFromFileAsync($file)) ([Windows.Data.Pdf.PdfDocument])
$page=$doc.GetPage(0);$s=$page.Size;$long=[Math]::Max($s.Width,$s.Height)
$scale=[Math]::Max([double]$env:OCTANE_DPI/96,[double]$env:OCTANE_IMAGE/$long)
$scale=[Math]::Min($scale,[Math]::Min([double]$env:OCTANE_EDGE/$long,[Math]::Sqrt([double]$env:OCTANE_PIXELS/($s.Width*$s.Height))))
$opts=New-Object Windows.Data.Pdf.PdfPageRenderOptions
$opts.DestinationWidth=[uint32][Math]::Max(1,[Math]::Round($s.Width*$scale))
$opts.DestinationHeight=[uint32][Math]::Max(1,[Math]::Round($s.Height*$scale))
$opts.BitmapEncoderId=[Windows.Graphics.Imaging.BitmapEncoder]::PngEncoderId
$folder=Wait ([Windows.Storage.StorageFolder]::GetFolderFromPathAsync($env:OCTANE_DIR)) ([Windows.Storage.StorageFolder])
$out=Wait ($folder.CreateFileAsync($env:OCTANE_NAME,[Windows.Storage.CreationCollisionOption]::ReplaceExisting)) ([Windows.Storage.StorageFile])
$stream=Wait ($out.OpenAsync([Windows.Storage.FileAccessMode]::ReadWrite)) ([Windows.Storage.Streams.IRandomAccessStream])
try{$k=$asAction.Invoke($null,@($page.RenderToStreamAsync($stream,$opts)));$k.Wait()|Out-Null}finally{$stream.Dispose()}
[Console]::Out.Write((@{pages=$doc.PageCount;width=$opts.DestinationWidth;height=$opts.DestinationHeight;pageWidth=$s.Width;pageHeight=$s.Height}|ConvertTo-Json -Compress))
"""


def pdf_largest_picture(data):
    """Long edge in pixels of the largest picture (image XObject) in a PDF, 0 for none. Image dictionaries belong to
    streams, which are never inside compressed object streams, so scanning the file finds them."""
    best = 0
    for m in re.finditer(rb'/Subtype\s*/Image\b', data):
        start, end = data.rfind(b' obj', 0, m.start()), data.find(b'stream', m.end())
        part = data[max(0, start):end if end > 0 else m.end() + 4096]
        w = re.search(rb'/Width\s+(\d+)(?!\d)(?!\s+\d+\s+R)', part)
        h = re.search(rb'/Height\s+(\d+)(?!\d)(?!\s+\d+\s+R)', part)
        if w and h:
            best = max(best, int(w[1]), int(h[1]))
    return best


_TIFF_TYPES = {1: ('B', 1), 2: ('s', 1), 3: ('H', 2), 4: ('I', 4), 5: ('R', 8), 7: ('B', 1), 8: ('h', 2), 9: ('i', 4), 10: ('r', 8), 11: ('f', 4), 12: ('d', 8)}


def read_tiff_tags(path):
    """Minimal TIFF/EXIF reader for IFD0 + Exif IFD of TIFF-structured RAWs (ARW, NEF, DNG, ORF, ...)."""
    import struct
    tags = {}
    with open(path, 'rb') as f:
        head = f.read(8)
        if head[:2] not in (b'II', b'MM'):
            return tags
        e = '<' if head[:2] == b'II' else '>'
        if struct.unpack(e + 'H', head[2:4])[0] != 42:
            return tags

        def read_ifd(offset, depth=0):
            f.seek(offset)
            raw_count = f.read(2)
            if len(raw_count) < 2:
                return
            count = struct.unpack(e + 'H', raw_count)[0]
            entries = f.read(12 * count)
            for i in range(min(count, len(entries) // 12)):
                tag, typ, n, val = struct.unpack(e + 'HHI4s', entries[i * 12:i * 12 + 12])
                if typ not in _TIFF_TYPES or n > 4096:
                    continue
                code, size = _TIFF_TYPES[typ]
                total = size * n
                if total <= 4:
                    data = val[:total]
                else:
                    pos = f.tell()
                    f.seek(struct.unpack(e + 'I', val)[0])
                    data = f.read(total)
                    f.seek(pos)
                if len(data) < total:
                    continue
                if code == 's':
                    value = data.split(b'\x00')[0].decode('latin-1')
                elif code in 'Rr':
                    fmt = 'II' if code == 'R' else 'ii'
                    vals = [struct.unpack(e + fmt, data[j * 8:j * 8 + 8]) for j in range(n)]
                    vals = [a / b if b else 0.0 for a, b in vals]
                    value = vals[0] if n == 1 else tuple(vals)
                else:
                    vals = struct.unpack(e + code * n, data)
                    value = vals[0] if n == 1 else vals
                tags.setdefault(tag, value)
                if tag == 0x8769 and depth == 0 and isinstance(value, int):
                    here = f.tell()
                    read_ifd(value, 1)
                    f.seek(here)

        read_ifd(struct.unpack(e + 'I', head[4:8])[0])
    return tags


_DECODE_LUT = None


def _srgb_lut():
    global _DECODE_LUT
    if _DECODE_LUT is None:
        _DECODE_LUT = srgb_decode(np.arange(65536, dtype=np.float32) / 65535.0)
    return _DECODE_LUT


def read_base_srgb(path):
    """Load a stored base layer as float32 sRGB-encoded RGB in [0, 1]."""
    fast = _read_png16(path)
    if fast is not None:
        return fast
    return np.ascontiguousarray(_decode_base(path)[..., ::-1]).astype(np.float32) * (1.0 / 65535.0)


def read_base_linear(path):
    """A stored base layer as float32 linear RGB: _srgb_lut() looked up from the 16-bit samples on the band pool.
    The same as _srgb_lut()[(read_base_srgb(path) * 65535 + 0.5).astype(np.uint16)], since in float32
    u * (1 / 65535) * 65535 + 0.5 truncates back to u for all 65536 values (checked exhaustively). ~4.5x faster
    than that at 42 MP, ~3.5x for a proxy."""
    lut = _srgb_lut()
    fast = _read_png16(path, lut)
    if fast is not None:
        return fast
    src = _decode_base(path)[..., ::-1]   # BGR to RGB
    out = np.empty(src.shape, lut.dtype)
    # A row at a time: take() copies the indices to intp first. 'clip' writes straight to out ('raise' buffers it)
    # and never clips here, since every uint16 is an index into the 65536-entry table.
    in_bands(lambda a, b: [np.take(lut, src[r], out=out[r], mode='clip') for r in range(a, b)], len(src))
    return out


def _decode_base(path):
    """A stored base layer decoded by cv2, as uint16 in cv2's channel order."""
    data = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    if data is None:
        raise EngineError('The AI base layer could not be read.')
    if data.dtype != np.uint16:
        data = data.astype(np.uint16) * 257
    return data


PNG_BAND_BYTES = 4 << 20   # scanline bytes per deflate band


def _adler32_combine(a, b, n):
    """Adler-32 of X + Y from a = adler32(X), b = adler32(Y) and n = len(Y) (zlib's adler32_combine)."""
    m, r = 65521, n % 65521
    s1 = ((a & 0xffff) + (b & 0xffff) + m - 1) % m
    s2 = (r * (a & 0xffff) + (a >> 16) + (b >> 16) + m - r) % m
    return s2 << 16 | s1


def write_png16(path, rgb):
    """Write H x W x 3 uint16 RGB as a 16-bit PNG. cv2.imencode deflates on one thread after trying every filter
    on every row (~40 MB/s); here every row gets the Up filter and bands of rows are deflated (run-length matching,
    zlib releases the GIL) on the band pool into one zlib stream: each band ends in a sync flush and is its own IDAT
    chunk, and the bands' Adler-32s are combined. ~15x faster at about the same size for photos (Up + RLE matched
    cv2's adaptive filters + level 1); any PNG reader reads it."""
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    line = w * 6
    step = max(1, PNG_BAND_BYTES // line)

    def band(a):
        b = min(h, a + step)
        be = rgb[max(0, a - 1):b].byteswap().view(np.uint8).reshape(-1, line)   # PNG samples are big-endian
        rows = np.empty((b - a, line + 1), np.uint8)
        rows[:, 0] = 2                                                          # filter Up: byte minus the one above
        if a == 0:
            rows[0, 1:] = be[0]
        np.subtract(be[1:], be[:-1], out=rows[1 if a == 0 else 0:, 1:])
        z = zlib.compressobj(1, zlib.DEFLATED, -15, 9, zlib.Z_RLE)
        data = z.compress(rows) + z.flush(zlib.Z_FINISH if b == h else zlib.Z_SYNC_FLUSH)
        data = b'\x78\x01' + data if a == 0 else data                           # zlib header before the first band
        return data, zlib.crc32(data, zlib.crc32(b'IDAT')), zlib.adler32(rows), rows.nbytes

    def chunk(kind, data, crc=None):
        crc = zlib.crc32(data, zlib.crc32(kind)) if crc is None else crc
        return [struct.pack('>I', len(data)) + kind, data, struct.pack('>I', crc)]

    pool, pending, adler = _pool(), deque(), 1
    with open(path, 'wb') as f:
        f.writelines([b'\x89PNG\r\n\x1a\n'] + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 16, 2, 0, 0, 0)))
        for a in range(0, h, step):
            pending.append(pool.submit(band, a))
            while len(pending) > 16 or (pending and a + step >= h):         # written in order, 16 bands in flight
                data, crc, part, n = pending.popleft().result()
                f.writelines(chunk(b'IDAT', data, crc))
                adler = _adler32_combine(adler, part, n)
        f.writelines(chunk(b'IDAT', struct.pack('>I', adler)) + chunk(b'IEND', b''))   # zlib trailer, end


_PNG_HEAD = b'\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR'
_PNG_TAIL = b'\x00\x00\x00\x04IDAT'           # write_png16's last IDAT holds only the Adler-32
_PNG_IEND = b'\x00\x00\x00\x00IEND\xaeB`\x82'


def _read_png16(path, lut=None):
    """read_base_srgb() of a write_png16() file on the band pool, or None for any other PNG (cv2 reads those). cv2
    inflates and unfilters on one thread; here each band's IDAT is inflated on its own and the Up filter is undone
    as a running sum down the rows, each band starting from the row above it (carried in from the bands' column
    sums). Samples are scaled as cv2's are, so the result is bit-identical. Every CRC, the Adler-32, the length and
    each row's filter byte are checked. ~12x faster at 42 MP, ~7x for a proxy. With lut (65536 float32 entries),
    each sample is looked up in it instead (read_base_linear)."""
    with open(path, 'rb') as f:
        if f.seek(0, 2) < 73:
            return None
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)   # copy-on-write: bands get a final block below
    pending = deque()
    try:
        size = len(mm)
        head, tail = mm[:33], mm[size - 28:]
        if head[:16] != _PNG_HEAD or tail[:8] != _PNG_TAIL or tail[16:] != _PNG_IEND:
            return None
        w, h, depth, kind, comp, filt, lace, crc = struct.unpack_from('>IIBBBBBI', head, 16)
        if ((depth, kind, comp, filt, lace) != (16, 2, 0, 0, 0) or not 0 < w <= 1 << 20 or not 0 < h <= 1 << 20
                or w * h > 1 << 30 or zlib.crc32(head[12:29]) != crc
                or zlib.crc32(tail[4:12]) != struct.unpack_from('>I', tail, 12)[0]):
            return None
        bands, pos = [], 33
        while pos < size - 28:
            n, tag = struct.unpack_from('>I4s', mm, pos)
            if tag != b'IDAT' or pos + 12 + n > size - 28:
                return None
            bands.append((pos + 8, pos + 8 + n, struct.unpack_from('>I', mm, pos + 8 + n)[0]))
            pos += 12 + n
        if not bands or mm[bands[0][0]:bands[0][0] + 2] != b'\x78\x01':
            return None
        for s, e, _ in bands[:-1]:
            mm[e:e + 2] = b'\x03\x00'      # an empty final block after each sync-flushed band (over its stored CRC)
        line, last = w * 6, len(bands) - 1
        hint = min(h, max(1, PNG_BAND_BYTES // line)) * (line + 1)   # one write_png16 band, inflated in one buffer
        k = max(1, (768 << 10) // (line * 4))                        # rows per conversion call, see unfilter
        scale = np.float32(1.0 / 65535.0)
        out = np.empty((h, w * 3), np.float32)

        def convert(be, dst):              # big-endian samples, cast and scaled as cv2's, or looked up
            if lut is None:
                np.multiply(be, scale, out=dst)
            else:
                np.take(lut, be, out=dst, mode='clip')   # see read_base_linear

        def inflate(i):
            s, e, crc = bands[i]
            with view[s - 4:e] as chunk:
                if zlib.crc32(chunk) != crc:
                    return None
            with view[s + 2 if i == 0 else s:e + 2 if i < last else e] as seg:
                try:
                    raw = zlib.decompress(seg, -15, hint)     # one shot: GIL-free, no joining of output blocks
                except zlib.error:
                    return None
            if len(raw) % (line + 1):
                return None
            rows = np.frombuffer(raw, np.uint8).reshape(-1, line + 1)
            if (rows[:, 0] != 2).any():
                return None
            return rows, zlib.adler32(raw), np.add.reduce(rows[:, 1:], axis=0, dtype=np.uint8)

        def unfilter(rows, top, prev):
            # Up filter: each byte is the one above plus this one, mod 256; prev is the row above the band. Rows are
            # converted k at a time: fewer calls, while take()'s intp copy of the indices (4 bytes per row byte)
            # stays under 1 MB. Larger blocks come back from the Windows heap as fresh pages, faulted in on every
            # call (twice as slow).
            n = len(rows)
            if line < 4096:                # narrow rows: one running sum down the band beats a call per row
                u8 = np.cumsum(rows[:, 1:], axis=0, dtype=np.uint8)
                np.add(u8, prev, out=u8)
                for i in range(0, n, k):
                    convert(u8[i:i + k].view('>u2'), out[top + i:top + min(n, i + k)])
                return
            blk = np.empty((k, line), np.uint8)
            for i in range(0, n, k):
                m = min(k, n - i)
                for j in range(m):
                    prev = np.add(rows[i + j, 1:], prev, out=blk[j])
                convert(blk[:m].view('>u2'), out[top + i:top + i + m])

        pool, jobs = _pool(), []
        adler, top, carry = 1, 0, np.zeros(line, np.uint8)
        with memoryview(mm) as view:
            for i in range(len(bands)):
                pending.append(pool.submit(inflate, i))
                while len(pending) > 16 or (pending and i == last):
                    part = pending.popleft().result()
                    if part is None or top + len(part[0]) > h:
                        return None
                    rows, a, colsum = part
                    adler = _adler32_combine(adler, a, rows.size)
                    carry, prev = carry + colsum, carry
                    jobs.append(pool.submit(unfilter, rows, top, prev))   # overlaps the inflating of later bands
                    top += len(rows)
        for j in jobs:
            j.result()
        if top != h or adler != struct.unpack_from('>I', tail, 8)[0]:
            return None
        return out.reshape(h, w, 3)
    finally:
        for p in pending:                  # a bad band ends the read: the rest finish before the mapping closes
            if not p.cancel():
                p.exception()
        mm.close()


def write_base(folder, srgb):
    """Atomically store a base layer (float32 sRGB in [0,1] or uint16) plus a 3072 px proxy for fast previews."""
    folder = Path(folder)
    if srgb.dtype == np.uint16:
        u16 = srgb
    else:
        u16 = np.empty(srgb.shape, np.uint16)
        in_bands(lambda a, b: np.copyto(u16[a:b], np.clip(srgb[a:b], 0, 1) * 65535 + 0.5, casting='unsafe'),
                 len(srgb))
    h, w = u16.shape[:2]
    proxy = u16
    if max(h, w) > PROXY_EDGE:
        s = PROXY_EDGE / max(h, w)
        proxy = cv2.resize(u16, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    for name, arr in ((AI_PROXY, proxy), (AI_BASE, u16)):
        tmp = folder / (name + '.tmp')
        try:
            write_png16(tmp, arr)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        tmp.replace(folder / name)
    return w, h


def clear_base(folder):
    for name in (AI_BASE, AI_PROXY):
        try:
            (Path(folder) / name).unlink()
        except FileNotFoundError:
            pass


# ---------------------------------------------------------------- engine
class Engine:
    def __init__(self, cache_mb=256):
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.cache_limit = max(32, min(2048, cache_mb)) * 1024 * 1024
        self.lock = threading.Lock()
        self.full = None  # (key, full-resolution 8-channel base, metadata) for the zoomed editor, one photo at a time
        self.linear = None  # (key, read-only full_linear() result) for crop copies, one photo at a time

    # cache -------------------------------------------------------
    def _cache_get(self, key):
        with self.lock:
            hit = self.cache.get(key)
            if hit is not None:
                self.cache.move_to_end(key)
            return hit

    def _cache_put(self, key, arr):
        with self.lock:
            self.cache[key] = arr
            self.cache_bytes += arr.nbytes
            while self.cache_bytes > self.cache_limit or len(self.cache) > 12:
                _, old = self.cache.popitem(last=False)
                self.cache_bytes -= old.nbytes

    # metadata ----------------------------------------------------
    @staticmethod
    def _exif(path, raw=None):
        """Camera/lens/exposure metadata: TIFF-based RAWs are walked directly, JPEGs use Pillow,
        and other containers fall back to the embedded preview's EXIF (metadata only, never pixels)."""
        tags = {}
        try:
            if Path(path).suffix.lower() in ('.jpg', '.jpeg', '.jpe', '.png'):
                with Image.open(path) as im:
                    ex = im.getexif()
                    tags.update(dict(ex))
                    tags.update(ex.get_ifd(0x8769))
            else:
                tags = read_tiff_tags(path)
                if raw is not None and not tags.get(0x0110):
                    thumb = raw.extract_thumb()
                    if thumb.format == rawpy.ThumbFormat.JPEG:
                        with Image.open(io.BytesIO(thumb.data)) as im:
                            ex = im.getexif()
                            tags.update(dict(ex))
                            tags.update(ex.get_ifd(0x8769))
        except Exception:
            pass
        text = lambda v: v.strip('\x00 ').strip() if isinstance(v, str) else ''
        out = {'camera': text(tags.get(0x0110)) or None, 'lens': text(tags.get(0xA434)) or None}
        for key, tag in (('focalLength', 0x920A), ('aperture', 0x829D), ('shutter', 0x829A), ('exposureBias', 0x9204)):
            v = tags.get(tag)
            if isinstance(v, (int, float)) or hasattr(v, '__float__'):
                try:
                    out[key] = round(float(v), 4)
                except (TypeError, ValueError, ZeroDivisionError):
                    pass
        iso = tags.get(0x8827) or tags.get(0x8832)
        if isinstance(iso, (tuple, list)):
            iso = iso[0] if iso else None
        if iso:
            out['iso'] = int(iso)
        return out

    @staticmethod
    def _tidy(meta):
        for k in ('focalLength', 'aperture'):
            if k in meta and float(meta[k]).is_integer():
                meta[k] = int(meta[k])
        return meta

    def _raw_meta(self, path, raw):
        sizes = raw.sizes
        w, h = sizes.crop_width or sizes.width, sizes.crop_height or sizes.height
        if sizes.flip in (5, 6):
            w, h = h, w
        exif = self._exif(path, raw)
        meta = {'width': int(w), 'height': int(h), 'camera': exif.pop('camera', None) or 'Camera RAW',
                'decoder': 'LibRaw ' + '.'.join(str(v) for v in rawpy.libraw_version),
                'lensCorrectionSupported': False, 'lensCorrectionDefault': False, 'rawNoiseSupported': True,
                'raw9Available': False, 'lens': exif.pop('lens', None) or 'Lens not recorded', 'format': 'RAW',
                'workingSpace': WORKING_SPACE, 'colorProfile': 'LibRaw Adobe matrix (D65) to Rec.2020'}
        meta.update(exif)
        return self._tidy(meta)

    # decoding ----------------------------------------------------
    def _decode_raw(self, path, raw, r, limit, iso, highlights=True):
        """White-balanced camera RGB (as-shot multipliers; _profile turns it into Rec.2020), highlights reconstructed
        unless `highlights` is False (the ColorChecker builder needs the sensor's own clipping). Cached in camera
        space, so changing the camera profile never re-decodes."""
        sizes = raw.sizes
        native_w, native_h = sizes.crop_width or sizes.width, sizes.crop_height or sizes.height
        if native_w * native_h > MAX_PIXELS or native_w < 1:
            raise EngineError('Unsupported RAW dimensions')
        fraction = max(0.05, min(r.crop[2], r.crop[3]) if r.crop else 1.0)
        decode_limit = min(10000, math.ceil(limit / fraction)) if limit > 0 else 0
        strength = 0.0
        if r.noiseMode == 'auto':
            stops = max(0.0, math.log2(max(100.0, iso) / 100))
            strength = min(1.0, max(0.10, 0.10 + stops * 0.16))
        elif r.noise > 0:
            strength = min(1.0, max(0.0, r.noise / 100))
        try:
            mtime = Path(path).stat().st_mtime_ns
        except OSError:
            mtime = 0
        key = (str(path), mtime, decode_limit, round(strength, 3), round(r.hlRecon) if highlights else -1)
        hit = self._cache_get(key)
        if hit is not None:
            return hit.astype(np.float32), True
        half = decode_limit > 0 and decode_limit <= max(native_w, native_h) // 2
        kwargs = dict(use_camera_wb=True, no_auto_bright=True, output_bps=16, gamma=(1, 1),
                      output_color=rawpy.ColorSpace.raw, half_size=half,
                      highlight_mode=rawpy.HighlightMode.Ignore, user_flip=None)
        if not half:
            kwargs['demosaic_algorithm'] = rawpy.DemosaicAlgorithm.DHT
        if strength > 0:
            kwargs['noise_thr'] = float(strength * 500)
            kwargs['fbdd_noise_reduction'] = (rawpy.FBDDNoiseReductionMode.Full if strength > 0.55
                                              else rawpy.FBDDNoiseReductionMode.Light)
        try:
            rgb16 = raw.postprocess(**kwargs)
        except Exception as e:
            raise EngineError('The RAW decoder could not decode this file. No JPEG fallback was used. (' + str(e) + ')')
        # postprocess returns the full active area; trim the sensor's masked border.
        div = 2 if half else 1
        l, t = sizes.crop_left_margin // div, sizes.crop_top_margin // div
        cw, ch = (sizes.crop_width or sizes.width) // div, (sizes.crop_height or sizes.height) // div
        if sizes.flip in (5, 6):
            l, t, cw, ch = t, l, ch, cw
        if cw > 0 and ch > 0 and (cw, ch) != rgb16.shape[1::-1] and l + cw <= rgb16.shape[1] and t + ch <= rgb16.shape[0]:
            rgb16 = rgb16[t:t + ch, l:l + cw]
        img = np.empty(rgb16.shape, np.float32)
        in_bands(lambda a, b: np.multiply(rgb16[a:b], np.float32(1.0 / 65535.0), out=img[a:b]), len(img))
        del rgb16
        ceiling = channel_ceilings(raw)
        seen = band_max(img)
        ceiling = np.where(seen > 0.9 * ceiling, np.minimum(ceiling, seen), ceiling).astype(np.float32)
        if highlights:
            img = reconstruct_highlights(img, ceiling, r.hlRecon)
        if decode_limit:
            img = resize_to(img, decode_limit)
        # Full-resolution decodes are cached too (zooming in and exports re-use them; DHT takes seconds), as long
        # as one takes at most a quarter of the cache.
        if decode_limit or img.size * 2 <= self.cache_limit // 4:
            self._cache_put(key, img.astype(np.float16))
        return img, False

    def _decode_jpeg(self, path, r, limit):
        try:
            im = Image.open(path)
            if im.format != 'JPEG':
                raise EngineError('This file is not a valid JPEG.')
            w, h = im.size
            if w < 1 or w * h > MAX_PIXELS:
                raise EngineError('Unsupported JPEG dimensions')
            exif = self._exif(path)
            # The embedded profile (Pillow joins a multi-segment APP2), used only when it describes the decoded colours.
            icc = im.info.get('icc_profile') or None
            space = {'L': b'GRAY', 'RGB': b'RGB ', 'CMYK': b'CMYK'}.get(im.mode)
            # No profile, but the camera's EXIF says Adobe RGB (DCF option file).
            adobe = not icc and space == b'RGB ' and exif_adobe_rgb(im)
            im = ImageOps.exif_transpose(im)
            if im.mode == 'CMYK' and icc and icc[16:20] == space:
                try:
                    from PIL import ImageCms
                    im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                                   ImageCms.createProfile('sRGB'), outputMode='RGB')
                    icc = space = None
                except Exception:
                    pass
            im = im.convert('RGB')
        except EngineError:
            raise
        except Exception:
            raise EngineError('This file is not a valid JPEG.')
        # Adobe RGB, Display P3, ProPhoto...: converted exactly like a PNG / TIFF. sRGB, untagged and unread profiles
        # keep the plain sRGB decode.
        state, curves, matrix = icc_transform(icc) if icc and icc[16:20] == space else ('unread' if icc else 'none', None, None)
        if adobe:
            state, curves, matrix = 'exif', *ADOBE_RGB
        name = (icc_name(icc) if icc else None) or 'Embedded ICC profile'
        meta = {'width': im.size[0], 'height': im.size[1], 'camera': exif.pop('camera', None) or 'JPEG image',
                'decoder': 'Pillow JPEG', 'format': 'JPEG', 'lensCorrectionSupported': False,
                'lensCorrectionDefault': False, 'raw9Available': False, 'rawNoiseSupported': False,
                'lens': exif.pop('lens', None) or 'Lens not recorded', 'workingSpace': WORKING_SPACE,
                'colorProfile': {'converted': name + ' (embedded, converted)', 'unread': name + ' (embedded, read as sRGB)',
                                 'exif': 'Adobe RGB (1998) (EXIF colour space, converted)'}.get(
                    state, 'sRGB (display-referred source)')}
        meta.update(exif)
        self._tidy(meta)
        if state in ('converted', 'exif'):
            return Raster(np.asarray(im, dtype=np.uint8), curves, matrix), meta
        return im, meta

    def _decode_image(self, path, r, limit):
        """JPEG, PNG, TIFF, GIF or PDF -> (pixels for _jpeg_to_linear, metadata)."""
        if path.suffix.lower().lstrip('.') in JPEG_EXT:
            return self._decode_jpeg(path, r, limit)
        return self._decode_raster(path)

    def _decode_raster(self, path):
        """PNG, TIFF, GIF (first frame) or PDF (first page) -> (Raster at full resolution, metadata)."""
        kind = RASTER_FORMATS[path.suffix.lower().lstrip('.')]
        source, pdf = self._pdf_page(path) if kind == 'PDF' else (path, None)
        bad = EngineError('This file is not a valid %s.' % kind)
        try:
            im = Image.open(source)
        except Exception:
            if kind != 'TIFF':
                raise bad
            im = None  # a 32-bit float TIFF: Pillow cannot open it, OpenCV can
        pixels, frames, orientation, icc, reader = None, 1, 1, None, 'OpenCV'
        try:
            if im is not None:
                if im.format != ('PNG' if pdf else kind):
                    raise bad
                if im.size[0] < 1 or im.size[0] * im.size[1] > MAX_PIXELS:
                    raise EngineError('Unsupported %s dimensions' % kind)
                frames = getattr(im, 'n_frames', 1)
                orientation = im.getexif().get(0x0112, 1) if kind in ('PNG', 'TIFF') else 1
                icc = im.info.get('icc_profile')
            # OpenCV for PNG (any depth) and for 16-bit / float colour TIFF, which Pillow would cut to 8 bits. Pillow
            # for the rest: palette images, GIF, and 8-bit or grey TIFF, where OpenCV premultiplies alpha and turns grey
            # pictures the wrong way. OpenCV turns a TIFF upright itself but never a PNG; exif_transpose never twice.
            deep = im is None or kind == 'TIFF' and im.mode in ('RGB', 'RGBA', 'RGBX') and max(im.tag_v2.get(258, (8,))) > 8
            if deep or kind in ('PNG', 'PDF') and im.mode not in ('P', 'PA'):
                a = cv2.imdecode(np.fromfile(str(source), np.uint8), cv2.IMREAD_UNCHANGED)
                if a is not None and a.dtype in (np.uint8, np.uint16, np.float32) and (a.ndim == 2 or a.shape[2] in (3, 4)):
                    pixels = a if a.ndim == 2 else cv2.cvtColor(a, cv2.COLOR_BGRA2RGBA if a.shape[2] == 4 else cv2.COLOR_BGR2RGB)
            if pixels is None:
                if im is None:
                    raise bad
                reader = 'Pillow'
                im.seek(0)
                frame = ImageOps.exif_transpose(im) if kind in ('PNG', 'TIFF') else im
                if frame.mode in ('I;16', 'I;16B', 'I;16L', 'I;16N', 'I', 'F'):  # 16-bit / float grey keeps its depth
                    g = np.asarray(frame)
                    pixels = g.astype(np.float32) if frame.mode == 'F' else np.clip(g, 0, 65535).astype(np.uint16)
                elif frame.mode == 'CMYK' and icc:
                    try:
                        from PIL import ImageCms
                        frame = ImageCms.profileToProfile(frame, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                                          ImageCms.createProfile('sRGB'), outputMode='RGB')
                        icc = None
                    except Exception:
                        pass
                if pixels is None:
                    pixels = np.asarray(frame.convert('RGBA'))
        except EngineError:
            raise
        except Exception:
            raise bad
        finally:
            if im is not None:
                im.close()
        if pixels.ndim == 2:
            pixels = np.repeat(pixels[..., None], 3, axis=2)
        transparent = False
        if pixels.shape[2] == 4:
            top = np.float32(1.0 if pixels.dtype == np.float32 else np.iinfo(pixels.dtype).max)
            if pixels[..., 3].min() < top:  # shown on white, as image viewers do
                transparent = True
                a = pixels[..., 3:].astype(np.float32) / top
                rgb = pixels[..., :3].astype(np.float32) * a + top * (1 - a)
                pixels = rgb if pixels.dtype == np.float32 else np.rint(rgb).astype(pixels.dtype)
            else:
                pixels = pixels[..., :3]
        if reader == 'OpenCV' and kind == 'PNG':
            pixels = orient(pixels, orientation)
        h, w = pixels.shape[:2]
        if w * h > MAX_PIXELS:
            raise EngineError('Unsupported %s dimensions' % kind)
        state, curves, matrix = icc_transform(icc) if icc else ('none', None, None)
        name = (icc_name(icc) if icc else None) or 'Embedded ICC profile'
        depth = pixels.dtype.itemsize * 8
        if pdf:
            decoder = 'Windows PDF engine, page 1 of %d at %d dpi' % (pdf.get('pages', 1), round(w * 96 / max(1e-6, pdf.get('pageWidth', w))))
        else:
            decoder = '%s %s %d-bit' % (reader, kind, depth) + (', %s 1 of %d' % ('frame' if kind == 'GIF' else 'page', frames) if frames > 1 else '')
        exif = self._exif(path) if kind in ('PNG', 'TIFF') else {}
        meta = {'width': w, 'height': h, 'camera': exif.pop('camera', None) or ('PDF document' if pdf else kind + ' image'),
                'decoder': decoder + (', transparency on white' if transparent else ''), 'format': kind, 'bitDepth': depth,
                'lensCorrectionSupported': False, 'lensCorrectionDefault': False, 'raw9Available': False,
                'rawNoiseSupported': False, 'lens': exif.pop('lens', None) or 'Lens not recorded', 'workingSpace': WORKING_SPACE,
                'colorProfile': {'converted': name + ' (embedded, converted)', 'unread': name + ' (embedded, read as sRGB)'}.get(
                    state, 'sRGB (display-referred source)')}
        if (pdf or {}).get('pages', frames) > 1:
            meta['pages'] = (pdf or {}).get('pages', frames)
        meta.update(exif)
        self._tidy(meta)
        return Raster(pixels, curves, matrix), meta

    def _pdf_page(self, path):
        """A PDF's first page as a PNG beside the original, drawn once by Windows' own PDF engine (no extra libraries):
        at 300 dpi, or at the resolution of its largest picture when that is more (a photo saved as a PDF keeps all its
        pixels), within 10000 px on the long edge and 100 MP. -> (PNG path, {pages, width, height, pageWidth,
        pageHeight}, page sizes in 1/96 inch)."""
        png, note = path.parent / PDF_PAGE, path.parent / (Path(PDF_PAGE).stem + '.json')
        st = path.stat()
        stamp = [st.st_size, st.st_mtime_ns]
        try:
            info = json.loads(note.read_text())
            if info.get('source') == stamp and png.is_file():
                return png, info
        except (OSError, ValueError):
            pass
        data = path.read_bytes()
        if b'%PDF-' not in data[:1024]:
            raise EngineError('This file is not a valid PDF.')
        tmp = path.parent / ('pdf_page-%s.tmp' % uuid.uuid4().hex)
        env = {**os.environ, 'OCTANE_PDF': str(path.resolve()), 'OCTANE_DIR': str(path.parent.resolve()), 'OCTANE_NAME': tmp.name,
               'OCTANE_DPI': '300', 'OCTANE_IMAGE': str(pdf_largest_picture(data)), 'OCTANE_EDGE': '10000', 'OCTANE_PIXELS': '100000000'}
        del data
        try:
            run = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', _PDF_SCRIPT], capture_output=True,
                                 text=True, timeout=180, env=env, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            info = json.loads(run.stdout) if run.returncode == 0 and tmp.is_file() else None
        except (OSError, ValueError, subprocess.TimeoutExpired):
            info = None
        if not info:
            tmp.unlink(missing_ok=True)
            raise EngineError('Windows could not draw this PDF. It may be password-protected or damaged.')
        info['source'] = stamp
        os.replace(tmp, png)
        part = note.with_name('%s-%s.tmp' % (note.stem, uuid.uuid4().hex))
        part.write_text(json.dumps(info))
        os.replace(part, note)
        return png, info

    def _jpeg_to_linear(self, im, r, limit):
        fraction = max(0.05, min(r.crop[2], r.crop[3]) if r.crop else 1.0)
        arr = im.pixels if isinstance(im, Raster) else np.asarray(im, dtype=np.uint8)
        h, w = arr.shape[:2]
        size = min(max(w, h), math.ceil(limit / fraction)) if limit > 0 else max(w, h)
        if size < max(w, h):
            scale = size / max(w, h)
            arr = cv2.resize(arr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        if isinstance(im, Raster):
            return im.linear(arr)
        return srgb_decode(arr.astype(np.float32) / 255.0)

    # AI base layer -------------------------------------------------
    def _load_base(self, base, r, limit):
        """Linear sRGB-primaries base layer in [0, 1] (the AI tools' storage format)."""
        fraction = max(0.05, min(r.crop[2], r.crop[3]) if r.crop else 1.0)
        decode_limit = min(10000, math.ceil(limit / fraction)) if limit > 0 else 0
        proxy = base.with_name(AI_PROXY)
        use_proxy = decode_limit > 0 and decode_limit <= PROXY_EDGE and proxy.is_file()
        src = proxy if use_proxy else base
        st = src.stat()
        key = (str(src), st.st_mtime_ns, st.st_size, decode_limit)
        if decode_limit:
            hit = self._cache_get(key)
            if hit is not None:
                return hit.astype(np.float32), True
        img = read_base_linear(src)
        if decode_limit:
            img = resize_to(img, decode_limit)
            self._cache_put(key, img.astype(np.float16))
        return np.ascontiguousarray(img, np.float32), False

    @staticmethod
    def _open_raw(path):
        """Open a RAW with LibRaw, turning decoder failures into actionable messages (newer Sony bodies
        need a LibRaw that knows them; corrupt/truncated files are reported separately)."""
        version = '.'.join(str(v) for v in rawpy.libraw_version)
        try:
            return rawpy.imread(str(path))
        except rawpy.LibRawFileUnsupportedError:
            raise EngineError('LibRaw %s does not recognise this RAW. For a new camera model, update the decoder '
                              '(pip install -U rawpy) and rebuild Octane.' % version)
        except (rawpy.LibRawDataError, rawpy.LibRawIOError):
            raise EngineError('This RAW file looks truncated or corrupt (e.g. an interrupted card copy).')
        except Exception:
            raise EngineError('This is not a camera RAW file, or its format is not supported by the installed decoder.')

    def full_linear(self, path, camera_profile='auto'):
        """Full-resolution, edit-free linear sRGB-primaries decode: the starting point for neural tools. RAWs go
        through the photo's camera profile, which the AI layer then keeps."""
        path = Path(path)
        ext = path.suffix.lower().lstrip('.')
        if ext in IMAGE_EXT:
            im, _ = self._decode_image(path, Recipe(), 0)
            return self._jpeg_to_linear(im, Recipe(), 0)
        if ext not in RAW_EXT:
            raise EngineError('Unsupported file type.')
        raw = self._open_raw(path)
        try:
            img, _ = self._decode_raw(path, raw, Recipe(), 0, 400)
            img = self._profile(img, raw, camera_profile, self._raw_meta(path, raw))
        finally:
            raw.close()
        out = np.empty_like(img)

        def band(a, b):
            # One row past the band, so its last pixels take OpenCV's vector path as in a single call (the
            # scalar tail it uses for a buffer's final pixels rounds differently).
            np.maximum(transform(img[a:b + 1], M2020_TO_709)[:b - a], 0.0, out=out[a:b])
        in_bands(band, len(img))
        return out

    @staticmethod
    def _profile(img, raw, choice, meta):
        """White-balanced camera RGB -> linear Rec.2020 through the photo's camera profile ('auto' = the body
        default), interpolated by the shot's as-shot colour temperature. Notes the profile in `meta`."""
        camera = meta.get('camera')
        try:
            cm = profiles.body_color_matrix(camera, raw.rgb_xyz_matrix)
            profile = profiles.resolve(choice, camera) or profiles.standard_profile(camera, cm)
        except profiles.ProfileError as e:
            raise EngineError(str(e))
        neutral = profiles.wb_neutral(raw.camera_whitebalance)
        cct = profiles.neutral_cct(cm, neutral) if neutral is not None else 6504.0
        img, weight = profiles.render(img, profile, cct)
        meta.update(colorProfile=profiles.label(profile, cct, weight), cameraProfile=profile['id'], shotCCT=round(cct))
        return img

    def profile_info(self, path, choice):
        """What the Camera profile tool shows for a RAW, from metadata only: body, as-shot colour temperature,
        the built-in profile and the profile `choice` resolves to."""
        raw = self._open_raw(path)
        try:
            meta = self._raw_meta(path, raw)
            camera = meta.get('camera')
            try:
                cm = profiles.body_color_matrix(camera, raw.rgb_xyz_matrix)
                standard = profiles.standard_profile(camera, cm)
                profile = profiles.resolve(choice, camera) or standard
            except profiles.ProfileError as e:
                raise EngineError(str(e))
            neutral = profiles.wb_neutral(raw.camera_whitebalance)
        finally:
            raw.close()
        cct = profiles.neutral_cct(cm, neutral) if neutral is not None else 6504.0
        _, _, weight = profiles.interpolate(profile, cct)
        return {'camera': camera, 'shotCCT': round(cct), 'standard': profiles.summary(standard),
                'resolved': profile['id'], 'label': profiles.label(profile, round(cct), weight)}

    @staticmethod
    def _geometry(img, r):
        """Lens corrections and framing, shared by the base stage and the ColorChecker builder (so the builder
        samples exactly the picture its grid was placed on). With a crop, only the rows it needs are computed."""
        if r.crop and crop_framing_fits(img):
            return crop_framing(img, r)
        img = apply_ca(img, r.caRed, r.caBlue)
        img = apply_lens_vignette(img, r.lensVignette, r.lensVigMid)
        img = apply_distortion(img, r.distortion)
        img = apply_transform(img, r.tfVertical, r.tfHorizontal, r.tfAspect, r.tfScale, r.tfOffsetX, r.tfOffsetY)
        img = apply_rotation(img, r.rotation)
        return apply_crop(img, r.crop)

    # Settings _geometry applies: baked into a new photo by bake_framing, then reset on that photo.
    FRAMING_KEYS = ('crop', 'rotation', 'distortion', 'caRed', 'caBlue', 'lensVignette', 'lensVigMid',
                    'tfVertical', 'tfHorizontal', 'tfAspect', 'tfScale', 'tfOffsetX', 'tfOffsetY')

    def bake_framing(self, path, recipe, use_ai=True):
        """A photo's lens corrections and framing (crop, straighten, perspective) applied at full resolution to its
        base (its AI layer if it has one): sRGB-encoded float32 in [0, 1], the base layer of a new photo made from
        the crop. Colour edits are not baked; they carry over as settings."""
        path = Path(path)
        r = Recipe(recipe)
        base = path.parent / AI_BASE
        if use_ai and base.is_file():
            img = read_base_linear(base)
        else:
            img = self._kept_linear(path, r.cameraProfile)
        img = np.ascontiguousarray(img, np.float32)
        if r.spots:
            img = heal.apply_spots(img, r.spots)  # healing is baked too; the new photo starts with no spots
        img = self._geometry(img, r)
        return srgb_encode_bands(img)

    def _kept_linear(self, path, choice):
        """full_linear(), kept for one photo and camera profile at a time: sending the same photo's crop to
        another AI tool (or re-cropping it) skips the RAW decode. Read-only, since the next crop shares it."""
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size, choice, self._profiles_stamp())
        with self.lock:
            if self.linear and self.linear[0] == key:
                return self.linear[1]
            self.linear = None  # free the previous one before decoding
        img = self.full_linear(path, choice)
        if img.nbytes <= self.cache_limit:  # 24 MP: 288 MB
            img.flags.writeable = False
            with self.lock:
                self.linear = (key, img)
        return img

    def fit_chart(self, req):
        """ColorChecker calibration from a RAW: camera-space decode (no highlight rebuild) with the photo's geometry,
        then camera_profiles.fit_chart. req['corners'] are 4 (x, y) points normalised to the displayed photo."""
        path = Path(req['input'])
        if path.suffix.lower().lstrip('.') not in RAW_EXT:
            raise EngineError('Profiles are built from a RAW of the chart; this photo is a JPEG.')
        if (path.parent / AI_BASE).is_file():
            raise EngineError('This photo has an AI layer. Revert AI edits before building a profile from it.')
        r = Recipe(req.get('recipe'))
        raw = self._open_raw(path)
        try:
            meta = self._raw_meta(path, raw)
            img, _ = self._decode_raw(path, raw, r, 2400, meta.get('iso', 400), highlights=False)
            ceiling = channel_ceilings(raw)
            try:
                cm = profiles.body_color_matrix(meta['camera'], raw.rgb_xyz_matrix)
            except profiles.ProfileError as e:
                raise EngineError(str(e))
            neutral = profiles.wb_neutral(raw.camera_whitebalance)
        finally:
            raw.close()
        seen = img.reshape(-1, 3).max(axis=0)
        ceiling = np.where(seen > 0.9 * ceiling, np.minimum(ceiling, seen), ceiling)
        img = self._geometry(img, r)
        h, w = img.shape[:2]
        corners = [(float(x) * w, float(y) * h) for x, y in req['corners']]
        try:
            fit = profiles.fit_chart(img, corners, ceiling, cm, neutral if neutral is not None else np.ones(3),
                                     bool(req.get('hueSat', True)))
        except profiles.ProfileError as e:
            raise EngineError(str(e))
        fit['corners'] = [[x / w, y / h] for x, y in fit['corners']]
        fit['camera'] = meta['camera']
        return fit

    # pipeline ----------------------------------------------------
    def analyze(self, img, recipe=None, fmt=None):
        """Auto exposure, measured the way the photo displays: through its view transform (develop.wgsl's AgX or
        standard curve) and, for black & white, through the monochrome mixer. The middle tone goes to the sRGB
        reference cameras use (ISO 12232 standard output sensitivity: 18% grey at sRGB 118); highlights are protected
        (the brightest 1.5% at most at sRGB 247, with 0.2 EV of latitude)."""
        recipe = recipe or {}
        small = np.ascontiguousarray(resize_to(img, 192).reshape(-1, 3))
        small = small[np.isfinite(small).all(axis=1)]
        if small.size == 0:
            return {'exposure': 0}
        mix = recipe.get('bwMix') or []

        def tones(ev):
            """Median and 98.5th percentile luminance at exposure ev. The mixer's shift depends on chroma, which
            grows with exposure in Oklab, so black & white is measured again at each exposure tried."""
            y = bw_luma(small[None] * np.float32(2.0 ** ev), mix)[0] if len(mix) == 8 else luma(small) * np.float32(2.0 ** ev)
            y = np.sort(np.maximum(y, 0.0))
            return float(y[y.size // 2]), float(y[min(y.size - 1, int(y.size * 0.985))])
        median, bright = tones(0.0)
        view = recipe.get('view') if recipe.get('view') in VIEW_NAMES else ('standard' if fmt in DISPLAY_FORMATS else 'agx')
        wp = float(recipe.get('whitePoint') or 5.0)
        mid_ev = exposure_for(lambda ev: view_neutral(max(0.004 * 2.0 ** ev, tones(ev)[0]), view, wp), SOS_GREY)
        hi_ev = exposure_for(lambda ev: view_neutral(max(0.02 * 2.0 ** ev, tones(ev)[1]), view, wp), 0.97)
        ev = max(-2.0, min(2.0, min(mid_ev, hi_ev + 0.20)))
        return {'exposure': round(ev * 20) / 20, 'medianLuminance': median, 'highlightLuminance': bright,
                'monochrome': len(mix) == 8, 'view': view,
                'method': 'ISO 12232 sRGB reference (18% grey at sRGB 118) through the photo\'s view'
                          + (' and monochrome mix' if len(mix) == 8 else '') + ', highlight protected.'}

    def _base(self, path, r, limit, action):
        """Base stage -> (scene-referred linear Rec.2020 float32, metadata, decode cache hit)."""
        ext = path.suffix.lower().lstrip('.')
        hit = False
        ai_base = path.parent / AI_BASE
        use_ai = ai_base.is_file()
        decode_at = 384 if action == 'auto' else limit
        if ext in IMAGE_EXT:
            im, result = self._decode_image(path, r, limit)
            if use_ai:
                img, hit = self._load_base(ai_base, r, decode_at)
            else:
                img = self._jpeg_to_linear(im, r, decode_at)
            raw_source = False
        else:
            if ext not in RAW_EXT:
                raise EngineError('This is not a camera RAW file. Renamed raster files are not supported.')
            raw = self._open_raw(path)
            try:
                result = self._raw_meta(path, raw)
                if use_ai:
                    img, hit = self._load_base(ai_base, r, decode_at)
                else:
                    img, hit = self._decode_raw(path, raw, r, decode_at, result.get('iso', 400))
                    img = self._profile(img, raw, r.cameraProfile, result)
            finally:
                raw.close()
            raw_source = not use_ai
        if not raw_source:
            # Display-range sources (JPEG, PNG, TIFF, GIF, PDF, AI layer) are linear sRGB primaries here.
            if action != 'auto' and (r.noise > 0 or r.noiseMode == 'auto'):
                strength = r.noise
                if r.noiseMode == 'auto':
                    strength = min(65.0, max(15.0, 15 + math.log2(max(100.0, result.get('iso', 400)) / 400) * 12))
                img = apply_noise_fallback(img, strength)
            img = transform(img, M709_TO_2020)
        if result.get('format') not in DISPLAY_FORMATS:
            img = img * np.float32(2.0 ** BASELINE_EV)
        scale = img.shape[1] / max(1, result.get('width') or img.shape[1])  # decode size vs. full resolution
        if action != 'auto':
            if r.colorNR > 0:
                img = apply_color_nr(img, r.colorNR, r.colorNRDetail, r.colorNRSmooth)
            if (r.noise > 0 or r.noiseMode == 'auto') and (r.nrDetail != 50 or r.nrContrast > 0):
                img = apply_luma_detail(img, r.nrDetail, r.nrContrast, scale)
            # Sharpening runs on the GPU (develop.wgsl) so it is live in the editor.
            if r.spots:
                img = heal.apply_spots(img, r.spots, inplace=True)  # img is this call's own array here
        # Masks are drawn on the GPU in the unframed photo's coordinates: tell it how output pixels map back.
        result['geometry'] = geometry_params(r, img.shape[1], img.shape[0])
        img = self._geometry(img, r)
        if limit > 0 and action != 'auto':
            img = resize_to(img, limit)
        return np.ascontiguousarray(img, np.float32), result, hit

    @staticmethod
    def _tag_space(path, space):
        """Embed the output ICC profile (display_color.py, from the camera-profiles work). Display P3 pixels
        without a P3 tag would be read as sRGB, so a P3 export fails rather than going out untagged."""
        try:
            from display_color import embed_profile
        except ImportError:
            if space == 'p3':
                raise EngineError('Display P3 export needs display_color.py (ICC profile writer), which is missing.')
            return
        embed_profile(Path(path), space)

    @staticmethod
    def base_scale(img, result, r):
        """Base pixels per full-resolution pixel, for sizing the GPU sharpening radius."""
        return img.shape[1] / max(1.0, (result.get('width') or img.shape[1]) * (r.crop[2] if r.crop else 1.0))

    def base(self, req):
        """Base for the editor's GPU preview: float16 H x W x 8 (linear Rec.2020 RGB, then fine / medium /
        large log-luminance detail and haze transmission), plus metadata including the scene airlight."""
        import time
        start = time.time()
        path = Path(req['input'])
        if not path.is_file():
            raise EngineError('The original file is missing from the Octane library.')
        if req.get('region'):
            return self.base_region(path, Recipe(req.get('recipe')), req['region'], int(req.get('limit', 2048)), start)
        img, result, hit = self._base(path, Recipe(req.get('recipe')), int(req.get('limit', 1600)), 'base')
        parts, air = detail_parts(img)
        out = pack_base(img, parts)
        result.update(outputWidth=int(img.shape[1]), outputHeight=int(img.shape[0]), cacheHit=hit, airlight=air,
                      baseScale=self.base_scale(img, result, Recipe(req.get('recipe'))),
                      renderMS=int((time.time() - start) * 1000))
        return out, result

    # Sharpening runs on the GPU, so it never changes the base.
    _GPU_ONLY = ('sharpness', 'sharpRadius', 'sharpDetail', 'sharpMasking')

    @staticmethod
    def _profiles_stamp():
        """Changes when a camera profile or a body default is saved or deleted (they change the base pixels)."""
        root = getattr(profiles.STORE, 'root', None)
        if root is None:
            return None
        try:
            return tuple(sorted((p.name, p.stat().st_mtime_ns) for p in Path(root).glob('*.json')))
        except OSError:
            return None

    def _full_base(self, path, r):
        """Full-resolution 8-channel base (the same layers as base()), kept for one photo and setting at a time
        so zooming and panning only cut regions from it."""
        try:
            ai = (path.parent / AI_BASE).stat()
            ai = (ai.st_mtime_ns, ai.st_size)
        except OSError:
            ai = None
        settings = tuple(sorted((k, v) for k, v in vars(r).items() if k not in self._GPU_ONLY))
        key = (str(path), path.stat().st_mtime_ns, ai, self._profiles_stamp(), settings)
        with self.lock:
            if self.full and self.full[0] == key:
                return self.full[1], self.full[2], True
            self.full = None  # free the previous one before building
        img, result, hit = self._base(path, r, 0, 'base')
        parts, air = detail_parts(img)
        out = pack_base(img, parts)
        result.update(airlight=air, baseScale=self.base_scale(img, result, r), decodeHit=hit)
        del img, parts
        if out.nbytes <= self.cache_limit // 2:
            with self.lock:
                self.full = (key, out, result)
        return out, result, False

    def base_region(self, path, r, region, limit, start):
        """Part of the full-resolution base for the zoomed editor: `region` = [x0, y0, x1, y1] as fractions of
        the framed photo, scaled down to at most `limit` px on the long edge, with a border of real neighbours
        (`margin` px) so GPU sharpening matches across the edge. Returns the H x W x 8 float16 tile (margin
        included) and where it sits in the photo."""
        import time
        full, meta, hit = self._full_base(path, r)
        H, W = full.shape[:2]
        x0, y0, x1, y1 = (float(v) for v in region)
        X0, Y0 = max(0, math.floor(x0 * W)), max(0, math.floor(y0 * H))
        X1, Y1 = min(W, math.ceil(x1 * W)), min(H, math.ceil(y1 * H))
        if X1 - X0 < 8 or Y1 - Y0 < 8:
            raise EngineError('Invalid preview region')
        rw, rh = X1 - X0, Y1 - Y0
        s = min(1.0, limit / max(rw, rh))

        def cut(m):
            a, b, c, d = max(0, Y0 - m), min(H, Y1 + m), max(0, X0 - m), min(W, X1 + m)
            pad = ((a - (Y0 - m), Y1 + m - b), (c - (X0 - m), X1 + m - d), (0, 0))
            part = full[a:b, c:d]
            return np.pad(part, pad, mode='edge') if any(v for p in pad for v in p) else part

        if s >= 1.0:
            margin, tw, th = 8, rw, rh
            tile = np.ascontiguousarray(cut(margin))
        else:
            mn = math.ceil(8 / s) + 1
            tw, th = max(1, round(rw * s)), max(1, round(rh * s))
            margin = round(mn * s)
            tile = resize_base(cut(mn), (tw + 2 * margin, th + 2 * margin))
        sx, sy = tw / rw, th / rh
        info = {k: meta[k] for k in ('format', 'width', 'height', 'airlight', 'geometry') if k in meta}
        info.update(tileWidth=tw, tileHeight=th, margin=margin, fullWidth=W * sx, fullHeight=H * sy,
                    offset=(X0 * sx, Y0 * sy), rect=(X0 / W, Y0 / H, X1 / W, Y1 / H), sourceWidth=W, sourceHeight=H,
                    baseScale=meta.get('baseScale', 1.0) * sx, cacheHit=hit, renderMS=int((time.time() - start) * 1000))
        return tile, info

    def process(self, req):
        import time
        start = time.time()
        path = Path(req['input'])
        if not path.is_file():
            raise EngineError('The original file is missing from the Octane library.')
        recipe = req.get('recipe') or {}
        r = Recipe(recipe)
        limit = int(req.get('limit', 1600))
        action = req.get('action', 'render')
        if action == 'inspect':
            ext = path.suffix.lower().lstrip('.')
            if ext in IMAGE_EXT:
                return self._decode_image(path, r, limit)[1]
            if ext not in RAW_EXT:
                raise EngineError('This is not a camera RAW file. Renamed raster files are not supported.')
            raw = self._open_raw(path)
            try:
                return self._raw_meta(path, raw)
            finally:
                raw.close()
        img, result, hit = self._base(path, r, limit, action)
        if action == 'auto':
            result.update(self.analyze(img, recipe, result.get('format')))
            return result

        out = req.get('output')
        if not out:
            raise EngineError('Missing output path')
        out = Path(out)
        sixteen = limit == 0 and action not in ('compactHEIF', 'jpeg', 'jpegFine', 'hdr')
        space = req.get('space', 'srgb')
        if space not in ('srgb', 'p3'):
            raise EngineError('Unknown output colour space')
        # HDR exports (hdr.py): {'kind': 'ultrahdr' | 'avif' | 'jxl', 'stops': headroom}; the develop pass also gives
        # each pixel's HDR gain.
        hdr = req.get('hdr') if action == 'hdr' else None
        aux, air = detail_layers(img) if needs_detail(recipe) else (None, None)
        try:
            disp = GPU.develop(img, {**recipe, 'outputSpace': 1 if space == 'p3' else 0}, result.get('format'),
                               dither=not sixteen, aux=aux, airlight=air, scale=self.base_scale(img, result, r),
                               geometry=result.get('geometry'),
                               rasters=local_edits.load_rasters(path.parent, recipe.get('masks')),
                               lut=film.lut_for(recipe), hdr_stops=float(hdr['stops']) if hdr else 0.0)
        except GpuError as e:
            raise EngineError(str(e))
        del img
        if hdr:
            return self._write_hdr(out, disp, req, hdr, space, result, start)
        if req.get('frame'):
            disp = add_frame(disp, req['frame'])  # the photo's decorative frame (export option)
        if action == 'jpegCapped' and limit > 0 and max(disp.shape[:2]) > limit:
            disp = resize_to(disp, limit)  # the frame counts toward the long edge
        if action == 'jpegInstagram':
            # The base came out about 1080 px wide; rounding and the frame are fixed here, to exactly 1080 px.
            size = instagram_size(disp.shape[1], disp.shape[0])
            if size != (disp.shape[1], disp.shape[0]):
                shrink = size[0] * size[1] < disp.shape[0] * disp.shape[1]
                disp = np.clip(cv2.resize(disp, size, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC), 0, 1)
        gray8 = None
        if action in ('jpegFine', 'jpegCapped', 'jpegInstagram'):
            if action == 'jpegFine' and req.get('fine') == 'gray':
                # One grey channel: smaller, and no faint colour tints in neutral tones. A neutral render gives its own
                # grey; anything else (a colour photo, or toning, which this drops) uses Rec.709 luminance.
                from mono import neutral_gray
                gray = neutral_gray(disp)
                result['toningDropped'] = gray is None
                if gray is None:
                    gray = disp[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
                gray8 = (np.clip(fine_grain(gray), 0, 1) * 255 + 0.5).astype(np.uint8)
            else:
                disp = np.clip(fine_grain(disp), 0, 1)
        if sixteen:
            gray = None
            if req.get('gray') and action == 'render':
                # Black & white export: an untoned render becomes a one-channel grayscale PNG (mono.py).
                from mono import neutral_gray, write_gray_png16
                gray = neutral_gray(disp)
                result['grayscale'] = gray is not None
            if gray is not None:
                write_gray_png16(out, gray)
                del gray
            else:
                self._write(out, '.png', (disp * 65535.0 + 0.5).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1])
            disp8 = None
        else:
            disp8 = (disp * 255.0 + 0.5).astype(np.uint8)
            if action == 'compactHEIF':
                result['compressionQuality'] = self._write_heif(disp8, out)
            elif action == 'jpeg':
                self._write(out, '.jpg', disp8, [cv2.IMWRITE_JPEG_QUALITY, 94])
            elif action == 'jpegCapped':
                result['jpegQuality'] = self._write_jpeg_capped(disp8, out)
            elif action in ('jpegFine', 'jpegInstagram'):
                q = FINE_JPEG_QUALITY['gray' if gray8 is not None else 'color']
                buf = io.BytesIO()
                if gray8 is not None:
                    Image.fromarray(gray8, 'L').save(buf, 'JPEG', quality=q, optimize=True, progressive=True)
                else:
                    Image.fromarray(disp8).save(buf, 'JPEG', quality=q, subsampling=0, optimize=True, progressive=True)
                Path(out).write_bytes(buf.getvalue())
                result.update(jpegQuality=q, grayscale=gray8 is not None)
            else:
                self._write(out, '.png', disp8, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if (limit == 0 and action in ('render', 'compactHEIF') or action == 'jpegInstagram') and not result.get('grayscale'):
            self._tag_space(out, space)
        result['colorSpace'] = space
        if action == 'preview' or limit == 1600:
            if disp8 is None:
                disp8 = (disp * 255.0 + 0.5).astype(np.uint8)
            self._write(out.with_suffix('.thumb.jpg'), '.jpg', resize_to(disp8, 240), [cv2.IMWRITE_JPEG_QUALITY, 75])
        result['outputWidth'] = int(disp.shape[1])
        result['outputHeight'] = int(disp.shape[0])
        result['cacheHit'] = hit
        result['renderMS'] = int((time.time() - start) * 1000)
        return result

    @staticmethod
    def _write_hdr(out, developed, req, hdr, space, result, start):
        """HDR export (hdr.py) of a develop pass that returned (SDR, gain). A decorative frame is SDR only (gain 0)."""
        import time
        import hdr as hdr_export
        disp, gain = developed
        if req.get('frame'):
            disp = add_frame(disp, req['frame'])
            framed = np.zeros(disp.shape[:2], np.float32)
            e = (disp.shape[1] - gain.shape[1]) // 2
            framed[e:e + gain.shape[0], e:e + gain.shape[1]] = gain
            gain = framed
        if hdr['kind'] == 'ultrahdr':
            disp = np.clip(fine_grain(disp), 0, 1)  # the 8-bit SDR base gets the Fine JPEG's anti-banding grain
        try:
            result.update(hdr_export.write(out, disp, gain, hdr['kind'], hdr['stops'], space))
        except hdr_export.HdrError as e:
            raise EngineError(str(e))
        result.update(colorSpace=space, outputWidth=int(disp.shape[1]), outputHeight=int(disp.shape[0]),
                      renderMS=int((time.time() - start) * 1000))
        return result

    @staticmethod
    def _write(path, ext, arr, params):
        ok, buf = cv2.imencode(ext, np.ascontiguousarray(arr[..., ::-1]), params)  # RGB -> BGR for OpenCV
        if not ok:
            raise EngineError('Could not encode the output image.')
        Path(path).write_bytes(buf.tobytes())

    @staticmethod
    def _write_jpeg_capped(disp8, out, max_bytes=4 * 1024 * 1024):
        """The highest JPEG quality up to 92 (full 4:4:4 colour from 90 up) whose file fits in `max_bytes`, found by
        bisection. Above ~92 the file grows a lot with no visible gain, so 92 is the ceiling. Returns the quality."""
        im = Image.fromarray(disp8)

        def encode(q):
            buf = io.BytesIO()
            im.save(buf, 'JPEG', quality=q, subsampling=0 if q >= 90 else 2, optimize=True)
            return buf.getvalue()

        best, quality = encode(92), 92
        if len(best) > max_bytes:
            best, quality, lo, hi = None, None, 60, 91
            while lo <= hi:
                mid = (lo + hi) // 2
                data = encode(mid)
                if len(data) <= max_bytes:
                    best, quality, lo = data, mid, mid + 1
                else:
                    hi = mid - 1
            if best is None:
                best, quality = encode(60), 60
        Path(out).write_bytes(best)
        return quality

    @staticmethod
    def _write_heif(candidate, out, target=3_000_000):
        import pillow_heif
        pillow_heif.register_heif_opener()
        best_q = None

        def size_at(arr, q):
            Image.fromarray(arr).save(out, format='HEIF', quality=int(round(q * 100)))
            return out.stat().st_size

        for _ in range(6):
            too_large = None
            for q in (0.90, 0.78, 0.66, 0.54, 0.42, 0.30):
                if size_at(candidate, q) <= target:
                    best_q = q
                    if too_large is not None:
                        lo, hi = q, too_large
                        for _ in range(3):
                            trial = (lo + hi) / 2
                            if size_at(candidate, trial) <= target:
                                best_q, lo = trial, trial
                            else:
                                hi = trial
                        size_at(candidate, best_q)
                    break
                too_large = q
            if best_q is not None:
                return best_q
            size = out.stat().st_size
            scale = min(0.88, max(0.35, math.sqrt(target / max(size, 1)) * 0.92))
            candidate = cv2.resize(candidate, (max(1, round(candidate.shape[1] * scale)), max(1, round(candidate.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        raise EngineError('Could not meet the 3 MB target for this photo')


def _worker():
    """JSON-lines worker, kept for parity with `RawEngine --worker` (used by tests and the CLI)."""
    import os
    engine = Engine(int(os.environ.get('OCTANE_CACHE_MB', '256')))
    for line in sys.stdin:
        try:
            print(json.dumps(engine.process(json.loads(line)), sort_keys=True), flush=True)
        except Exception as e:
            print(json.dumps({'error': str(e)}), flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] == '--worker':
        _worker()
