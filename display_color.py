"""Output colour for other people's screens: ICC profiles, profile embedding, and the output check.

Apple screens (iPhone, iPad, Mac) are colour-managed and factory-calibrated to Display P3, so an export that carries
its ICC profile looks the same on all of them. This module writes ICC v4 display profiles (sRGB and Display P3,
matrix + parametric sRGB curve, D50 PCS with a Bradford 'chad'), embeds them in PNG (iCCP) and JPEG (APP2) files, tags
HEIC through its nclx colour box, and
measures how a rendered photo will hold up on screens Octane cannot control: crushed shadows on phones and cheap
panels, blown highlights, and skin pushed too far by uncalibrated wide-gamut monitors.
"""
import datetime
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np

D50_ICC = (0.9642, 1.0, 0.8249)
D65 = (0.3127, 0.3290)
PRIMARIES = {'srgb': ((0.640, 0.330), (0.300, 0.600), (0.150, 0.060)),
             'p3': ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060))}
NAMES = {'srgb': 'sRGB (Octane)', 'p3': 'Display P3 (Octane)'}
BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])


# ---------------------------------------------------------------- ICC v4 writer
def _xyz(xy):
    x, y = xy
    return np.array([x / y, 1.0, (1 - x - y) / y])


def rgb_to_xyz(space):
    """RGB -> XYZ (D65 white) for one of PRIMARIES."""
    m = np.stack([_xyz(p) for p in PRIMARIES[space]], 1)
    return m * np.linalg.solve(m, _xyz(D65))


def _bradford(src, dst):
    s, d = BRADFORD @ src, BRADFORD @ dst
    return np.linalg.inv(BRADFORD) @ np.diag(d / s) @ BRADFORD


def _s15(v):
    return struct.pack('>i', int(round(v * 65536)))


def _xyz_tag(v):
    return b'XYZ \0\0\0\0' + b''.join(_s15(c) for c in v)


def _mluc(text):
    s = text.encode('utf-16-be')
    return b'mluc\0\0\0\0' + struct.pack('>II', 1, 12) + b'enUS' + struct.pack('>II', len(s), 28) + s


def icc_profile(space):
    """ICC v4.3 display profile for 'srgb' or 'p3' (both use the sRGB transfer curve)."""
    d50 = np.array(D50_ICC)
    chad = _bradford(_xyz(D65), d50)
    cols = chad @ rgb_to_xyz(space)
    curve = b'para\0\0\0\0' + struct.pack('>HH', 3, 0) + b''.join(
        _s15(v) for v in (2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045))
    tags = [(b'desc', _mluc(NAMES[space])), (b'cprt', _mluc('No copyright, use freely')), (b'wtpt', _xyz_tag(d50)),
            (b'chad', b'sf32\0\0\0\0' + b''.join(_s15(v) for v in chad.ravel())),
            (b'rXYZ', _xyz_tag(cols[:, 0])), (b'gXYZ', _xyz_tag(cols[:, 1])), (b'bXYZ', _xyz_tag(cols[:, 2])),
            (b'rTRC', curve), (b'gTRC', curve), (b'bTRC', curve)]
    table, data, offset, seen = b'', b'', 128 + 4 + 12 * len(tags), {}
    for sig, body in tags:
        if body in seen:                       # the three TRC tags share one curve
            at, size = seen[body]
        else:
            at, size = offset + len(data), len(body)
            seen[body] = (at, size)
            data += body + b'\0' * (-len(body) % 4)
        table += sig + struct.pack('>II', at, size)
    now = datetime.datetime(2026, 1, 1)        # fixed, so identical profiles are byte-identical
    total = 128 + 4 + len(table) + len(data)
    header = (struct.pack('>I', total) + b'\0\0\0\0' + struct.pack('>I', 0x04300000) + b'mntrRGB XYZ '
              + struct.pack('>6H', now.year, now.month, now.day, 0, 0, 0) + b'acspMSFT' + b'\0' * 4 + b'\0' * 8
              + b'\0' * 8 + struct.pack('>I', 0) + b''.join(_s15(v) for v in D50_ICC) + b'\0' * 4 + b'\0' * 16 + b'\0' * 28)
    assert len(header) == 128
    return header + struct.pack('>I', len(tags)) + table + data


# ---------------------------------------------------------------- embedding
def _png_chunk(kind, body):
    return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body) & 0xffffffff)


def embed_png(data, space):
    """Insert an iCCP chunk right after IHDR (dropping any sRGB / gAMA / iCCP chunk already there)."""
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('Not a PNG file')
    out, pos = [data[:8]], 8
    while pos < len(data):
        n = struct.unpack('>I', data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        chunk = data[pos:pos + 12 + n]
        pos += 12 + n
        if kind in (b'sRGB', b'gAMA', b'iCCP'):
            continue
        out.append(chunk)
        if kind == b'IHDR':
            name = NAMES[space].encode('latin-1')[:79]
            out.append(_png_chunk(b'iCCP', name + b'\0\0' + zlib.compress(icc_profile(space), 9)))
    return b''.join(out)


def embed_jpeg(data, space):
    """Insert an ICC_PROFILE APP2 segment after the leading APP0/APP1 segments (replacing any ICC segment)."""
    if data[:2] != b'\xff\xd8':
        raise ValueError('Not a JPEG file')
    pos, head = 2, [data[:2]]
    while data[pos] == 0xFF and data[pos + 1] in (0xE0, 0xE1, 0xE2):
        n = struct.unpack('>H', data[pos + 2:pos + 4])[0]
        seg = data[pos:pos + 2 + n]
        if not (data[pos + 1] == 0xE2 and seg[4:16] == b'ICC_PROFILE\0'):
            head.append(seg)
        pos += 2 + n
    icc = icc_profile(space)
    body = b'ICC_PROFILE\0' + bytes([1, 1]) + icc
    head.append(b'\xff\xe2' + struct.pack('>H', len(body) + 2) + body)
    return b''.join(head) + data[pos:]


NCLX_PRIMARIES = {'srgb': 1, 'p3': 12}   # ITU-T H.273: 1 = BT.709 / sRGB, 12 = SMPTE EG 432-1 (Display P3, D65)


def _boxes(data, start, end):
    pos = start
    while pos + 8 <= end:
        size, kind = struct.unpack('>I4s', data[pos:pos + 8])
        head = 8
        if size == 1:
            size, head = struct.unpack('>Q', data[pos + 8:pos + 16])[0], 16
        elif size == 0:
            size = end - pos
        yield kind, pos, head, size
        pos += size


def embed_heic(data, space):
    """Set the primaries of the HEIF 'nclx' colour box (meta/iprp/ipco/colr) in place. The encoder already writes
    nclx with the sRGB transfer curve, which Display P3 shares, so no bytes move and nothing is re-encoded."""
    data = bytearray(data)
    for kind, pos, head, size in _boxes(data, 0, len(data)):
        if kind != b'meta':
            continue
        for k2, p2, h2, s2 in _boxes(data, pos + head + 4, pos + size):          # meta is a FullBox
            if k2 != b'iprp':
                continue
            for k3, p3, h3, s3 in _boxes(data, p2 + h2, p2 + s2):
                if k3 != b'ipco':
                    continue
                for k4, p4, h4, s4 in _boxes(data, p3 + h3, p3 + s3):
                    if k4 == b'colr' and data[p4 + h4:p4 + h4 + 4] == b'nclx':
                        struct.pack_into('>H', data, p4 + h4 + 4, NCLX_PRIMARIES[space])
                        return bytes(data)
    if space == 'srgb':
        return bytes(data)          # untagged HEIC is read as sRGB
    raise ValueError('This HEIC file has no nclx colour box to tag as Display P3.')


def embed_profile(path, space='srgb'):
    """Tag an exported PNG (iCCP), JPEG (APP2 ICC) or HEIC (nclx primaries) with `space` in place."""
    path = Path(path)
    data = path.read_bytes()
    ext = path.suffix.lower()
    if ext == '.png':
        data = embed_png(data, space)
    elif ext in ('.jpg', '.jpeg'):
        data = embed_jpeg(data, space)
    elif ext in ('.heic', '.heif'):
        data = embed_heic(data, space)
    else:
        raise ValueError('Cannot tag ' + ext + ' files with a colour space')
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


# ---------------------------------------------------------------- output check
def _lab(rgb8):
    """8-bit sRGB -> CIELAB (D65), via OpenCV."""
    return cv2.cvtColor(rgb8, cv2.COLOR_RGB2Lab).astype(np.float32) * np.array([100 / 255, 1, 1], np.float32) - np.array([0, 128, 128], np.float32)


def check_file(path):
    """output_check on a rendered 8-bit image file."""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('The check render could not be read.')
    return output_check(np.ascontiguousarray(img[..., ::-1]))


def output_check(rgb8):
    """How a display-ready sRGB render (H x W x 3 uint8) will hold up on screens Octane can't control.
    Returns measured shares (0..1) and plain-language findings, worst first."""
    img = rgb8 if max(rgb8.shape[:2]) <= 1200 else cv2.resize(rgb8, None, fx=1200 / max(rgb8.shape[:2]), fy=1200 / max(rgb8.shape[:2]), interpolation=cv2.INTER_AREA)
    lab = _lab(np.ascontiguousarray(img))
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    n = L.size
    # Detail in deep shadows: local contrast where L* < 12. Phones at low brightness, glossy laptops in daylight and
    # cheap panels all lose this range first.
    local = cv2.absdiff(cv2.GaussianBlur(L, (0, 0), 1.0), cv2.GaussianBlur(L, (0, 0), 4.0))
    deep = L < 12
    shadow_detail = float((deep & (local > 0.8)).sum() / n)
    deep_share = float(deep.sum() / n)
    blown = float(((img >= 254).any(axis=2) & (L > 92)).sum() / n)
    C = np.hypot(a, b)
    hue = (np.degrees(np.arctan2(b, a)) + 360) % 360
    skin = (hue > 25) & (hue < 75) & (C > 8) & (L > 25) & (L < 90)
    skin_share = float(skin.sum() / n)
    skin_hot = float((skin & (C > 38)).sum() / max(1, skin.sum())) if skin_share > 0.01 else 0.0
    neon = float((C > 75).sum() / n)
    median_L = float(np.median(L))
    findings = []
    if shadow_detail > 0.02:
        findings.append(('warn', 'Shadow detail sits below L* 12 in %.0f%% of the frame. On phones at low brightness and on '
                         'cheap or glossy screens it turns to flat black. Lift Blacks or Shadows a little if it matters.' % (shadow_detail * 100)))
    if blown > 0.005:
        findings.append(('warn', '%.1f%% of the frame is clipped white. That looks blown on every screen; Highlights or '
                         'Whites can bring texture back.' % (blown * 100)))
    if skin_hot > 0.15:
        findings.append(('warn', '%.0f%% of the skin tones are already strongly saturated. Uncalibrated wide-gamut monitors '
                         '(most cheap "HDR" laptops) add about a quarter more, so skin can go orange. Ease Vibrance or '
                         'Saturation slightly.' % (skin_hot * 100)))
    if neon > 0.02:
        findings.append(('info', '%.0f%% of the frame uses very saturated colour, which shifts most between screens.' % (neon * 100)))
    if median_L < 22:
        findings.append(('info', 'The photo is dark overall (median L* %.0f). It will look darker still on a phone in '
                         'daylight.' % median_L))
    if not findings:
        findings.append(('ok', 'No risk found: shadows, highlights and skin should hold up on typical phones and laptops.'))
    return {'shadowDetail': round(shadow_detail, 4), 'deepShadows': round(deep_share, 4), 'blown': round(blown, 4),
            'skinShare': round(skin_share, 4), 'skinSaturated': round(skin_hot, 4), 'veryStrongColour': round(neon, 4),
            'medianL': round(median_L, 1), 'findings': [{'level': lv, 'text': t} for lv, t in findings]}
