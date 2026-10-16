"""Black & white exports: an untoned render is written as a true one-channel 16-bit grayscale PNG.

One grey channel instead of three can't pick up a colour cast in a viewer, a print driver or a lab, and the file is
about a third the size. The PNG carries an ICC v4 Gray profile with the sRGB tone curve, so its greys match the
colour export exactly. Neutral greys are identical in sRGB and Display P3 (same D65 white, same curve), so one profile
serves both export spaces. A toned photo (sepia, selenium, any colour left in the render) is not neutral and goes
out as the usual RGB file.
"""
import datetime
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np

from display_color import D50_ICC, D65, _bradford, _mluc, _png_chunk, _s15, _xyz, _xyz_tag

NAME = 'Gray, sRGB curve (Octane)'
TOLERANCE = 0.75 / 255  # widest channel spread that still counts as neutral (float rounding is far below this)


def neutral_gray(disp):
    """The grey image (H x W, 0..1) when every pixel of the RGB render is neutral, else None (toned or colour)."""
    if disp.ndim != 3 or disp.shape[2] < 3:
        return None
    rgb = disp[..., :3]
    if float((rgb.max(axis=2) - rgb.min(axis=2)).max()) > TOLERANCE:
        return None
    return rgb.mean(axis=2)


def gray_icc():
    """ICC v4.3 display profile for gray data: D50 PCS, Bradford 'chad' from D65, sRGB parametric curve."""
    d50 = np.array(D50_ICC)
    chad = _bradford(_xyz(D65), d50)
    curve = b'para\0\0\0\0' + struct.pack('>HH', 3, 0) + b''.join(
        _s15(v) for v in (2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045))
    tags = [(b'desc', _mluc(NAME)), (b'cprt', _mluc('No copyright, use freely')), (b'wtpt', _xyz_tag(d50)),
            (b'chad', b'sf32\0\0\0\0' + b''.join(_s15(v) for v in chad.ravel())), (b'kTRC', curve)]
    table, data, offset = b'', b'', 128 + 4 + 12 * len(tags)
    for sig, body in tags:
        table += sig + struct.pack('>II', offset + len(data), len(body))
        data += body + b'\0' * (-len(body) % 4)
    now = datetime.datetime(2026, 1, 1)  # fixed, so the profile is byte-identical every time
    total = 128 + 4 + len(table) + len(data)
    header = (struct.pack('>I', total) + b'\0\0\0\0' + struct.pack('>I', 0x04300000) + b'mntrGRAYXYZ '
              + struct.pack('>6H', now.year, now.month, now.day, 0, 0, 0) + b'acspMSFT' + b'\0' * 4 + b'\0' * 8
              + b'\0' * 8 + struct.pack('>I', 0) + b''.join(_s15(v) for v in D50_ICC) + b'\0' * 4 + b'\0' * 16
              + b'\0' * 28)
    assert len(header) == 128
    return header + struct.pack('>I', len(tags)) + table + data


def embed_gray_png(data):
    """Insert the Gray profile as an iCCP chunk right after IHDR (dropping any sRGB / gAMA / iCCP chunk)."""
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
            out.append(_png_chunk(b'iCCP', NAME.encode('latin-1')[:79] + b'\0\0' + zlib.compress(gray_icc(), 9)))
    return b''.join(out)


def write_gray_png16(path, gray):
    """Write a grey image (H x W, 0..1) as a 16-bit grayscale PNG with the Gray profile embedded."""
    arr = np.clip(gray * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    ok, buf = cv2.imencode('.png', arr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError('Could not encode the grayscale PNG.')
    Path(path).write_bytes(embed_gray_png(buf.tobytes()))
