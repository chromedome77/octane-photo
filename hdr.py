"""HDR exports from the scene-referred render: Ultra HDR JPEG (SDR JPEG + gain map), HDR AVIF and HDR JPEG XL.

The GPU develop pass gives two things per pixel (gpu_engine.develop with hdr_stops): the SDR picture (AgX and every
edit, display-encoded sRGB or Display P3) and the HDR gain, 0..1 of the headroom (hdr_gain() in develop.wgsl: a
function of the scene light, 0 up to 1 EV above mid grey, the full headroom for light at the white point plus the
headroom). The HDR rendition is SDR x 2^(stops x gain), in linear light, 1.0 = SDR white.

- Ultra HDR JPEG: the SDR JPEG (with its ICC profile) is the base image every viewer shows; the gain map, a
  grayscale JPEG of the gain, rides along as a second image (CIPA Multi-Picture Format), described both by the
  Adobe / Google XMP (hdrgm, Ultra HDR v1) and by ISO 21496-1 metadata. HDR displays apply as much of it as they
  have headroom for (Chrome, Android, Windows Photos with HDR on).
- AVIF and JPEG XL hold the HDR rendition itself: BT.2020 primaries, SMPTE ST 2084 (PQ), SDR white at 203 nits
  (ITU-R BT.2408), 10-bit 4:2:0 AV1 (Main profile, what Windows' AV1 extension and Chrome decode) and 16-bit JPEG XL.
  They are encoded by ffmpeg (libaom-av1, libjxl), found on PATH or at OCTANE_FFMPEG.
"""
import io
import os
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

SDR_WHITE_NITS = 203.0
STOPS = (2.0, 3.0, 4.0)
BASE_QUALITY = 92        # the SDR base: same as the Fine JPEG export (4:4:4)
GAIN_QUALITY = 90        # the gain map: smooth, mostly zero; 90 keeps highlight gradients clean
XMP_NS = b'http://ns.adobe.com/xap/1.0/\x00'
ISO_NS = b'urn:iso:std:iso:ts:21496:-1\x00'
M709_TO_2020 = np.array([[0.627403954, 0.329282997, 0.043313049], [0.069097268, 0.919540411, 0.011362321],
                         [0.016391421, 0.088013317, 0.895595262]], np.float32)
MP3_TO_2020 = np.array([[0.753833034, 0.198597369, 0.047569597], [0.045743849, 0.94177722, 0.012478931],
                        [-0.00121034, 0.017601717, 0.983608623]], np.float32)


class HdrError(Exception):
    pass


def _segment(marker, payload):
    if len(payload) > 65533:
        raise HdrError('JPEG metadata segment too large')
    return b'\xff' + bytes([marker]) + struct.pack('>H', len(payload) + 2) + payload


def _primary_xmp(gain_length):
    return ('<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Octane">'
            '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description rdf:about="" xmlns:Container="http://ns.google.com/photos/1.0/container/" '
            'xmlns:Item="http://ns.google.com/photos/1.0/container/item/" '
            'xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0">'
            '<Container:Directory><rdf:Seq>'
            '<rdf:li rdf:parseType="Resource"><Container:Item Item:Semantic="Primary" Item:Mime="image/jpeg"/></rdf:li>'
            f'<rdf:li rdf:parseType="Resource"><Container:Item Item:Semantic="GainMap" Item:Mime="image/jpeg" Item:Length="{gain_length}"/></rdf:li>'
            '</rdf:Seq></Container:Directory></rdf:Description></rdf:RDF></x:xmpmeta>').encode()


def _gain_xmp(stops):
    s = f'{stops:.6g}'
    return ('<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Octane">'
            '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description rdf:about="" xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0" '
            f'hdrgm:GainMapMin="0" hdrgm:GainMapMax="{s}" hdrgm:Gamma="1" hdrgm:OffsetSDR="0" hdrgm:OffsetHDR="0" '
            f'hdrgm:HDRCapacityMin="0" hdrgm:HDRCapacityMax="{s}" hdrgm:BaseRenditionIsHDR="False"/>'
            '</rdf:RDF></x:xmpmeta>').encode()


def iso_metadata(stops):
    """ISO 21496-1 gain map metadata: versions 0, flags (one channel, gain applied in the base image's colour space),
    then numerator / denominator pairs: base headroom 0 (SDR), alternate headroom = stops, and for the channel the
    gain map's min 0 and max (log2), gamma 1, base and alternate offsets 0."""
    d = 10000
    out = struct.pack('>HHB', 0, 0, 0x40)
    out += struct.pack('>IIII', 0, d, round(stops * d), d)
    out += struct.pack('>iIiIIIiIiI', 0, d, round(stops * d), d, d, d, 0, d, 0, d)
    return out


def _mpf(primary_size, gain_size, gain_offset):
    """CIPA DC-007 Multi-Picture Format APP2 payload: MP Index IFD (version, image count, two MP entries). Offsets are
    from the TIFF header that follows 'MPF\\0'; the primary image's own offset is 0 by definition."""
    entries = struct.pack('>IIIHH', 0x030000, primary_size, 0, 0, 0) + struct.pack('>IIIHH', 0, gain_size, gain_offset, 0, 0)
    ifd = struct.pack('>H', 3)
    ifd += struct.pack('>HHI', 0xB000, 7, 4) + b'0100'
    ifd += struct.pack('>HHII', 0xB001, 4, 1, 2)
    ifd += struct.pack('>HHII', 0xB002, 7, len(entries), 8 + 2 + 3 * 12 + 4)
    ifd += struct.pack('>I', 0)  # no further IFD
    return b'MPF\x00' + b'MM\x00\x2a' + struct.pack('>I', 8) + ifd + entries


def _split_after_app0(jpeg):
    """(SOI + JFIF APP0, rest): the gain map segments go after APP0, which JFIF wants first."""
    if jpeg[:2] != b'\xff\xd8':
        raise HdrError('Not a JPEG stream')
    i = 2
    if jpeg[i:i + 2] == b'\xff\xe0':
        i += 2 + struct.unpack('>H', jpeg[i + 2:i + 4])[0]
    return jpeg[:i], jpeg[i:]


def ultra_hdr(base_jpeg, gain_jpeg, stops):
    """Assemble an Ultra HDR JPEG from an SDR JPEG and a grayscale gain map JPEG."""
    g_head, g_rest = _split_after_app0(gain_jpeg)
    gain = g_head + _segment(0xE1, XMP_NS + _gain_xmp(stops)) + _segment(0xE2, ISO_NS + iso_metadata(stops)) + g_rest
    head, rest = _split_after_app0(base_jpeg)
    xmp = _segment(0xE1, XMP_NS + _primary_xmp(len(gain)))
    iso = _segment(0xE2, ISO_NS + struct.pack('>HH', 0, 0))  # version only: "this image has an ISO gain map"
    mpf_size = len(_segment(0xE2, _mpf(0, 0, 0)))
    tiff_at = len(head) + len(xmp) + len(iso) + 4 + 4  # marker, length, 'MPF\0'
    primary_size = len(head) + len(xmp) + len(iso) + mpf_size + len(rest)
    mpf = _segment(0xE2, _mpf(primary_size, len(gain), primary_size - tiff_at))
    return head + xmp + iso + mpf + rest + gain


def _jpeg(arr, mode, quality, icc=None):
    buf = io.BytesIO()
    extra = {'icc_profile': icc} if icc else {}
    Image.fromarray(arr, mode).save(buf, 'JPEG', quality=quality, subsampling=0 if mode == 'RGB' else -1, optimize=True, **extra)
    return buf.getvalue()


def srgb_decode(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def pq_encode(nits):
    y = np.clip(nits / 10000.0, 0.0, 1.0) ** (2610 / 16384)
    return ((0.8359375 + 18.8515625 * y) / (1.0 + 18.6875 * y)) ** 78.84375


def hdr_linear(disp, gain, stops, space):
    """The HDR rendition in linear BT.2020, 1.0 = SDR white: SDR (decoded) x 2^(stops x gain)."""
    m = MP3_TO_2020 if space == 'p3' else M709_TO_2020
    lin = srgb_decode(np.clip(disp, 0.0, 1.0)) @ m.T
    lin *= np.exp2(stops * np.clip(gain, 0.0, 1.0))[..., None]
    return np.maximum(lin, 0.0)


def find_ffmpeg():
    path = os.environ.get('OCTANE_FFMPEG') or shutil.which('ffmpeg')
    if not path or not Path(path).is_file():
        raise HdrError('HDR AVIF and JPEG XL exports are encoded by ffmpeg, which was not found on PATH. Install ffmpeg '
                       '(with libaom and libjxl) or set OCTANE_FFMPEG to ffmpeg.exe.')
    return path


def _ffmpeg(rgb16, out, codec_args):
    h, w = rgb16.shape[:2]
    cmd = [find_ffmpeg(), '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb48le',
           '-s', f'{w}x{h}', '-i', '-',
           '-vf', 'setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=gbr:range=pc,' + codec_args[0],
           *codec_args[1:], '-frames:v', '1', str(out)]
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    run = subprocess.run(cmd, input=np.ascontiguousarray(rgb16, '<u2').tobytes(), capture_output=True, creationflags=flags, timeout=900)
    if run.returncode or not Path(out).is_file() or Path(out).stat().st_size == 0:
        raise HdrError('ffmpeg could not encode the HDR file: ' + run.stderr.decode('utf-8', 'replace').strip()[-400:])


def write(out, disp, gain, kind, stops, space='srgb'):
    """Write the HDR export `kind` ('ultrahdr', 'avif', 'jxl') to `out`. disp: SDR, display-encoded floats (H x W x 3);
    gain: H x W, 0..1 of `stops`. Returns details for the export dialog."""
    stops = float(stops)
    if kind == 'ultrahdr':
        from display_color import icc_profile
        base = _jpeg((np.clip(disp, 0, 1) * 255 + 0.5).astype(np.uint8), 'RGB', BASE_QUALITY, icc_profile(space))
        gmap = _jpeg((np.clip(gain, 0, 1) * 255 + 0.5).astype(np.uint8), 'L', GAIN_QUALITY)
        Path(out).write_bytes(ultra_hdr(base, gmap, stops))
        return {'hdr': 'Ultra HDR JPEG', 'headroom': stops, 'gainMapBytes': len(gmap)}
    pq = pq_encode(hdr_linear(disp, gain, stops, space) * SDR_WHITE_NITS)
    rgb16 = (pq * 65535.0 + 0.5).astype(np.uint16)
    tags = ['-color_primaries', 'bt2020', '-color_trc', 'smpte2084']
    if kind == 'avif':
        h, w = rgb16.shape[:2]
        if w % 2 or h % 2:  # 4:2:0 wants even sizes: repeat the last column / row
            rgb16 = np.pad(rgb16, ((0, h % 2), (0, w % 2), (0, 0)), mode='edge')
        _ffmpeg(rgb16, out, ['scale=out_color_matrix=bt2020nc:out_range=pc,format=yuv420p10le', '-c:v', 'libaom-av1',
                             '-still-picture', '1', '-crf', '18', '-cpu-used', '6', '-row-mt', '1', '-tiles', '4x4',
                             *tags, '-colorspace', 'bt2020nc', '-color_range', 'pc'])
        return {'hdr': 'HDR AVIF (PQ, 10-bit)', 'headroom': stops}
    if kind == 'jxl':
        _ffmpeg(rgb16, out, ['format=rgb48le', '-c:v', 'libjxl', '-distance', '0.8', '-effort', '7', *tags,
                             '-colorspace', 'rgb', '-color_range', 'pc'])
        return {'hdr': 'HDR JPEG XL (PQ, 16-bit)', 'headroom': stops}
    raise HdrError('Unknown HDR format')
