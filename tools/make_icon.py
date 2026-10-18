"""Render Octane's app icon: a frosted white tile with an orange folded-ribbon "O" (two round-ended half arcs that
cross over each other, like a twisted band). Writes assets/octane-icon.png (1024 px) and assets/octane.ico (16-256 px).

    .venv\\Scripts\\python.exe tools\\make_icon.py
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
SS = 2                      # supersampling
S = 1024 * SS               # working canvas
C = S / 2                   # centre
RC, W = 0.190 * S, 0.126 * S  # ribbon centre-line radius and width


def lin(size, top, bottom, angle=0.0):
    """RGBA image with a linear gradient from `top` to `bottom` (RGB tuples), tilted by `angle` degrees."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / (size - 1)
    a = np.radians(angle)
    t = np.clip((x - .5) * np.sin(a) + (y - .5) * np.cos(a) + .5, 0, 1)[..., None]
    rgb = np.array(top, np.float32) * (1 - t) + np.array(bottom, np.float32) * t
    return Image.fromarray(np.dstack([rgb, np.full((size, size, 1), 255, np.float32)]).astype(np.uint8), 'RGBA')


def arc(a0, a1, cap0=True, cap1=True):
    """Mask of a thick arc (angles in degrees, clockwise from 3 o'clock) with round caps."""
    m = Image.new('L', (S, S), 0)
    d = ImageDraw.Draw(m)
    r = RC + W / 2
    d.arc([C - r, C - r, C + r, C + r], a0, a1, fill=255, width=round(W))
    for a, cap in ((a0, cap0), (a1, cap1)):
        if cap:
            x, y = C + RC * np.cos(np.radians(a)), C + RC * np.sin(np.radians(a))
            d.ellipse([x - W / 2, y - W / 2, x + W / 2, y + W / 2], fill=255)
    return m


def paint(base, mask, fill):
    base.alpha_composite(Image.composite(fill, Image.new('RGBA', (S, S), (0, 0, 0, 0)), mask))


def shadow(base, mask, onto, dx, dy, blur, rgb, strength):
    """Soft shadow of `mask`, cast only onto the `onto` mask."""
    sh = mask.transform(mask.size, Image.AFFINE, (1, 0, -dx, 0, 1, -dy)).filter(ImageFilter.GaussianBlur(blur))
    a = (np.asarray(sh, np.float32) * np.asarray(onto, np.float32) / 255 * strength).astype(np.uint8)
    layer = Image.new('RGBA', (S, S), rgb + (0,))
    layer.putalpha(Image.fromarray(a))
    base.alpha_composite(layer)


def render():
    img = Image.new('RGBA', (S, S), (0, 0, 0, 0))
    # Tile: frosted white rounded square with a soft drop shadow.
    pad, rad = 0.086 * S, 0.205 * S
    tile = Image.new('L', (S, S), 0)
    ImageDraw.Draw(tile).rounded_rectangle([pad, pad, S - pad, S - pad], rad, fill=255)
    drop = tile.transform(tile.size, Image.AFFINE, (1, 0, 0, 0, 1, -0.022 * S)).filter(ImageFilter.GaussianBlur(0.03 * S))
    shade = Image.new('RGBA', (S, S), (60, 40, 30, 0))
    shade.putalpha(Image.fromarray((np.asarray(drop, np.float32) * .24).astype(np.uint8)))
    img.alpha_composite(shade)
    paint(img, tile, lin(S, (253, 252, 250), (238, 234, 229)))
    # Warm glow on the tile under the ribbon, as light through frosted glass.
    ring = arc(0, 359.9, False, False)
    glow = ring.transform(ring.size, Image.AFFINE, (1, 0, 0, 0, 1, -0.03 * S)).filter(ImageFilter.GaussianBlur(0.07 * S))
    g = Image.new('RGBA', (S, S), (255, 120, 50, 0))
    g.putalpha(Image.fromarray((np.asarray(glow, np.float32) * np.asarray(tile, np.float32) / 255 * .30).astype(np.uint8)))
    img.alpha_composite(g)
    # Inner top highlight of the tile edge.
    edge = Image.new('L', (S, S), 0)
    ImageDraw.Draw(edge).rounded_rectangle([pad, pad, S - pad, S - pad], rad, outline=255, width=round(0.004 * S))
    hi = Image.new('RGBA', (S, S), (255, 255, 255, 0))
    hi.putalpha(Image.fromarray((np.asarray(edge, np.float32) * np.linspace(.9, 0, S)[:, None]).astype(np.uint8)))
    img.alpha_composite(hi)
    # Ribbon: the left half (the band's shaded underside) and the right half (its lit face) cross at top and bottom:
    # right over left at the top, left over right at the bottom.
    left, right = arc(80, 280), arc(-100, 100)
    bottom_left = arc(80, 128, True, False)
    face = lin(S, (255, 176, 66), (255, 92, 28), angle=20)
    under = lin(S, (255, 122, 44), (226, 66, 24), angle=-25)
    paint(img, left, under)
    shadow(img, right, left, 0.006 * S, 0.012 * S, 0.018 * S, (150, 40, 10), .55)
    paint(img, right, face)
    shadow(img, bottom_left, right, -0.006 * S, -0.010 * S, 0.016 * S, (150, 40, 10), .50)
    paint(img, bottom_left, under)
    # A soft specular sheen along the upper outside of the lit half.
    sheen = arc(-75, -20, False, False).filter(ImageFilter.GaussianBlur(0.045 * S))
    sh = Image.new('RGBA', (S, S), (255, 236, 200, 0))
    sh.putalpha(Image.fromarray((np.asarray(sheen, np.float32) * np.asarray(right, np.float32) / 255 * .16).astype(np.uint8)))
    img.alpha_composite(sh)
    return img.resize((1024, 1024), Image.LANCZOS)


if __name__ == '__main__':
    icon = render()
    (ROOT / 'assets').mkdir(exist_ok=True)
    icon.save(ROOT / 'assets' / 'octane-icon.png', optimize=True)
    icon.save(ROOT / 'assets' / 'octane.ico', sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print('wrote assets/octane-icon.png and assets/octane.ico')
