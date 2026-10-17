"""Cut the app screenshots into the crops the slides use.

The screenshots are 3200 x 1800 captures of the editor (1600 x 900 at 2x) taken from a scratch library.
Usage: .venv\\Scripts\\python infographic\\prep.py <folder with the screenshots>
The crops go to infographic\\shots\\, which is git-ignored like every image file.
"""
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).parent

# name: (screenshot, (left, top, right, bottom) in screenshot pixels, or None for the whole frame)
CROPS = {
    'cover-main': ('editor', (540, 130, 3200, 1700)),
    'cover-left': ('masks', (900, 160, 2000, 1537)),
    'cover-profile': ('profile', (2445, 440, 3200, 1075)),
    'scopes': ('scope_wave', (1000, 140, 3200, 1560)),
    'editor': ('editor', None),
    'profile': ('profile', (540, 130, 3200, 1700)),
    'versions-pool': ('export_p3', (0, 140, 520, 620)),
    'versions-p3': ('export_p3', (2420, 20, 3200, 700)),
    'ai': ('ai_setup', (1680, 30, 3200, 1010)),
    'zoom': ('zoom', (545, 90, 2410, 1300)),
    'masks': ('masks', (540, 130, 3200, 1700)),
    'bw': ('bw', (540, 130, 3200, 1700)),
    'zones': ('zone', (2440, 310, 3200, 530)),
    'crop': ('crop', (540, 140, 2440, 1590)),
    'search': ('search', (2440, 230, 3200, 1250)),
    'filmstrip': ('export', (1515, 845, 3165, 1700)),
}


def main(src):
    out = HERE / 'shots'
    out.mkdir(exist_ok=True)
    for name, (shot, box) in CROPS.items():
        image = Image.open(src / f'{shot}.png').convert('RGB')
        if box:
            image = image.crop(box)
        image.save(out / f'{name}.png', optimize=True)
        print(f'{name}.png', image.size)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
