# Quick Windows 11 Instagram Carousel

This tool turns photos, usually Octane exports, into an Instagram carousel that's ready to post, then opens
instagram.com so you can post it yourself.
- It never logs in, never uploads, and never asks for, stores or types a password or token.
- It doesn't use Instagram's API or unofficial libraries, and it doesn't automate the website.

## Run

- **Window:** double-click `Instagram Carousel.bat`, or drop photos or folders on it, in carousel order.
  - Drop more onto the window, or use *Add photos…* or *Add folder…*. *Up* and *Down* set the order.
  - It uses Octane's `.venv`: Pillow, pillow-heif, NumPy and Python's own tkinter, nothing extra.
- **Send to menu:** `.venv\Scripts\python tools\instagram-carousel\instagram_carousel.py --install-sendto` adds
  **Instagram carousel (Octane)** to Explorer's right-click *Send to* menu. `--uninstall-sendto` removes it.
- **Command line:** `.venv\Scripts\python tools\instagram-carousel\instagram_carousel.py --make PHOTOS…` followed by
  any of:

  | Option | What it does |
  | --- | --- |
  | `--aspect 4:5\|3:4\|1:1\|1.91:1` | Slide shape. The default is 4:5. |
  | `--fit crop\|white\|black` | Fill and crop, or keep the whole photo inside a white or black border. |
  | `--margin PERCENT` | With a border: space around the photo, in percent of the slide width. |
  | `--panorama [N]` | Split one wide photo across N slides. Without N, the tool picks the number from the photo's width. |
  | `--out DIR` | Save into this new or empty folder. |
  | `--open` | Open instagram.com and the slides in Explorer afterwards. |

  `PHOTOS` can be files, folders or wildcards. The exit code is 1 if nothing could be made.

## What it takes

- **Accepted:** HEIC/HEIF, JPEG and PNG. Each file is checked by its contents, not just its name.
- **Skipped with a warning:** anything else, such as RAW files, video, or a `.jpg` that is really a PNG.
- **Folders:** only the top level is read, sorted by name.
- **Your files:** they are only read, never changed.

## What it makes

- **Shapes:** every slide has the same shape, because Instagram crops all slides to the first one's.

  | Shape | Size | Notes |
  | --- | --- | --- |
  | 4:5 | 1080 × 1350 | The default; works everywhere. |
  | 3:4 | 1080 × 1440 | Matches the profile grid. |
  | 1:1 | 1080 × 1080 | |
  | 1.91:1 | 1080 × 566 | |

  A carousel holds up to 20 photos. If you add more, only the first 20 are used, and the tool says so.
- **Fit:**
  - *Fill (crop)* crops from the centre.
  - *White border* and *Black border* keep the whole photo, with an optional 3% or 6% margin.
  - *Panorama* spreads one wide photo seamlessly across slides. The preview suggests it when a single photo is wide.
- **Colour:** slides are sRGB, which every screen and Instagram itself expect.
  - Photos with an embedded ICC profile are converted through LittleCMS (relative colorimetric).
  - Octane's Display P3 HEIC, which is tagged with an `nclx` colour box rather than a profile, is converted with the
    matrix built from its primaries.
  - Black-and-white exports, including 16-bit greyscale PNG, stay neutral.
- **Orientation:** a phone photo stored sideways is turned upright, following its EXIF orientation.
- **Enlarging:** a photo smaller than the slide is enlarged, and the tool says so.
- **Files:** `01.jpg`, `02.jpg`, … at JPEG quality 95 with 4:4:4 chroma and an embedded sRGB profile.
  - **No EXIF**, so location, camera and date data stay on your PC.
  - Each carousel goes into a new folder, `Pictures\Instagram carousels\<date and time>`. *Change…* picks another
    base folder.
  - Nothing is ever overwritten.

## Posting

1. Click *Open Instagram*. It opens https://www.instagram.com/ in your default browser and shows the slides in
   Explorer, already selected.
2. Sign in, click **Create** (+), and drag the selected slides in. Start the drag on `01.jpg` so the order holds.
3. Check the order (Instagram lets you reorder), then add the caption and post.

## Why there's no direct upload

Instagram's Content Publishing API can make carousels, but it has three requirements that rule it out:
- Every photo has to be on a public web server, because Meta downloads it from a URL.
- It needs a Meta developer app with publishing permission and an access token.
- It only works for Professional (Business or Creator) accounts.

That would mean putting private photos online, which breaks Octane's rule that nothing leaves the PC unless you
choose. Unofficial libraries log in with your password and break Instagram's terms. So the tool prepares the carousel
locally, and you post it on Instagram's own website.

## Remembered settings

`%LOCALAPPDATA%\Octane Instagram Carousel\settings.json` keeps the last shape, fit, margin and base folder. Nothing
else is stored.

## Tests

```
.venv\Scripts\python -m unittest discover -s tools\instagram-carousel -v
```

The tests use real JPEG, PNG and HEIC files, including a P3-tagged HEIC and a PNG with Octane's own P3 ICC profile.
They check:
- the colour conversion against the published P3→sRGB matrix;
- the output sizes for every shape;
- the crop, border and margin maths;
- that panorama slices join back into the exact strip;
- the 20-slide limit;
- that no EXIF is written and the sRGB profile is embedded;
- that sources are unchanged and nothing is overwritten;
- the command line and the Send to shortcut.

Verified on 2026-10-16 on this PC:
- In the window: a real `WM_DROPFILES` drop, reordering, the live preview for every option, Make, and the panorama
  split.
- The `.bat` launcher.
- `--make --open`: Edge opened instagram.com, and Explorer showed the new folder with 01–05.jpg selected.
