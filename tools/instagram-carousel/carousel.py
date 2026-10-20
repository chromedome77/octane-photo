"""Core of the Instagram carousel tool: read photos, make same-shape sRGB slides, save them, hand off to instagram.com.

Nothing here talks to Instagram: the user posts the slides on instagram.com, signed in by themselves, and the website
is not automated. Publishing directly through Meta's official API is the separate, opt-in instagram_api.py.
Source files are only read; slides go into a new folder and never overwrite anything.
"""
from __future__ import annotations

import ctypes
import datetime as dt
import glob
import io
import os
import subprocess
import sys
import warnings
import webbrowser
from ctypes import wintypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageCms, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:  # HEIC then reads as "can't open"
    pillow_heif = None

INSTAGRAM_URL = "https://www.instagram.com/"
SHAPES = {"4:5": (1080, 1350), "3:4": (1080, 1440), "1:1": (1080, 1080), "1.91:1": (1080, 566)}
FITS = {"crop": None, "white": (255, 255, 255), "black": (0, 0, 0)}  # border colour per fit mode
MAX_SLIDES = 20
KINDS = {".heic": "HEIF", ".heif": "HEIF", ".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
SKIP_SILENTLY = {"desktop.ini", "thumbs.db", ".ds_store"}
TOOL_DIR = Path(__file__).resolve().parent
SENDTO_NAME = "Instagram carousel (Octane).lnk"

_SRGB_PROFILE = ImageCms.createProfile("sRGB")
SRGB_ICC = ImageCms.ImageCmsProfile(_SRGB_PROFILE).tobytes()
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass
class Settings:
    shape: str = "4:5"
    fit: str = "crop"  # crop, white, black
    margin: float = 0.0  # border modes: space around the photo, as a fraction of the slide width
    panorama: int | None = None  # None: one slide per photo; 0: split one photo into an automatic number; n: n slides

    @property
    def size(self) -> tuple[int, int]:
        return SHAPES[self.shape]


@dataclass
class Source:
    path: Path
    image: Image.Image  # orientation applied, 8-bit RGB or L, still in the file's own colour space
    to_srgb: Callable[[Image.Image], Image.Image]
    space: str  # what the colour conversion does, for the UI
    full_size: tuple[int, int] = (0, 0)  # pixel size of the original (image may be a thumbnail)


@dataclass
class Result:
    folder: Path
    files: list[Path] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- photos

_HEVC = {b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"hevm", b"hevs"}


def sniff(path: Path) -> str | None:
    """What the file really is, from its first bytes: 'JPEG', 'PNG', 'HEIF', 'AVIF' or None."""
    with open(path, "rb") as f:
        head = f.read(256)
    if head[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if head[4:8] == b"ftyp":
        end = min(int.from_bytes(head[:4], "big"), len(head))
        major = head[8:12]
        compatible = {head[i:i + 4] for i in range(16, end - 3, 4)}
        if major in (b"avif", b"avis"):
            return "AVIF"
        if major in _HEVC or compatible & _HEVC:
            return "HEIF"
        if ({major} | compatible) & {b"mif1", b"msf1"} and not compatible & {b"avif", b"avis"}:
            return "HEIF"
    return None


def collect(paths) -> tuple[list[Path], list[str]]:
    """HEIC/HEIF, JPEG and PNG photos from files, folders (sorted by name) and wildcards, in the order given,
    plus warnings for everything skipped."""
    photos: list[Path] = []
    notes: list[str] = []
    seen: set[str] = set()

    def add_file(path: Path) -> None:
        path = path.resolve()
        key = os.path.normcase(str(path))
        if key in seen:
            return
        seen.add(key)
        kind = KINDS.get(path.suffix.lower())
        if kind is None:
            notes.append(f"Skipped {path.name}: carousels are made from HEIC/HEIF, JPEG and PNG")
            return
        try:
            actual = sniff(path)
        except OSError as e:
            notes.append(f"Skipped {path.name}: can't read it ({e.strerror or e})")
            return
        if actual != kind:
            what = f"{actual} data" if actual else "not a HEIC, JPEG or PNG image"
            notes.append(f"Skipped {path.name}: the name says {kind} but the file is {what}")
            return
        photos.append(path)

    for raw in paths:
        raw = str(raw)
        matches = sorted(glob.glob(raw)) if any(c in raw for c in "*?[") else [raw]
        if not matches:
            notes.append(f"Nothing matches {raw}")
        for match in matches:
            path = Path(match)
            if path.is_dir():
                subfolders = 0
                for child in sorted(path.iterdir(), key=lambda p: p.name.lower()):
                    if child.is_dir():
                        subfolders += 1
                    elif child.name.lower() not in SKIP_SILENTLY:
                        add_file(child)
                if subfolders:
                    notes.append(f"{path.name}: {subfolders} subfolder(s) not included; add them separately")
            elif path.is_file():
                add_file(path)
            else:
                notes.append(f"Not found: {match}")
    return photos, notes


# ---------------------------------------------------------------- colour

_D65 = (0.3127, 0.3290)
_SRGB_PRIMARIES = ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06))
_BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])


def _xyz(x: float, y: float) -> np.ndarray:
    return np.array([x / y, 1.0, (1 - x - y) / y])


def _rgb_to_xyz(primaries, white) -> np.ndarray:
    m = np.stack([_xyz(*p) for p in primaries], axis=1)
    return m * np.linalg.solve(m, _xyz(*white))


def primaries_to_srgb(primaries, white=_D65) -> np.ndarray:
    """Linear-light matrix from RGB with these primaries and white to sRGB (Bradford-adapted to D65)."""
    adapt = np.eye(3)
    if max(abs(white[0] - _D65[0]), abs(white[1] - _D65[1])) > 1e-3:
        cone = np.diag((_BRADFORD @ _xyz(*_D65)) / (_BRADFORD @ _xyz(*white)))
        adapt = np.linalg.inv(_BRADFORD) @ cone @ _BRADFORD
    return np.linalg.inv(_rgb_to_xyz(_SRGB_PRIMARIES, _D65)) @ adapt @ _rgb_to_xyz(primaries, white)


def _matrix_converter(m: np.ndarray) -> Callable[[Image.Image], Image.Image]:
    """sRGB-curve RGB with other primaries -> sRGB: decode the curve, apply m, clip to the sRGB gamut, re-encode."""
    lut = np.arange(256) / 255.0
    decode = np.where(lut <= 0.04045, lut / 12.92, ((lut + 0.055) / 1.055) ** 2.4).astype(np.float32)

    def convert(img: Image.Image) -> Image.Image:
        lin = decode[np.asarray(img.convert("RGB"))] @ m.T.astype(np.float32)
        lin = np.clip(lin, 0.0, 1.0)
        out = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
        return Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGB")

    return convert


def _as_rgb(img: Image.Image) -> Image.Image:
    return img if img.mode == "RGB" else img.convert("RGB")


def load(path: Path, max_side: int | None = None) -> Source:
    """Open a photo with orientation applied, and work out how to turn it into sRGB. Colour conversion happens
    after resizing (see render), so a 24 MP photo is converted at slide size. max_side makes a small preview copy."""
    with warnings.catch_warnings(), Image.open(path) as opened:  # closed again, so the photo is never left locked
        warnings.simplefilter("ignore")  # odd EXIF blocks only matter for orientation, which Pillow handles
        full_size = opened.size
        if max_side and opened.format == "JPEG":
            opened.draft("RGB", (max_side, max_side))
        info = dict(opened.info)
        img = ImageOps.exif_transpose(opened)  # always a loaded copy
    if (img.width > img.height) != (full_size[0] > full_size[1]):  # turned by its EXIF orientation
        full_size = full_size[::-1]
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):  # 16-bit greyscale (e.g. a B&W PNG export)
        img = Image.fromarray((np.asarray(img, dtype=np.float32) / 257 + 0.5).clip(0, 255).astype(np.uint8), "L")
    elif img.mode in ("LA", "La"):
        img = img.convert("L")
    elif img.mode not in ("RGB", "L", "CMYK"):
        img = img.convert("RGB")
    if max_side and max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.LANCZOS)

    icc = info.get("icc_profile")
    nclx = info.get("nclx_profile") or {}
    if icc and img.mode != "L":
        try:
            profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            name = ImageCms.getProfileDescription(profile).strip() or "embedded profile"
        except (OSError, ImageCms.PyCMSError):
            profile, name = None, ""
        if profile is not None and "srgb" not in name.lower():
            transform = ImageCms.buildTransform(profile, _SRGB_PROFILE, img.mode, "RGB",
                                                renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
            return Source(path, img, lambda im: ImageCms.applyTransform(im, transform), f"{name} to sRGB", full_size)
    if nclx.get("color_primaries") not in (None, 1, 2) and "color_primary_red_x" in nclx and img.mode == "RGB":
        primaries = tuple((nclx[f"color_primary_{c}_x"], nclx[f"color_primary_{c}_y"])
                          for c in ("red", "green", "blue"))
        white = (nclx["color_primary_white_x"], nclx["color_primary_white_y"])
        name = "Display P3" if nclx["color_primaries"] == 12 else f"primaries {nclx['color_primaries']}"
        return Source(path, img, _matrix_converter(primaries_to_srgb(primaries, white)), f"{name} to sRGB", full_size)
    if img.mode == "CMYK":
        return Source(path, img, _as_rgb, "CMYK to RGB", full_size)
    return Source(path, img, _as_rgb, "black and white" if img.mode == "L" else "sRGB", full_size)


# ---------------------------------------------------------------- slides

def _resize(img: Image.Image, w: int, h: int) -> Image.Image:
    return img if img.size == (w, h) else img.resize((w, h), Image.LANCZOS, reducing_gap=3.0)


def _pad(settings: Settings, slide_w: int) -> int:
    return round(settings.margin * slide_w) if settings.fit != "crop" else 0


def _place(src: Source, w: int, h: int, pad: int, settings: Settings) -> Image.Image:
    """The photo filling (crop) or fitted inside (border, pad pixels from the edge) a w x h canvas, in sRGB."""
    img = src.image
    iw, ih = img.size
    if settings.fit == "crop":
        scale = max(w / iw, h / ih)
        sw, sh = max(w, round(iw * scale)), max(h, round(ih * scale))
        left, top = (sw - w) // 2, (sh - h) // 2
        return src.to_srgb(_resize(img, sw, sh).crop((left, top, left + w, top + h)))
    scale = min(max(w - 2 * pad, 1) / iw, max(h - 2 * pad, 1) / ih)
    sw, sh = max(1, round(iw * scale)), max(1, round(ih * scale))
    canvas = Image.new("RGB", (w, h), FITS[settings.fit])
    canvas.paste(src.to_srgb(_resize(img, sw, sh)), ((w - sw) // 2, (h - sh) // 2))
    return canvas


def _enlarged(src: Source, w: int, h: int, pad: int, settings: Settings) -> bool:
    """Whether the full-size photo has to be enlarged to fill its place on a w x h slide (or strip)."""
    fw, fh = src.full_size
    scale = max(w / fw, h / fh) if settings.fit == "crop" else min((w - 2 * pad) / fw, (h - 2 * pad) / fh)
    return scale > 1.01


def slide_count(src: Source, settings: Settings) -> int:
    """Slides a panorama split makes: the chosen number, or as many as the photo's width fills."""
    if settings.panorama:
        return max(2, min(MAX_SLIDES, settings.panorama))
    w, h = settings.size
    iw, ih = src.full_size
    return max(2, min(MAX_SLIDES, round((iw / ih) / (w / h))))


def _set_notes(count: int, settings: Settings, enlarged: list[str]) -> list[str]:
    notes = []
    if settings.panorama is not None and count > 1:
        notes.append("Panorama split uses one photo; only the first is used")
    elif settings.panorama is None and count > MAX_SLIDES:
        notes.append(f"Instagram carousels hold {MAX_SLIDES} photos; only the first {MAX_SLIDES} are used")
    if enlarged:
        notes.append(f"Enlarged to fit (smaller than the slide): {', '.join(enlarged)}")
    return notes


def _slides(src: Source, settings: Settings, w: int, h: int, enlarged: list[str]) -> list[Image.Image]:
    """One slide, or the panorama's slides, for one photo at slide size w x h."""
    full_w, full_h = settings.size
    pad = _pad(settings, w)
    n = slide_count(src, settings) if settings.panorama is not None else 1
    if _enlarged(src, full_w * n, full_h, _pad(settings, full_w), settings):
        enlarged.append(src.path.name)
    if n == 1:
        return [_place(src, w, h, pad, settings)]
    strip = _place(src, w * n, h, pad, settings)
    return [strip.crop((i * w, 0, (i + 1) * w, h)) for i in range(n)]


def render(sources: list[Source], settings: Settings, size: tuple[int, int] | None = None
           ) -> tuple[list[Image.Image], list[str]]:
    """Slides at size (default: the shape's 1080 px size; the window passes a small size for its preview), plus
    notes about the photo limit and enlarged photos."""
    w, h = size or settings.size
    used = sources[:1] if settings.panorama is not None else sources[:MAX_SLIDES]
    enlarged: list[str] = []
    slides = [slide for src in used for slide in _slides(src, settings, w, h, enlarged)]
    return slides, _set_notes(len(sources), settings, enlarged)


# ---------------------------------------------------------------- saving and handing off

def data_dir() -> Path:
    """The tool's own folder: remembered settings, the encrypted API token, the publish log and cloudflared.
    OCTANE_IG_HOME overrides it (tests)."""
    return Path(os.environ.get("OCTANE_IG_HOME") or os.path.join(
        os.environ.get("LOCALAPPDATA") or str(Path.home()), "Octane Instagram Carousel"))


def default_base() -> Path:
    """Pictures\\Instagram carousels (Pictures as Windows has it, which may be redirected)."""
    pictures = Path.home() / "Pictures"
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as k:
            pictures = Path(os.path.expandvars(winreg.QueryValueEx(k, "My Pictures")[0]))
    except (ImportError, OSError):
        pass
    return pictures / "Instagram carousels"


def default_out_dir(base: Path | None = None) -> Path:
    """A new dated folder for one carousel, inside base."""
    return (Path(base) if base else default_base()) / dt.datetime.now().strftime("%Y-%m-%d %H%M%S")


def make(paths: list[Path], settings: Settings, out_dir: Path | None = None, progress=None) -> Result:
    """Render and save the carousel as 01.jpg, 02.jpg, ... in a new (or empty) folder: 1080 px wide sRGB JPEGs
    with an sRGB profile and no EXIF, so location and camera data stay on the PC. Photos are read one at a time."""
    if not paths:
        raise ValueError("No photos to make a carousel from")
    folder = Path(out_dir) if out_dir else default_out_dir()
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"The folder isn't empty, so nothing was saved: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    result = Result(folder)
    used = paths[:1] if settings.panorama is not None else paths[:MAX_SLIDES]
    enlarged: list[str] = []
    w, h = settings.size
    for i, path in enumerate(used, 1):
        if progress:
            progress(f"Making slide {len(result.files) + 1} from {path.name} ({i}/{len(used)})")
        for slide in _slides(load(path), settings, w, h, enlarged):
            target = folder / f"{len(result.files) + 1:02d}.jpg"
            with open(target, "xb") as f:  # never overwrite
                slide.save(f, "JPEG", quality=95, subsampling=0, optimize=True, icc_profile=SRGB_ICC)
            result.files.append(target)
    result.notes = _set_notes(len(paths), settings, enlarged)
    return result


def open_instagram(files: list[Path]) -> None:
    """Show the slides in Explorer, selected, and open instagram.com in the default browser. The user signs in,
    clicks Create and drags the slides in; nothing on the website is automated."""
    if files:
        show_in_explorer(files[0].parent, files)
    webbrowser.open(INSTAGRAM_URL, new=2)


def show_in_explorer(folder: Path, files: list[Path]) -> None:
    """Open folder in Explorer with files selected (falls back to just opening the folder)."""
    if sys.platform == "win32":
        try:
            shell32, ole32 = ctypes.WinDLL("shell32"), ctypes.WinDLL("ole32")
            ole32.CoInitialize(None)
            shell32.ILCreateFromPathW.argtypes = [wintypes.LPCWSTR]
            shell32.ILCreateFromPathW.restype = ctypes.c_void_p
            shell32.ILFindLastID.argtypes = [ctypes.c_void_p]
            shell32.ILFindLastID.restype = ctypes.c_void_p
            shell32.SHOpenFolderAndSelectItems.argtypes = [ctypes.c_void_p, ctypes.c_uint,
                                                           ctypes.POINTER(ctypes.c_void_p), wintypes.DWORD]
            shell32.SHOpenFolderAndSelectItems.restype = ctypes.c_long
            ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
            folder_id = shell32.ILCreateFromPathW(str(folder))
            items = [i for i in (shell32.ILCreateFromPathW(str(f)) for f in files) if i]
            try:
                if folder_id and items:
                    children = (ctypes.c_void_p * len(items))(*[shell32.ILFindLastID(i) for i in items])
                    if shell32.SHOpenFolderAndSelectItems(folder_id, len(items), children, 0) == 0:
                        return
            finally:
                for pidl in [folder_id, *items]:
                    if pidl:
                        ole32.CoTaskMemFree(pidl)
        except (OSError, AttributeError):
            pass
        os.startfile(folder)
    else:
        webbrowser.open(folder.as_uri())


# ---------------------------------------------------------------- Send to shortcut

def sendto_dir() -> Path:
    return Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "SendTo"


def install_sendto(folder: Path | None = None) -> Path:
    """Add an 'Instagram carousel (Octane)' entry to Explorer's Send to menu (opens the window)."""
    folder = Path(folder) if folder else sendto_dir()
    if not folder.is_dir():
        raise OSError(f"Send to folder not found: {folder}")
    link = folder / SENDTO_NAME
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    if not pythonw.exists():
        pythonw = Path(sys.executable)
    icon = TOOL_DIR.parents[1] / "assets" / "octane.ico"
    env = dict(os.environ, OCT_LNK=str(link), OCT_TARGET=str(pythonw),
               OCT_ARGS=f'"{TOOL_DIR / "instagram_carousel.py"}"', OCT_DIR=str(TOOL_DIR),
               OCT_ICON=str(icon) if icon.exists() else f"{pythonw},0")
    script = ("$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:OCT_LNK); "
              "$s.TargetPath = $env:OCT_TARGET; $s.Arguments = $env:OCT_ARGS; $s.WorkingDirectory = $env:OCT_DIR; "
              "$s.IconLocation = $env:OCT_ICON; $s.Description = 'Make an Instagram carousel from photos'; $s.Save()")
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], env=env, check=True,
                   capture_output=True, timeout=60, creationflags=_NO_WINDOW)
    if not link.exists():
        raise OSError("the Send to shortcut wasn't created")
    return link


def uninstall_sendto(folder: Path | None = None) -> bool:
    link = (Path(folder) if folder else sendto_dir()) / SENDTO_NAME
    if link.exists():
        link.unlink()
        return True
    return False
