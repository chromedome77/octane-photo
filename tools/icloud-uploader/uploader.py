"""Core of the iCloud uploader: find photos, find iCloud's folder, copy, check, log.

Nothing here talks to Apple. Path 1 copies files into the folder that Apple's own iCloud for Windows app watches, and
that app uploads them with the account the user signed in to. Path 2 opens icloud.com/photos and the files in
Explorer so the user can sign in and drag them in. No Apple ID, password or code is asked for, stored or typed, and
no unofficial iCloud API is used. Source files are only read.
"""
from __future__ import annotations

import csv
import ctypes
import datetime as dt
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
import webbrowser
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path

ICLOUD_PHOTOS_URL = "https://www.icloud.com/photos/"
STORE_APP_URL = "ms-windows-store://pdp/?ProductId=9PKTQ5699M62"  # iCloud for Windows in the Microsoft Store
STORE_WEB_URL = "https://apps.microsoft.com/detail/9PKTQ5699M62"
ADP_URL = "https://support.apple.com/108756"  # Apple: how to turn on Advanced Data Protection

KINDS = {".heic": "HEIF", ".heif": "HEIF", ".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
SKIP_SILENTLY = {"desktop.ini", "thumbs.db", ".ds_store"}
TOOL_DIR = Path(__file__).resolve().parent
SENDTO_NAME = "iCloud Photos (Octane uploader).lnk"
METHOD_APP, METHOD_WEB = "iCloud for Windows", "iCloud website"
WAITING = ("copied", "uploading")  # copied, iCloud hasn't confirmed yet

NOT_FOUND = ("iCloud for Windows' iCloud Photos folder wasn't found on this PC. Install iCloud for Windows from the "
             "Microsoft Store, sign in to it yourself and turn on Photos, then try again (or choose the folder).")

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class Refused(Exception):
    """Copying was refused because there is no upload folder."""


@dataclass
class Photo:
    path: Path
    kind: str
    size: int
    status: str = "ready"  # ready, copied, uploading, uploaded, picked up, already there, failed
    dest: Path | None = None
    sha256: str = ""
    note: str = ""


@dataclass
class Target:
    path: Path
    how: str
    cloud: bool = False  # inside a Windows Cloud Files sync root, so each file's sync state can be read


# ---------------------------------------------------------------- settings and log

def data_dir() -> Path:
    """Settings, log and staging copies live here. OCTANE_ICLOUD_HOME overrides it (tests)."""
    base = os.environ.get("OCTANE_ICLOUD_HOME") or os.path.join(
        os.environ.get("LOCALAPPDATA") or str(Path.home()), "Octane iCloud Uploader")
    path = Path(base)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_settings() -> dict:
    try:
        return json.loads((data_dir() / "settings.json").read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(settings: dict) -> None:
    (data_dir() / "settings.json").write_text(json.dumps(settings, indent=2), "utf-8")


LOG_FIELDS = ["time", "method", "status", "file", "bytes", "sha256", "destination", "note"]


def log_path() -> Path:
    return data_dir() / "upload-log.csv"


def log_event(method: str, photo: Photo, status: str | None = None, note: str | None = None) -> bool:
    """Append one row to the CSV log. False if the log couldn't be written (open in Excel, for example)."""
    path = log_path()
    new = not path.exists()
    row = [dt.datetime.now().astimezone().isoformat(timespec="seconds"), method, status or photo.status,
           str(photo.path), photo.size, photo.sha256, str(photo.dest or ""), photo.note if note is None else note]
    try:
        with open(path, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(LOG_FIELDS)
            writer.writerow(row)
        return True
    except OSError:
        return False


def read_log(limit: int = 20) -> list[dict]:
    try:
        with open(log_path(), newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    except OSError:
        return []
    return rows[-limit:] if limit else rows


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


def collect(paths, recursive: bool = False) -> tuple[list[Photo], list[str]]:
    """Photos iCloud takes (HEIC/HEIF, JPEG, PNG) from files, folders and wildcards, plus warnings for the rest."""
    photos: list[Photo] = []
    warnings: list[str] = []
    seen: set[str] = set()

    def add_file(path: Path) -> None:
        path = path.resolve()
        key = os.path.normcase(str(path))
        if key in seen:
            return
        seen.add(key)
        kind = KINDS.get(path.suffix.lower())
        if kind is None:
            warnings.append(f"Skipped {path.name}: iCloud upload here takes HEIC/HEIF, JPEG and PNG only")
            return
        try:
            size = path.stat().st_size
            actual = sniff(path)
        except OSError as e:
            warnings.append(f"Skipped {path.name}: can't read it ({e.strerror or e})")
            return
        if actual != kind:
            what = f"{actual} data" if actual else "not a HEIC, JPEG or PNG image"
            warnings.append(f"Skipped {path.name}: the name says {kind} but the file is {what}")
            return
        photos.append(Photo(path, kind, size))

    def add_folder(folder: Path) -> None:
        subfolders = 0
        children = folder.rglob("*") if recursive else folder.iterdir()
        for child in sorted(children, key=lambda p: (str(p.parent).lower(), p.name.lower())):
            if child.is_dir():
                subfolders += not recursive
            elif child.name.lower() not in SKIP_SILENTLY:
                add_file(child)
        if subfolders:
            warnings.append(f"{folder.name}: {subfolders} subfolder(s) not included; add them separately")

    for raw in paths:
        raw = str(raw)
        matches = glob.glob(raw) if any(c in raw for c in "*?[") else [raw]
        if not matches:
            warnings.append(f"Nothing matches {raw}")
        for match in matches:
            path = Path(match)
            if path.is_dir():
                add_folder(path)
            elif path.is_file():
                add_file(path)
            else:
                warnings.append(f"Not found: {match}")
    return photos, warnings


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------- finding iCloud for Windows' folder

def _reg_subkeys(key):
    import winreg
    i = 0
    while True:
        try:
            yield winreg.EnumKey(key, i)
        except OSError:
            return
        i += 1


def _reg_value(key, name: str):
    import winreg
    try:
        return winreg.QueryValueEx(key, name)[0]
    except OSError:
        return None


def _registered_folders() -> list[Path]:
    """Folders iCloud for Windows registered with Explorer: Cloud Files sync roots and navigation-pane entries."""
    try:
        import winreg
    except ImportError:
        return []
    found: list[Path] = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"SOFTWARE\Microsoft\Windows\CurrentVersion\Explorer\SyncRootManager") as roots:
            for name in list(_reg_subkeys(roots)):
                with winreg.OpenKey(roots, name) as root:
                    label = f"{name} {_reg_value(root, 'DisplayNameResource') or ''}".lower()
                    if "icloud" not in label or "photo" not in label:
                        continue
                    try:
                        with winreg.OpenKey(root, "UserSyncRoots") as users:
                            i = 0
                            while True:
                                try:
                                    _, value, _ = winreg.EnumValue(users, i)
                                except OSError:
                                    break
                                if isinstance(value, str):
                                    found.append(Path(os.path.expandvars(value)))
                                i += 1
                    except OSError:
                        pass
    except OSError:
        pass
    hkcu = winreg.HKEY_CURRENT_USER
    try:
        with winreg.OpenKey(hkcu, r"Software\Microsoft\Windows\CurrentVersion\Explorer\Desktop\NameSpace") as ns:
            for clsid in list(_reg_subkeys(ns)):
                try:
                    with winreg.OpenKey(ns, clsid) as entry, \
                            winreg.OpenKey(hkcu, rf"Software\Classes\CLSID\{clsid}") as cls:
                        label = f"{_reg_value(entry, '') or ''} {_reg_value(cls, '') or ''}".lower()
                        if "icloud" not in label or "photo" not in label:
                            continue
                        with winreg.OpenKey(cls, r"Instance\InitPropertyBag") as bag:
                            target = _reg_value(bag, "TargetFolderPath")
                        if target:
                            found.append(Path(os.path.expandvars(target)))
                except OSError:
                    continue
    except OSError:
        pass
    return found


def default_picture_dirs() -> list[Path]:
    dirs: list[Path] = []
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as k:
            dirs.append(Path(os.path.expandvars(winreg.QueryValueEx(k, "My Pictures")[0])))
    except (ImportError, OSError):
        pass
    dirs.append(Path.home() / "Pictures")
    unique: dict[str, Path] = {}
    for d in dirs:
        unique.setdefault(os.path.normcase(str(d)), d)
    return list(unique.values())


def detect(picture_dirs: list[Path] | None = None, registry: bool = True) -> list[Target]:
    """Candidate upload folders, best first. iCloud for Windows 7 uploads from 'iCloud Photos\\Uploads'; later
    versions upload whatever is dropped on 'iCloud Photos' itself (Explorer's navigation pane or Pictures)."""
    targets: list[Target] = []
    seen: set[str] = set()

    def add(path: Path, how: str) -> None:
        if (path / "Uploads").is_dir():
            path, how = path / "Uploads", how + ", Uploads folder (iCloud for Windows 7)"
        key = os.path.normcase(str(path))
        if key in seen or not path.is_dir():
            return
        seen.add(key)
        targets.append(Target(path, how, in_sync_root(path)))

    if registry:
        for path in _registered_folders():
            add(path, "registered in Explorer by iCloud for Windows")
    for pictures in default_picture_dirs() if picture_dirs is None else picture_dirs:
        add(Path(pictures) / "iCloud Photos", "iCloud Photos in your Pictures folder")
    return targets


def current_target(settings: dict | None = None) -> tuple[Target | None, str]:
    """The folder to copy into (the user's choice, else the best detected one), or None and the reason."""
    settings = load_settings() if settings is None else settings
    chosen = settings.get("upload_folder")
    if chosen:
        path = Path(chosen)
        if path.is_dir():
            return Target(path, "chosen by you", in_sync_root(path)), ""
        return None, f"The upload folder you chose is missing: {path}"
    found = detect()
    return (found[0], "") if found else (None, NOT_FOUND)


def looks_like_icloud(path: Path) -> bool:
    return "icloud" in str(path).lower()


# ---------------------------------------------------------------- Windows Cloud Files state (read-only)

def _cldapi():
    if sys.platform != "win32":
        return None
    try:
        return ctypes.WinDLL("cldapi")
    except OSError:
        return None


def in_sync_root(path: Path) -> bool:
    """True when path is inside a Windows Cloud Files sync root (how iCloud for Windows and OneDrive sync)."""
    cld = _cldapi()
    if cld is None:
        return False
    fn = cld.CfGetSyncRootInfoByPath
    fn.argtypes = [wintypes.LPCWSTR, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    fn.restype = ctypes.c_long
    info, returned = ctypes.c_longlong(), wintypes.DWORD()  # CF_SYNC_ROOT_BASIC_INFO
    return fn(str(path), 0, ctypes.byref(info), ctypes.sizeof(info), ctypes.byref(returned)) == 0


def cloud_sync_state(path: Path) -> str | None:
    """'in sync' or 'syncing' for a Cloud Files placeholder; None for an ordinary file. Reads attributes only, so
    it never downloads the file."""
    cld = _cldapi()
    if cld is None:
        return None
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    # FILE_READ_ATTRIBUTES, share all, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT
    handle = k32.CreateFileW(str(path), 0x80, 7, None, 3, 0x02000000 | 0x00200000, None)
    if not handle or handle == ctypes.c_void_p(-1).value:
        return None
    try:
        fn = cld.CfGetPlaceholderInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
        fn.restype = ctypes.c_long
        buf, returned = ctypes.create_string_buffer(4096 + 64), wintypes.DWORD()  # CF_PLACEHOLDER_BASIC_INFO
        if fn(handle, 0, buf, len(buf), ctypes.byref(returned)) != 0:
            return None
        return "in sync" if int.from_bytes(buf.raw[4:8], "little") == 1 else "syncing"  # InSyncState
    finally:
        k32.CloseHandle(handle)


def icloud_running() -> bool | None:
    """Whether any iCloud for Windows process is running (None if that can't be told)."""
    try:
        out = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True, errors="replace",
                             timeout=15, creationflags=_NO_WINDOW).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    names = [line.split(",")[0].strip('"').lower() for line in out.splitlines() if line.strip()]
    return any(n.startswith(("icloud", "applephotostreams")) for n in names)


# ---------------------------------------------------------------- path 1: iCloud for Windows

def send(photos: list[Photo], target: Target | None, progress=None) -> None:
    """Copy photos into the iCloud for Windows folder. Each copy is made and checked in a staging folder first, then
    moved in whole, so iCloud never sees a half-written file. Nothing in the folder is overwritten."""
    if target is None or not target.path.is_dir():
        raise Refused(NOT_FOUND if target is None else f"The upload folder is missing: {target.path}")
    staging = data_dir() / "staging"
    staging.mkdir(exist_ok=True)
    for photo in photos:
        if photo.status not in ("ready", "failed"):
            continue
        if progress:
            progress(photo, "copying")
        try:
            _send_one(photo, target, staging)
        except OSError as e:
            photo.status, photo.note = "failed", e.strerror or str(e)
        if not log_event(METHOD_APP, photo):
            photo.note = (photo.note + "; " if photo.note else "") + "not logged (log file in use)"
        if progress:
            progress(photo, photo.status)


def _send_one(photo: Photo, target: Target, staging: Path) -> None:
    photo.sha256 = sha256_of(photo.path)
    dest, n = target.path / photo.path.name, 2
    while dest.exists():
        if _same_file(dest, photo):
            photo.status, photo.dest, photo.note = "already there", dest, "an identical file is already in the folder"
            return
        dest, n = target.path / f"{photo.path.stem} ({n}){photo.path.suffix}", n + 1
    staged = staging / f"{uuid.uuid4().hex}{photo.path.suffix.lower()}"
    try:
        shutil.copy2(photo.path, staged)
        if sha256_of(staged) != photo.sha256:
            raise OSError("the copy didn't match the original")
        try:
            os.rename(staged, dest)  # same drive: appears in one step; never replaces an existing file
        except OSError as e:
            if getattr(e, "winerror", None) != 17:  # ERROR_NOT_SAME_DEVICE
                raise
            _copy_new(staged, dest, photo.sha256)
    finally:
        staged.unlink(missing_ok=True)
    photo.status, photo.dest = "copied", dest
    photo.note = "" if dest.name == photo.path.name else f"saved as {dest.name} (name was taken)"


def _same_file(dest: Path, photo: Photo) -> bool:
    try:
        if dest.stat().st_size != photo.size:
            return False
    except OSError:
        return False
    if cloud_sync_state(dest) is not None:  # reading a cloud placeholder could download it; name and size will do
        return True
    return sha256_of(dest) == photo.sha256


def _copy_new(src: Path, dest: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with open(src, "rb") as fi, open(dest, "xb") as fo:
        for chunk in iter(lambda: fi.read(1 << 20), b""):
            digest.update(chunk)
            fo.write(chunk)
    shutil.copystat(src, dest)
    if digest.hexdigest() != expected:
        dest.unlink()
        raise OSError("the copy didn't match the original")


def check(photos: list[Photo]) -> list[Photo]:
    """Look at copied photos again: still waiting, being uploaded, in sync with iCloud, or taken out of the folder.
    Logs and returns the ones that changed."""
    changed = []
    for photo in photos:
        if photo.status not in WAITING or photo.dest is None:
            continue
        if not os.path.lexists(photo.dest):
            status, note = "picked up", "no longer in the upload folder"
        else:
            state = cloud_sync_state(photo.dest)
            status, note = {"in sync": ("uploaded", "iCloud for Windows reports it in sync"),
                            "syncing": ("uploading", "iCloud for Windows is uploading it")}.get(state, ("copied", ""))
        if status != photo.status:
            photo.status, photo.note = status, note
            log_event(METHOD_APP, photo)
            changed.append(photo)
    return changed


# ---------------------------------------------------------------- path 2: iCloud website

def open_website(photos: list[Photo], max_folders: int = 10) -> list[Path]:
    """Show the photos' folders in Explorer (files selected) and open icloud.com/photos in the default browser.
    The user signs in and drags the files in; nothing is automated on the website."""
    folders: dict[Path, list[Path]] = {}
    for photo in photos:
        folders.setdefault(photo.path.parent, []).append(photo.path)
    opened = list(folders)[:max_folders]
    for folder in opened:
        show_in_explorer(folder, folders[folder])
    webbrowser.open(ICLOUD_PHOTOS_URL, new=2)
    for photo in photos:
        if photo.path.parent in opened:
            log_event(METHOD_WEB, photo, "shown for website", "sign in on icloud.com and drag the files in")
    return opened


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


def open_store() -> None:
    try:
        os.startfile(STORE_APP_URL)
    except OSError:
        webbrowser.open(STORE_WEB_URL)


# ---------------------------------------------------------------- Send to shortcut

def sendto_dir() -> Path:
    return Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "SendTo"


def install_sendto(folder: Path | None = None) -> Path:
    """Add an 'iCloud Photos (Octane uploader)' entry to Explorer's Send to menu (opens the window)."""
    folder = Path(folder) if folder else sendto_dir()
    if not folder.is_dir():
        raise OSError(f"Send to folder not found: {folder}")
    link = folder / SENDTO_NAME
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    if not pythonw.exists():
        pythonw = Path(sys.executable)
    icon = TOOL_DIR.parents[1] / "assets" / "octane.ico"
    env = dict(os.environ, OCT_LNK=str(link), OCT_TARGET=str(pythonw), OCT_ARGS=f'"{TOOL_DIR / "icloud_upload.py"}"',
               OCT_DIR=str(TOOL_DIR), OCT_ICON=str(icon) if icon.exists() else f"{pythonw},0")
    script = ("$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:OCT_LNK); "
              "$s.TargetPath = $env:OCT_TARGET; $s.Arguments = $env:OCT_ARGS; $s.WorkingDirectory = $env:OCT_DIR; "
              "$s.IconLocation = $env:OCT_ICON; $s.Description = 'Hand photos to iCloud for Windows or icloud.com'; "
              "$s.Save()")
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
