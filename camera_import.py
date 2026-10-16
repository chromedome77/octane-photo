"""Local mounted-camera discovery and verified, non-overwriting original copies."""
import hashlib
import os
import shutil
import uuid
from pathlib import Path

RAW_EXT = {'.arw', '.arq', '.sr2', '.srf', '.dng', '.nef', '.nrw', '.cr2', '.cr3', '.crw', '.raf', '.orf', '.rw2', '.pef', '.rwl', '.raw'}
JPEG_EXT = {'.jpg', '.jpeg', '.jpe'}


def inside(path, root):
    try:
        return os.path.normcase(os.path.commonpath((str(path.resolve()), str(root.resolve())))) == os.path.normcase(str(root.resolve()))
    except ValueError:  # different drives
        return False


def _drive_volumes():
    """Windows drive roots that are not network shares, labelled like Explorer: 'EOS_DIGITAL (E:)'."""
    import ctypes
    kernel32 = ctypes.windll.kernel32
    volumes = []
    mask = kernel32.GetLogicalDrives()
    for index in range(26):
        if not mask & (1 << index):
            continue
        letter = chr(ord('A') + index)
        root = f'{letter}:\\'
        if kernel32.GetDriveTypeW(root) in (0, 1, 4):  # unknown, no root, network
            continue
        label = ctypes.create_unicode_buffer(261)
        if not kernel32.GetVolumeInformationW(root, label, 261, None, None, None, None, 0):
            continue  # empty card reader slot
        volumes.append((Path(root), f'{label.value or "Removable Disk"} ({letter}:)'))
    return volumes


def mounted_sources(volumes_root=None):
    """Camera cards/volumes with a DCIM folder. `volumes_root` (a directory of volume folders) is for tests;
    by default every Windows drive letter is checked."""
    if volumes_root is None:
        candidates = _drive_volumes()
    else:
        if not volumes_root.is_dir():
            return []
        candidates = [(v, v.name) for v in sorted(volumes_root.iterdir(), key=lambda p: p.name.casefold())]
    sources = []
    for volume, name in candidates:
        try:
            if volume.is_symlink() or not volume.is_dir():
                continue
            dcim = volume / 'DCIM'
            if dcim.is_dir() and not dcim.is_symlink() and inside(dcim, volume):
                sources.append({'id': hashlib.sha256(str(dcim.resolve()).encode()).hexdigest(),
                                'name': name, 'root': dcim.resolve()})
        except OSError:
            continue
    return sources


def photos_in(source, limit=10000):
    root = source['root']
    photos = []
    for folder, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(folder) / d).is_symlink()]
        for name in sorted(files):
            path = Path(folder) / name
            ext = path.suffix.lower()
            if ext not in RAW_EXT | JPEG_EXT or path.is_symlink() or not path.is_file() or not inside(path, root):
                continue
            stat = path.stat()
            photos.append({'id': hashlib.sha256(str(path.resolve()).encode()).hexdigest(),
                           'name': name, 'relative': str(path.relative_to(root)),
                           'format': 'JPEG' if ext in JPEG_EXT else 'RAW',
                           'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'path': path})
            if len(photos) >= limit:
                return photos, True
    return photos, False


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def copy_original(source, destination, expected_hash):
    """Copy to the selected folder without overwriting a file already there."""
    destination = destination.resolve()
    if not destination.is_dir():
        raise ValueError('Choose an existing destination folder.')
    stem, suffix = source.stem, source.suffix
    for number in range(1, 10000):
        name = source.name if number == 1 else f'{stem} ({number}){suffix}'
        target = destination / name
        if target.exists():
            if not target.is_symlink() and target.is_file() and target.stat().st_size == source.stat().st_size and sha256_file(target) == expected_hash:
                return target
            continue
        try:
            with target.open('xb') as output, source.open('rb') as original:
                shutil.copyfileobj(original, output, 1024 * 1024)
                output.flush()
                os.fsync(output.fileno())
            if sha256_file(target) != expected_hash:
                raise OSError('Destination copy did not match the camera original.')
            return target
        except FileExistsError:
            continue
        except BaseException:
            target.unlink(missing_ok=True)
            raise
    raise OSError('Too many files with this name in the destination.')
