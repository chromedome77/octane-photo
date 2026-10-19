"""LUT library for the LUT and mood tool: .cube 3D LUTs imported into <library>/luts, applied by develop.wgsl.

A LUT is stored as the file the user imported (<id>.cube, id = the first 16 hex digits of its SHA-1, so importing the
same file twice gives the same LUT) plus an entry in index.json: name, size and the input it expects. Display LUTs
(the usual creative looks) take and give sRGB / Rec.709 display values and run after the curves; S-Log3 LUTs (film
emulations built for Sony footage) take scene light in S-Gamut3.Cine / S-Log3 and run in place of the view transform.
The recipe names the LUT (`lut`), its input (`lutSpace`) and its intensity (`lutAmount`).
"""
import hashlib
import json
import re
import threading
from pathlib import Path

import numpy as np

MAX_BYTES = 32 * 1024 * 1024
MAX_SIZE = 65            # LUT_3D_SIZE
ONE_D_GRID = 33          # 1D-only LUTs become a 33^3 table
SPACES = ('display', 'slog3')
ID_RE = re.compile(r'[0-9a-f]{16}')
SLOG3_WORDS = re.compile(r's[-_ ]?log[-_ ]?3|s[-_ ]?gamut[-_ ]?3', re.I)


class LutError(Exception):
    pass


def parse_cube(text):
    """.cube text (Adobe / Resolve) -> {'title', 'size', 'min', 'max', 'table': N^3 x 3 float32, red fastest}.
    A 1D LUT is turned into the equivalent 3D table."""
    title, size3, size1, lo, hi, rows = '', 0, 0, [0.0] * 3, [1.0] * 3, []
    for raw in text.splitlines():
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        head = line.split(None, 1)[0].upper()
        rest = line[len(head):].strip()
        try:
            if head == 'TITLE':
                title = rest.strip('"')[:120]
            elif head == 'LUT_3D_SIZE':
                size3 = int(rest)
            elif head == 'LUT_1D_SIZE':
                size1 = int(rest)
            elif head == 'DOMAIN_MIN':
                lo = [float(v) for v in rest.split()]
            elif head == 'DOMAIN_MAX':
                hi = [float(v) for v in rest.split()]
            elif head in ('LUT_3D_INPUT_RANGE', 'LUT_1D_INPUT_RANGE'):
                a, b = (float(v) for v in rest.split())
                lo, hi = [a] * 3, [b] * 3
            elif head[0].isdigit() or head[0] in '-+.':
                rows.append([float(v) for v in line.split()])
            else:
                raise LutError('Unknown .cube keyword: ' + head[:40])
        except ValueError:
            raise LutError('Unreadable line in the .cube file: ' + raw.strip()[:60])
    if len(lo) != 3 or len(hi) != 3 or any(not b > a for a, b in zip(lo, hi)):
        raise LutError('Invalid DOMAIN_MIN / DOMAIN_MAX')
    if size3 and size1:
        raise LutError('LUTs with a 1D shaper in front of the 3D table are not supported; export a plain 3D LUT.')
    if not size3 and not size1:
        raise LutError('Not a .cube LUT (no LUT_3D_SIZE)')
    data = np.array(rows, np.float32) if rows else np.zeros((0, 3), np.float32)
    if data.ndim != 2 or data.shape[1] != 3 or not np.isfinite(data).all():
        raise LutError('LUT entries must be three numbers per line')
    if size3:
        if not 2 <= size3 <= MAX_SIZE:
            raise LutError(f'LUT size {size3} is outside 2..{MAX_SIZE}')
        if len(data) != size3 ** 3:
            raise LutError(f'The LUT has {len(data)} entries; LUT_3D_SIZE {size3} needs {size3 ** 3}')
        table, n = data, size3
    else:
        if not 2 <= size1 <= 65536 or len(data) != size1:
            raise LutError('Invalid 1D LUT')
        n = ONE_D_GRID
        g = np.linspace(0.0, 1.0, n, dtype=np.float32)
        x = np.linspace(0.0, 1.0, size1, dtype=np.float32)
        r, gg, b = (np.interp(g, x, data[:, c]).astype(np.float32) for c in range(3))
        B, Gc, R = np.meshgrid(b, gg, r, indexing='ij')  # red fastest
        table = np.stack([R.ravel(), Gc.ravel(), B.ravel()], axis=1)
    return {'title': title, 'size': n, 'min': lo, 'max': hi, 'table': np.ascontiguousarray(table, np.float32)}


def guess_space(name, title):
    """S-Log3 LUTs say so in their name or title (Sony's own and most film emulations for Sony cameras)."""
    return 'slog3' if SLOG3_WORDS.search(name or '') or SLOG3_WORDS.search(title or '') else 'display'


class LutStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.cache = {}

    def _index(self):
        try:
            items = json.loads((self.root / 'index.json').read_text(encoding='utf-8'))
            return [x for x in items if isinstance(x, dict) and ID_RE.fullmatch(str(x.get('id', '')))]
        except (OSError, ValueError):
            return []

    def _save_index(self, items):
        temp = self.root / 'index.tmp'
        temp.write_text(json.dumps(items, ensure_ascii=False), encoding='utf-8')
        temp.replace(self.root / 'index.json')

    def all(self):
        with self.lock:
            return [x for x in self._index() if (self.root / (x['id'] + '.cube')).is_file()]

    def add(self, data, filename):
        """Import .cube bytes. Returns the entry (an existing one when the same file was imported before)."""
        if not data or len(data) > MAX_BYTES:
            raise LutError('A .cube LUT must be between 1 byte and 32 MB')
        try:
            text = data.decode('utf-8-sig')
        except UnicodeDecodeError:
            raise LutError('The .cube file is not text')
        lut = parse_cube(text)
        ident = hashlib.sha1(data).hexdigest()[:16]
        stem = re.sub(r'\.cube$', '', Path(str(filename or '')).name, flags=re.I).strip()
        name = (lut['title'] or stem or 'LUT')[:80]
        entry = {'id': ident, 'name': name, 'size': lut['size'], 'space': guess_space(stem, lut['title'])}
        with self.lock:
            items = [x for x in self._index() if x['id'] != ident]
            old = next((x for x in self._index() if x['id'] == ident), None)
            (self.root / (ident + '.cube')).write_bytes(data)
            entry = old or entry
            self._save_index(items + [entry])
            self.cache[ident] = lut
        return entry

    def delete(self, ident):
        if not ID_RE.fullmatch(str(ident)):
            raise LutError('Invalid LUT')
        with self.lock:
            items = self._index()
            if not any(x['id'] == ident for x in items):
                raise LutError('LUT not found')
            self._save_index([x for x in items if x['id'] != ident])
            (self.root / (ident + '.cube')).unlink(missing_ok=True)
            self.cache.pop(ident, None)

    def read(self, ident):
        """The parsed LUT, or None when there is no such LUT (a recipe whose LUT was removed renders without it)."""
        if not ident or not ID_RE.fullmatch(str(ident)):
            return None
        with self.lock:
            if ident not in self.cache:
                path = self.root / (ident + '.cube')
                if not path.is_file():
                    return None
                try:
                    self.cache[ident] = parse_cube(path.read_bytes().decode('utf-8-sig'))
                except (LutError, OSError, UnicodeDecodeError):
                    return None
            return self.cache[ident]


STORE = None


def open_store(root):
    global STORE
    STORE = LutStore(root)
    return STORE


def lut_for(recipe):
    """The recipe's LUT for GPU.develop, or None."""
    return STORE.read(recipe.get('lut')) if STORE is not None and recipe.get('lut') else None
