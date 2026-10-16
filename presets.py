"""User presets (Lightroom-style): named sets of recipe values saved from a photo and applied to others.

A preset stores only the groups the user ticked when saving (for example Basic tone and Color grading), so applying
it changes those settings and leaves everything else on the target photo alone. Crop/transform and lens corrections
are off by default, like Lightroom. Presets are JSON files in <library>/presets, so they travel with the library.
Keys the editor adds later and no group names land in 'Other tools', so a preset never silently drops a setting.
"""
import json
import re
import threading
import time
import uuid
from pathlib import Path

# (id, label, ticked by default, recipe keys)
GROUPS = (
    ('basic', 'Basic tone', True, ('exposure', 'contrast', 'highlights', 'shadows', 'whites', 'blacks')),
    ('color', 'White balance & color', True, ('temperature', 'tint', 'vibrance', 'saturation', 'hue')),
    ('presence', 'Presence', True, ('texture', 'clarity', 'dehaze', 'midDetail', 'colorBoost')),
    ('curves', 'Curves', True, ('curve', 'curveR', 'curveG', 'curveB', 'curveL', 'pcHighlights', 'pcLights', 'pcDarks',
                                'pcShadows', 'pcSplit1', 'pcSplit2', 'pcSplit3')),
    ('coloreditor', 'Color editor & skin', True, ('colorBands', 'rangeHue', 'rangeWidth', 'rangeFalloff', 'rangeHueShift',
                                                  'rangeSat', 'rangeLight', 'skinHue', 'skinWidth', 'skinHueU', 'skinSatU', 'skinLightU')),
    ('grading', 'Color grading & primaries', True, ('shadowHue', 'shadowColor', 'midHue', 'midColor', 'highlightHue',
                                                    'highlightColor', 'shadowLum', 'midLum', 'highlightLum', 'globalHue',
                                                    'globalColor', 'gradeBalance', 'gradeBlend', 'lift', 'gamma', 'gain',
                                                    'rContrast', 'rPivot')),
    ('bw', 'Black & white', True, ('bwMix',)),
    ('detail', 'Detail & noise', True, ('sharpness', 'sharpRadius', 'sharpDetail', 'sharpMasking', 'noise', 'noiseMode',
                                         'nrDetail', 'nrContrast', 'colorNR', 'colorNRDetail', 'colorNRSmooth')),
    ('effects', 'Effects (vignette, grain, frame)', True, ('vigAmount', 'vigMidpoint', 'vigRoundness', 'vigFeather',
                                                           'vigHighlights', 'grainAmount', 'grainSize', 'grainRough', 'frame')),
    ('calibration', 'Calibration', True, ('calShadowTint', 'calRedHue', 'calRedSat', 'calGreenHue', 'calGreenSat',
                                          'calBlueHue', 'calBlueSat')),
    ('raw', 'RAW decode & camera profile', True, ('view', 'whitePoint', 'hlRecon', 'cameraProfile')),
    ('lens', 'Lens corrections', False, ('lensCorrection', 'distortion', 'caRed', 'caBlue', 'fringePurple', 'fringeGreen',
                                         'lensVignette', 'lensVigMid')),
    ('geometry', 'Crop & transform', False, ('crop', 'rotation', 'tfVertical', 'tfHorizontal', 'tfAspect', 'tfScale',
                                             'tfOffsetX', 'tfOffsetY')),
)
INTERNAL = {'stash'}   # editor bookkeeping, never part of a preset
ID_RE = re.compile(r'[a-f0-9]{32}')


class PresetError(Exception):
    pass


def groups(recipe_keys):
    """Group definitions for the recipe keys the editor has now, plus 'Other tools' for keys no group names."""
    known = set(recipe_keys) - INTERNAL
    out, named = [], set()
    for gid, label, on, keys in GROUPS:
        present = [k for k in keys if k in known]
        named.update(keys)
        if present:
            out.append({'id': gid, 'label': label, 'default': on, 'keys': present})
    other = sorted(known - named)
    if other:
        out.append({'id': 'other', 'label': 'Other tools', 'default': True, 'keys': other})
    return out


def valid_name(name):
    return isinstance(name, str) and 1 <= len(name.strip()) <= 60 and all(ch.isprintable() for ch in name)


class PresetStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def _path(self, ident):
        if not isinstance(ident, str) or not ID_RE.fullmatch(ident):
            raise PresetError('Invalid preset ID')
        return self.root / (ident + '.json')

    def _write(self, preset):
        path = self._path(preset['id'])
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(preset, ensure_ascii=False), encoding='utf-8')
        tmp.replace(path)

    def get(self, ident):
        try:
            return json.loads(self._path(ident).read_text(encoding='utf-8'))
        except FileNotFoundError:
            return None

    def all(self):
        out = []
        for path in self.root.glob('*.json'):
            if ID_RE.fullmatch(path.stem):
                try:
                    out.append(json.loads(path.read_text(encoding='utf-8')))
                except ValueError:
                    continue
        return sorted(out, key=lambda p: (p['name'].lower(), p['created']))

    def save(self, name, group_ids, recipe, recipe_keys, camera=None, ident=None):
        """Store the ticked groups of an already validated recipe. ident updates an existing preset in place."""
        if not valid_name(name):
            raise PresetError('Preset names are 1 to 60 printable characters.')
        defs = {g['id']: g for g in groups(recipe_keys)}
        chosen = [g for g in group_ids if g in defs] if isinstance(group_ids, list) else []
        if not chosen:
            raise PresetError('Choose at least one group of settings for the preset.')
        values = {k: recipe[k] for g in chosen for k in defs[g]['keys'] if k in recipe}
        with self.lock:
            now = time.time()
            old = self.get(ident) if ident else None
            if ident and not old:
                raise PresetError('Preset not found')
            preset = {'id': old['id'] if old else uuid.uuid4().hex, 'name': name.strip(), 'groups': chosen,
                      'values': values, 'created': old['created'] if old else now, 'modified': now}
            # A custom camera profile only fits photos from the body it was made for; remember which.
            if values.get('cameraProfile') not in (None, 'auto', 'standard'):
                preset['camera'] = camera
            self._write(preset)
            return preset

    def rename(self, ident, name):
        if not valid_name(name):
            raise PresetError('Preset names are 1 to 60 printable characters.')
        with self.lock:
            preset = self.get(ident)
            if not preset:
                raise PresetError('Preset not found')
            preset['name'], preset['modified'] = name.strip(), time.time()
            self._write(preset)
            return preset

    def delete(self, ident):
        with self.lock:
            preset = self.get(ident)
            if not preset:
                raise PresetError('Preset not found')
            self._path(ident).unlink()
            return preset


STORE = None


def open_store(root):
    global STORE
    STORE = PresetStore(root)
    return STORE
