"""AI suggestions for how an edit will hold up on other people's screens (off by default).

Two providers answer the same prompt with slider values in a JSON schema; Octane shows them as suggestions and nothing
changes until the user applies one:
- local: a vision model in the user's Ollama (127.0.0.1:11434, /api/chat with a format schema). Stays on this PC.
- cloud: the user's own Codex CLI (`codex exec`, signed in with `codex login`), read-only and ephemeral. It sends a
  1024 px render to OpenAI, so it needs an explicit opt-in and is not recommended for private photos.
Both see the render of the current edit plus the measured risks from display_color.output_check.
"""
import base64
import json
import os
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

# The sliders the advisor may move: the global tone and colour controls a viewer's screen affects most.
KEYS = ('exposure', 'contrast', 'highlights', 'shadows', 'whites', 'blacks', 'vibrance', 'saturation', 'temperature', 'tint')
TIMEOUT = 240
OLLAMA = 'http://127.0.0.1:11434'
_local = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class AdvisorError(Exception):
    pass


def codex_path():
    found = shutil.which('codex')
    if found:
        return found
    local = Path(os.environ.get('LOCALAPPDATA', '')) / 'Programs' / 'OpenAI' / 'Codex' / 'bin' / 'codex.exe'
    return str(local) if local.is_file() else None


def _schema():
    item = {'type': 'object', 'additionalProperties': False, 'required': ['key', 'value', 'why'],
            'properties': {'key': {'type': 'string', 'enum': list(KEYS)}, 'value': {'type': 'number'},
                           'why': {'type': 'string'}}}
    return {'type': 'object', 'additionalProperties': False, 'required': ['summary', 'suggestions'],
            'properties': {'summary': {'type': 'string'}, 'suggestions': {'type': 'array', 'maxItems': 4, 'items': item}}}


def _prompt(recipe, report, ranges):
    current = {k: recipe.get(k, 0) for k in KEYS}
    limits = {k: list(ranges[k]) for k in KEYS if k in ranges}
    risks = '\n'.join('- ' + f['text'] for f in report.get('findings', [])) or '- none measured'
    return ('You help a photographer make an edit look as intended on other people\'s screens. The attached image is a '
            '1024 px sRGB render of the current edit. Priorities: iPhones, iPads and Macs first (colour-managed Display '
            'P3, often viewed at medium brightness or in daylight), then uncalibrated Windows laptops and cheap monitors '
            '(crushed shadows, oversaturated colour, cool white point).\n\n'
            'Measured risks:\n' + risks + '\n\n'
            'Current slider values: ' + json.dumps(current) + '\nAllowed ranges: ' + json.dumps(limits) + '\n\n'
            'Suggest at most 4 slider changes as absolute new values. Keep the photographer\'s look and intent; only '
            'correct what would break or read differently on other screens. If nothing needs changing, return an empty '
            'list and say why. Each "why" is one short sentence. Do not run commands or read files; reply only with '
            'JSON matching the schema.')


def _ollama(path, body=None, timeout=5):
    req = urllib.request.Request(OLLAMA + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={'Content-Type': 'application/json'})
    with _local.open(req, timeout=timeout) as r:
        return json.loads(r.read())


def local_models():
    """Vision-capable models in the local Ollama, largest first ([] when Ollama isn't running)."""
    try:
        tags = _ollama('/api/tags').get('models', [])
    except OSError:
        return []
    out = []
    for m in tags:
        try:
            if 'vision' in _ollama('/api/show', {'model': m['name']}).get('capabilities', []):
                out.append((m.get('size', 0), m['name']))
        except OSError:
            continue
    return [name for _, name in sorted(out, reverse=True)]


def providers():
    models = local_models()
    return {'local': {'available': bool(models), 'models': models},
            'cloud': {'available': bool(codex_path())}}


def _answer(answer, recipe, ranges):
    suggestions = []
    for s in answer.get('suggestions', [])[:4]:
        key, value = s.get('key'), s.get('value')
        if key not in KEYS or not isinstance(value, (int, float)) or key not in ranges:
            continue
        lo, hi = ranges[key]
        value = round(min(hi, max(lo, float(value))), 2 if key == 'exposure' else 0)
        if value != recipe.get(key, 0):
            suggestions.append({'key': key, 'value': value, 'current': recipe.get(key, 0), 'why': str(s.get('why', ''))[:240]})
    return {'summary': str(answer.get('summary', ''))[:600], 'suggestions': suggestions}


def suggest(image_path, recipe, report, ranges, provider='local', model=None):
    """Slider suggestions from the local Ollama model or (opt-in) the cloud Codex CLI.
    Returns {'summary', 'suggestions': [{key, value, current, why}], 'provider', 'model'}."""
    if provider == 'local':
        models = local_models()
        if not models:
            raise AdvisorError('No local vision model found. Start Ollama and pull one (for example gemma4), or use the cloud option.')
        model = model if model in models else models[0]
        body = {'model': model, 'stream': False, 'think': False, 'format': _schema(), 'options': {'temperature': 0.2},
                'messages': [{'role': 'user', 'content': _prompt(recipe, report, ranges),
                              'images': [base64.b64encode(Path(image_path).read_bytes()).decode()]}]}
        try:
            reply = _ollama('/api/chat', body, timeout=TIMEOUT)
            answer = json.loads(reply['message']['content'])
        except (OSError, KeyError, ValueError) as e:
            raise AdvisorError('The local model did not answer (%s).' % str(e)[:200])
        return {**_answer(answer, recipe, ranges), 'provider': 'local', 'model': model}
    if provider != 'cloud':
        raise AdvisorError('Unknown suggestion provider')
    codex = codex_path()
    if not codex:
        raise AdvisorError('The Codex CLI was not found. Install it and run "codex login", or leave cloud suggestions off.')
    with tempfile.TemporaryDirectory(prefix='octane-advice-') as temp:
        temp = Path(temp)
        image = temp / 'edit.jpg'
        shutil.copyfile(image_path, image)
        (temp / 'schema.json').write_text(json.dumps(_schema()), encoding='utf-8')
        out = temp / 'answer.json'
        cmd = [codex, 'exec', '--skip-git-repo-check', '--ephemeral', '-s', 'read-only', '--color', 'never',
               '-C', str(temp), '-i', str(image), '--output-schema', str(temp / 'schema.json'), '-o', str(out), '-']
        try:
            run = subprocess.run(cmd, input=_prompt(recipe, report, ranges), capture_output=True, text=True, encoding='utf-8',
                                 errors='replace', timeout=TIMEOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except subprocess.TimeoutExpired:
            raise AdvisorError('Codex did not answer within %d seconds.' % TIMEOUT)
        if run.returncode or not out.is_file():
            tail = (run.stderr or run.stdout or '').strip().splitlines()[-3:]
            hint = ' Run "codex login" in a terminal if you are signed out.' if 'login' in ' '.join(tail).lower() or 'auth' in ' '.join(tail).lower() else ''
            raise AdvisorError('Codex failed: ' + (' '.join(tail)[:300] or 'no answer') + hint)
        try:
            answer = json.loads(out.read_text(encoding='utf-8'))
        except ValueError:
            raise AdvisorError('Codex returned something other than the expected JSON.')
    return {**_answer(answer, recipe, ranges), 'provider': 'cloud', 'model': 'Codex (OpenAI)'}
