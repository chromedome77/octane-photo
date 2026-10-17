"""Render slides.html to 01.png ... NN.png (1080 x 1350, Instagram 4:5) with headless Edge.

Each slide is drawn at 2x and scaled down with Lanczos, so text and screenshots stay sharp.
Usage: .venv\\Scripts\\python infographic\\render.py   (run infographic\\prep.py first for the screenshots)
"""
import base64
import io
import json
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import websocket
from PIL import Image

HERE = Path(__file__).parent
EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
W, H, SCALE = 1080, 1350, 2
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


class Tab:
    def __init__(self, port):
        for _ in range(50):
            try:
                tabs = json.loads(OPENER.open(f'http://127.0.0.1:{port}/json', timeout=2).read())
                page = next(t for t in tabs if t['type'] == 'page' and t['url'].startswith('file:'))
                break
            except Exception:
                time.sleep(0.2)
        else:
            raise RuntimeError('Edge did not open slides.html')
        self.ws = websocket.create_connection(page['webSocketDebuggerUrl'], timeout=60, suppress_origin=True)
        self.n = 0

    def call(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({'id': self.n, 'method': method, 'params': params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get('id') == self.n:
                if 'error' in msg:
                    raise RuntimeError(f'{method}: {msg["error"]}')
                return msg['result']

    def js(self, expr):
        result = self.call('Runtime.evaluate', expression=expr, returnByValue=True, awaitPromise=True)
        if 'exceptionDetails' in result:
            raise RuntimeError(json.dumps(result['exceptionDetails'])[:500])
        return result['result'].get('value')


def main():
    profile = Path(tempfile.mkdtemp(prefix='octane-slides-'))
    port = free_port()
    edge = subprocess.Popen([str(EDGE), '--headless=new', f'--remote-debugging-port={port}', f'--user-data-dir={profile}',
                             '--hide-scrollbars', '--no-first-run', '--no-default-browser-check',
                             f'--window-size={W},{H}', (HERE / 'slides.html').as_uri()])
    try:
        tab = Tab(port)
        tab.call('Page.bringToFront')
        tab.call('Emulation.setDeviceMetricsOverride', width=W, height=H, deviceScaleFactor=SCALE, mobile=False)
        tab.js("new Promise(r => document.readyState === 'complete' ? r() : addEventListener('load', r))")
        tab.js('document.fonts.ready.then(() => true)')
        count = tab.js("document.querySelectorAll('.slide').length")
        for n in range(1, count + 1):
            tab.js(f'show({n})')
            # the footer must sit inside the slide; anything above it that overflows pushes it out
            room = tab.js("(() => { const s = document.querySelector('.slide.show'); const f = s.querySelector('.foot');"
                          " return Math.round(s.getBoundingClientRect().bottom - f.getBoundingClientRect().bottom) })()")
            # a headless tab behind Edge's sync dialog gets no animation frames, so settle on a timer instead
            tab.call('Page.bringToFront')
            tab.js('new Promise(r => setTimeout(r, 150))')
            shot = tab.call('Page.captureScreenshot', format='png',
                            clip=dict(x=0, y=0, width=W, height=H, scale=1))['data']
            image = Image.open(io.BytesIO(base64.b64decode(shot))).convert('RGB')
            image = image.resize((W, H), Image.LANCZOS)
            out = HERE / f'{n:02d}.png'
            image.save(out, optimize=True)
            print(f'{out.name}  footer {room}px above the bottom edge' + ('  << OVERFLOW' if room < 30 else ''))
    finally:
        close(port)
        edge.terminate()
        time.sleep(1)
        shutil.rmtree(profile, ignore_errors=True)


def close(port):
    """msedge.exe hands off to a browser process and returns, so close that browser over CDP, not via Popen."""
    try:
        url = json.loads(OPENER.open(f'http://127.0.0.1:{port}/json/version', timeout=5).read())['webSocketDebuggerUrl']
        ws = websocket.create_connection(url, timeout=10, suppress_origin=True)
        ws.send(json.dumps({'id': 1, 'method': 'Browser.close'}))
        for _ in range(50):
            time.sleep(0.2)
            OPENER.open(f'http://127.0.0.1:{port}/json/version', timeout=1)
    except Exception:
        pass   # the endpoint is gone: the browser has exited


if __name__ == '__main__':
    main()
