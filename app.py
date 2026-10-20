"""Octane for Windows: native desktop shell.

Hosts the HTML editor in a WebView2 window (Edge/Chromium) and runs the local photo service in-process.
The editor's live preview runs develop.wgsl in WebGPU on the RTX 5080; renders and exports run the same
shader through wgpu-native. Everything stays on this PC; the server only listens on 127.0.0.1.
"""
import argparse
import ctypes
import os
import threading
from pathlib import Path

APP_DATA = Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local')) / 'Octane'
APP_DATA.mkdir(parents=True, exist_ok=True)
# WebView2 must render on the RTX 5080 (never the Arc A380). pywebview sets its own AdditionalBrowserArguments,
# so its overscroll flag is repeated here.
os.environ.setdefault('WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS',
                      '--disable-features=ElasticOverscroll --force_high_performance_gpu')

import server  # noqa: E402  (imports engine -> gpu_engine)

RESOURCES = server.ROOT
TITLE = 'Octane'
BACKGROUND = '#17181b'
DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_SYSTEMBACKDROP_TYPE = 38
DWMSBT_MAINWINDOW = 2  # Mica


def warm_up_gpu():
    try:
        server.engine.GPU.warm_up()
    except Exception:
        pass  # reported in the editor's Performance panel via /api/gpu


def style_window(window):
    """Dark Mica title bar + taskbar/window icon (purely cosmetic)."""
    try:
        hwnd = ctypes.windll.user32.FindWindowW(None, window.title)
        if not hwnd:
            return
        dwm = ctypes.windll.dwmapi
        for attr, value in ((DWMWA_USE_IMMERSIVE_DARK_MODE, 1), (DWMWA_SYSTEMBACKDROP_TYPE, DWMSBT_MAINWINDOW)):
            v = ctypes.c_int(value)
            dwm.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(v), ctypes.sizeof(v))
        icon = RESOURCES / 'assets' / 'octane.ico'
        if icon.is_file():
            big = ctypes.windll.user32.LoadImageW(None, str(icon), 1, 32, 32, 0x10)
            small = ctypes.windll.user32.LoadImageW(None, str(icon), 1, 16, 16, 0x10)
            ctypes.windll.user32.SendMessageW(hwnd, 0x80, 1, big)    # WM_SETICON ICON_BIG
            ctypes.windll.user32.SendMessageW(hwnd, 0x80, 0, small)  # ICON_SMALL
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description='Octane photo editor for Windows')
    parser.add_argument('--data-dir', type=Path, default=server.DEFAULT_LIBRARY, help='photo library location')
    parser.add_argument('--browser', action='store_true', help='open in the default browser instead of a window')
    parser.add_argument('--debug', action='store_true', help='enable WebView2 developer tools')
    args = parser.parse_args()

    threading.Thread(target=warm_up_gpu, daemon=True).start()
    srv, url, lock = server.start_server(args.data_dir)
    if srv is not None:
        threading.Thread(target=srv.serve_forever, daemon=True).start()

    if args.browser:
        import webbrowser
        webbrowser.open(url)
        if srv is None:
            return
        print('Octane is running at ' + url + ' - press Ctrl-C to stop.')
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        server.shutdown(srv, lock)
        return

    import webview
    webview.settings['ALLOW_DOWNLOADS'] = True
    window = webview.create_window(TITLE, url, width=1600, height=1000, min_size=(1100, 720),
                                   background_color=BACKGROUND, text_select=False)

    def choose_folder(prompt):
        result = window.create_file_dialog(webview.FileDialog.FOLDER)
        return result[0] if result else None

    def choose_files(prompt):
        # Import photos…: the native dialog returns real paths, so each photo remembers its original location
        patterns = ';'.join('*' + e for e in sorted(server.RAW_EXT | server.IMAGE_EXT))
        result = window.create_file_dialog(webview.FileDialog.OPEN, allow_multiple=True,
                                           file_types=(f'Photos ({patterns})', 'All files (*.*)'))
        return list(result) if result else None

    def choose_save(filename, folder):
        # Export → Save As…: the Windows Save dialog (it asks before replacing a file)
        ext = os.path.splitext(filename)[1] or '.*'
        result = window.create_file_dialog(webview.FileDialog.SAVE, directory=folder, save_filename=filename,
                                           file_types=(f'{ext[1:].upper()} file (*{ext})', 'All files (*.*)'))
        return (result if isinstance(result, str) else result[0]) if result else None

    server.FOLDER_CHOOSER = choose_folder
    server.FILES_CHOOSER = choose_files
    server.SAVE_CHOOSER = choose_save
    window.events.shown += lambda: style_window(window)
    try:
        webview.start(debug=args.debug, private_mode=False, storage_path=str(APP_DATA / 'webview'))
    except Exception as error:
        # WebView2 runtime missing/blocked: fall back to the browser so the app is still usable.
        print('Could not start the app window (' + str(error) + '); opening in your browser instead.')
        import webbrowser
        webbrowser.open(url)
        if srv is not None:
            try:
                threading.Event().wait()
            except KeyboardInterrupt:
                pass
    finally:
        if srv is not None:
            server.shutdown(srv, lock)


if __name__ == '__main__':
    main()
