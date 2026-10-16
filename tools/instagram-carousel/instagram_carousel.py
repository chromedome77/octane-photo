"""Make an Instagram carousel from photos, then hand it to instagram.com or publish it with Instagram's API.
See README.md.

    pythonw instagram_carousel.py [photos or folders]          open the window (drop more photos on it)
    python instagram_carousel.py --make [photos] [--open]       make the slides without the window
    python instagram_carousel.py --make [photos] --publish --caption TEXT --yes
                                                                 make them and post them with the API
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import queue
import sys
import threading
import webbrowser
from ctypes import wintypes
from pathlib import Path

import carousel as cr
import instagram_api as api

FIT_LABELS = {"crop": "Fill (crop)", "white": "White border", "black": "Black border"}
MARGINS = {0.0: "None", 0.03: "3%", 0.06: "6%"}
PREVIEW_SOURCE_SIDE = 720
SETUP_HINT = "Instagram → API setup with Instagram login → Generate token"


# ---------------------------------------------------------------- command line

def main(argv=None) -> int:
    if sys.stdout is None:  # pythonw has no console
        sys.stdout = sys.stderr = open(os.devnull, "w")
    ap = argparse.ArgumentParser(prog="instagram_carousel", description="Make Instagram carousel slides (one shape, "
                                 "1080 px sRGB JPEGs) from HEIC/HEIF, JPEG or PNG photos, then open instagram.com, "
                                 "or post them with Instagram's official API (--publish). Nothing is uploaded "
                                 "unless you publish.")
    ap.add_argument("paths", nargs="*", help="photos or folders, in carousel order")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--make", action="store_true", help="make the slides without opening the window")
    mode.add_argument("--install-sendto", action="store_true", help="add this tool to Explorer's Send to menu")
    mode.add_argument("--uninstall-sendto", action="store_true", help="remove it from Send to again")
    mode.add_argument("--connect", action="store_true", help="paste an Instagram User access token (hidden while "
                      "you paste), check it and save it encrypted")
    mode.add_argument("--account", action="store_true", help="show the connected account and its publishing limit")
    mode.add_argument("--forget-token", action="store_true", help="delete the saved access token from this PC")
    mode.add_argument("--get-cloudflared", action="store_true", help="download Cloudflare's cloudflared.exe for "
                      "publishing (needs --yes)")
    ap.add_argument("--aspect", choices=list(cr.SHAPES), default="4:5", help="slide shape (default 4:5)")
    ap.add_argument("--fit", choices=list(cr.FITS), default="crop", help="fill and crop, or fit inside a border")
    ap.add_argument("--margin", type=float, default=0, metavar="PERCENT",
                    help="with a border: space around the photo, in percent of the slide width")
    ap.add_argument("--panorama", type=int, nargs="?", const=0, metavar="N",
                    help="split one wide photo into N seamless slides (no N: as many as its width fills)")
    ap.add_argument("--out", type=Path, help="save into this new or empty folder (default: a new dated folder in "
                    "Pictures\\Instagram carousels)")
    ap.add_argument("--open", action="store_true", help="with --make: open instagram.com and the slides afterwards")
    ap.add_argument("--publish", action="store_true", help="with --make: post the slides publicly with Instagram's "
                    "API, as the connected account (needs --yes)")
    ap.add_argument("--caption", default="", help="with --publish: the caption")
    ap.add_argument("--caption-file", type=Path, help="with --publish: read the caption from this UTF-8 text file")
    ap.add_argument("--yes", action="store_true", help="confirm posting publicly (or downloading cloudflared)")
    ap.add_argument("--sendto-dir", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.install_sendto:
        print(f"Added to Send to: {cr.install_sendto(args.sendto_dir)}")
        return 0
    if args.uninstall_sendto:
        print("Removed from Send to." if cr.uninstall_sendto(args.sendto_dir) else "It wasn't in Send to.")
        return 0
    if args.connect:
        return cli_connect()
    if args.account:
        return cli_account()
    if args.forget_token:
        return cli_forget()
    if args.get_cloudflared:
        return cli_get_cloudflared(args.yes)
    if args.publish and not args.make:
        ap.error("--publish goes with --make")
    if args.make:
        return cli_make(args)
    return run_window(args.paths)


def cli_make(args) -> int:
    photos, notes = cr.collect(args.paths)
    for note in notes:
        print(f"warning: {note}")
    if not photos:
        print("Nothing to make: give HEIC/HEIF, JPEG or PNG photos, or folders of them.")
        return 1
    settings = cr.Settings(args.aspect, args.fit, max(0.0, min(args.margin, 20)) / 100, args.panorama)
    account, caption = None, ""
    if args.publish:
        try:
            caption = args.caption_file.read_text("utf-8-sig") if args.caption_file else args.caption
        except (OSError, UnicodeDecodeError) as e:
            print(f"Can't read the caption file: {e}")
            return 1
        caption = caption.strip()
        account = api.load_account()
        problems = publish_blockers(account, settings, len(photos), caption)
        if problems:
            for problem in problems:
                print(f"Can't publish: {problem}.")
            print("Nothing was made or posted.")
            return 1
    try:
        result = cr.make(photos, settings, args.out, progress=print)
    except (OSError, ValueError) as e:
        print(f"Nothing was saved: {e}")
        return 1
    for note in result.notes:
        print(f"note: {note}")
    w, h = settings.size
    print(f"Made {len(result.files)} slide(s), {w} x {h} px, in {result.folder}")
    if args.publish:
        return cli_publish(account, result.files, settings, caption, args.yes)
    if args.open:
        cr.open_instagram(result.files)
        print(f"Opened {cr.INSTAGRAM_URL} and the slides in Explorer. Sign in, click Create, then drag the slides in.")
    return 0


def publish_blockers(account, settings: cr.Settings, photos: int, caption: str) -> list[str]:
    """What stops a carousel with these settings from being published with the API, before anything is made."""
    problems = []
    if account is None:
        problems.append("no Instagram account is connected; run --connect first")
    if settings.shape not in api.SHAPES:
        problems.append(f"Instagram's API takes shapes from 4:5 to 1.91:1, so use --aspect {', '.join(api.SHAPES)} "
                        f"({settings.shape} can only be posted on instagram.com)")
    count = photos if settings.panorama is None else settings.panorama or 0
    if count > api.MAX_SLIDES:
        problems.append(f"the API posts up to {api.MAX_SLIDES} slides, and this would make {count} (instagram.com "
                        f"takes up to {cr.MAX_SLIDES})")
    return problems + [p[0].lower() + p[1:] for p in api.caption_problems(caption)]


def post_summary(account: api.Account, files: list[Path], shape: str, caption: str, longest: int | None = None) -> str:
    """What a post will be: the account, the slides and the caption. Shown before every publish."""
    from PIL import Image
    with Image.open(files[0]) as im:
        w, h = im.size
    shown = caption
    if longest and len(caption) > longest:
        shown = f"{caption[:longest]}… ({len(caption) - longest:,} more characters)"
    what = f"{len(files)} slides" if len(files) > 1 else "1 photo (a single post, not a carousel)"
    return (f"Post publicly to Instagram as @{account.username}?\n\n"
            f"{what}, {shape} ({w} × {h} px), from {files[0].parent}\n"
            f"Caption: {('“' + shown + '”') if caption else '(none)'}\n\n"
            "Instagram downloads the slides from this PC through a temporary Cloudflare tunnel, at a random address "
            "that closes as soon as publishing ends. The post is public as soon as it's published.")


def fresh(account: api.Account, log=None) -> api.Account:
    """The account with its token refreshed if it's a day old or more (a failed refresh keeps the current one)."""
    if not api.needs_refresh(account):
        return account
    try:
        account = api.refresh_account(account)
        if log:
            log(f"Refreshed the access token: {account.describe()}")
    except (api.ApiError, OSError) as e:
        if log:
            log(f"Couldn't refresh the access token: {e}")
    return account


def cli_publish(account: api.Account, files: list[Path], settings: cr.Settings, caption: str, yes: bool) -> int:
    problems = api.slide_problems(files)
    if problems:
        for problem in problems:
            print(f"Can't publish: {problem}.")
        print("The slides were kept; nothing was posted.")
        return 1
    print()
    print(post_summary(account, files, settings.shape, caption))
    print()
    if not yes:
        print("Not posted. Run it again with --yes to post this publicly.")
        return 2
    if api.find_cloudflared() is None:
        print("Not posted: publishing needs Cloudflare's cloudflared.exe for the tunnel. Get it with "
              "--get-cloudflared --yes, then try again.")
        return 1
    log = api.Log(print, account.token)
    account = fresh(account, log)
    log.hidden.append(account.token)
    try:
        published = api.publish(account, files, caption, log=log)
    except api.ApiError as e:
        log(f"Not published: {e}")
        return 1
    print(f"Posted {published.slides} slide(s) as @{account.username}: {published.permalink or published.media_id}")
    return 0


def cli_connect() -> int:
    import getpass
    print("Paste the Instagram User access token you generated in the Meta App Dashboard "
          f"({SETUP_HINT}). It isn't shown while you paste.")
    try:
        token = getpass.getpass("Access token: ")
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled; nothing was saved.")
        return 1
    try:
        account = api.connect(token)
    except api.ApiError as e:
        print(f"Not connected: {e}")
        return 1
    try:
        answer = input(f"This token belongs to @{account.username} (Instagram account {account.user_id}). "
                       "Save it? [y/N] ")
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if answer.strip().lower() not in ("y", "yes"):
        print("Nothing was saved.")
        return 1
    path = api.save_account(account)
    print(f"Connected as @{account.username}. The token is saved encrypted for this Windows user in {path}.")
    return 0


def cli_account() -> int:
    account = api.load_account()
    if account is None:
        print("No Instagram account is connected. Run --connect to paste an access token.")
        return 1
    account = fresh(account, print)
    try:
        graph = api.Graph(account.token)
        user_id, username = graph.me()
        used, total = graph.publishing_limit(user_id)
    except api.ApiError as e:
        print(f"@{account.username}: {e}")
        return 1
    print(f"Connected as {account.describe()} (Instagram account {user_id})")
    if username != account.username:
        print(f"Instagram now calls it @{username}.")
    print(f"API posts in the last 24 hours: {used} of {total}")
    return 0


def cli_forget() -> int:
    account = api.load_account()
    if not api.forget_account():
        print("No token was saved.")
        return 0
    print(f"Deleted the saved token{f' for @{account.username}' if account else ''}. Instagram keeps a token valid "
          "until it expires; to revoke it now, remove the app in Instagram's settings under Apps and websites.")
    return 0


def cli_get_cloudflared(yes: bool) -> int:
    have = api.find_cloudflared()
    try:
        if have:
            print(f"Already there: {have}, signed by {api.verify_cloudflared(have)}")
            return 0
        release = api.cloudflared_release()
    except api.ApiError as e:
        print(e)
        return 1
    print(f"cloudflared {release.tag}: {api.CLOUDFLARED_ASSET}, {release.size:,} bytes "
          f"({release.size / 2**20:.1f} MB)\nfrom {release.url}\ninto {api.cloudflared_dir()}\n"
          "It is only run while publishing, and only if it's validly signed by Cloudflare, Inc.")
    if not yes:
        print("Not downloaded. Run it again with --yes to download it.")
        return 2
    try:
        path = api.download_cloudflared(release, progress=print)
    except api.ApiError as e:
        print(e)
        return 1
    print(f"Downloaded {path}: the size and SHA-256 match GitHub's, and it's signed by {api.CLOUDFLARED_SIGNER}")
    return 0


# ---------------------------------------------------------------- window

BG, BAR, PANEL, LINE, SEP = "#1c1c1c", "#1f1f1f", "#282828", "#151515", "#3a3a3a"
TEXT, DIM, FAINT, ACCENT, WARN = "#d4d4d4", "#9c9c9c", "#6f6f6f", "#e2453c", "#e0773a"
BOX, BOX_LINE, GOOD = "#1a1a1a", "#3c3c3c", "#7cc47f"


def settings_path() -> Path:
    """Remembered window choices (shape, fit, margin, output folder), in the tool's data folder."""
    return cr.data_dir() / "settings.json"


def run_window(paths) -> int:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    app = App()
    if paths:
        app.add_paths(paths)
    app.mainloop()
    return 0


class DropTarget:
    """Files dropped from Explorer, through WM_DROPFILES on the window's frame. The window procedure only queues
    the paths; the Tk loop picks them up, so no Tk call happens inside the hook."""

    def __init__(self, window):
        user32, self.shell32 = ctypes.WinDLL("user32"), ctypes.WinDLL("shell32")
        self.queue: list[list[str]] = []
        proc_type = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM,
                                       wintypes.LPARAM)
        user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        user32.SetWindowLongPtrW.restype = ctypes.c_void_p
        user32.CallWindowProcW.argtypes = [ctypes.c_void_p, wintypes.HWND, wintypes.UINT, wintypes.WPARAM,
                                           wintypes.LPARAM]
        user32.CallWindowProcW.restype = ctypes.c_ssize_t
        self.shell32.DragQueryFileW.argtypes = [ctypes.c_void_p, wintypes.UINT, wintypes.LPWSTR, wintypes.UINT]
        self.shell32.DragQueryFileW.restype = wintypes.UINT
        self.shell32.DragFinish.argtypes = [ctypes.c_void_p]
        self.shell32.DragAcceptFiles.argtypes = [wintypes.HWND, wintypes.BOOL]
        self.user32 = user32
        self.hwnd = int(window.wm_frame(), 16)
        self._proc = proc_type(self._wndproc)  # kept alive for as long as the window
        self.shell32.DragAcceptFiles(self.hwnd, True)
        self._old = user32.SetWindowLongPtrW(self.hwnd, -4, ctypes.cast(self._proc, ctypes.c_void_p))  # GWLP_WNDPROC

    def _wndproc(self, hwnd, msg, wparam, lparam):
        if msg == 0x0233:  # WM_DROPFILES
            try:
                paths = []
                for i in range(self.shell32.DragQueryFileW(wparam, 0xFFFFFFFF, None, 0)):
                    size = self.shell32.DragQueryFileW(wparam, i, None, 0) + 1
                    buf = ctypes.create_unicode_buffer(size)
                    self.shell32.DragQueryFileW(wparam, i, buf, size)
                    paths.append(buf.value)
                self.queue.append(paths)
            finally:
                self.shell32.DragFinish(wparam)
            return 0
        return self.user32.CallWindowProcW(self._old, hwnd, msg, wparam, lparam)


class App:
    def __init__(self):
        import tkinter as tk
        from tkinter import font as tkfont, ttk
        self.tk, self.ttk = tk, ttk
        self.root = root = tk.Tk()
        self.s = root.winfo_fpixels("1i") / 96
        root.title("Quick Windows 11 Instagram Carousel")
        root.configure(bg=BG)
        icon = cr.TOOL_DIR.parents[1] / "assets" / "octane.ico"
        if icon.exists():
            try:
                root.iconbitmap(default=str(icon))
            except tk.TclError:
                pass
        height = max(self.px(720), min(self.px(1000), root.winfo_screenheight() - self.px(80)))
        root.geometry(f"{self.px(880)}x{height}")
        root.minsize(self.px(720), min(self.px(780), height))
        families = set(tkfont.families(root))
        ui = next((f for f in ("Segoe UI Variable Text", "Segoe UI") if f in families), "TkDefaultFont")
        display = "Bahnschrift" if "Bahnschrift" in families else ui
        self.f_title, self.f_head = (display, 16), (display, 10, "bold")
        self.f_ui, self.f_small = (ui, 10), (ui, 9)

        self.photos: list[Path] = []
        self.sources: dict[Path, cr.Source] = {}  # small sRGB-ready copies for the preview
        self.failed: dict[Path, str] = {}
        self.rows: dict[Path, str] = {}
        self.events: queue.Queue = queue.Queue()
        self.load_queue: queue.Queue = queue.Queue()
        self.busy = False
        self.last_files: list[Path] = []
        self.made_key = self._making_key = None  # (photos, settings) of the slides in last_files
        self.account = api.load_account()  # the connected Instagram account, decrypted with DPAPI
        self.account_note = ""
        self.preview_images = []
        self._preview_job = None
        saved = self._load_saved()
        self.shape = tk.StringVar(value=saved.get("shape") if saved.get("shape") in cr.SHAPES else "4:5")
        self.fit = tk.StringVar(value=saved.get("fit") if saved.get("fit") in cr.FITS else "crop")
        self.margin = tk.StringVar(value=str(saved.get("margin") if saved.get("margin") in MARGINS else 0.0))
        self.panorama = tk.BooleanVar(value=False)
        self.slides_n = tk.StringVar(value="auto")
        self.out_base = Path(saved["out_base"]) if saved.get("out_base") else cr.default_base()
        self._style()
        self._build()
        for var in (self.shape, self.fit, self.margin, self.panorama, self.slides_n):
            var.trace_add("write", lambda *_: self._options_changed())
        self._options_changed()
        self._show_account()
        root.update_idletasks()
        self._dark_title(root)
        if self.account and api.needs_refresh(self.account):
            threading.Thread(target=self._refresh_worker, args=(self.account,), daemon=True).start()
        self.drop = None
        if sys.platform == "win32":
            try:
                self.drop = DropTarget(root)
            except (OSError, AttributeError, ValueError):
                self.say("Drag and drop isn't available; use Add photos… instead.", WARN)
        threading.Thread(target=self._loader, daemon=True).start()
        root.after(100, self._tick)

    def mainloop(self):
        self.root.mainloop()

    def px(self, n: float) -> int:
        return int(round(n * self.s))

    @staticmethod
    def _dark_title(window):
        try:  # dark title bar, like Octane (DWMWA_USE_IMMERSIVE_DARK_MODE)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(int(window.wm_frame(), 16), 20, ctypes.byref(ctypes.c_int(1)),
                                                       4)
        except (AttributeError, OSError, ValueError):
            pass

    # ---------------------------------------------------------------- remembered choices

    def _load_saved(self) -> dict:
        try:
            return json.loads(settings_path().read_text("utf-8"))
        except (OSError, ValueError):
            return {}

    def _save(self):
        data = {"shape": self.shape.get(), "fit": self.fit.get(), "margin": float(self.margin.get()),
                "out_base": str(self.out_base)}
        try:
            path = settings_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=2), "utf-8")
        except OSError:
            pass

    def settings(self) -> cr.Settings:
        n = None
        if self.panorama.get():
            n = 0 if self.slides_n.get() == "auto" else int(self.slides_n.get())
        margin = float(self.margin.get()) if self.fit.get() != "crop" else 0.0
        return cr.Settings(self.shape.get(), self.fit.get(), margin, n)

    # ---------------------------------------------------------------- layout

    def _style(self):
        style = self.ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("Treeview", background=BOX, fieldbackground=BOX, foreground=TEXT, bordercolor=BOX,
                        lightcolor=BOX, darkcolor=BOX, rowheight=self.px(24), font=self.f_ui)
        style.map("Treeview", background=[("selected", "#3d3d3d")], foreground=[("selected", "#ffffff")])
        style.configure("Treeview.Heading", background=PANEL, foreground=DIM, relief="flat", bordercolor=LINE,
                        lightcolor=PANEL, darkcolor=PANEL, font=self.f_small, padding=(self.px(6), self.px(3)))
        style.map("Treeview.Heading", background=[("active", "#323232")])
        for orient in ("Vertical", "Horizontal"):
            style.configure(f"{orient}.TScrollbar", background=SEP, troughcolor=BOX, bordercolor=BOX,
                            arrowcolor=DIM, lightcolor=SEP, darkcolor=SEP, gripcount=0)
            style.map(f"{orient}.TScrollbar", background=[("active", "#4a4a4a")])

    def _button(self, parent, text, command, accent=False):
        tk = self.tk
        b = tk.Button(parent, text=text, command=command, font=self.f_ui, relief="flat", bd=0, cursor="hand2",
                      activeforeground="#ffffff", disabledforeground=FAINT, highlightthickness=0,
                      padx=self.px(12), pady=self.px(4))
        b.bind("<Enter>", lambda e: b.config(bg=b.hover) if str(b["state"]) != "disabled" else None)
        b.bind("<Leave>", lambda e: b.config(bg=b.base))
        self._accent(b, accent)
        return b

    def _accent(self, b, accent: bool):
        b.base, b.hover = (ACCENT, "#f0574e") if accent else ("#353535", "#424242")
        b.config(bg=b.base, fg="#ffffff" if accent else TEXT, activebackground=b.hover)

    def _link(self, parent, text, command, bg=BAR):
        tk = self.tk
        link = tk.Label(parent, text=text, font=self.f_small, fg=DIM, bg=bg, cursor="hand2")
        link.bind("<Button-1>", lambda e: command())
        link.bind("<Enter>", lambda e: link.config(fg=TEXT))
        link.bind("<Leave>", lambda e: link.config(fg=DIM))
        return link

    def _segmented(self, parent, var, options):
        """A row of buttons acting as one choice (the chosen one in the accent colour)."""
        tk = self.tk
        frame = tk.Frame(parent, bg=PANEL)
        frame.buttons = {}

        def refresh(*_):
            for value, b in frame.buttons.items():
                on = var.get() == value
                b.config(bg=ACCENT if on else "#353535", fg="#ffffff" if on else TEXT,
                         activebackground="#f0574e" if on else "#424242")

        for value, label in options:
            b = tk.Button(frame, text=label, font=self.f_small, relief="flat", bd=0, cursor="hand2",
                          highlightthickness=0, padx=self.px(10), pady=self.px(3), disabledforeground=FAINT,
                          activeforeground="#ffffff", command=lambda v=value: var.set(v))
            b.pack(side="left", padx=(0, 1))
            frame.buttons[value] = b
        var.trace_add("write", refresh)
        refresh()
        frame.refresh = refresh
        return frame

    def _wrap(self, label):
        label.bind("<Configure>", lambda e: label.config(wraplength=max(e.width - 4, 50)))

    def _build(self):
        tk, ttk, root, px = self.tk, self.ttk, self.root, self.px

        head = tk.Frame(root, bg=BAR)
        head.pack(fill="x", side="top")
        tk.Label(head, text="Quick Windows 11 Instagram Carousel", font=self.f_title, fg="#eeeeee", bg=BAR).pack(
            anchor="w", padx=px(16), pady=(px(12), 0))
        sub = tk.Label(head, font=self.f_small, fg=DIM, bg=BAR, justify="left", anchor="w", text=(
            "Makes carousel slides in one shape: 1080 px sRGB JPEGs, numbered in order, with location and camera "
            "data removed. Post them yourself on instagram.com with Open Instagram, or connect a Professional "
            "account and publish them with Instagram's official API. Your photos are only read, and nothing is "
            "uploaded unless you publish."))
        sub.pack(fill="x", padx=px(16), pady=(px(2), px(12)))
        self._wrap(sub)
        tk.Frame(root, bg=LINE, height=1).pack(fill="x", side="top")

        foot = tk.Frame(root, bg=BAR)
        foot.pack(fill="x", side="bottom")
        tk.Frame(root, bg=LINE, height=1).pack(fill="x", side="bottom")
        self.status = tk.Label(foot, text="", font=self.f_small, fg=DIM, bg=BAR, anchor="w", justify="left")
        self.status.pack(side="left", fill="x", expand=True, padx=(px(16), px(8)), pady=px(8))
        self._wrap(self.status)
        self._link(foot, "Open slides folder", self.open_folder).pack(side="right", padx=(px(8), px(16)))

        actions = tk.Frame(root, bg=BG)
        actions.pack(fill="x", side="bottom", padx=px(16), pady=(px(10), px(12)))
        self.open_button = self._button(actions, "Open Instagram", self.open_instagram)
        self.open_button.pack(side="right")
        self.open_button.config(state="disabled")
        self.make_button = self._button(actions, "Make carousel", self.make, accent=True)
        self.make_button.pack(side="right", padx=(0, px(6)))
        tk.Label(actions, text="Save to", font=self.f_small, fg=FAINT, bg=BG).pack(side="left")
        self.out_label = tk.Label(actions, text="", font=self.f_small, fg=TEXT, bg=BG, anchor="w")
        self.out_label.pack(side="left", padx=(px(8), 0))
        self._link(actions, "Change…", self.choose_out, bg=BG).pack(side="left", padx=(px(10), 0))
        self._show_out()
        self._build_publish()

        preview = tk.Frame(root, bg=PANEL, padx=px(14), pady=px(10))
        preview.pack(fill="x", side="bottom", padx=px(16))
        top = tk.Frame(preview, bg=PANEL)
        top.pack(fill="x")
        tk.Label(top, text="PREVIEW", font=self.f_head, fg=DIM, bg=PANEL).pack(side="left")
        self.preview_info = tk.Label(top, text="", font=self.f_small, fg=FAINT, bg=PANEL)
        self.preview_info.pack(side="left", padx=(px(8), 0))
        self.canvas = tk.Canvas(preview, bg=BOX, height=px(196), highlightthickness=0, bd=0)
        self.canvas.pack(fill="x", pady=(px(8), 0))
        hscroll = ttk.Scrollbar(preview, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(xscrollcommand=hscroll.set)
        hscroll.pack(fill="x")
        self.preview_notes = tk.Label(preview, text="", font=self.f_small, fg=WARN, bg=PANEL, anchor="w",
                                      justify="left")
        self.preview_notes.pack(fill="x", pady=(px(4), 0))
        self._wrap(self.preview_notes)

        opts = tk.Frame(root, bg=PANEL, padx=px(14), pady=px(12))
        opts.pack(fill="x", side="bottom", padx=px(16), pady=(px(12), px(10)))
        opts.columnconfigure(1, weight=1)

        def label(row, text):
            tk.Label(opts, text=text, font=self.f_small, fg=DIM, bg=PANEL, anchor="e").grid(
                row=row, column=0, sticky="e", padx=(0, px(10)), pady=px(3))

        label(0, "Shape")
        shape_row = tk.Frame(opts, bg=PANEL)
        shape_row.grid(row=0, column=1, sticky="w")
        self._segmented(shape_row, self.shape, [(k, k) for k in cr.SHAPES]).pack(side="left")
        tk.Label(shape_row, text="4:5 suits most feeds · 3:4 matches the profile grid", font=self.f_small, fg=FAINT,
                 bg=PANEL).pack(side="left", padx=(px(12), 0))
        label(1, "Fit")
        fit_row = tk.Frame(opts, bg=PANEL)
        fit_row.grid(row=1, column=1, sticky="w")
        self._segmented(fit_row, self.fit, list(FIT_LABELS.items())).pack(side="left")
        tk.Label(fit_row, text="Margin", font=self.f_small, fg=DIM, bg=PANEL).pack(side="left", padx=(px(16), px(8)))
        self.margin_buttons = self._segmented(fit_row, self.margin, [(str(k), v) for k, v in MARGINS.items()])
        self.margin_buttons.pack(side="left")
        label(2, "Panorama")
        pano_row = tk.Frame(opts, bg=PANEL)
        pano_row.grid(row=2, column=1, sticky="w")
        self.pano_check = tk.Checkbutton(pano_row, text="Split one wide photo seamlessly across",
                                         variable=self.panorama,
                                         font=self.f_small, fg=TEXT, bg=PANEL, activebackground=PANEL,
                                         activeforeground=TEXT, selectcolor=BOX, disabledforeground=FAINT,
                                         highlightthickness=0, bd=0)
        self.pano_check.pack(side="left")
        self.pano_spin = tk.Spinbox(pano_row, values=["auto"] + [str(n) for n in range(2, cr.MAX_SLIDES + 1)],
                                    textvariable=self.slides_n, width=5, state="readonly", font=self.f_small,
                                    readonlybackground=BOX, disabledbackground=PANEL, disabledforeground=FAINT,
                                    fg=TEXT, buttonbackground=SEP, relief="flat",
                                    highlightthickness=0, wrap=False)
        self.pano_spin.pack(side="left", padx=(px(6), px(6)))
        self.pano_hint = tk.Label(pano_row, text="slides", font=self.f_small, fg=DIM, bg=PANEL)
        self.pano_hint.pack(side="left")

        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=px(16), pady=(px(12), 0))
        bar = tk.Frame(body, bg=BG)
        bar.pack(fill="x")
        tk.Label(bar, text="PHOTOS", font=self.f_head, fg=DIM, bg=BG).pack(side="left")
        self.count = tk.Label(bar, text="", font=self.f_small, fg=FAINT, bg=BG)
        self.count.pack(side="left", padx=(px(8), 0))
        for text, command in (("Clear", self.clear), ("Remove", self.remove_selected), ("Down", lambda: self.move(1)),
                              ("Up", lambda: self.move(-1)), ("Add folder…", self.add_folder),
                              ("Add photos…", self.add_files)):
            self._button(bar, text, command).pack(side="right", padx=(px(6), 0))
        self.warn = tk.Label(body, text="", font=self.f_small, fg=WARN, bg=BG, anchor="w", justify="left")
        self.warn.pack(fill="x", side="bottom", pady=(px(4), 0))
        self._wrap(self.warn)
        frame = tk.Frame(body, bg=BOX_LINE, padx=1, pady=1)
        frame.pack(fill="both", expand=True, pady=(px(8), 0))
        self.tree = ttk.Treeview(frame, columns=("n", "name", "pixels", "colour"), show="headings",
                                 selectmode="extended", height=4)
        for col, text, width, stretch in (("n", "#", 36, False), ("name", "Name", 300, True),
                                          ("pixels", "Pixels", 110, False), ("colour", "Colour", 180, False)):
            self.tree.heading(col, text=text, anchor="w")
            self.tree.column(col, width=px(width), stretch=stretch, anchor="w")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.bind("<Delete>", lambda e: self.remove_selected())
        self.empty = tk.Label(frame, text="Drop HEIC, JPEG or PNG photos or folders here, in carousel order\n"
                              "or use Add photos…", font=self.f_ui, fg=FAINT, bg=BOX, justify="center")
        self._refresh_list()

    def _build_publish(self):
        """The Instagram API panel, just above the action row: account, Connect…, caption and Publish."""
        tk, px = self.tk, self.px
        pub = tk.Frame(self.root, bg=PANEL, padx=px(14), pady=px(10))
        pub.pack(fill="x", side="bottom", padx=px(16), pady=(px(10), 0))
        top = tk.Frame(pub, bg=PANEL)
        top.pack(fill="x")
        tk.Label(top, text="PUBLISH WITH INSTAGRAM API", font=self.f_head, fg=DIM, bg=PANEL).pack(side="left")
        self.account_label = tk.Label(top, text="", font=self.f_small, fg=FAINT, bg=PANEL)
        self.account_label.pack(side="left", padx=(px(8), 0))
        self.forget_link = self._link(top, "", self.forget_token, bg=PANEL)
        self.forget_link.pack(side="right")
        self.connect_button = self._button(top, "Connect…", self.connect)
        self.connect_button.pack(side="right", padx=(0, px(12)))
        row = tk.Frame(pub, bg=PANEL)
        row.pack(fill="x", pady=(px(8), 0))
        self.publish_button = self._button(row, "Publish", self.publish)
        self.publish_button.pack(side="right", anchor="n", padx=(px(10), 0))
        box = tk.Frame(row, bg=BOX_LINE, padx=1, pady=1)
        box.pack(side="left", fill="x", expand=True)
        self.caption = tk.Text(box, height=3, wrap="word", font=self.f_ui, bg=BOX, fg=TEXT, insertbackground=TEXT,
                               selectbackground="#3d3d3d", relief="flat", bd=0, highlightthickness=0,
                               padx=px(6), pady=px(4), undo=True)
        self.caption.pack(fill="x")
        self.caption.bind("<<Modified>>", self._caption_changed)
        self.caption_hint = tk.Label(box, text="Caption (optional)", font=self.f_ui, fg=FAINT, bg=BOX)
        self.caption_hint.bind("<Button-1>", lambda e: self.caption.focus_set())
        info = tk.Frame(pub, bg=PANEL)
        info.pack(fill="x", pady=(px(4), 0))
        self.caption_count = tk.Label(info, text="", font=self.f_small, fg=FAINT, bg=PANEL)
        self.caption_count.pack(side="right", anchor="n")
        self.publish_hint = tk.Label(info, text="", font=self.f_small, fg=FAINT, bg=PANEL, anchor="w", justify="left")
        self.publish_hint.pack(side="left", fill="x", expand=True)
        self._wrap(self.publish_hint)

    # ---------------------------------------------------------------- Instagram API

    def _caption_text(self) -> str:
        return self.caption.get("1.0", "end-1c")

    def _caption_changed(self, _event=None):
        self.caption.edit_modified(False)  # so <<Modified>> fires on the next change too
        self._update_publish()

    def _key(self):
        return tuple(self.photos), self.settings()

    def _publish_block(self) -> str | None:
        """Why Publish can't run right now, or None."""
        if self.account is None:
            return "Connect an Instagram Professional account to publish directly. The README has the setup steps."
        settings = self.settings()
        if settings.shape not in api.SHAPES:
            return ("Instagram's API takes shapes from 4:5 to 1.91:1, so 3:4 can only be posted with "
                    "Open Instagram.")
        count = len(self.photos) if settings.panorama is None else settings.panorama or 0
        if count > api.MAX_SLIDES:
            return (f"Instagram's API posts up to {api.MAX_SLIDES} slides; this carousel would have {count}. "
                    f"Remove some, or use Open Instagram (up to {cr.MAX_SLIDES}).")
        problems = api.caption_problems(self._caption_text())
        if problems:
            return problems[0] + "."
        if not self.last_files or self.made_key != self._key():
            return "Make carousel first: Publish posts the slides you made."
        if len(self.last_files) > api.MAX_SLIDES:
            return (f"This carousel has {len(self.last_files)} slides and Instagram's API posts up to "
                    f"{api.MAX_SLIDES}. Choose fewer panorama slides, or use Open Instagram.")
        return None

    def _update_publish(self):
        if not hasattr(self, "publish_button"):
            return
        text = self._caption_text()
        chars, tags, mentions = api.caption_counts(text)
        self.caption_count.config(text=f"{chars:,} / {api.CAPTION_MAX:,} characters · {tags} / {api.HASHTAGS_MAX} "
                                       f"hashtags · {mentions} / {api.MENTIONS_MAX} @",
                                  fg=WARN if api.caption_problems(text) else FAINT)
        if text:
            self.caption_hint.place_forget()
        else:
            self.caption_hint.place(x=self.px(7), y=self.px(4))
        block = self._publish_block()
        self.publish_button.config(state="disabled" if block or self.busy else "normal")
        self.connect_button.config(state="disabled" if self.busy else "normal")
        n = len(self.last_files)
        self.publish_hint.config(text=block or (f"Posts the {n} slide{'s' if n != 1 else ''} publicly as "
                                                f"@{self.account.username}. You'll be asked to confirm first."),
                                 fg=FAINT if block else DIM)

    def _show_account(self):
        if self.account:
            self.account_label.config(text=f"Connected as {self.account.describe()}{self.account_note}",
                                      fg=WARN if self.account_note else GOOD)
            self.forget_link.config(text="Forget token")
        else:
            self.account_label.config(text="Not connected", fg=FAINT)
            self.forget_link.config(text="")
        self._update_publish()

    def _refresh_worker(self, account):
        """Background: refresh a token that's a day old or more, so it keeps its 60 days."""
        try:
            self.events.put(("account", api.refresh_account(account), None))
        except api.ApiError as e:
            if e.kind == "token":
                self.events.put(("account-note", " · the token is no longer valid; Connect again", None))
        except OSError:
            pass

    def connect(self):
        """Paste a token (masked), check it with GET /me, then save it encrypted."""
        tk, px = self.tk, self.px
        if self.busy:
            return
        dlg = tk.Toplevel(self.root)
        dlg.title("Connect an Instagram account")
        dlg.configure(bg=BG, padx=px(18), pady=px(14))
        dlg.transient(self.root)
        dlg.resizable(False, False)
        token = tk.StringVar()
        checked: dict = {"account": None}
        answers: queue.Queue = queue.Queue()

        def check():
            check_button.config(state="disabled")
            save_button.config(state="disabled")
            result.config(text="Checking with Instagram…", fg=DIM)
            value = token.get()
            threading.Thread(target=lambda: answers.put(self._attempt(lambda: api.connect(value))),
                             daemon=True).start()
            self.root.after(100, wait)

        def wait():
            if not dlg.winfo_exists():
                return
            try:
                ok, value = answers.get_nowait()
            except queue.Empty:
                self.root.after(100, wait)
                return
            check_button.config(state="normal")
            if ok and value.token == token.get().strip():
                checked["account"] = value
                result.config(text=f"This token belongs to @{value.username} (Instagram account {value.user_id}). "
                                   "Save it to publish as this account?", fg=GOOD)
                save_button.config(state="normal")
                self._accent(save_button, True)
                self._accent(check_button, False)
            elif not ok:
                result.config(text=value, fg=WARN)

        def save():
            account = checked["account"]
            if account is None or account.token != token.get().strip():
                return
            try:
                api.save_account(account)
            except OSError as e:
                result.config(text=f"Couldn't save it: {e}", fg=WARN)
                return
            self.account, self.account_note = account, ""
            close()
            self._show_account()
            self.say(f"Connected as @{account.username}. The token is saved on this PC, encrypted for your Windows "
                     "account.", GOOD)

        def changed(*_):
            checked["account"] = None
            save_button.config(state="disabled")
            self._accent(save_button, False)
            self._accent(check_button, True)

        def paste():
            try:
                token.set(self.root.clipboard_get().strip())
            except tk.TclError:
                result.config(text="The clipboard has no text.", fg=WARN)

        def close():
            token.set("")
            dlg.grab_release()
            dlg.destroy()

        tk.Label(dlg, justify="left", anchor="w", wraplength=px(470), font=self.f_small, fg=DIM, bg=BG, text=(
            "Paste the Instagram User access token you generated for your Professional account in the Meta App "
            f"Dashboard ({SETUP_HINT}). The README has the setup steps.\n\n"
            "The tool checks it with Instagram, then keeps it only on this PC, encrypted for your Windows account. "
            "It's never shown, printed or logged.")).pack(fill="x")
        row = tk.Frame(dlg, bg=BG)
        row.pack(fill="x", pady=(px(12), 0))
        entry = tk.Entry(row, textvariable=token, show="•", font=self.f_ui, bg=BOX, fg=TEXT, insertbackground=TEXT,
                         relief="flat", highlightthickness=1, highlightbackground=BOX_LINE, highlightcolor=ACCENT)
        entry.pack(side="left", fill="x", expand=True, ipady=px(3))
        self._button(row, "Paste", paste).pack(side="left", padx=(px(6), 0))
        result = tk.Label(dlg, text="", font=self.f_small, fg=DIM, bg=BG, anchor="w", justify="left",
                          wraplength=px(470))
        result.pack(fill="x", pady=(px(10), 0))
        buttons = tk.Frame(dlg, bg=BG)
        buttons.pack(fill="x", pady=(px(12), 0))
        self._button(buttons, "Cancel", close).pack(side="right")
        save_button = self._button(buttons, "Save", save)
        save_button.pack(side="right", padx=(0, px(6)))
        save_button.config(state="disabled")
        check_button = self._button(buttons, "Check", check, accent=True)
        check_button.pack(side="right", padx=(0, px(6)))
        token.trace_add("write", changed)
        entry.bind("<Return>", lambda e: check())
        dlg.bind("<Escape>", lambda e: close())
        dlg.protocol("WM_DELETE_WINDOW", close)
        dlg.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - dlg.winfo_reqwidth()) // 2
        y = self.root.winfo_rooty() + self.px(120)
        dlg.geometry(f"+{max(x, 0)}+{max(y, 0)}")
        self._dark_title(dlg)
        dlg.grab_set()
        entry.focus_set()

    @staticmethod
    def _attempt(fn):
        try:
            return True, fn()
        except (api.ApiError, ValueError, OSError) as e:
            return False, str(e)

    def forget_token(self):
        from tkinter import messagebox
        if self.account is None or self.busy:
            return
        if not messagebox.askyesno("Forget token", f"Delete the saved access token for @{self.account.username} "
                                   "from this PC?\n\nInstagram keeps a token valid until it expires. To revoke it "
                                   "now, remove the app in Instagram's settings under Apps and websites.",
                                   icon="question", default="no", parent=self.root):
            return
        api.forget_account()
        self.account, self.account_note = None, ""
        self._show_account()
        self.say("Deleted the saved token.")

    def publish(self):
        from tkinter import messagebox
        if self.busy:
            return
        block = self._publish_block()
        if block:
            self.say(block, WARN)
            return
        problems = api.slide_problems(self.last_files)
        if problems:
            messagebox.showwarning("Can't publish", "\n".join(problems), parent=self.root)
            return
        if api.find_cloudflared() is None:
            self._set_busy(True)
            self.say("Publishing needs Cloudflare's cloudflared.exe. Looking up the latest release…")
            threading.Thread(target=lambda: self.events.put(("cloudflared-release", *self._attempt(
                api.cloudflared_release))), daemon=True).start()
            return
        self._confirm_publish()

    def _offer_cloudflared(self, release: api.Release):
        from tkinter import messagebox
        if not messagebox.askyesno("Download cloudflared?", (
                "Instagram downloads the slides from a public web address, so publishing opens a temporary "
                "Cloudflare quick tunnel to this PC. That needs Cloudflare's cloudflared.exe, which isn't on this PC "
                "yet.\n\nDownload it now?\n\n"
                f"File: {api.CLOUDFLARED_ASSET}, {release.size / 2**20:.1f} MB, version {release.tag}\n"
                f"From: {release.url}\nInto: {api.cloudflared_dir()}\n\n"
                "Its size and SHA-256 are checked against GitHub's, and it only runs if it's validly signed by "
                "Cloudflare, Inc."), icon="question", default="no", parent=self.root):
            self._set_busy(False)
            self.say("cloudflared wasn't downloaded, so nothing was posted. Open Instagram still works.")
            return

        def work():
            try:
                path = api.download_cloudflared(release, lambda m: self.events.put(("progress", m, None)))
                self.events.put(("cloudflared-ready", path, None))
            except api.ApiError as e:
                self.events.put(("cloudflared-failed", str(e), None))
        threading.Thread(target=work, daemon=True).start()

    def _confirm_publish(self):
        from tkinter import messagebox
        files, caption, account = list(self.last_files), self._caption_text().strip(), self.account
        if not messagebox.askyesno("Publish to Instagram", post_summary(account, files, self.made_key[1].shape,
                                                                        caption, longest=600),
                                   icon="warning", default="no", parent=self.root):
            self.say("Nothing was posted.")
            return
        self._set_busy(True)
        threading.Thread(target=self._publish_worker, args=(account, files, caption), daemon=True).start()

    def _publish_worker(self, account, files, caption):
        log = api.Log(lambda m: self.events.put(("progress", m, None)), account.token)
        try:
            account = fresh(account)
            log.hidden.append(account.token)
            self.events.put(("account", account, None))
            self.events.put(("published", api.publish(account, files, caption, log=log), None))
        except api.ApiError as e:
            log(f"Not published: {e}")
            self.events.put(("publish-failed", str(e), e.kind))
        except Exception as e:  # reported rather than lost in the thread
            message = api.redact(f"{type(e).__name__}: {e}", *log.hidden)
            log(f"Not published: {message}")
            self.events.put(("publish-failed", message, "other"))

    def _published(self, published: api.Published):
        from tkinter import messagebox
        self._set_busy(False)
        where = published.permalink or f"media {published.media_id}"
        self.say(f"Published {published.slides} slide{'s' if published.slides != 1 else ''} as "
                 f"@{self.account.username}: {where}. The tunnel is closed.", GOOD)
        if published.permalink and messagebox.askyesno(
                "Published", f"The post is live on Instagram as @{self.account.username}:\n{published.permalink}\n\n"
                "Open it in your browser?", parent=self.root):
            webbrowser.open(published.permalink, new=2)

    def _set_busy(self, busy: bool):
        self.busy = busy
        self.make_button.config(state="disabled" if busy else "normal")
        self._update_publish()

    # ---------------------------------------------------------------- photos

    def say(self, text, color=DIM):
        self.status.config(text=text, fg=color)

    def add_paths(self, paths):
        photos, notes = cr.collect(paths)
        new = [p for p in photos if p not in self.photos]
        self.photos += new
        for p in new:
            self.load_queue.put(p)
        if len(notes) > 3:
            notes = notes[:2] + [f"…and {len(notes) - 2} more skipped"]
        self.warn.config(text="\n".join(notes))
        self._refresh_list()
        if new:
            self.say(f"Added {len(new)} photo{'s' if len(new) != 1 else ''}.")
        elif photos:
            self.say("Those photos are already in the list.")

    def _refresh_list(self):
        self.tree.delete(*self.tree.get_children())
        self.rows = {}
        for i, p in enumerate(self.photos, 1):
            src = self.sources.get(p)
            pixels = f"{src.full_size[0]} × {src.full_size[1]}" if src else ""
            colour = src.space if src else self.failed.get(p, "reading…")
            self.rows[p] = self.tree.insert("", "end", values=(i, p.name, pixels, colour))
        if self.photos:
            self.empty.place_forget()
            self.count.config(text=f"{len(self.photos)}" + (f" · only the first {cr.MAX_SLIDES} are used"
                                                            if len(self.photos) > cr.MAX_SLIDES else ""))
        else:
            self.empty.place(relx=0.5, rely=0.55, anchor="center")
            self.count.config(text="")
        self._options_changed()

    def _selected(self) -> list[Path]:
        chosen = set(self.tree.selection())
        return [p for p in self.photos if self.rows.get(p) in chosen]

    def move(self, step: int):
        chosen = self._selected()
        if not chosen or self.busy:
            return
        order = self.photos[:]
        indices = [order.index(p) for p in chosen]
        if (step < 0 and min(indices) == 0) or (step > 0 and max(indices) == len(order) - 1):
            return
        for i in sorted(indices, reverse=step > 0):
            order[i], order[i + step] = order[i + step], order[i]
        self.photos = order
        self._refresh_list()
        self.tree.selection_set([self.rows[p] for p in chosen])

    def remove_selected(self):
        if self.busy:
            return
        chosen = set(self._selected())
        self.photos = [p for p in self.photos if p not in chosen]
        self._refresh_list()

    def clear(self):
        if self.busy:
            return
        self.photos = []
        self.warn.config(text="")
        self._refresh_list()
        self.say("")

    def add_files(self):
        from tkinter import filedialog
        files = filedialog.askopenfilenames(parent=self.root, title="Choose photos for the carousel", filetypes=[
            ("Photos (HEIC, HEIF, JPEG, PNG)", "*.heic *.heif *.jpg *.jpeg *.png"), ("All files", "*.*")])
        if files:
            self.add_paths(sorted(files, key=lambda f: Path(f).name.lower()))

    def add_folder(self):
        from tkinter import filedialog
        folder = filedialog.askdirectory(parent=self.root, title="Choose a folder of photos", mustexist=True)
        if folder:
            self.add_paths([folder])

    def _loader(self):
        """Background thread: small sRGB-ready copies for the preview, one photo at a time."""
        while True:
            path = self.load_queue.get()
            try:
                self.events.put(("loaded", path, cr.load(path, PREVIEW_SOURCE_SIDE)))
            except Exception as e:  # shown in the list instead of stopping the loader
                self.events.put(("load-failed", path, f"can't read: {e}"))

    # ---------------------------------------------------------------- options and preview

    def _options_changed(self):
        one = len(self.photos) == 1
        if not one and self.panorama.get():
            self.panorama.set(False)
            return  # the variable trace calls back here
        self.pano_check.config(state="normal" if one else "disabled")
        self.pano_spin.config(state="readonly" if one and self.panorama.get() else "disabled")
        self.pano_hint.config(text="slides" if one else "slides (one photo only)")
        border = self.fit.get() != "crop"
        for b in self.margin_buttons.buttons.values():
            b.config(state="normal" if border else "disabled")
            if not border:
                b.config(bg="#2c2c2c")
        if border:
            self.margin_buttons.refresh()
        if self.last_files and not self.busy:  # something changed since the last carousel: Make is next again
            self._accent(self.make_button, True)
            self._accent(self.open_button, False)
        self._save()
        self._update_publish()
        if self._preview_job:
            self.root.after_cancel(self._preview_job)
        self._preview_job = self.root.after(120, self.render_preview)

    def render_preview(self):
        from PIL import ImageTk
        self._preview_job = None
        self.canvas.delete("all")
        self.preview_images = []
        settings = self.settings()
        w, h = settings.size
        ready = [self.sources[p] for p in self.photos if p in self.sources]
        if not self.photos:
            self.preview_info.config(text="")
            self.preview_notes.config(text="")
            return
        ph = self.px(160)
        pw = max(1, round(ph * w / h))
        slides, notes = cr.render(ready, settings, (pw, ph))
        gap, x = self.px(8), self.px(8)
        for i, slide in enumerate(slides, 1):
            img = ImageTk.PhotoImage(slide)
            self.preview_images.append(img)
            self.canvas.create_image(x, self.px(8), image=img, anchor="nw")
            self.canvas.create_text(x + pw / 2, self.px(8) + ph + self.px(12), text=f"{i:02d}", fill=DIM,
                                    font=self.f_small)
            x += pw + gap
        self.canvas.configure(scrollregion=(0, 0, x, self.px(196)))
        if len(ready) == 1 and settings.panorama is None:
            fw, fh = ready[0].full_size
            if fw / fh >= 1.8 * w / h:  # a panorama shown as one slide loses most of its width
                n = cr.slide_count(ready[0], cr.Settings(settings.shape, panorama=0))
                notes.append(f"Tip: this photo is wide; Panorama can spread it across {n} slides.")
        waiting = sum(p not in self.sources and p not in self.failed for p in self.photos)
        info = f"{len(slides)} slide{'s' if len(slides) != 1 else ''} · {w} × {h} px JPEG"
        self.preview_info.config(text=info + (f" · reading {waiting} more…" if waiting else ""))
        self.preview_notes.config(text="\n".join(notes))

    # ---------------------------------------------------------------- output

    def _show_out(self):
        parts = self.out_base.parts
        shown = self.out_base if len(str(self.out_base)) <= 56 or len(parts) < 4 else Path(parts[0], "…", *parts[-2:])
        self.out_label.config(text=f"{shown}\\<date and time>")

    def choose_out(self):
        from tkinter import filedialog
        folder = filedialog.askdirectory(parent=self.root, title="Where carousels are saved (each gets a new folder)",
                                         initialdir=str(self.out_base if self.out_base.exists() else Path.home()))
        if folder:
            self.out_base = Path(folder)
            self._show_out()
            self._save()

    def make(self):
        from tkinter import messagebox
        if self.busy:
            return
        if not self.photos:
            self.say("Add photos first.", WARN)
            return
        bad = [p.name for p in self.photos if p in self.failed]
        if bad:
            messagebox.showwarning("Can't read some photos", "Remove these first:\n\n" + "\n".join(bad),
                                   parent=self.root)
            return
        self._making_key = self._key()
        self._set_busy(True)
        settings, photos, out = self.settings(), list(self.photos), cr.default_out_dir(self.out_base)
        threading.Thread(target=self._make_worker, args=(photos, settings, out), daemon=True).start()

    def _make_worker(self, photos, settings, out):
        try:
            result = cr.make(photos, settings, out, progress=lambda m: self.events.put(("progress", m, None)))
            self.events.put(("made", result, None))
        except Exception as e:  # reported in a message box rather than lost in the thread
            self.events.put(("make-failed", f"{type(e).__name__}: {e}", None))

    def _made(self, result: cr.Result):
        self.last_files, self.made_key = result.files, self._making_key
        self._set_busy(False)
        self.open_button.config(state="normal")
        self._accent(self.open_button, True)
        self._accent(self.make_button, False)
        notes = (" " + " ".join(f"{n}." for n in result.notes)) if result.notes else ""
        ready = self.account is not None and self._publish_block() is None
        self.say(f"Made {len(result.files)} slides in the folder “{result.folder.name}”. "
                 f"Next: Open Instagram{', or Publish' if ready else ''}.{notes}",
                 WARN if result.notes else GOOD)

    def open_instagram(self):
        if not self.last_files:
            return
        cr.open_instagram(self.last_files)
        self.say("Opened instagram.com and the slides in Explorer. Sign in, click Create (+), then drag the selected "
                 "slides in, starting the drag on 01.jpg. Instagram lets you reorder them before posting.")

    def open_folder(self):
        folder = self.last_files[0].parent if self.last_files else self.out_base
        if folder.exists():
            os.startfile(folder)
        else:
            self.say("No carousel has been saved there yet.")

    def _tick(self):
        if self.drop:
            while self.drop.queue:
                self.add_paths(self.drop.queue.pop(0))
        changed = False
        while True:
            try:
                kind, a, b = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "loaded":
                self.sources[a] = b
                changed = True
            elif kind == "load-failed":
                self.failed[a] = b
                changed = True
            elif kind == "progress":
                self.say(a)
            elif kind == "made":
                self._made(a)
            elif kind == "make-failed":
                from tkinter import messagebox
                self._set_busy(False)
                self.say("Nothing was saved.", ACCENT)
                messagebox.showwarning("Carousel not made", a, parent=self.root)
            elif kind == "account":
                if self.account and a.user_id == self.account.user_id:
                    self.account, self.account_note = a, ""
                    self._show_account()
            elif kind == "account-note":
                self.account_note = a
                self._show_account()
            elif kind == "cloudflared-release":
                if a:
                    self._offer_cloudflared(b)
                else:
                    self._set_busy(False)
                    self.say(f"Nothing was posted: {b}", ACCENT)
            elif kind == "cloudflared-ready":
                self._set_busy(False)
                self.say(f"cloudflared is ready ({a}), and its Cloudflare signature checks out.", GOOD)
                self._confirm_publish()
            elif kind == "cloudflared-failed":
                from tkinter import messagebox
                self._set_busy(False)
                self.say("cloudflared wasn't installed, so nothing was posted.", ACCENT)
                messagebox.showwarning("cloudflared not installed", a, parent=self.root)
            elif kind == "published":
                self._published(a)
            elif kind == "publish-failed":
                from tkinter import messagebox
                self._set_busy(False)
                if b == "token":
                    self.account_note = " · the token is no longer valid; Connect again"
                    self._show_account()
                self.say(f"Not published: {a}", ACCENT)
                messagebox.showwarning("Not published", a, parent=self.root)
        if changed:
            self._refresh_list()
        self.root.after(100, self._tick)


if __name__ == "__main__":
    sys.exit(main())
