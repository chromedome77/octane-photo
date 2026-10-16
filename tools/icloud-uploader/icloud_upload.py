"""Upload photos to iCloud Photos through Apple's own app or website. See README.md.

    pythonw icloud_upload.py [photos or folders]          open the window (drop more photos on it)
    python icloud_upload.py --send [photos or folders]    copy into iCloud for Windows' folder
    python icloud_upload.py --web [photos or folders]     open icloud.com/photos and the photos in Explorer
"""
from __future__ import annotations

import argparse
import ctypes
import os
import queue
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

import uploader as up

WATCH_SECONDS = 600
STATUS_TEXT = {
    "ready": "Ready", "copying": "Copying...", "copied": "Copied, waiting for iCloud",
    "uploading": "iCloud is uploading", "uploaded": "Uploaded, iCloud in sync",
    "picked up": "Taken by iCloud", "already there": "Already in the iCloud folder", "failed": "Failed",
}


# ---------------------------------------------------------------- command line

def main(argv=None) -> int:
    if sys.stdout is None:  # pythonw has no console
        sys.stdout = sys.stderr = open(os.devnull, "w")
    ap = argparse.ArgumentParser(prog="icloud_upload", description="Hand photos (HEIC/HEIF, JPEG, PNG) to Apple's "
                                 "iCloud for Windows app or the iCloud website. Nothing is sent by this tool itself.")
    ap.add_argument("paths", nargs="*", help="photos or folders")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--send", action="store_true", help="copy into iCloud for Windows' upload folder (no window)")
    mode.add_argument("--web", action="store_true", help="open icloud.com/photos and the photos in Explorer")
    mode.add_argument("--status", action="store_true", help="show the upload folder and whether iCloud is running")
    mode.add_argument("--log", nargs="?", const=20, type=int, metavar="N", help="show the last N log entries")
    mode.add_argument("--install-sendto", action="store_true", help="add this tool to Explorer's Send to menu")
    mode.add_argument("--uninstall-sendto", action="store_true", help="remove it from Send to again")
    ap.add_argument("--folder", type=Path, help="copy into this folder instead of the detected one (this run only)")
    ap.add_argument("--wait", type=int, default=0, metavar="SECONDS",
                    help="with --send: keep checking this long that iCloud takes the files")
    ap.add_argument("--recursive", action="store_true", help="include subfolders")
    ap.add_argument("--sendto-dir", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.send:
        return cli_send(args)
    if args.web:
        return cli_web(args)
    if args.status:
        return cli_status()
    if args.log is not None:
        rows = up.read_log(args.log)
        for r in rows:
            print(f"{r['time']}  {r['method']:<18} {r['status']:<17} {r['file']}"
                  + (f"  ->  {r['destination']}" if r["destination"] else "") + (f"  ({r['note']})" if r["note"] else ""))
        print(f"{len(rows)} entr{'y' if len(rows) == 1 else 'ies'} shown. Log: {up.log_path()}")
        return 0
    if args.install_sendto:
        print(f"Added to Send to: {up.install_sendto(args.sendto_dir)}")
        return 0
    if args.uninstall_sendto:
        print("Removed from Send to." if up.uninstall_sendto(args.sendto_dir) else "It wasn't in Send to.")
        return 0
    return run_window(args.paths, args.recursive)


def _collect(args) -> list[up.Photo]:
    photos, warnings = up.collect(args.paths, args.recursive)
    for w in warnings:
        print(f"warning: {w}")
    return photos


def cli_send(args) -> int:
    photos = _collect(args)
    if not photos:
        print("Nothing to send: give HEIC/HEIF, JPEG or PNG photos, or folders of them.")
        return 1
    if args.folder:
        if not args.folder.is_dir():
            print(f"Refused: the folder doesn't exist: {args.folder}\nNothing was copied.")
            return 1
        target = up.Target(args.folder.resolve(), "given with --folder", up.in_sync_root(args.folder))
        if not up.looks_like_icloud(target.path) and not target.cloud:
            print("warning: this doesn't look like iCloud Photos; files here are only uploaded if iCloud for Windows "
                  "watches this folder.")
    else:
        target, why = up.current_target()
        if target is None:
            print(f"Refused: {why}\nNothing was copied. iCloud for Windows: {up.STORE_WEB_URL}")
            return 1
    print(f"Upload folder: {target.path} ({target.how})")
    if up.icloud_running() is False:
        print("warning: iCloud for Windows doesn't seem to be running; the photos wait in the folder until it starts.")
    up.send(photos, target)
    for p in photos:
        print(f"  {STATUS_TEXT.get(p.status, p.status):<30} {p.path.name}" + (f"  ({p.note})" if p.note else ""))
    deadline = time.monotonic() + max(args.wait, 0)
    while any(p.status in up.WAITING for p in photos) and time.monotonic() < deadline:
        time.sleep(2)
        for p in up.check(photos):
            print(f"  {STATUS_TEXT.get(p.status, p.status):<30} {p.path.name}" + (f"  ({p.note})" if p.note else ""))
    waiting = sum(p.status in up.WAITING for p in photos)
    failed = sum(p.status == "failed" for p in photos)
    if waiting:
        print(f"{waiting} photo(s) copied and waiting for iCloud for Windows; check its status in the notification area.")
    print(f"Log: {up.log_path()}")
    return 1 if failed else 0


def cli_web(args) -> int:
    photos = _collect(args)
    folders = up.open_website(photos)
    for folder in folders:
        print(f"Opened in Explorer: {folder}")
    print(f"Opened {up.ICLOUD_PHOTOS_URL} in your default browser. Sign in there yourself, then drag the selected "
          "photos onto the page (or use its Upload button).")
    return 0


def cli_status() -> int:
    settings = up.load_settings()
    target, why = up.current_target(settings)
    print(f"Upload folder: {target.path} ({target.how}{', Windows cloud-sync folder' if target.cloud else ''})"
          if target else f"Upload folder: none. {why}")
    for t in up.detect():
        print(f"  found: {t.path} ({t.how})")
    running = up.icloud_running()
    print(f"iCloud for Windows running: {'unknown' if running is None else 'yes' if running else 'no'}")
    print(f"Log: {up.log_path()}")
    return 0


# ---------------------------------------------------------------- window

BG, BAR, PANEL, LINE, SEP = "#1c1c1c", "#1f1f1f", "#282828", "#151515", "#3a3a3a"
TEXT, DIM, FAINT, ACCENT, WARN = "#d4d4d4", "#9c9c9c", "#6f6f6f", "#e2453c", "#e0773a"
BOX, BOX_LINE, GOOD = "#1a1a1a", "#3c3c3c", "#7cc47f"


def run_window(paths, recursive=False) -> int:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    app = App()
    if paths:
        app.add_paths(paths, recursive)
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
        root.title("Upload to iCloud Photos · Octane")
        root.configure(bg=BG)
        icon = up.TOOL_DIR.parents[1] / "assets" / "octane.ico"
        if icon.exists():
            try:
                root.iconbitmap(default=str(icon))
            except tk.TclError:
                pass
        root.geometry(f"{self.px(800)}x{self.px(720)}")
        root.minsize(self.px(660), self.px(600))
        families = set(tkfont.families(root))
        ui = next((f for f in ("Segoe UI Variable Text", "Segoe UI") if f in families), "TkDefaultFont")
        display = "Bahnschrift" if "Bahnschrift" in families else ui
        self.f_title, self.f_head = (display, 16), (display, 10, "bold")
        self.f_ui, self.f_small = (ui, 10), (ui, 9)

        self.photos: list[up.Photo] = []
        self.rows: dict[int, str] = {}
        self.events: queue.Queue = queue.Queue()
        self.busy = False
        self.watch_until = 0.0
        self.settings = up.load_settings()
        self.target: up.Target | None = None
        self._style()
        self._build()
        self.refresh_target()
        root.update_idletasks()
        try:  # dark title bar, like Octane (DWMWA_USE_IMMERSIVE_DARK_MODE)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(int(root.wm_frame(), 16), 20, ctypes.byref(ctypes.c_int(1)), 4)
        except (AttributeError, OSError, ValueError):
            pass
        self.drop = None
        if sys.platform == "win32":
            try:
                self.drop = DropTarget(root)
            except (OSError, AttributeError, ValueError):
                self.say("Drag and drop isn't available; use Add photos… instead.", WARN)
        root.after(100, self._tick)

    def mainloop(self):
        self.root.mainloop()

    def px(self, n: float) -> int:
        return int(round(n * self.s))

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
        style.configure("Vertical.TScrollbar", background=SEP, troughcolor=BOX, bordercolor=BOX, arrowcolor=DIM,
                        lightcolor=SEP, darkcolor=SEP, gripcount=0)
        style.map("Vertical.TScrollbar", background=[("active", "#4a4a4a")])

    def _button(self, parent, text, command, accent=False, bg=PANEL):
        tk = self.tk
        base, hover = (ACCENT, "#f0574e") if accent else ("#353535", "#424242")
        b = tk.Button(parent, text=text, command=command, font=self.f_ui, relief="flat", bd=0, cursor="hand2",
                      bg=base, fg="#ffffff" if accent else TEXT, activebackground=hover,
                      activeforeground="#ffffff", disabledforeground=FAINT, highlightthickness=0,
                      padx=self.px(12), pady=self.px(4))
        b.bind("<Enter>", lambda e: b.config(bg=hover) if str(b["state"]) != "disabled" else None)
        b.bind("<Leave>", lambda e: b.config(bg=base))
        return b

    def _link(self, parent, text, command, bg=BAR):
        tk = self.tk
        link = tk.Label(parent, text=text, font=self.f_small, fg=DIM, bg=bg, cursor="hand2")
        link.bind("<Button-1>", lambda e: command())
        link.bind("<Enter>", lambda e: link.config(fg=TEXT))
        link.bind("<Leave>", lambda e: link.config(fg=DIM))
        return link

    def _panel(self, parent, number, title, text):
        tk = self.tk
        panel = tk.Frame(parent, bg=PANEL, padx=self.px(14), pady=self.px(12))
        head = tk.Frame(panel, bg=PANEL)
        head.pack(fill="x")
        tk.Label(head, text=number, font=self.f_head, bg=ACCENT, fg="#ffffff", width=2).pack(side="left")
        tk.Label(head, text=title, font=self.f_head, bg=PANEL, fg=TEXT).pack(side="left", padx=(self.px(8), 0))
        body = tk.Label(panel, text=text, font=self.f_small, bg=PANEL, fg=DIM, justify="left", anchor="w")
        body.pack(fill="x", pady=(self.px(6), 0))
        self._wrap(body)
        return panel

    def _wrap(self, label):
        label.bind("<Configure>", lambda e: label.config(wraplength=max(e.width - 4, 50)))

    def _build(self):
        tk, ttk, root, px = self.tk, self.ttk, self.root, self.px

        head = tk.Frame(root, bg=BAR)
        head.pack(fill="x", side="top")
        tk.Label(head, text="Upload to iCloud Photos", font=self.f_title, fg="#eeeeee", bg=BAR).pack(
            anchor="w", padx=px(16), pady=(px(12), 0))
        sub = tk.Label(head, font=self.f_small, fg=DIM, bg=BAR, justify="left", anchor="w", text=(
            "This tool never signs in to Apple and sends nothing itself. Apple's iCloud for Windows app or the "
            "iCloud website does the upload, signed in by you. Your files are only read, never changed."))
        sub.pack(fill="x", padx=px(16), pady=(px(2), px(12)))
        self._wrap(sub)
        tk.Frame(root, bg=LINE, height=1).pack(fill="x", side="top")

        foot = tk.Frame(root, bg=BAR)
        foot.pack(fill="x", side="bottom")
        tk.Frame(root, bg=LINE, height=1).pack(fill="x", side="bottom")
        self.status = tk.Label(foot, text="", font=self.f_small, fg=DIM, bg=BAR, anchor="w", justify="left")
        self.status.pack(side="left", fill="x", expand=True, padx=(px(16), px(8)), pady=px(8))
        self._link(foot, "End-to-end encryption (ADP)", self.open_adp).pack(side="right", padx=(px(8), px(16)))
        self._link(foot, "Open log", self.open_log).pack(side="right", padx=px(8))

        paths = tk.Frame(root, bg=BG)
        paths.pack(fill="x", side="bottom", padx=px(16), pady=px(12))
        paths.columnconfigure(0, weight=1, uniform="p")
        paths.columnconfigure(1, weight=1, uniform="p")
        paths.rowconfigure(0, weight=1)

        app = self._panel(paths, "1", "iCloud for Windows", "Copies the photos into the iCloud Photos folder of "
                          "Apple's iCloud for Windows app, which uploads them and is checked file by file.")
        app.grid(row=0, column=0, sticky="nsew", padx=(0, px(6)))
        fold = tk.Frame(app, bg=PANEL)
        fold.pack(fill="x", pady=(px(10), 0))
        tk.Label(fold, text="Upload folder", font=self.f_small, fg=FAINT, bg=PANEL).pack(side="left")
        self._link(fold, "Detect", self.detect_again, bg=PANEL).pack(side="right")
        self._link(fold, "Choose…", self.choose_folder, bg=PANEL).pack(side="right", padx=(0, px(12)))
        self.folder_label = tk.Label(app, text="", font=self.f_small, bg=BOX, fg=TEXT, anchor="w", justify="left",
                                     padx=px(8), pady=px(5))
        self.folder_label.pack(fill="x", pady=(px(4), 0))
        self._wrap(self.folder_label)
        self.folder_how = tk.Label(app, text="", font=self.f_small, bg=PANEL, fg=DIM, anchor="w", justify="left")
        self.folder_how.pack(fill="x", pady=(px(4), 0))
        self._wrap(self.folder_how)
        row = tk.Frame(app, bg=PANEL)
        row.pack(fill="x", pady=(px(10), 0))
        self.send_button = self._button(row, "Send to iCloud for Windows", self.send, accent=True)
        self.send_button.pack(side="left")
        self.store_button = self._button(app, "Get iCloud for Windows (Microsoft Store)", up.open_store)

        web = self._panel(paths, "2", "iCloud website", "Opens icloud.com/photos in your browser and the photos in "
                          "Explorer, already selected. Sign in on the website yourself, then drag them onto the page. "
                          "With Advanced Data Protection, approve the web sign-in on your iPhone or Mac.")
        web.grid(row=0, column=1, sticky="nsew", padx=(px(6), 0))
        self._button(web, "Open iCloud website", self.website).pack(anchor="w", pady=(px(10), 0))

        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=px(16), pady=(px(12), 0))
        bar = tk.Frame(body, bg=BG)
        bar.pack(fill="x")
        tk.Label(bar, text="PHOTOS", font=self.f_head, fg=DIM, bg=BG).pack(side="left")
        self.count = tk.Label(bar, text="", font=self.f_small, fg=FAINT, bg=BG)
        self.count.pack(side="left", padx=(px(8), 0))
        for text, command in (("Clear", self.clear), ("Remove", self.remove_selected),
                              ("Add folder…", self.add_folder), ("Add photos…", self.add_files)):
            self._button(bar, text, command).pack(side="right", padx=(px(6), 0))

        self.warn = tk.Label(body, text="", font=self.f_small, fg=WARN, bg=BG, anchor="w", justify="left")
        self.warn.pack(fill="x", side="bottom", pady=(px(6), 0))  # packed before the list so it never gets squeezed
        self._wrap(self.warn)
        frame = tk.Frame(body, bg=BOX_LINE, padx=1, pady=1)
        frame.pack(fill="both", expand=True, pady=(px(8), 0))
        self.tree = ttk.Treeview(frame, columns=("name", "type", "size", "status"), show="headings",
                                 selectmode="extended")
        for col, label, width, stretch in (("name", "Name", 260, True), ("type", "Type", 60, False),
                                           ("size", "Size", 80, False), ("status", "Status", 220, False)):
            self.tree.heading(col, text=label, anchor="e" if col == "size" else "w")
            self.tree.column(col, width=px(width), stretch=stretch, anchor="e" if col == "size" else "w")
        self.tree.tag_configure("good", foreground=GOOD)
        self.tree.tag_configure("bad", foreground=ACCENT)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.bind("<Delete>", lambda e: self.remove_selected())
        self.empty = tk.Label(frame, text="Drop HEIC, JPEG or PNG photos or folders here\nor use Add photos…",
                              font=self.f_ui, fg=FAINT, bg=BOX, justify="center")
        self._refresh_list()

    # ---------------------------------------------------------------- list

    def say(self, text, color=DIM):
        self.status.config(text=text, fg=color)

    def add_paths(self, paths, recursive=False):
        photos, warnings = up.collect(paths, recursive)
        known = {os.path.normcase(str(p.path)) for p in self.photos}
        new = [p for p in photos if os.path.normcase(str(p.path)) not in known]
        self.photos += new
        for p in new:
            self.rows[id(p)] = self.tree.insert("", "end", values=self._values(p))
        if len(warnings) > 4:
            warnings = warnings[:3] + [f"…and {len(warnings) - 3} more skipped"]
        self.warn.config(text="\n".join(warnings))
        self._refresh_list()
        if new:
            self.say(f"Added {len(new)} photo{'s' if len(new) != 1 else ''}.")
        elif photos:
            self.say("Those photos are already in the list.")

    def _values(self, p: up.Photo):
        status = STATUS_TEXT.get(p.status, p.status)
        if p.status == "failed" and p.note:
            status += f": {p.note}"
        elif p.status == "ready" and p.note:
            status = p.note
        elif p.dest and p.dest.name != p.path.name:
            status += f", saved as {p.dest.name}"
        size = f"{p.size / 1e6:.1f} MB" if p.size >= 1e5 else f"{max(p.size / 1e3, 0.1):.1f} kB"
        return (p.path.name, p.kind, size, status)

    def _update_row(self, p: up.Photo, status: str | None = None):
        iid = self.rows.get(id(p))
        if not iid:
            return
        values = list(self._values(p))
        if status == "copying":
            values[3] = STATUS_TEXT["copying"]
        state = status or p.status
        tag = "good" if state in ("uploaded", "picked up", "already there") else "bad" if state == "failed" else ""
        self.tree.item(iid, values=values, tags=(tag,) if tag else ())

    def _refresh_list(self):
        if self.photos:
            self.empty.place_forget()
            total = sum(p.size for p in self.photos)
            self.count.config(text=f"{len(self.photos)} · {total / 1e6:.1f} MB")
        else:
            self.empty.place(relx=0.5, rely=0.55, anchor="center")
            self.count.config(text="")

    def add_files(self):
        from tkinter import filedialog
        files = filedialog.askopenfilenames(parent=self.root, title="Choose photos to upload", filetypes=[
            ("Photos (HEIC, HEIF, JPEG, PNG)", "*.heic *.heif *.jpg *.jpeg *.png"), ("All files", "*.*")])
        if files:
            self.add_paths(files)

    def add_folder(self):
        from tkinter import filedialog
        folder = filedialog.askdirectory(parent=self.root, title="Choose a folder of photos", mustexist=True)
        if folder:
            self.add_paths([folder])

    def remove_selected(self):
        if self.busy:
            return
        chosen = set(self.tree.selection())
        keep = []
        for p in self.photos:
            if self.rows.get(id(p)) in chosen:
                self.tree.delete(self.rows.pop(id(p)))
            else:
                keep.append(p)
        self.photos = keep
        self._refresh_list()

    def clear(self):
        if self.busy:
            return
        self.tree.delete(*self.tree.get_children())
        self.photos, self.rows = [], {}
        self.warn.config(text="")
        self._refresh_list()
        self.say("")

    # ---------------------------------------------------------------- path 1

    def refresh_target(self):
        self.target, why = up.current_target(self.settings)
        if self.target:
            self.folder_label.config(text=str(self.target.path), fg=TEXT)
            extra = " · Windows cloud-sync folder, upload state read per file" if self.target.cloud else ""
            self.folder_how.config(text=f"Folder {self.target.how}{extra}", fg=DIM)
            self.store_button.pack_forget()
        else:
            self.folder_label.config(text="No iCloud Photos folder found", fg=WARN)
            self.folder_how.config(text=why, fg=WARN)
            self.store_button.pack(anchor="w", pady=(self.px(8), 0))

    def choose_folder(self):
        from tkinter import filedialog, messagebox
        folder = filedialog.askdirectory(parent=self.root, mustexist=True,
                                         title="Choose iCloud for Windows' iCloud Photos folder")
        if not folder:
            return
        path = Path(folder)
        if not up.looks_like_icloud(path) and not up.in_sync_root(path) and not messagebox.askyesno(
                "Not an iCloud folder?", f"{path}\n\nThis doesn't look like iCloud Photos. Photos copied here are "
                "only uploaded if iCloud for Windows watches this folder.\n\nUse it anyway?", icon="warning",
                parent=self.root):
            return
        self.settings["upload_folder"] = str(path)
        up.save_settings(self.settings)
        self.refresh_target()
        self.say("Upload folder set. It's remembered until you click Detect.")

    def detect_again(self):
        self.settings.pop("upload_folder", None)
        up.save_settings(self.settings)
        self.refresh_target()
        self.say("Found iCloud for Windows' folder." if self.target else "iCloud for Windows' folder wasn't found.",
                 DIM if self.target else WARN)

    def send(self):
        from tkinter import messagebox
        if self.busy:
            return
        pending = [p for p in self.photos if p.status in ("ready", "failed")]
        if not pending:
            self.say("Add photos first." if not self.photos else "Everything in the list was already sent.")
            return
        self.refresh_target()
        if self.target is None:
            _, why = up.current_target(self.settings)
            if messagebox.askyesno("iCloud for Windows not found", f"{why}\n\nNothing was copied.\n\nOpen iCloud for "
                                   "Windows in the Microsoft Store?", icon="warning", parent=self.root):
                up.open_store()
            return
        self.busy = True
        self.send_button.config(state="disabled")
        self.say(f"Copying {len(pending)} photo{'s' if len(pending) != 1 else ''}…")
        threading.Thread(target=self._send_worker, args=(pending, self.target), daemon=True).start()

    def _send_worker(self, pending, target):
        try:
            up.send(pending, target, progress=lambda p, s: self.events.put(("row", p, s)))
        except up.Refused as e:
            self.events.put(("refused", str(e), None))
        except Exception as e:  # report anything unexpected instead of dying silently in a thread
            self.events.put(("refused", f"{type(e).__name__}: {e}", None))
        self.events.put(("sent", pending, None))

    def _after_send(self, pending):
        self.busy = False
        self.send_button.config(state="normal")
        copied = sum(p.status in up.WAITING for p in pending)
        there = sum(p.status == "already there" for p in pending)
        failed = sum(p.status == "failed" for p in pending)
        parts = [f"{copied} copied to iCloud for Windows"] + ([f"{there} already there"] if there else []) + \
                ([f"{failed} failed"] if failed else [])
        note = ""
        if copied and up.icloud_running() is False:
            note = " iCloud for Windows isn't running; they'll upload when it starts."
        self.say(", ".join(parts) + "." + note, ACCENT if failed else WARN if note else DIM)
        if copied:
            self.watch_until = time.monotonic() + WATCH_SECONDS
            self.root.after(2000, self._watch)

    def _watch(self):
        for p in up.check(self.photos):
            self._update_row(p)
        waiting = [p for p in self.photos if p.status in up.WAITING]
        if waiting and time.monotonic() < self.watch_until:
            self.root.after(2000, self._watch)
        elif waiting:
            self.say(f"{len(waiting)} photo(s) still waiting for iCloud for Windows; check its icon in the "
                     "notification area.", WARN)
        elif self.photos:
            self.say("iCloud for Windows has taken all copied photos.", GOOD)

    # ---------------------------------------------------------------- path 2 and footer

    def website(self):
        photos = list(self.photos)
        folders = up.open_website(photos)
        for p in photos:
            if p.status == "ready":
                p.note = "Shown in Explorer for icloud.com"
                self._update_row(p)
        where = f" and {len(folders)} folder{'s' if len(folders) != 1 else ''} in Explorer" if folders else ""
        self.say(f"Opened icloud.com/photos in your browser{where}. Sign in there yourself, then drag the "
                 "selected photos onto the page.")

    def open_log(self):
        path = up.log_path()
        if not path.exists():
            self.say("Nothing has been logged yet.")
            return
        subprocess.Popen(["notepad.exe", str(path)])

    def open_adp(self):
        import webbrowser
        webbrowser.open(up.ADP_URL, new=2)

    def _tick(self):
        if self.drop:
            while self.drop.queue:
                self.add_paths(self.drop.queue.pop(0))
        while True:
            try:
                kind, a, b = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "row":
                self._update_row(a, b)
            elif kind == "refused":
                from tkinter import messagebox
                messagebox.showwarning("Nothing was copied", a, parent=self.root)
            elif kind == "sent":
                for p in a:
                    self._update_row(p)
                self._after_send(a)
        self.root.after(100, self._tick)


if __name__ == "__main__":
    sys.exit(main())
