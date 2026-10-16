"""Publish a carousel with Meta's official Instagram API (Instagram API with Instagram Login). See README.md.

The tool only calls graph.instagram.com. It uses an Instagram User access token that the user generates for their own
Professional account in the Meta App Dashboard and pastes into the tool. No password is ever handled, and no
unofficial library or website automation is used. The token stays in the tool's data folder, encrypted for the
Windows user with DPAPI, and is never printed or logged.

Instagram only takes photos from a public URL. So while a post is being published, a local server on 127.0.0.1 serves
the slides under a random 32-byte path, reached through a temporary Cloudflare quick tunnel (cloudflared). The server
serves only those JPEGs and logs every request. The server and the tunnel shut down as soon as publishing finishes,
fails or times out.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from ctypes import wintypes
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from PIL import Image

import carousel as cr

GRAPH_URL = "https://graph.instagram.com"
API_VERSION = "v25.0"
MAX_SLIDES = 10  # the website takes 20
MIN_ASPECT, MAX_ASPECT = 4 / 5, 1.91
SHAPES = [s for s, (w, h) in cr.SHAPES.items() if MIN_ASPECT - 1e-3 <= w / h <= MAX_ASPECT + 1e-3]  # not 3:4
CAPTION_MAX, HASHTAGS_MAX, MENTIONS_MAX = 2200, 30, 20
IMAGE_MAX_BYTES = 8 * 1024 * 1024
REFRESH_AFTER = 24 * 3600  # Instagram refreshes a long-lived token once it is at least a day old
PUBLISH_TIMEOUT = 600.0  # the whole publish, in seconds; the tunnel closes when it runs out
TOKEN_FILE, LOG_FILE = "instagram-token.dpapi", "publish-log.txt"
CLOUDFLARED_RELEASES = "https://api.github.com/repos/cloudflare/cloudflared/releases/latest"
CLOUDFLARED_ASSET = "cloudflared-windows-amd64.exe"
CLOUDFLARED_SIGNER = "Cloudflare, Inc."
_RELEASE_PREFIX = "https://github.com/cloudflare/cloudflared/releases/download/"
_USER_AGENT = "Octane-Instagram-Carousel"
_CHECK_AGENT = "Octane tunnel check"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class ApiError(Exception):
    """A failed Instagram API call or publish step. The message is safe to show: it never contains the token."""

    def __init__(self, message: str, kind: str = "other", code=None, subcode=None):
        super().__init__(message)
        self.kind, self.code, self.subcode = kind, code, subcode  # kind: token, permission, rate, fetch, media, ...


class TunnelError(ApiError):
    def __init__(self, message: str):
        super().__init__(message, "tunnel")


# ---------------------------------------------------------------- limits

_HASHTAG = re.compile(r"(?<![\w&])#\w+")
_MENTION = re.compile(r"(?<![\w.@])@[\w.]+")


def caption_counts(caption: str) -> tuple[int, int, int]:
    """Characters, hashtags and @ mentions, as Instagram limits them."""
    return len(caption), len(_HASHTAG.findall(caption)), len(_MENTION.findall(caption))


def caption_problems(caption: str) -> list[str]:
    chars, tags, mentions = caption_counts(caption)
    problems = []
    if chars > CAPTION_MAX:
        problems.append(f"The caption has {chars:,} characters; Instagram allows {CAPTION_MAX:,}")
    if tags > HASHTAGS_MAX:
        problems.append(f"The caption has {tags} hashtags; Instagram allows {HASHTAGS_MAX}")
    if mentions > MENTIONS_MAX:
        problems.append(f"The caption has {mentions} @ mentions; Instagram allows {MENTIONS_MAX}")
    return problems


def slide_problems(files) -> list[str]:
    """What stops these slides from being published with the API: 1–10 JPEGs of at most 8 MB, 4:5 to 1.91:1."""
    files = [Path(f) for f in files]
    if not files:
        return ["There are no slides to publish"]
    problems = []
    if len(files) > MAX_SLIDES:
        problems.append(f"Instagram's API posts up to {MAX_SLIDES} slides and this carousel has {len(files)}; "
                        f"Open Instagram takes up to {cr.MAX_SLIDES}")
    for f in files:
        try:
            kind, size = cr.sniff(f), f.stat().st_size
            with Image.open(f) as im:
                w, h = im.size
        except OSError:
            problems.append(f"Can't read {f.name}")
            continue
        if kind != "JPEG":
            problems.append(f"{f.name} isn't a JPEG, and the API takes JPEG only")
        elif size > IMAGE_MAX_BYTES:
            problems.append(f"{f.name} is {size / 2**20:.1f} MB, and the API takes up to 8 MB")
        elif not MIN_ASPECT - 0.005 <= w / h <= MAX_ASPECT + 0.005:
            problems.append(f"{f.name} is {w} × {h}, but the API takes shapes from 4:5 to 1.91:1 "
                            f"(3:4 can only be posted with Open Instagram)")
    return problems


# ---------------------------------------------------------------- data folder, log

def token_path() -> Path:
    return cr.data_dir() / TOKEN_FILE


def log_path() -> Path:
    return cr.data_dir() / LOG_FILE


def redact(text: str, *hidden: str) -> str:
    for s in hidden:
        if s:
            text = text.replace(s, "[token]")
    return text


class Log:
    """Progress lines for the window or the console, also appended to publish-log.txt. Every line has the token
    removed first, in case an error message ever echoes it."""

    def __init__(self, echo=None, secret: str = "", path: Path | None = None):
        self.echo, self.hidden, self.path = echo, [secret], path or log_path()
        self.lock = threading.Lock()

    def __call__(self, message) -> None:
        message = redact(str(message), *self.hidden)
        with self.lock:
            if self.echo:
                self.echo(message)
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8", newline="\n") as f:
                    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}\n")
            except OSError:
                pass


# ---------------------------------------------------------------- DPAPI

_ENTROPY = b"Octane Instagram Carousel token v1"


class _Blob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _dpapi(name: str, data: bytes) -> bytes:
    crypt32, kernel32 = ctypes.WinDLL("crypt32", use_last_error=True), ctypes.WinDLL("kernel32")
    fn = getattr(crypt32, name)
    fn.argtypes = [ctypes.POINTER(_Blob), ctypes.c_void_p, ctypes.POINTER(_Blob), ctypes.c_void_p, ctypes.c_void_p,
                   wintypes.DWORD, ctypes.POINTER(_Blob)]
    fn.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    buf = ctypes.create_string_buffer(data, max(len(data), 1))
    ent = ctypes.create_string_buffer(_ENTROPY, len(_ENTROPY))
    blob_in = _Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    entropy = _Blob(len(_ENTROPY), ctypes.cast(ent, ctypes.POINTER(ctypes.c_char)))
    out = _Blob()
    try:
        # CRYPTPROTECT_UI_FORBIDDEN; the key belongs to this Windows user, so other accounts can't decrypt it
        if not fn(ctypes.byref(blob_in), None, ctypes.byref(entropy), None, None, 0x1, ctypes.byref(out)):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return ctypes.string_at(out.pbData, out.cbData)
        finally:
            kernel32.LocalFree(ctypes.cast(out.pbData, ctypes.c_void_p))
    finally:
        ctypes.memset(buf, 0, len(data))


def protect(data: bytes) -> bytes:
    """Encrypt for the current Windows user (CryptProtectData)."""
    return _dpapi("CryptProtectData", data)


def unprotect(blob: bytes) -> bytes:
    return _dpapi("CryptUnprotectData", blob)


# ---------------------------------------------------------------- account

@dataclass
class Account:
    user_id: str  # the Instagram professional account ID (user_id from GET /me), used for publishing
    username: str
    token: str = field(repr=False)
    saved: float = 0.0  # when the token was saved or last refreshed (Unix time)
    expires: float | None = None  # known once Instagram has refreshed it

    def describe(self) -> str:
        if self.expires:
            return f"@{self.username} · token valid until {time.strftime('%d %b %Y', time.localtime(self.expires))}"
        return f"@{self.username}"


def save_account(account: Account, path: Path | None = None) -> Path:
    path = path or token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps({"user_id": account.user_id, "username": account.username, "token": account.token,
                       "saved": account.saved, "expires": account.expires}).encode()
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(protect(data))
    os.replace(tmp, path)
    return path


def load_account(path: Path | None = None) -> Account | None:
    """The saved account, or None (nothing saved, or saved by another Windows user)."""
    path = path or token_path()
    try:
        data = json.loads(unprotect(path.read_bytes()))
        return Account(str(data["user_id"]), data["username"], data["token"], float(data.get("saved") or 0),
                       data.get("expires"))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def forget_account(path: Path | None = None) -> bool:
    path = path or token_path()
    if not path.exists():
        return False
    path.write_bytes(b"\0" * path.stat().st_size)
    path.unlink()
    return True


def connect(token: str, base: str | None = None) -> Account:
    """Check a pasted token with GET /me and return the account it belongs to (not saved yet)."""
    token = token.strip()
    if not token:
        raise ApiError("Paste the access token first", "token")
    if len(token) < 20 or any(c.isspace() for c in token):
        raise ApiError("That doesn't look like an access token. Copy the whole token from the Meta App Dashboard.",
                       "token")
    user_id, username = Graph(token, base).me()
    return Account(user_id, username, token, time.time())


def needs_refresh(account: Account, now: float | None = None) -> bool:
    return (now or time.time()) - account.saved >= REFRESH_AFTER


def refresh_account(account: Account, base: str | None = None, path: Path | None = None) -> Account:
    """Exchange the long-lived token for a fresh 60-day one (grant_type=ig_refresh_token) and save it."""
    token, expires_in = Graph(account.token, base).refresh()
    now = time.time()
    fresh = Account(account.user_id, account.username, token, now, now + expires_in if expires_in else None)
    save_account(fresh, path)
    return fresh


# ---------------------------------------------------------------- Graph API

def _check_base(url: str) -> str:
    """The token only ever goes to graph.instagram.com (or a mock Graph API on 127.0.0.1, in the tests)."""
    parts = urlsplit(url)
    if (parts.scheme, parts.hostname) in (("https", "graph.instagram.com"), ("http", "127.0.0.1")):
        return url.rstrip("/")
    raise ValueError("The access token is only sent to https://graph.instagram.com")


def _opener(url: str):
    if urlsplit(url).hostname == "127.0.0.1":  # never through a proxy
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def _explain(code, sub) -> tuple[str, str]:
    """Meta's error code and subcode as (kind, what to tell the user)."""
    if code in (190, 102):
        return "token", ("The access token is no longer valid: it expired, was revoked, or the account's password "
                         "changed. Generate a new one in the Meta App Dashboard and Connect again.")
    if sub == 2207051:
        return "rate", "Instagram has paused publishing for this account to protect against spam. Try again later."
    if sub == 2207042 or code in (4, 17, 32, 613):
        return "rate", ("Instagram's API limit is reached: its cap on posts in 24 hours (--account shows it), or its "
                        "limit on calls per hour. Try again later, or post on instagram.com.")
    if code in (10, 200) or (isinstance(code, int) and 200 < code < 300):
        return "permission", ("The token doesn't allow publishing. Generate it with the instagram_business_basic "
                              "and instagram_business_content_publish permissions, then Connect again.")
    if code == 9004 or sub == 2207052:
        return "fetch", "Instagram couldn't download the slides from the temporary tunnel."
    if sub == 2207003:
        return "fetch", "Instagram took too long to download the slides through the tunnel."
    if sub == 2207004:
        return "media", "A slide is larger than Instagram's 8 MB limit."
    if sub == 2207009:
        return "media", "Instagram's API takes shapes from 4:5 to 1.91:1."
    if sub == 2207010:
        return "caption", "The caption is over Instagram's limit of 2,200 characters, 30 hashtags and 20 @ mentions."
    if sub == 2207028:
        return "media", "A carousel needs 2 to 10 slides."
    if sub == 2207050:
        return "account", "Instagram says the account is restricted. Check the Instagram app."
    return "other", ""


def _api_error(body: bytes, status: int, token: str) -> ApiError:
    try:
        err = json.loads(body).get("error") or {}
    except (ValueError, AttributeError):
        err = {}
    if not isinstance(err, dict):
        err = {"message": str(err)}
    code, sub = err.get("code"), err.get("error_subcode")
    meta = str(err.get("error_user_msg") or err.get("message") or f"HTTP {status}").strip()
    kind, text = _explain(code, sub)
    ref = f"code {code}/{sub}" if sub else f"code {code}" if code is not None else f"HTTP {status}"
    message = f"{text} (Instagram: {meta}; {ref})" if text else f"Instagram refused the request: {meta} ({ref})"
    return ApiError(redact(message, token), kind, code, sub)


class Graph:
    """Calls to graph.instagram.com with the user's token. The token goes in the POST body, or the query of a GET,
    and never into a message, log line or exception."""

    def __init__(self, token: str, base: str | None = None, timeout: float = 60):
        self.token = token
        self.base = _check_base(base or GRAPH_URL)
        self.host = urlsplit(self.base).netloc
        self.timeout = timeout
        self._opener = _opener(self.base)

    def _url(self, path: str, versioned: bool) -> str:
        return f"{self.base}/{API_VERSION}/{path}" if versioned else f"{self.base}/{path}"

    def get(self, path: str, versioned: bool = True, **params) -> dict:
        query = urlencode({**params, "access_token": self.token})
        return self._call(urllib.request.Request(f"{self._url(path, versioned)}?{query}",
                                                 headers={"User-Agent": _USER_AGENT}))

    def post(self, path: str, **params) -> dict:
        body = urlencode({**params, "access_token": self.token}).encode()
        return self._call(urllib.request.Request(self._url(path, True), data=body, method="POST", headers={
            "Content-Type": "application/x-www-form-urlencoded", "User-Agent": _USER_AGENT}))

    def _call(self, request) -> dict:
        try:
            with self._opener.open(request, timeout=self.timeout) as r:
                body = r.read()
        except urllib.error.HTTPError as e:  # its URL may hold the token, so only the parsed body is kept
            try:
                body = e.read()
            except OSError:
                body = b""
            finally:
                e.close()
            raise _api_error(body, e.code, self.token) from None
        except (urllib.error.URLError, OSError) as e:
            reason = getattr(e, "reason", None) or e
            raise ApiError(redact(f"Can't reach {self.host}: {reason}", self.token), "network") from None
        try:
            data = json.loads(body)
        except ValueError:
            raise ApiError(f"{self.host} sent a reply that isn't JSON", "other") from None
        if not isinstance(data, dict):
            raise ApiError(f"{self.host} sent an unexpected reply", "other")
        if "error" in data:
            raise _api_error(body, 200, self.token)
        return data

    @staticmethod
    def _first(data: dict) -> dict:
        rows = data.get("data")
        return rows[0] if isinstance(rows, list) and rows and isinstance(rows[0], dict) else data

    def _id(self, data: dict) -> str:
        if not data.get("id"):
            raise ApiError(f"{self.host} didn't return an ID", "other")
        return str(data["id"])

    def me(self) -> tuple[str, str]:
        """(user_id, username) of the token's account."""
        row = self._first(self.get("me", fields="user_id,username"))
        if not row.get("user_id") or not row.get("username"):
            raise ApiError("Instagram didn't say which account this token belongs to", "token")
        return str(row["user_id"]), str(row["username"])

    def refresh(self) -> tuple[str, int]:
        data = self.get("refresh_access_token", versioned=False, grant_type="ig_refresh_token")
        if not data.get("access_token"):
            raise ApiError("Instagram didn't return a refreshed token", "token")
        return str(data["access_token"]), int(data.get("expires_in") or 0)

    def publishing_limit(self, ig_id: str) -> tuple[int, int]:
        """(posts used, posts allowed) in the current 24 hours."""
        row = self._first(self.get(f"{ig_id}/content_publishing_limit", fields="quota_usage,config"))
        config = row.get("config") if isinstance(row.get("config"), dict) else {}
        return int(row.get("quota_usage") or 0), int(config.get("quota_total") or 50)

    def create_image(self, ig_id: str, image_url: str, caption: str = "", carousel_item: bool = False) -> str:
        params = {"image_url": image_url}
        if carousel_item:
            params["is_carousel_item"] = "true"
        elif caption:
            params["caption"] = caption
        return self._id(self.post(f"{ig_id}/media", **params))

    def create_carousel(self, ig_id: str, children: list[str], caption: str = "") -> str:
        params = {"media_type": "CAROUSEL", "children": ",".join(children)}
        if caption:
            params["caption"] = caption
        return self._id(self.post(f"{ig_id}/media", **params))

    def status(self, container_id: str) -> tuple[str, str]:
        data = self.get(container_id, fields="status_code,status")
        return str(data.get("status_code") or ""), str(data.get("status") or "")

    def publish(self, ig_id: str, creation_id: str) -> str:
        return self._id(self.post(f"{ig_id}/media_publish", creation_id=creation_id))

    def permalink(self, media_id: str) -> str | None:
        return self.get(media_id, fields="permalink").get("permalink")


# ---------------------------------------------------------------- the slide server

def _clean(text: str, limit: int = 80) -> str:
    text = "".join(c if c.isprintable() else "?" for c in text)
    return text if len(text) <= limit else text[:limit - 1] + "…"


class _SlideHandler(BaseHTTPRequestHandler):
    server_version, sys_version = "Octane", ""
    timeout = 30

    def do_GET(self):
        self._serve(body=True)

    def do_HEAD(self):
        self._serve(body=False)

    def __getattr__(self, name):  # every other method gets the same 404
        if name.startswith("do_"):
            return self._refuse
        raise AttributeError(name)

    def send_error(self, code, message=None, explain=None):  # malformed requests too
        self._refuse()

    def log_message(self, *args):  # SlideServer keeps its own log
        pass

    def _serve(self, body: bool):
        slides = self.server.slides
        name, file = slides.routes.get(urlsplit(self.path).path, (None, None))
        if file is None:
            return self._refuse()
        data = file.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Robots-Tag", "noindex")
        self.end_headers()
        if body:
            self.wfile.write(data)
        slides.record(self, name, 200, len(data) if body else 0)

    def _refuse(self):
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()
        self.close_connection = True
        self.server.slides.record(self, None, 404, 0)


class SlideServer:
    """Serves only the given JPEGs, at http://127.0.0.1:<port>/<key>/01.jpg, 02.jpg, …, where key is 32 random
    bytes. Every other path and method gets a 404. Each request is logged, with the key left out."""

    def __init__(self, files, log=print):
        self.key = secrets.token_urlsafe(32)
        self.names = [f"{i:02d}.jpg" for i in range(1, len(files) + 1)]
        self.routes = {f"/{self.key}/{n}": (n, Path(f)) for n, f in zip(self.names, files)}
        self.log = log
        self.fetches: list[tuple[str | None, int, str]] = []  # (slide or None, status, user agent)
        self._lock = threading.Lock()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _SlideHandler)
        self.httpd.daemon_threads = True
        self.httpd.slides = self
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
        self.thread.start()
        self.closed = False

    def path(self, index: int) -> str:
        return f"/{self.key}/{self.names[index]}"

    def record(self, handler, name, status, size):
        headers = getattr(handler, "headers", None)  # missing when the request line itself was malformed
        agent = _clean(headers.get("User-Agent", "") if headers else "", 60) or "no user agent"
        who = _clean((headers.get("CF-Connecting-IP") if headers else None) or handler.client_address[0], 45)
        with self._lock:
            self.fetches.append((name, status, agent))
        if status == 200:
            what = f"{size / 1024:.0f} KB" if size else "headers only"
            self.log(f"Served {name} ({what}) to {agent} at {who}")
        else:
            method = _clean(getattr(handler, "command", None) or "?", 10)
            path = _clean((getattr(handler, "path", "") or "").replace(self.key, "…"))
            self.log(f"Refused {method} {path} with 404 ({agent} at {who})")

    def downloads(self) -> int:
        """Slides served to anyone but this PC's own check."""
        return sum(1 for name, status, agent in self.fetches if status == 200 and agent != _CHECK_AGENT)

    def close(self):
        if not self.closed:
            self.closed = True
            self.httpd.shutdown()
            self.httpd.server_close()
            self.thread.join(5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------- cloudflared

def cloudflared_dir() -> Path:
    return cr.data_dir() / "cloudflared"


def find_cloudflared() -> Path | None:
    """cloudflared.exe in the tool's own folder, else one on PATH. Either is checked by signer() before each use."""
    own = cloudflared_dir() / "cloudflared.exe"
    if own.is_file():
        return own
    found = shutil.which("cloudflared")
    return Path(found) if found else None


def signer(path: Path) -> tuple[str, str]:
    """(Authenticode status, signer certificate subject) from Windows, through Get-AuthenticodeSignature."""
    script = "$s = Get-AuthenticodeSignature -LiteralPath $env:OCT_FILE; \"$($s.Status)|$($s.SignerCertificate.Subject)\""
    env = {k: v for k, v in os.environ.items() if k.upper() != "PSMODULEPATH"}  # Windows PowerShell's own modules
    env["OCT_FILE"] = str(path)
    out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], env=env,
                         capture_output=True, text=True, timeout=120, creationflags=_NO_WINDOW)
    status, _, subject = out.stdout.strip().partition("|")
    return status.strip(), subject.strip()


def _organization(subject: str) -> str:
    m = re.search(r'(?:^|,\s*)O=(?:"([^"]*)"|([^,]*))', subject)
    return (m.group(1) or m.group(2) or "").strip() if m else ""


def verify_cloudflared(path: Path) -> str:
    """Raise unless path has a valid Authenticode signature from Cloudflare, Inc.; returns the subject."""
    try:
        status, subject = signer(path)
    except (OSError, subprocess.SubprocessError) as e:
        raise TunnelError(f"Couldn't check cloudflared's signature: {e}") from None
    if status != "Valid" or _organization(subject) != CLOUDFLARED_SIGNER:
        raise TunnelError(f"{path} isn't validly signed by {CLOUDFLARED_SIGNER} (signature: {status or 'none'}"
                          f"{', ' + subject if subject else ''}), so it wasn't run")
    return subject


@dataclass
class Release:
    tag: str
    url: str
    size: int
    sha256: str | None


def cloudflared_release() -> Release:
    """The latest official cloudflared release for 64-bit Windows, from Cloudflare's GitHub."""
    request = urllib.request.Request(CLOUDFLARED_RELEASES, headers={
        "Accept": "application/vnd.github+json", "User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=30) as r:
            data = json.load(r)
        asset = next(a for a in data["assets"] if a.get("name") == CLOUDFLARED_ASSET)
    except (OSError, ValueError, KeyError, StopIteration) as e:
        raise TunnelError(f"Couldn't look up the latest cloudflared release on GitHub: {e}") from None
    url = str(asset.get("browser_download_url") or "")
    if not url.startswith(_RELEASE_PREFIX):
        raise TunnelError(f"Unexpected download address for cloudflared: {url}")
    digest = str(asset.get("digest") or "")
    return Release(str(data.get("tag_name") or "?"), url, int(asset.get("size") or 0),
                   digest[7:].lower() if digest.startswith("sha256:") else None)


def download_cloudflared(release: Release, progress=None) -> Path:
    """Download cloudflared.exe into its own folder in the tool's data folder, then check its size, its SHA-256
    against GitHub's and its Authenticode signature. Anything that fails a check is deleted."""
    folder = cloudflared_dir()
    folder.mkdir(parents=True, exist_ok=True)
    part, target = folder / "cloudflared.exe.part", folder / "cloudflared.exe"
    digest, done, shown = hashlib.sha256(), 0, 0
    try:
        with urllib.request.urlopen(urllib.request.Request(release.url, headers={"User-Agent": _USER_AGENT}),
                                    timeout=60) as r, open(part, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress and (done - shown >= 5 << 20 or done == release.size):
                    shown = done
                    progress(f"Downloading cloudflared {release.tag}: {done / 2**20:.0f} of "
                             f"{release.size / 2**20:.0f} MB")
        if release.size and done != release.size:
            raise TunnelError(f"The download stopped at {done:,} of {release.size:,} bytes, so it was deleted")
        if release.sha256 and digest.hexdigest() != release.sha256:
            raise TunnelError("The download's SHA-256 doesn't match the one GitHub lists, so it was deleted")
    except OSError as e:
        part.unlink(missing_ok=True)
        raise TunnelError(f"Couldn't download cloudflared: {e}") from None
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    os.replace(part, target)
    try:
        verify_cloudflared(target)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    with open(folder / "source.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{release.tag}\n{release.url}\nsha256 {digest.hexdigest()}\n")
    return target


def _kill_with_us(proc) -> int | None:
    """Put proc in a job object that Windows kills when this process ends, so a crash can't leave the tunnel open."""
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)

        class Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class Extended(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", ctypes.c_ulonglong * 6),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = Extended()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if (k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))  # extended limits
                and k32.AssignProcessToJobObject(job, int(proc._handle))):
            return job
        k32.CloseHandle(job)
    except (OSError, AttributeError, ValueError):
        pass
    return None


_QUICK_URL = re.compile(r"https://(?:[a-z0-9]+-)+[a-z0-9]+\.trycloudflare\.com")


class QuickTunnel:
    """`cloudflared tunnel --url http://127.0.0.1:<port> --no-autoupdate`: a temporary public
    https://….trycloudflare.com address for the slide server, with no Cloudflare account. As a context manager it
    yields that address, and closing it stops cloudflared at once."""

    def __init__(self, port: int, log=print, exe: Path | None = None, timeout: float = 60):
        self.port, self.log, self.timeout = port, log, timeout
        self.exe = Path(exe) if exe else find_cloudflared()
        self.proc = None
        self.url: str | None = None
        self._job = None
        self._reader: threading.Thread | None = None
        self._lines: list[str] = []
        self._registered = False
        self._ready = threading.Event()

    def start(self) -> str:
        if self.exe is None:
            raise TunnelError("cloudflared.exe isn't installed, so there's no tunnel for Instagram to download the "
                              "slides through. Get it with Publish in the window, or --get-cloudflared.")
        verify_cloudflared(self.exe)
        self.log("Opening a temporary Cloudflare tunnel…")
        self.proc = subprocess.Popen([str(self.exe), "tunnel", "--url", f"http://127.0.0.1:{self.port}",
                                      "--no-autoupdate"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, creationflags=_NO_WINDOW)
        self._job = _kill_with_us(self.proc)
        self._reader = threading.Thread(target=self._read, args=(self.proc.stdout,), daemon=True)
        self._reader.start()
        deadline = time.monotonic() + self.timeout
        while not self._ready.wait(0.2):
            if self.proc.poll() is not None:
                raise TunnelError(f"cloudflared stopped before the tunnel opened: {self._tail()}")
            if time.monotonic() > deadline:
                raise TunnelError(f"The Cloudflare tunnel didn't open within {self.timeout:.0f} seconds: "
                                  f"{self._tail()}")
        self.log(f"Tunnel open at {self.url}")
        return self.url

    def _read(self, stream):
        try:
            for raw in stream:
                line = raw.decode("utf-8", "replace").rstrip()
                self._lines = (self._lines + [line])[-12:]
                if self.url is None and (m := _QUICK_URL.search(line)):
                    self.url = m.group(0)
                if "Registered tunnel connection" in line:
                    self._registered = True
                if self.url and self._registered:
                    self._ready.set()
        except (OSError, ValueError):  # the pipe closed
            pass

    def _tail(self) -> str:
        lines = [re.sub(r"^\S+\s+(INF|WRN|ERR)\s+", "", l) for l in self._lines if l.strip()]
        return _clean(" / ".join(lines[-3:]), 400) or "no output"

    def close(self):
        if self.proc is not None:
            running = self.proc.poll() is None
            if running:
                self.proc.terminate()
                try:
                    self.proc.wait(10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(5)
            if self._reader:
                self._reader.join(3)  # the pipe ends with the process
            if self.proc.stdout:
                self.proc.stdout.close()
            if running:
                self.log("Tunnel closed")
            self.proc = None
        if self._job:
            ctypes.WinDLL("kernel32").CloseHandle(wintypes.HANDLE(self._job))
            self._job = None

    def __enter__(self) -> str:
        try:
            return self.start()
        except BaseException:
            self.close()
            raise

    def __exit__(self, *exc):
        self.close()


def open_tunnel(port: int, log=print) -> QuickTunnel:
    """The tunnel publish() uses (the tests swap it for a local stand-in)."""
    return QuickTunnel(port, log)


def tunnel_problem(url: str, expected: bytes, log=print, wait: float = 20) -> str | None:
    """Fetch one slide through the tunnel from this PC, as a check, retrying while the new address spreads.
    None if it arrived intact, else what went wrong. Instagram uses its own DNS, so a failure here isn't fatal."""
    opener = _opener(url)
    deadline = time.monotonic() + wait
    problem = "no reply"
    while True:
        try:
            with opener.open(urllib.request.Request(url, headers={"User-Agent": _CHECK_AGENT}), timeout=15) as r:
                if r.read() == expected:
                    log("Checked from this PC: the tunnel serves the slides")
                    return None
                problem = "the tunnel served something else"
        except urllib.error.HTTPError as e:
            e.close()
            problem = f"HTTP {e.code}"
        except (urllib.error.URLError, OSError) as e:
            reason = getattr(e, "reason", e)
            if isinstance(reason, socket.gaierror):
                problem = (f"this PC's DNS doesn't resolve {urlsplit(url).hostname}; a DNS filter (NextDNS, a VPN's "
                           "blocker, Pi-hole…) may block trycloudflare.com")
            else:
                problem = str(reason)
        if time.monotonic() > deadline:
            log(f"Couldn't fetch a slide through the tunnel from this PC: {problem}. Instagram uses its own DNS, so "
                "it will try anyway.")
            return problem
        time.sleep(2)


# ---------------------------------------------------------------- publishing

@dataclass
class Published:
    media_id: str
    permalink: str | None
    slides: int
    downloads: int  # slide downloads served through the tunnel


_POLL = (1, 1, 2, 3, 5, 5, 10, 10, 15, 15, 30)  # images are usually FINISHED at once, so start quickly
POLL_LIMIT = 300  # Meta: poll a container for no more than 5 minutes


def _wait(graph: Graph, container: str, what: str, sleep, deadline: float, log) -> None:
    """Poll status_code until FINISHED, for at most POLL_LIMIT seconds (and never past the publish deadline)."""
    waited = 0
    for i in range(10_000):
        code, detail = graph.status(container)
        if code in ("FINISHED", "PUBLISHED"):
            return
        if code in ("ERROR", "EXPIRED"):
            raise ApiError(f"Instagram couldn't process {what}: {_clean(detail or code, 300)}", "media")
        if waited >= POLL_LIMIT or time.monotonic() > deadline:
            raise ApiError(f"Instagram was still processing {what} when the time ran out; nothing was posted",
                           "timeout")
        if i == 1:
            log(f"Waiting for Instagram to process {what}…")
        delay = min(_POLL[min(i, len(_POLL) - 1)], POLL_LIMIT - waited)
        sleep(delay)
        waited += delay


def publish(account: Account, files, caption: str = "", *, log=print, base: str | None = None, tunnel=None,
            sleep=time.sleep, timeout: float = PUBLISH_TIMEOUT) -> Published:
    """Post the slides publicly as one carousel (or one photo), through Meta's Content Publishing API:
    check the publishing limit, open the slide server and the tunnel, create one container per slide
    (is_carousel_item), then the CAROUSEL container with the caption, wait for FINISHED and media_publish.
    The server and the tunnel are closed as soon as that ends, however it ends."""
    files = [Path(f) for f in files]
    caption = caption.strip()
    problems = slide_problems(files) + caption_problems(caption)
    if problems:
        raise ApiError("; ".join(problems), "limits")
    deadline = time.monotonic() + timeout
    graph, ig = Graph(account.token, base), account.user_id
    used, total = graph.publishing_limit(ig)
    if used >= total:
        raise ApiError(f"@{account.username} has used all {total} API posts allowed in 24 hours. Try again later, "
                       f"or post on instagram.com.", "rate")
    log(f"Publishing limit: {used} of {total} API posts used in the last 24 hours")
    opener = tunnel or open_tunnel
    with SlideServer(files, log) as server, opener(server.port, log) as public:
        urls = [public.rstrip("/") + server.path(i) for i in range(len(files))]
        tunnel_problem(urls[0], files[0].read_bytes(), log)
        if len(files) == 1:
            log("Instagram is downloading the photo…")
            container = graph.create_image(ig, urls[0], caption)
        else:
            children = []
            for i, url in enumerate(urls, 1):
                if time.monotonic() > deadline:
                    raise ApiError("Publishing ran out of time; nothing was posted", "timeout")
                log(f"Instagram is downloading slide {i} of {len(urls)}…")
                children.append(graph.create_image(ig, url, carousel_item=True))
            for i, child in enumerate(children, 1):
                _wait(graph, child, f"slide {i}", sleep, deadline, log)
            log("Creating the carousel…")
            container = graph.create_carousel(ig, children, caption)
        _wait(graph, container, "the post", sleep, deadline, log)
        log("Publishing…")
        try:
            media_id = graph.publish(ig, container)
        except ApiError as e:
            if e.kind == "network":
                e.args = (f"{e}. The post may still have gone through, so check the profile before trying again.",)
            raise
        downloads = server.downloads()
    try:
        permalink = graph.permalink(media_id)
    except ApiError:
        permalink = None
    log(f"Published as @{account.username}: {permalink or 'media ' + media_id}")
    return Published(media_id, permalink, len(files), downloads)
