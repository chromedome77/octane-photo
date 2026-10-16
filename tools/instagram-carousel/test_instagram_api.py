"""Tests for publishing with Instagram's API, against a mock Graph API on 127.0.0.1. Nothing reaches Instagram.

    .venv\\Scripts\\python -m unittest discover -s tools\\instagram-carousel -v

The real-tunnel test only runs with OCTANE_IG_TUNNEL_TEST=1 and cloudflared installed. It opens a Cloudflare quick
tunnel, fetches a slide through it from this PC, and checks that the tunnel and the server are shut down again.
"""
import builtins
import contextlib
import getpass
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image

TOOL = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOL))
import carousel as cr  # noqa: E402
import instagram_api as api  # noqa: E402
import instagram_carousel  # noqa: E402

TOKEN = "IGAAT" + "q7" * 40 + "SECRET-TOKEN-ONE"  # distinctive, so a leak anywhere is easy to find
FRESH = "IGAAF" + "z9" * 40 + "SECRET-TOKEN-TWO"
IG_ID, MEDIA_ID = "17841400000000001", "18000000000000099"
PERMALINK = "https://www.instagram.com/p/OCTANETEST/"
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def no_sleep(_seconds):
    pass


@contextlib.contextmanager
def local_tunnel(port, log=print):
    """Stands in for the Cloudflare tunnel: the mock Graph API fetches from 127.0.0.1 directly."""
    log("(test) local stand-in for the tunnel")
    yield f"http://127.0.0.1:{port}"


def error(code, message, subcode=None):
    body = {"message": message, "type": "OAuthException", "code": code, "fbtrace_id": "AbCdEf"}
    if subcode:
        body["error_subcode"] = subcode
    return 400, {"error": body}


class MockGraph:
    """graph.instagram.com stand-in. It checks the token, downloads every image_url the way Instagram does, makes
    containers go IN_PROGRESS → FINISHED, refuses media_publish until a container is FINISHED, and records every
    request."""

    def __init__(self):
        self.tokens = {TOKEN, FRESH}
        self.quota_used, self.quota_total = 0, 50
        self.requests: list[tuple[str, str, dict, dict]] = []
        self.containers: dict[str, dict] = {}
        self.fetched: list[bytes] = []
        self.published: list[str] = []
        self.in_progress_polls = 1
        self.status_override = None
        self.instagram_cant_fetch = False
        self.publish_error = None
        self.echo_token = False
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.reply("GET", {})

            def do_POST(self):
                size = int(self.headers.get("Content-Length") or 0)
                self.reply("POST", {k: v[0] for k, v in parse_qs(self.rfile.read(size).decode()).items()})

            def reply(self, method, body):
                parts = urlsplit(self.path)
                query = {k: v[0] for k, v in parse_qs(parts.query).items()}
                mock.requests.append((method, parts.path, query, body))
                status, data = mock.route(method, parts.path, {**query, **body})
                raw = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def posts(self):
        return [r for r in self.requests if r[0] == "POST"]

    def _new(self, kind, **info) -> str:
        cid = f"1790000000000{len(self.containers):04d}"
        self.containers[cid] = dict(kind=kind, polls=0, status="IN_PROGRESS", **info)
        return cid

    def route(self, method, path, params):
        token = params.get("access_token")
        if token not in self.tokens:
            echoed = f" ({token})" if self.echo_token else ""
            return error(190, f"Error validating access token: Session has expired{echoed}.", 463)
        if path == "/refresh_access_token":
            if params.get("grant_type") != "ig_refresh_token":
                return error(100, "grant_type must be ig_refresh_token")
            return 200, {"access_token": FRESH, "token_type": "bearer", "expires_in": 5183944}
        if not path.startswith(f"/{api.API_VERSION}/"):
            return error(100, f"Unknown path {path}")
        rest = path[len(api.API_VERSION) + 2:]
        if rest == "me" and params.get("fields") == "user_id,username":
            return 200, {"user_id": IG_ID, "username": "octane_test", "id": "26000000000000001"}
        if rest == f"{IG_ID}/content_publishing_limit":
            return 200, {"data": [{"quota_usage": self.quota_used, "config": {"quota_total": self.quota_total,
                                                                               "quota_duration": 86400}}]}
        if rest == f"{IG_ID}/media" and method == "POST":
            if params.get("media_type") == "CAROUSEL":
                children = params.get("children", "").split(",")
                if any(c not in self.containers for c in children) or not 2 <= len(children) <= 10:
                    return error(100, "Carousels need at least 2 photos/videos and no more than 10", 2207028)
                return 200, {"id": self._new("carousel", children=children, caption=params.get("caption"))}
            url = params.get("image_url", "")
            try:
                if self.instagram_cant_fetch:
                    raise OSError("unreachable")
                with LOCAL.open(url, timeout=10) as r:
                    data, kind = r.read(), r.headers.get("Content-Type")
            except (urllib.error.URLError, OSError, ValueError):
                return error(9004, f"The media could not be fetched from this uri: {url}", 2207052)
            if kind != "image/jpeg" or not data.startswith(b"\xff\xd8\xff"):
                return error(36001, "The image format is not supported", 2207005)
            self.fetched.append(data)
            item = params.get("is_carousel_item") == "true"
            return 200, {"id": self._new("item" if item else "image", url=url, caption=params.get("caption"))}
        if rest == f"{IG_ID}/media_publish" and method == "POST":
            if self.publish_error:
                return self.publish_error
            container = self.containers.get(params.get("creation_id"))
            if not container or container["status"] != "FINISHED" or container["kind"] == "item":
                return error(9007, "The media is not ready for publishing, please wait for a moment", 2207027)
            self.published.append(params["creation_id"])
            self.quota_used += 1
            return 200, {"id": MEDIA_ID}
        if rest == MEDIA_ID and params.get("fields") == "permalink":
            return 200, {"permalink": PERMALINK, "id": MEDIA_ID}
        if rest in self.containers and params.get("fields", "").startswith("status_code"):
            container = self.containers[rest]
            container["polls"] += 1
            if self.status_override:
                return 200, {"status_code": self.status_override, "status": "Error: Media download has failed.",
                             "id": rest}
            if container["polls"] > self.in_progress_polls:
                container["status"] = "FINISHED"
            return 200, {"status_code": container["status"], "id": rest}
        return error(100, f"Unsupported {method} request")


class ApiTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="instagram-api-test-"))
        self.home = self.tmp / "home"
        self._env = os.environ.get("OCTANE_IG_HOME")
        os.environ["OCTANE_IG_HOME"] = str(self.home)
        self.mock = MockGraph()
        self.lines: list[str] = []

    def tearDown(self):
        self.mock.close()
        if self._env is None:
            os.environ.pop("OCTANE_IG_HOME", None)
        else:
            os.environ["OCTANE_IG_HOME"] = self._env
        shutil.rmtree(self.tmp, ignore_errors=True)

    def slides(self, n=3, shape="4:5", name="out") -> list[Path]:
        src = self.tmp / f"src-{name}"
        src.mkdir()
        photos = []
        for i in range(n):
            path = src / f"{i:02d}.png"
            Image.new("RGB", (1200, 1500), (40 + 15 * i, 90, 160)).save(path)
            photos.append(path)
        return cr.make(photos, cr.Settings(shape), self.tmp / name).files

    def account(self, token=TOKEN, saved=None) -> api.Account:
        return api.Account(IG_ID, "octane_test", token, time.time() if saved is None else saved)

    def publish(self, files, caption="", account=None, **kw):
        kw.setdefault("tunnel", local_tunnel)
        kw.setdefault("sleep", no_sleep)
        return api.publish(account or self.account(), files, caption, log=self.lines.append, base=self.mock.url, **kw)

    def assert_no_token(self, *texts):
        for text in texts:
            for secret in (TOKEN, FRESH):
                self.assertNotIn(secret, text)
                self.assertNotIn(secret[5:40], text)  # not even part of it


# ---------------------------------------------------------------- limits

class LimitTests(ApiTestCase):
    def test_api_shapes_exclude_3_4(self):
        self.assertEqual(api.SHAPES, ["4:5", "1:1", "1.91:1"])
        self.assertEqual(api.MAX_SLIDES, 10)

    def test_caption_limits(self):
        self.assertEqual(api.caption_problems("x" * 2200), [])
        self.assertIn("2,201 characters", api.caption_problems("x" * 2201)[0])
        tags = " ".join(f"#tag{i}" for i in range(30))
        self.assertEqual(api.caption_counts(tags)[1], 30)
        self.assertEqual(api.caption_problems(tags), [])
        self.assertIn("31 hashtags", api.caption_problems(tags + " #one_more")[0])
        self.assertEqual(api.caption_counts("mail me@example.com about C# or &#38;")[1:], (0, 0))
        mentions = " ".join(f"@friend.{i}" for i in range(21))
        self.assertIn("21 @ mentions", api.caption_problems(mentions)[0])

    def test_slide_limits(self):
        self.assertEqual(api.slide_problems(self.slides(3)), [])
        self.assertEqual(api.slide_problems(self.slides(1, "1.91:1", "wide")), [])
        tall = api.slide_problems(self.slides(2, "3:4", "tall"))
        self.assertEqual(len(tall), 2)
        self.assertIn("1080 × 1440", tall[0])
        many = api.slide_problems(self.slides(11, name="many"))
        self.assertTrue(many[0].startswith("Instagram's API posts up to 10 slides"))
        png = self.tmp / "really-a-png.jpg"
        Image.new("RGB", (1080, 1350)).save(png, "PNG")
        self.assertIn("isn't a JPEG", api.slide_problems([png])[0])
        self.assertEqual(api.slide_problems([]), ["There are no slides to publish"])

    def test_limits_stop_publishing_before_any_call(self):
        with self.assertRaises(api.ApiError) as caught:
            self.publish(self.slides(11), "hi")
        self.assertEqual(caught.exception.kind, "limits")
        with self.assertRaises(api.ApiError):
            self.publish(self.slides(2, "3:4", "tall"))
        with self.assertRaises(api.ApiError):
            self.publish(self.slides(2, name="ok"), "x" * 2201)
        self.assertEqual(self.mock.requests, [])


# ---------------------------------------------------------------- token storage

class TokenTests(ApiTestCase):
    def test_dpapi_round_trip(self):
        blob = api.protect(TOKEN.encode())
        self.assertNotIn(TOKEN.encode(), blob)
        self.assertEqual(api.unprotect(blob), TOKEN.encode())
        self.assertNotEqual(api.protect(TOKEN.encode()), blob)  # salted each time
        broken = bytearray(blob)
        broken[-5] ^= 0xFF
        with self.assertRaises(OSError):
            api.unprotect(bytes(broken))

    def test_saved_account_is_encrypted_and_forgotten(self):
        account = self.account()
        path = api.save_account(account)
        self.assertEqual(path, self.home / "instagram-token.dpapi")
        raw = path.read_bytes()
        for encoding in ("utf-8", "utf-16-le"):
            self.assertNotIn(TOKEN.encode(encoding), raw)
            self.assertNotIn(b"octane_test", raw)  # the whole record is encrypted
        self.assertEqual(api.load_account(), account)
        self.assert_no_token(repr(account), str(account), account.describe())
        self.assertTrue(api.forget_account())
        self.assertFalse(path.exists())
        self.assertIsNone(api.load_account())
        self.assertFalse(api.forget_account())
        path.write_bytes(b"not a DPAPI blob")
        self.assertIsNone(api.load_account())

    def test_connect_names_the_account(self):
        account = api.connect(f"  {TOKEN}\n", self.mock.url)
        self.assertEqual((account.user_id, account.username, account.token), (IG_ID, "octane_test", TOKEN))
        method, path, query, _ = self.mock.requests[0]
        self.assertEqual((method, path, query["fields"]), ("GET", f"/{api.API_VERSION}/me", "user_id,username"))
        with self.assertRaises(api.ApiError) as caught:
            api.connect("IGAAexpired" + "0" * 30, self.mock.url)
        self.assertEqual(caught.exception.kind, "token")
        self.assertIn("Connect again", str(caught.exception))
        with self.assertRaises(api.ApiError):
            api.connect("not a token", self.mock.url)

    def test_refresh_long_lived_token(self):
        old = self.account(saved=time.time() - 2 * 86400)
        self.assertTrue(api.needs_refresh(old))
        self.assertFalse(api.needs_refresh(self.account()))
        fresh = api.refresh_account(old, self.mock.url)
        self.assertEqual(fresh.token, FRESH)
        self.assertAlmostEqual(fresh.expires - time.time(), 5183944, delta=60)
        self.assertEqual(api.load_account().token, FRESH)
        _, path, query, _ = self.mock.requests[-1]
        self.assertEqual((path, query["grant_type"]), ("/refresh_access_token", "ig_refresh_token"))
        self.assertIn("token valid until", fresh.describe())

    def test_token_only_goes_to_graph_instagram_com(self):
        for bad in ("https://evil.example", "http://graph.instagram.com", "https://graph.instagram.com.evil.example"):
            with self.assertRaises(ValueError):
                api.Graph(TOKEN, bad)
        self.assertEqual(api.Graph(TOKEN).base, "https://graph.instagram.com")

    def test_errors_never_carry_the_token(self):
        self.mock.echo_token = True
        self.mock.tokens = set()
        with self.assertRaises(api.ApiError) as caught:
            api.Graph(TOKEN, self.mock.url).me()
        self.assertIn("[token]", str(caught.exception))
        self.assert_no_token(str(caught.exception), repr(caught.exception))
        self.assertTrue(caught.exception.__suppress_context__)  # the HTTPError, whose URL holds the token, is dropped
        log = api.Log(self.lines.append, TOKEN, self.tmp / "log.txt")
        log(f"something mentioned {TOKEN}")
        self.assert_no_token(self.lines[-1], (self.tmp / "log.txt").read_text("utf-8"))


# ---------------------------------------------------------------- the slide server

class SlideServerTests(ApiTestCase):
    def fetch(self, url, method="GET"):
        try:
            with LOCAL.open(urllib.request.Request(url, method=method), timeout=5) as r:
                return r.status, r.read(), r.headers
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read(), e.headers

    def test_serves_only_the_slides(self):
        files = self.slides(2)
        with api.SlideServer(files, self.lines.append) as server:
            self.assertEqual(server.httpd.server_address[0], "127.0.0.1")
            self.assertGreaterEqual(len(server.key), 43)  # 32 random bytes, URL-safe base64
            base = f"http://127.0.0.1:{server.port}"
            for i, f in enumerate(files):
                status, body, headers = self.fetch(base + server.path(i))
                self.assertEqual((status, body, headers["Content-Type"]), (200, f.read_bytes(), "image/jpeg"))
            status, body, headers = self.fetch(base + server.path(0), "HEAD")
            self.assertEqual((status, body, int(headers["Content-Length"])), (200, b"", files[0].stat().st_size))
            for path in ("/", "/01.jpg", f"/{server.key}", f"/{server.key}/", f"/{server.key}/03.jpg",
                         f"/{server.key}/../carousel.py", f"/{server.key}/%2e%2e/carousel.py",
                         f"/{server.key[:-1]}/01.jpg", f"/{server.key}/01.JPG", "/favicon.ico",
                         f"/{server.key}/{files[0].name}/../instagram_api.py"):
                self.assertEqual(self.fetch(base + path)[0], 404, path)
            for method in ("POST", "PUT", "DELETE", "OPTIONS", "PATCH", "PROPFIND"):
                self.assertEqual(self.fetch(base + server.path(0), method)[0], 404, method)
            self.assertEqual(server.downloads(), 3)
        log = "\n".join(self.lines)
        self.assertNotIn(server.key, log)
        self.assertEqual(log.count("Served 01.jpg"), 2)
        self.assertEqual(log.count("Refused"), 17)
        with self.assertRaises(urllib.error.URLError):  # shut down: nothing listens any more
            LOCAL.open(base + server.path(0), timeout=3)
        self.assertFalse(server.thread.is_alive())

    def test_each_server_gets_a_new_key(self):
        files = self.slides(1)
        with api.SlideServer(files, self.lines.append) as a, api.SlideServer(files, self.lines.append) as b:
            self.assertNotEqual(a.key, b.key)
            self.assertNotEqual(a.port, b.port)

    def test_tunnel_output_parsing(self):
        tunnel = api.QuickTunnel(1234, self.lines.append, exe=Path("cloudflared.exe"))
        lines = [b"2026-10-16T10:00:00Z INF Requesting new quick Tunnel on trycloudflare.com...\n",
                 b'2026-10-16T10:00:01Z ERR failed to reach "https://api.trycloudflare.com/tunnel"\n',
                 b"2026-10-16T10:00:02Z INF |  https://quiet-river-lamp-boat.trycloudflare.com          |\n",
                 b"2026-10-16T10:00:03Z INF Registered tunnel connection connIndex=0 protocol=quic\n"]
        tunnel._read(io.BytesIO(b"".join(lines)))
        self.assertEqual(tunnel.url, "https://quiet-river-lamp-boat.trycloudflare.com")
        self.assertTrue(tunnel._ready.is_set())
        missing = api.QuickTunnel(1234, self.lines.append)
        missing.exe = None
        with self.assertRaises(api.TunnelError) as caught:
            missing.start()
        self.assertIn("cloudflared.exe isn't installed", str(caught.exception))

    def test_signature_subject_parsing(self):
        subject = 'CN="Cloudflare, Inc.", O="Cloudflare, Inc.", L=San Francisco, S=California, C=US'
        self.assertEqual(api._organization(subject), "Cloudflare, Inc.")
        self.assertEqual(api._organization("CN=Someone Else, O=Cloudflare Fake Ltd, C=US"), "Cloudflare Fake Ltd")
        self.assertEqual(api._organization(""), "")

    def test_unsigned_cloudflared_is_refused(self):
        fake = self.tmp / "cloudflared.exe"
        shutil.copy(sys.executable, fake)  # signed, but by the Python Software Foundation
        with self.assertRaises(api.TunnelError) as caught:
            api.verify_cloudflared(fake)
        self.assertIn("isn't validly signed by Cloudflare, Inc.", str(caught.exception))
        fake.write_bytes(b"MZ not really a program")
        with self.assertRaises(api.TunnelError):
            api.verify_cloudflared(fake)


# ---------------------------------------------------------------- publishing

class PublishTests(ApiTestCase):
    def test_publish_carousel(self):
        files = self.slides(3)
        result = self.publish(files, "  Autumn light #octane @friend  ")
        self.assertEqual((result.media_id, result.permalink, result.slides), (MEDIA_ID, PERMALINK, 3))
        self.assertEqual(result.downloads, 3)  # Instagram's three downloads; this PC's own check isn't counted
        self.assertEqual(self.mock.fetched, [f.read_bytes() for f in files])  # in carousel order
        items = [c for c in self.mock.containers.values() if c["kind"] == "item"]
        carousel = next(c for c in self.mock.containers.values() if c["kind"] == "carousel")
        self.assertEqual(len(items), 3)
        self.assertTrue(all(c["caption"] is None for c in items))
        self.assertEqual(carousel["caption"], "Autumn light #octane @friend")
        self.assertEqual(carousel["children"], [cid for cid, c in self.mock.containers.items() if c["kind"] == "item"])
        self.assertEqual(len(self.mock.published), 1)
        calls = [(m, p.rsplit("/", 1)[-1]) for m, p, q, b in self.mock.requests if not p.endswith(tuple(
            self.mock.containers))]
        self.assertEqual(calls[0], ("GET", "content_publishing_limit"))  # checked first
        self.assertEqual(calls[-2:], [("POST", "media_publish"), ("GET", MEDIA_ID)])
        for method, path, query, body in self.mock.posts():
            self.assertNotIn("access_token", query)  # the token goes in the body, never the URL
            self.assertEqual(body["access_token"], TOKEN)
        urls = [c["url"] for c in items]
        self.assertTrue(all(u.endswith(f"/{i:02d}.jpg") for i, u in enumerate(urls, 1)))
        with self.assertRaises(urllib.error.URLError):  # the slide server is gone
            LOCAL.open(urls[0], timeout=3)
        log = "\n".join(self.lines)
        self.assertIn("Served 01.jpg", log)
        self.assertIn("Checked from this PC", log)
        self.assertIn(f"Published as @octane_test: {PERMALINK}", log)
        self.assert_no_token(log)

    def test_single_photo_is_a_plain_post(self):
        result = self.publish(self.slides(1), "One")
        self.assertEqual(result.permalink, PERMALINK)
        (container,) = self.mock.containers.values()
        self.assertEqual((container["kind"], container["caption"]), ("image", "One"))

    def test_expired_token(self):
        with self.assertRaises(api.ApiError) as caught:
            self.publish(self.slides(2), account=self.account("IGAAexpired" + "0" * 30))
        self.assertEqual((caught.exception.kind, caught.exception.code), ("token", 190))
        self.assertIn("Generate a new one in the Meta App Dashboard", str(caught.exception))
        self.assertEqual(self.mock.posts(), [])

    def test_rate_limits(self):
        self.mock.quota_used = 50
        with self.assertRaises(api.ApiError) as caught:
            self.publish(self.slides(2))
        self.assertEqual(caught.exception.kind, "rate")
        self.assertIn("all 50 API posts", str(caught.exception))
        self.assertEqual(self.mock.posts(), [])  # stopped before any container
        self.mock.quota_total = 100  # Meta's docs give 50 and 100; the tool goes by what the API reports
        self.publish(self.slides(2, name="hundred"))
        self.assertIn("Publishing limit: 50 of 100 API posts", "\n".join(self.lines))
        self.mock.quota_used = 0
        self.mock.publish_error = error(9, "You reached maximum number of posts", 2207042)
        with self.assertRaises(api.ApiError) as caught:
            self.publish(self.slides(2, name="again"))
        self.assertEqual(caught.exception.kind, "rate")
        self.assertIn("cap on posts in 24 hours", str(caught.exception))

    def test_unreachable_url(self):
        self.mock.instagram_cant_fetch = True
        ports = []

        @contextlib.contextmanager
        def tunnel(port, log):
            ports.append(port)
            yield f"http://127.0.0.1:{port}"
        with self.assertRaises(api.ApiError) as caught:
            self.publish(self.slides(2), tunnel=tunnel)
        self.assertEqual((caught.exception.kind, caught.exception.subcode), ("fetch", 2207052))
        self.assertIn("couldn't download the slides", str(caught.exception))
        with self.assertRaises(urllib.error.URLError):  # closed even though publishing failed
            LOCAL.open(f"http://127.0.0.1:{ports[0]}/", timeout=3)

    def test_tunnel_failure_closes_the_server(self):
        ports = []

        def tunnel(port, log):
            ports.append(port)
            raise api.TunnelError("cloudflared stopped before the tunnel opened")
        with self.assertRaises(api.TunnelError):
            self.publish(self.slides(2), tunnel=tunnel)
        with self.assertRaises(urllib.error.URLError):
            LOCAL.open(f"http://127.0.0.1:{ports[0]}/", timeout=3)

    def test_polls_until_finished(self):
        self.mock.in_progress_polls = 3
        delays = []
        self.publish(self.slides(2), sleep=delays.append)
        carousel = next(c for c in self.mock.containers.values() if c["kind"] == "carousel")
        self.assertEqual(carousel["polls"], 4)
        self.assertEqual(delays[:3], [1, 1, 2])

    def test_polling_stops_after_five_minutes(self):
        self.mock.in_progress_polls = 10 ** 6
        delays = []
        with self.assertRaises(api.ApiError) as caught:
            self.publish(self.slides(2), sleep=delays.append)
        self.assertEqual(caught.exception.kind, "timeout")
        self.assertEqual(sum(delays), api.POLL_LIMIT)  # Meta: no more than 5 minutes per container
        self.assertLessEqual(max(delays), 30)
        self.assertEqual(self.mock.published, [])

    def test_processing_error_and_timeout(self):
        self.mock.status_override = "ERROR"
        with self.assertRaises(api.ApiError) as caught:
            self.publish(self.slides(2))
        self.assertIn("Media download has failed", str(caught.exception))
        self.assertEqual(self.mock.published, [])
        self.mock.status_override = None
        self.mock.in_progress_polls = 10 ** 6
        with self.assertRaises(api.ApiError) as caught:
            self.publish(self.slides(2, name="slow"), sleep=lambda s: time.sleep(0.05), timeout=0.3)
        self.assertEqual(caught.exception.kind, "timeout")
        self.assertIn("nothing was posted", str(caught.exception))


# ---------------------------------------------------------------- command line

class CommandLineTests(ApiTestCase):
    def setUp(self):
        super().setUp()
        self.patches = [(api, "GRAPH_URL", self.mock.url), (api, "open_tunnel", local_tunnel),
                        (api, "find_cloudflared", lambda: Path("cloudflared.exe")),
                        (getpass, "getpass", lambda prompt="": TOKEN), (builtins, "input", lambda prompt="": "y")]
        self.saved = [(obj, name, getattr(obj, name)) for obj, name, _ in self.patches]
        for obj, name, value in self.patches:
            setattr(obj, name, value)
        self.output = []

    def tearDown(self):
        for obj, name, value in self.saved:
            setattr(obj, name, value)
        super().tearDown()

    def run_cli(self, *args) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = instagram_carousel.main([str(a) for a in args])
        self.output.append(out.getvalue())
        return code, out.getvalue()

    def photos(self, n=2) -> Path:
        folder = self.tmp / f"photos{n}"
        folder.mkdir()
        for i in range(n):
            Image.new("RGB", (1600, 2000), (200, 60 + 10 * i, 30)).save(folder / f"{i:02d}.jpg", quality=90)
        return folder

    def test_connect_publish_forget(self):
        code, out = self.run_cli("--connect")
        self.assertEqual(code, 0, out)
        self.assertIn("Connected as @octane_test", out)
        self.assertTrue((self.home / "instagram-token.dpapi").exists())
        code, out = self.run_cli("--account")
        self.assertEqual(code, 0, out)
        self.assertIn("API posts in the last 24 hours: 0 of 50", out)

        photos = self.photos(3)
        code, out = self.run_cli("--make", photos, "--publish", "--caption", "Three #octane", "--out",
                                 self.tmp / "unconfirmed")
        self.assertEqual(code, 2, out)
        self.assertIn("Post publicly to Instagram as @octane_test?", out)
        self.assertIn("3 slides, 4:5 (1080 × 1350 px)", out)
        self.assertIn("“Three #octane”", out)
        self.assertIn("Run it again with --yes", out)
        self.assertEqual(self.mock.posts(), [])  # nothing sent without --yes

        code, out = self.run_cli("--make", photos, "--publish", "--caption", "Three #octane", "--yes", "--out",
                                 self.tmp / "posted")
        self.assertEqual(code, 0, out)
        self.assertIn(f"Posted 3 slide(s) as @octane_test: {PERMALINK}", out)
        self.assertEqual(len(self.mock.published), 1)
        log = (self.home / "publish-log.txt").read_text("utf-8")
        self.assertIn("Served 03.jpg", log)

        code, out = self.run_cli("--forget-token")
        self.assertIn("Deleted the saved token for @octane_test", out)
        self.assertFalse((self.home / "instagram-token.dpapi").exists())
        code, out = self.run_cli("--make", photos, "--publish", "--yes")
        self.assertEqual(code, 1)
        self.assertIn("no Instagram account is connected", out)

        everything = "\n".join(self.output) + log
        for f in self.home.rglob("*"):
            if f.is_file():
                everything += f.read_bytes().decode("utf-8", "replace")
        self.assert_no_token(everything)

    def test_cli_enforces_api_limits(self):
        api.save_account(self.account())
        code, out = self.run_cli("--make", self.photos(2), "--aspect", "3:4", "--publish", "--yes", "--out",
                                 self.tmp / "tall")
        self.assertEqual(code, 1)
        self.assertIn("use --aspect 4:5, 1:1, 1.91:1", out)
        self.assertFalse((self.tmp / "tall").exists())  # nothing made
        code, out = self.run_cli("--make", self.photos(11), "--publish", "--yes", "--out", self.tmp / "many")
        self.assertEqual(code, 1)
        self.assertIn("this would make 11", out)
        caption = self.tmp / "caption.txt"
        caption.write_text(" ".join(f"#t{i}" for i in range(31)), "utf-8")
        code, out = self.run_cli("--make", self.photos(1), "--publish", "--caption-file", caption, "--yes")
        self.assertEqual(code, 1)
        self.assertIn("31 hashtags", out)
        self.assertEqual(self.mock.requests, [])
        with self.assertRaises(SystemExit):  # --publish only goes with --make
            self.run_cli("--publish", self.photos(3))

    def test_cli_expired_token(self):
        api.save_account(self.account("IGAAexpired" + "0" * 30))
        code, out = self.run_cli("--make", self.photos(2), "--publish", "--yes", "--out", self.tmp / "x")
        self.assertEqual(code, 1)
        self.assertIn("Not published: The access token is no longer valid", out)
        self.assertIn("Connect again", out)
        self.assert_no_token(out)

    def test_cli_refreshes_a_day_old_token(self):
        api.save_account(self.account(saved=time.time() - 3 * 86400))
        code, out = self.run_cli("--account")
        self.assertEqual(code, 0, out)
        self.assertIn("Refreshed the access token", out)
        self.assertEqual(api.load_account().token, FRESH)
        self.assert_no_token(out)

    def test_cli_without_cloudflared(self):
        api.save_account(self.account())
        api.find_cloudflared = lambda: None
        code, out = self.run_cli("--make", self.photos(2), "--publish", "--yes", "--out", self.tmp / "x")
        self.assertEqual(code, 1)
        self.assertIn("--get-cloudflared --yes", out)
        self.assertEqual(self.mock.posts(), [])


# ---------------------------------------------------------------- a real Cloudflare quick tunnel (opt-in)

@unittest.skipUnless(os.environ.get("OCTANE_IG_TUNNEL_TEST") == "1",
                     "set OCTANE_IG_TUNNEL_TEST=1 to open a real Cloudflare quick tunnel")
class RealTunnelTest(unittest.TestCase):
    def test_quick_tunnel_serves_the_slide_then_closes(self):
        exe = api.find_cloudflared()  # the real data folder: OCTANE_IG_HOME isn't overridden here
        if exe is None:
            self.skipTest("cloudflared isn't installed")
        tmp = Path(tempfile.mkdtemp(prefix="instagram-tunnel-test-"))
        lines: list[str] = []
        log = lambda m: (lines.append(m), print(m))  # noqa: E731
        try:
            src = tmp / "a.png"
            Image.new("RGB", (1200, 1500), (30, 120, 200)).save(src)
            slide = cr.make([src], cr.Settings("4:5"), tmp / "out").files[0]
            with api.SlideServer([slide], log) as server:
                tunnel = api.QuickTunnel(server.port, log, exe=exe)
                with tunnel as public:
                    self.assertRegex(public, r"^https://[a-z0-9-]+\.trycloudflare\.com$")
                    pid = tunnel.proc.pid
                    url = public + server.path(0)
                    problem = api.tunnel_problem(url, slide.read_bytes(), log, wait=90)
                    if problem is None:
                        try:
                            urllib.request.urlopen(f"{public}/{'x' * 43}/01.jpg", timeout=20)
                            self.fail("a wrong key was served")
                        except urllib.error.HTTPError as e:
                            e.close()
                            self.assertEqual(e.code, 404)
                self.assertIsNone(tunnel.proc)
                running = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True,
                                         text=True).stdout
                self.assertNotIn("cloudflared", running.lower())
                if problem is None:
                    time.sleep(3)
                    try:
                        with urllib.request.urlopen(url, timeout=20) as r:
                            self.assertNotEqual(r.read(), slide.read_bytes(), "the tunnel still serves the slide")
                    except (urllib.error.URLError, OSError):
                        pass  # Cloudflare answers 530 (or nothing) once the tunnel is gone
            with self.assertRaises(urllib.error.URLError):
                LOCAL.open(f"http://127.0.0.1:{server.port}{server.path(0)}", timeout=3)
            if problem and "DNS" in problem:  # opened and closed fine, but this PC can't look the address up
                self.skipTest(f"the tunnel opened and closed, but no fetch from this PC: {problem}")
            self.assertIsNone(problem, "couldn't fetch the slide through the tunnel from this PC")
            self.assertIn("Served 01.jpg", "\n".join(lines))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
