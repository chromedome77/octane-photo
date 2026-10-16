"""Tests for the iCloud uploader against stand-in folders (iCloud for Windows isn't needed).

    .venv\\Scripts\\python -m unittest discover -s tools\\icloud-uploader -v
"""
import csv
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import icloud_upload  # noqa: E402
import uploader as up  # noqa: E402


def make_photos(folder: Path) -> dict[str, Path]:
    from PIL import Image
    import pillow_heif
    folder.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 48), (180, 90, 40))
    files = {"jpg": folder / "a.jpg", "png": folder / "b.png", "heic": folder / "c.heic"}
    img.save(files["jpg"], quality=90)
    img.save(files["png"])
    pillow_heif.from_pillow(img).save(files["heic"], quality=80)
    (folder / "notes.txt").write_text("not a photo")
    img.save(folder / "fake.jpg", format="PNG")  # PNG data behind a .jpg name
    (folder / "desktop.ini").write_text("[.ShellClassInfo]")
    (folder / "sub").mkdir(exist_ok=True)
    img.save(folder / "sub" / "d.jpg")
    return files


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class UploaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="icloud-uploader-test-"))
        self.old_home = os.environ.get("OCTANE_ICLOUD_HOME")
        os.environ["OCTANE_ICLOUD_HOME"] = str(self.tmp / "home")
        self.src = self.tmp / "exports"
        self.files = make_photos(self.src)
        self.dest = self.tmp / "iCloud Photos stand-in"
        self.dest.mkdir()

    def tearDown(self):
        if self.old_home is None:
            os.environ.pop("OCTANE_ICLOUD_HOME", None)
        else:
            os.environ["OCTANE_ICLOUD_HOME"] = self.old_home
        shutil.rmtree(self.tmp, ignore_errors=True)

    def target(self):
        return up.Target(self.dest, "stand-in")

    def test_collect_accepts_photos_and_warns_on_the_rest(self):
        photos, warnings = up.collect([self.src])
        self.assertEqual([p.path.name for p in photos], ["a.jpg", "b.png", "c.heic"])
        self.assertEqual([p.kind for p in photos], ["JPEG", "PNG", "HEIF"])
        text = "\n".join(warnings)
        self.assertIn("notes.txt", text)
        self.assertIn("fake.jpg: the name says JPEG but the file is PNG data", text)
        self.assertIn("1 subfolder(s) not included", text)
        self.assertNotIn("desktop.ini", text)

    def test_collect_recursive_wildcards_and_duplicates(self):
        photos, _ = up.collect([self.src, self.files["jpg"]], recursive=True)
        self.assertEqual(sorted(p.path.name for p in photos), ["a.jpg", "b.png", "c.heic", "d.jpg"])
        photos, warnings = up.collect([str(self.src / "*.png"), str(self.src / "missing.jpg")])
        self.assertEqual([p.path.name for p in photos], ["b.png"])
        self.assertTrue(any("Not found" in w for w in warnings))

    def test_detect_layouts(self):
        none, v7, modern = self.tmp / "p0", self.tmp / "p7", self.tmp / "p14"
        none.mkdir()
        (v7 / "iCloud Photos" / "Uploads").mkdir(parents=True)
        (modern / "iCloud Photos").mkdir(parents=True)
        self.assertEqual(up.detect([none], registry=False), [])
        found = up.detect([v7], registry=False)
        self.assertEqual(found[0].path, v7 / "iCloud Photos" / "Uploads")
        self.assertIn("iCloud for Windows 7", found[0].how)
        self.assertEqual(up.detect([modern], registry=False)[0].path, modern / "iCloud Photos")

    def test_send_copies_exact_bytes_and_logs(self):
        before = {k: (digest(p), p.stat().st_mtime_ns) for k, p in self.files.items()}
        photos, _ = up.collect([self.src])
        up.send(photos, self.target())
        for p in photos:
            self.assertEqual(p.status, "copied")
            self.assertEqual(p.dest, self.dest / p.path.name)
            self.assertEqual(digest(p.dest), digest(p.path))
            self.assertEqual(p.dest.stat().st_mtime_ns, p.path.stat().st_mtime_ns)
        self.assertEqual({k: (digest(p), p.stat().st_mtime_ns) for k, p in self.files.items()}, before)
        self.assertEqual(list((up.data_dir() / "staging").iterdir()), [])
        rows = up.read_log(0)
        self.assertEqual([r["status"] for r in rows], ["copied"] * 3)
        self.assertEqual(rows[0]["method"], up.METHOD_APP)
        self.assertEqual(rows[0]["sha256"], digest(self.files["jpg"]))

    def test_send_again_skips_identical_and_renames_different(self):
        photos, _ = up.collect([self.files["jpg"]])
        up.send(photos, self.target())
        again, _ = up.collect([self.files["jpg"]])
        up.send(again, self.target())
        self.assertEqual(again[0].status, "already there")
        other = self.tmp / "other"
        other.mkdir()
        from PIL import Image
        Image.new("RGB", (32, 32), (0, 0, 255)).save(other / "a.jpg")
        different, _ = up.collect([other / "a.jpg"])
        up.send(different, self.target())
        self.assertEqual(different[0].status, "copied")
        self.assertEqual(different[0].dest.name, "a (2).jpg")
        self.assertEqual(digest(self.dest / "a.jpg"), digest(self.files["jpg"]))

    def test_refuses_without_a_folder(self):
        photos, _ = up.collect([self.src])
        with self.assertRaises(up.Refused):
            up.send(photos, None)
        with self.assertRaises(up.Refused):
            up.send(photos, up.Target(self.tmp / "missing", "gone"))
        self.assertFalse((self.tmp / "missing").exists())
        target, why = up.current_target({"upload_folder": str(self.tmp / "missing")})
        self.assertIsNone(target)
        self.assertIn("missing", why)

    def test_check_sees_pick_up(self):
        photos, _ = up.collect([self.files["png"]])
        up.send(photos, self.target())
        self.assertEqual(up.check(photos), [])
        photos[0].dest.rename(self.tmp / "taken.png")  # what iCloud does with an uploaded file
        self.assertEqual(up.check(photos), photos)
        self.assertEqual(photos[0].status, "picked up")
        self.assertEqual(up.read_log(1)[0]["status"], "picked up")

    def test_cli_send_and_refusal(self):
        code = icloud_upload.main(["--send", str(self.src), "--folder", str(self.dest)])
        self.assertEqual(code, 0)
        self.assertEqual(sorted(p.name for p in self.dest.iterdir()), ["a.jpg", "b.png", "c.heic"])
        code = icloud_upload.main(["--send", str(self.src), "--folder", str(self.tmp / "missing")])
        self.assertEqual(code, 1)
        self.assertFalse((self.tmp / "missing").exists())

    def test_sendto_shortcut(self):
        sendto = self.tmp / "SendTo"
        sendto.mkdir()
        link = up.install_sendto(sendto)
        self.assertEqual(link.name, up.SENDTO_NAME)
        script = "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:L); \"$($s.TargetPath)|$($s.Arguments)\""
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script], env=dict(os.environ, L=str(link)),
                             capture_output=True, text=True).stdout.strip()
        target, args = out.split("|", 1)
        self.assertTrue(target.lower().endswith("pythonw.exe"))
        self.assertIn("icloud_upload.py", args)
        self.assertTrue(up.uninstall_sendto(sendto))
        self.assertFalse(link.exists())


@unittest.skipUnless(sys.platform == "win32", "Windows only")
class CloudFilesTests(unittest.TestCase):
    def test_plain_file_is_not_a_placeholder(self):
        self.assertIsNone(up.cloud_sync_state(Path(__file__)))
        self.assertFalse(up.in_sync_root(Path(__file__).parent))

    def test_onedrive_file_reads_as_synced(self):
        """Read-only check of the Cloud Files calls on an existing OneDrive file; nothing is created there."""
        root = os.environ.get("OneDrive")
        if not root or not os.path.isdir(root):
            self.skipTest("no OneDrive folder")
        visible = (Path(d, n) for d, _, names in os.walk(root) for n in names)
        path = next((p for p in visible if not os.stat(p).st_file_attributes & 0x6), None)  # not hidden/system
        if path is None:
            self.skipTest("OneDrive folder has no ordinary files")
        self.assertTrue(up.in_sync_root(Path(root)))
        self.assertIn(up.cloud_sync_state(path), ("in sync", "syncing"))


if __name__ == "__main__":
    unittest.main()
