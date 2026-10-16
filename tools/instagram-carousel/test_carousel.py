"""Tests for the Instagram carousel tool with real JPEG, PNG and HEIC files (nothing is uploaded anywhere).

    .venv\\Scripts\\python -m unittest discover -s tools\\instagram-carousel -v
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pillow_heif
from PIL import Image

TOOL = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOL))
import carousel as cr  # noqa: E402
import instagram_carousel  # noqa: E402

try:
    sys.path.insert(1, str(TOOL.parents[1]))
    import display_color  # Octane's ICC writer, used read-only for a real Display P3 profile
except ImportError:
    display_color = None

P3_TO_SRGB = np.array([[1.2249, -0.2247, 0.0], [-0.0420, 1.0419, 0.0], [-0.0197, -0.0786, 1.0979]])  # published


def srgb_decode(v):
    v = np.asarray(v, dtype=float) / 255
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def srgb_encode(v):
    v = np.clip(v, 0, 1)
    return np.round(255 * np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CarouselTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="instagram-carousel-test-"))
        self.src = self.tmp / "exports"
        self.src.mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def photo(self, name, size=(1600, 1200), colour=(180, 90, 40), **save):
        path = self.src / name
        img = save.pop("image", None) or Image.new("RGB", size, colour)
        if path.suffix == ".heic":
            pillow_heif.from_pillow(img).save(path, quality=90, **save)
        else:
            img.save(path, **save)
        return path

    # ---------------------------------------------------------------- input

    def test_collect_keeps_order_and_warns(self):
        b = self.photo("b.png")
        a = self.photo("a.jpg")
        c = self.photo("c.heic")
        (self.src / "notes.txt").write_text("x")
        self.photo("fake.jpg", format="PNG")
        (self.src / "sub").mkdir()
        photos, notes = cr.collect([b, a, self.src])
        self.assertEqual([p.name for p in photos], ["b.png", "a.jpg", "c.heic"])  # given order, then the folder's
        text = "\n".join(notes)
        self.assertIn("notes.txt", text)
        self.assertIn("fake.jpg: the name says JPEG but the file is PNG data", text)
        self.assertIn("1 subfolder(s) not included", text)
        self.assertEqual(c, photos[2])

    def test_load_orientation_and_greyscale(self):
        exif = Image.Exif()
        exif[0x0112] = 6  # stored sideways, shown turned 90 degrees clockwise
        turned = self.photo("turned.jpg", size=(1200, 1600), exif=exif.tobytes())
        src = cr.load(turned)
        self.assertEqual(src.image.size, (1600, 1200))
        self.assertEqual(src.full_size, (1600, 1200))
        grey = self.src / "grey.png"
        Image.fromarray(np.full((40, 30), 40000, np.uint16)).save(grey)  # 16-bit greyscale
        g = cr.load(grey)
        self.assertEqual(g.space, "black and white")
        self.assertEqual(g.to_srgb(g.image).getpixel((0, 0)), (156, 156, 156))  # 40000 / 257
        small = cr.load(self.photo("big.jpg", size=(3000, 2000)), max_side=300)
        self.assertEqual(max(small.image.size), 300)
        self.assertEqual(small.full_size, (3000, 2000))

    def test_p3_heic_is_converted_to_srgb(self):
        p3 = self.photo("p3.heic", size=(32, 32), colour=(200, 100, 50), color_primaries=12,
                        transfer_characteristics=13, matrix_coefficients=6, full_range_flag=1)
        src = cr.load(p3)
        self.assertEqual(src.space, "Display P3 to sRGB")
        got = np.array(src.to_srgb(src.image).getpixel((16, 16)))
        decoded = np.array(src.image.getpixel((16, 16)))  # what the HEIC decodes to, before conversion
        expected = srgb_encode(P3_TO_SRGB @ srgb_decode(decoded))
        self.assertLessEqual(np.abs(got - expected).max(), 1)
        np.testing.assert_allclose(cr.primaries_to_srgb(((0.64, 0.33), (0.30, 0.60), (0.15, 0.06))), np.eye(3),
                                   atol=1e-6)

    @unittest.skipUnless(display_color, "display_color.py not importable")
    def test_icc_tagged_png_is_converted(self):
        p3 = self.photo("p3.png", size=(8, 8), colour=(200, 100, 50), icc_profile=display_color.icc_profile("p3"))
        src = cr.load(p3)
        self.assertIn("to sRGB", src.space)
        got = np.array(src.to_srgb(src.image).getpixel((4, 4)))
        self.assertLessEqual(np.abs(got - srgb_encode(P3_TO_SRGB @ srgb_decode((200, 100, 50)))).max(), 2)
        tagged = self.photo("srgb.png", size=(8, 8), icc_profile=display_color.icc_profile("srgb"))
        self.assertEqual(cr.load(tagged).space, "sRGB")

    # ---------------------------------------------------------------- slides

    def test_sizes_crop_and_border(self):
        img = Image.new("RGB", (2000, 1000), (255, 0, 0))
        img.paste((0, 0, 255), (1000, 0, 2000, 1000))  # left half red, right half blue
        path = self.photo("halves.png", image=img)
        src = cr.load(path)
        for shape, size in cr.SHAPES.items():
            for fit in cr.FITS:
                slides, _ = cr.render([src], cr.Settings(shape, fit))
                self.assertEqual(slides[0].size, size, (shape, fit))
        crop, _ = cr.render([src], cr.Settings("1:1", "crop"))
        self.assertEqual(crop[0].getpixel((10, 540)), (255, 0, 0))  # centre square: red on the left...
        self.assertEqual(crop[0].getpixel((1070, 540)), (0, 0, 255))  # ...blue on the right, nothing else
        border, _ = cr.render([src], cr.Settings("1:1", "white", margin=0.06))
        s = border[0]
        self.assertEqual(s.getpixel((540, 10)), (255, 255, 255))  # bars above and below the 2:1 photo
        self.assertEqual(s.getpixel((30, 540)), (255, 255, 255))  # 6% margin on the side (65 px)
        self.assertEqual(s.getpixel((80, 540)), (255, 0, 0))
        black, _ = cr.render([src], cr.Settings("4:5", "black"))
        self.assertEqual(black[0].getpixel((540, 5)), (0, 0, 0))

    def test_panorama_slices_join_back(self):
        y, x = np.mgrid[0:1000, 0:4300]
        img = Image.fromarray(np.dstack([x % 256, y % 256, (x // 7) % 256]).astype(np.uint8))
        src = cr.load(self.photo("pano.png", image=img))
        settings = cr.Settings("1:1", "crop", panorama=0)
        self.assertEqual(cr.slide_count(src, settings), 4)  # 4.3:1 over 1:1
        slides, notes = cr.render([src, src], settings)
        self.assertEqual(len(slides), 4)
        self.assertIn("Panorama split uses one photo", notes[0])
        joined = np.hstack([np.asarray(s) for s in slides])
        strip = np.asarray(cr._place(src, 1080 * 4, 1080, 0, settings))
        np.testing.assert_array_equal(joined, strip)
        three, _ = cr.render([src], cr.Settings("1:1", "crop", panorama=3))
        self.assertEqual(len(three), 3)

    def test_make_saves_clean_srgb_jpegs_and_never_overwrites(self):
        exif = Image.Exif()
        exif[0x0110] = "Secret Camera"
        gps = exif.get_ifd(0x8825)
        gps[2] = (40.0, 45.0, 0.0)
        a = self.photo("a.jpg", exif=exif.tobytes())
        b = self.photo("b.heic")
        before = {p: (digest(p), p.stat().st_mtime_ns) for p in (a, b)}
        out = self.tmp / "out"
        result = cr.make([a, b], cr.Settings("4:5"), out)
        self.assertEqual([f.name for f in result.files], ["01.jpg", "02.jpg"])
        for f in result.files:
            with Image.open(f) as im:
                self.assertEqual((im.format, im.size, im.mode), ("JPEG", (1080, 1350), "RGB"))
                self.assertEqual(im.info.get("icc_profile"), cr.SRGB_ICC)
                self.assertFalse(im.getexif())  # no camera, GPS or other EXIF data
        self.assertEqual({p: (digest(p), p.stat().st_mtime_ns) for p in (a, b)}, before)
        with self.assertRaises(FileExistsError):
            cr.make([a], cr.Settings("4:5"), out)
        self.assertEqual(sorted(f.name for f in out.iterdir()), ["01.jpg", "02.jpg"])
        self.assertRegex(cr.default_out_dir(self.tmp).name, r"^\d{4}-\d\d-\d\d \d{6}$")

    def test_twenty_slide_limit_and_enlarged_note(self):
        photos = [self.photo(f"{i:02d}.png", size=(60, 75)) for i in range(22)]
        result = cr.make(photos, cr.Settings("4:5"), self.tmp / "out")
        self.assertEqual(len(result.files), cr.MAX_SLIDES)
        self.assertTrue(any("only the first 20" in n for n in result.notes))
        self.assertTrue(any(n.startswith("Enlarged") for n in result.notes))

    def test_cli(self):
        self.photo("a.jpg")
        out = self.tmp / "cli-out"
        self.assertEqual(instagram_carousel.main(["--make", str(self.src), "--aspect", "1:1", "--fit", "white",
                                                  "--margin", "3", "--out", str(out)]), 0)
        with Image.open(out / "01.jpg") as im:
            self.assertEqual(im.size, (1080, 1080))
        self.assertEqual(instagram_carousel.main(["--make", str(self.tmp / "missing.jpg")]), 1)

    def test_sendto_shortcut(self):
        sendto = self.tmp / "SendTo"
        sendto.mkdir()
        link = cr.install_sendto(sendto)
        script = "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:L); \"$($s.TargetPath)|$($s.Arguments)\""
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script], env=dict(os.environ, L=str(link)),
                             capture_output=True, text=True).stdout.strip()
        target, args = out.split("|", 1)
        self.assertTrue(target.lower().endswith("pythonw.exe"))
        self.assertIn("instagram_carousel.py", args)
        self.assertTrue(cr.uninstall_sendto(sendto))
        self.assertFalse(link.exists())


if __name__ == "__main__":
    unittest.main()
