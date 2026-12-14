"""카메라와 실제 창 없이 캐릭터 파일 선택과 이미지 읽기를 확인한다."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

if "." in __package__:
    from .. import character_image as images
    from ..character_segmentation.detect_image import open_source
else:
    import character_image as images
    from character_segmentation.detect_image import open_source


class CharacterImageTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.image = Image.new("RGB", (64, 64), (218, 70, 39))

    def test_formats_and_file_patterns(self):
        patterns = images.IMAGE_FILETYPES[0][1]
        formats = Image.registered_extensions()
        for suffix in images.IMAGE_SUFFIXES:
            with self.subTest(suffix=suffix):
                self.assertIn("*"+suffix, patterns)
                self.assertIn("*"+suffix.upper(), patterns)
                path = self.folder / ("캐릭터 예제"+suffix.upper())
                self.image.save(path, format=formats[suffix])
                rgb = images.open_rgb(path)
                self.assertEqual(rgb.mode, "RGB")
                self.assertEqual(rgb.size, self.image.size)
                self.assertGreater(rgb.getpixel((20, 20))[0], 180)

    def test_first_frame(self):
        for suffix, fmt in (("gif", "GIF"), ("webp", "WEBP"), ("apng", "PNG"), ("tiff", "TIFF")):
            with self.subTest(suffix=suffix):
                path = self.folder / ("moving."+suffix)
                self.image.save(path, format=fmt, save_all=True,
                                append_images=[Image.new("RGB", self.image.size, "black")], duration=120)
                with Image.open(path) as source:
                    self.assertEqual(source.n_frames, 2)
                self.assertGreater(images.open_rgb(path).getpixel((15, 15))[0], 180)

    def test_orientation_alpha_and_content_detection(self):
        path = self.folder / "rotated.dat"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGBA", (80, 40), (30, 0, 0, 0)).save(path, format="PNG", exif=exif)
        rgb, original = open_source(path)
        self.assertEqual(rgb.size, (40, 80))
        self.assertEqual(rgb.getpixel((0, 0)), (114, 114, 114))
        self.assertEqual(original[0, 0].tolist(), [30, 0, 0, 0])
        np.testing.assert_array_equal(images.open_rgb(path), rgb)

    def test_invalid_file_and_missing_heif_plugin(self):
        path = self.folder/"broken.png"
        path.write_bytes(b"bad image")
        with self.assertRaisesRegex(OSError, "broken.png"):
            images.open_rgb(path)
        path = path.rename(self.folder/"broken.HEIC")
        with patch.object(images, "register_heif_opener", None):
            with self.assertRaisesRegex(OSError, "pillow-heif"):
                images.open_rgb(path)


if __name__ == "__main__":
    unittest.main()
