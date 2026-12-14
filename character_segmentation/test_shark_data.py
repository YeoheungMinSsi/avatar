"""합성 색상 표본만 사용해 등급과 검수 목록을 검증한다."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from .shark_data import candidates, eligible, publish


class SharkDataTests(unittest.TestCase):
    def test_requires_positive_tags_and_general_rating(self):
        self.assertTrue(eligible("g", "solo open_mouth sharp_teeth"))
        self.assertTrue(eligible("g", "solo shark_teeth"))
        for rating in ("s", "q", "e", None):
            self.assertFalse(eligible(rating, "solo sharp_teeth"))
        for tags in (None, "solo", "sharp_teeth", "solo sharp_teeth bikini", "solo sharp_teeth nude",
                     "solo shark_teeth underwear", "solo sharp_teeth cleavage", "solo sharp_teeth tongue_out"):
            self.assertFalse(eligible("g", tags))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root/"clean"
        self.selection = self.root/"chosen.json"
        rows = []
        for i, color in enumerate(("red", "blue", "green")):
            image = Image.new("RGB", (20, 16), color)
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            image.save(self.root/f"{digest}.png")
            rows.append(dict(sha256=digest, md5=str(i), id=i, rating="g" if i < 2 else "q"))
        (self.root/"train_02.json").write_text(json.dumps(rows+[rows[0]]), encoding="utf-8")
        self.rows = candidates(self.root)
        self.selection.write_text(json.dumps([rows[1]["sha256"]]), encoding="utf-8")

    def test_deduplicates_and_only_saves_reviewed_images(self):
        self.assertEqual(len(self.rows), 2)
        publish(self.rows, self.root, self.selection, self.out)
        self.assertEqual(list(self.out.glob("*.png")), [self.out/"1.png"])
        info = json.loads((self.out/"manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(info["samples"], self.rows[1:])
        with self.assertRaises(FileExistsError):
            publish(self.rows, self.root, self.selection, self.out)

    def test_modified_or_unknown_digest_rejected_before_export(self):
        Image.new("RGB", (20, 16), "white").save(self.root/(self.rows[1]["sha256"]+".png"))
        with self.assertRaises(ValueError):
            publish(self.rows, self.root, self.selection, self.out)
        self.selection.write_text('["missing"]', encoding="utf-8")
        with self.assertRaises(ValueError):
            publish(self.rows, self.root, self.selection, self.out)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
