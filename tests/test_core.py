import io
import unittest
from pathlib import Path

from PIL import Image

from fruitbasket.basket import BasketCheck, difference
from fruitbasket.domain import model_classes, normalize_photo, summarize
from fruitbasket.yolo import local_weights


class CoreTests(unittest.TestCase):
    def test_png_and_rotated_jpeg(self):
        for file_format, expected in [("PNG", (24, 12)), ("JPEG", (12, 24))]:
            with self.subTest(file_format=file_format):
                buffer = io.BytesIO()
                image = Image.new("RGB", (24, 12), "green")
                options = {}
                if file_format == "JPEG":
                    exif = image.getexif()
                    exif[274] = 6
                    options["exif"] = exif
                image.save(buffer, format=file_format, **options)
                photo, size = normalize_photo(buffer.getvalue())
                self.assertEqual(size, expected)
                self.assertEqual(Image.open(io.BytesIO(photo)).size, expected)
        with self.assertRaises(ValueError):
            normalize_photo(b"broken")

    def test_class_order_and_counts(self):
        registry = model_classes({0: "orange", 1: "pear", 2: "banana", 3: "apple"})
        self.assertEqual([item["id"] for item in registry], [4, 3, 2, 1])
        self.assertEqual(summarize([registry[i] for i in [3, 2, 2]], registry),
                         {"apple": 1, "banana": 2, "pear": 0, "orange": 0})
        extended = model_classes(["banana", "lemon", "mandarin", "dragon fruit"])
        self.assertEqual([item["id"] for item in extended], [2, None, None, None])

    def test_shortage_surplus_stability_and_retry(self):
        target = {"apple": 2, "banana": 1, "pear": 0, "orange": 0}
        wrong = {"apple": 1, "banana": 2, "pear": 0, "orange": 0}
        self.assertEqual(difference(target, wrong), {"apple": -1, "banana": 1, "pear": 0, "orange": 0})
        check = BasketCheck(target, min_frames=3, min_seconds=1)
        for order, at, counts in [(1, 0, target), (2, .5, target), (3, .7, wrong),
                                   (4, 1, target), (5, 1.5, target), (6, 1.9, target)]:
            self.assertIsNone(check.observe(order, at, counts, str(order)))
        self.assertEqual(check.observe(7, 2.1, target, "seven"), "seven")
        self.assertEqual(check.observe(8, 3, target, "eight"), "seven")
        check.confirm("snapshot-id")
        self.assertEqual(check.observe(9, 4, target, "nine"), "seven")
        self.assertEqual(check.snapshot_id, "snapshot-id")

    def test_out_of_order_and_empty_attempt(self):
        empty = BasketCheck({"apple": 0}, 1, 0)
        self.assertIsNone(empty.observe(1, 0, {"apple": 0}, "empty"))
        new_session = BasketCheck({"apple": 1}, 2, 1)
        self.assertIsNone(new_session.observe(2, 0, {"apple": 1}, "second"))
        self.assertIsNone(new_session.observe(1, 1, {"apple": 1}, "stale"))
        self.assertEqual(new_session.observe(3, 2, {"apple": 1}, "third"), "third")

    def test_missing_weights_fail_before_dependency_import(self):
        with self.assertRaisesRegex(ValueError, "best.pt"):
            local_weights(Path("weights/best.pt"))
