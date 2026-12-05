import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from PIL import Image

from fruitbasket.basket import BasketCheck, difference
from fruitbasket.domain import model_classes, normalize_photo, summarize
from fruitbasket.predict import CombinedDetector, FixtureDetector, match_contours, predict_frame
from fruitbasket.yolo import file_sha256, local_weights, model_settings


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
        with TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "best.pt"):
                local_weights(Path(temporary) / "best.pt")

    def test_stale_freeze_falls_back_except_in_official_mode(self):
        import json

        defaults = {"imgsz": 640, "conf": .25, "nms_iou": .65, "max_det": 300}
        with TemporaryDirectory() as temporary:
            weights = Path(temporary) / "best.pt"
            weights.write_bytes(b"first checkpoint")
            frozen = weights.with_name("frozen.json")
            chosen = {**defaults, "conf": .6}
            frozen.write_text(json.dumps({"sha256": file_sha256(weights), "config": chosen}))
            self.assertEqual(model_settings(weights, defaults), (chosen, None))
            weights.write_bytes(b"replacement")
            settings, warning = model_settings(weights, defaults)
            self.assertEqual(settings, defaults)
            self.assertIn("SHA-256", warning)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                model_settings(weights, defaults, strict=True)

    def test_separate_contours_match_boxes_one_to_one_by_class_and_iou(self):
        apple = {"key": "apple", "xyxy": [0, 0, 10, 10], "polygon": None}
        mask = {**apple, "polygon": [[0, 0], [0, 10], [10, 0]]}
        self.assertEqual(match_contours([apple], [
            {**mask, "key": "orange"}, {**mask, "xyxy": [11, 0, 21, 10]},
            mask, mask,
        ]), [mask])

    def test_separate_contours_resolve_overlapping_instances(self):
        boxes = [{"key": "apple", "xyxy": [x, 0, x + 10, 10]} for x in (3, 0)]
        masks = [{"key": "apple", "xyxy": [x, 0, x + 10, 10],
                  "polygon": [[x, 0], [x, 10], [x + 10, 0]]} for x in (2, 5)]
        self.assertEqual(match_contours(boxes, masks), masks)

    def test_contour_failure_keeps_detection_result(self):
        buffer = io.BytesIO()
        Image.new("RGB", (80, 60), "green").save(buffer, format="JPEG")
        segmenter = Mock()
        segmenter.predict.side_effect = RuntimeError("segmenter failed")
        with self.assertLogs("fruitbasket.predict", level="WARNING"):
            result = predict_frame(buffer.getvalue(), "frame", FixtureDetector(), segmenter)
        self.assertEqual(len(result["detections"]), 3)
        self.assertEqual(result["contours"], [])
        self.assertIsNone(result["mask_model"])
        self.assertIn("Контуры", result["mask_error"])

    def test_contours_are_skipped_when_the_layer_is_off(self):
        buffer = io.BytesIO()
        Image.new("RGB", (80, 60), "green").save(buffer, format="JPEG")
        segmenter = Mock()
        result = predict_frame(buffer.getvalue(), "frame", FixtureDetector(), segmenter, masks=False)
        segmenter.predict.assert_not_called()
        self.assertEqual(len(result["detections"]), 3)
        self.assertEqual(result["contours"], [])

    def test_extended_keeps_core_results_and_filters_competing_labels(self):
        apple = {"key": "apple", "xyxy": [5, 5, 25, 25]}
        mango = {"key": "mango", "xyxy": [30, 5, 50, 25]}
        core = Mock(classes=[{"key": "apple"}], identifier={"settings": {"conf": .45}})
        core.predict.return_value = [apple]
        extra = Mock(classes=[{"key": "mango"}], identifier={"settings": {"conf": .35}})
        extra.predict.return_value = [mango, {**apple, "key": "mango"}]
        image = object()
        self.assertEqual(CombinedDetector(core, extra).predict(image, conf=.35), [apple, mango])
        core.predict.assert_called_once_with(image, conf=.35)
