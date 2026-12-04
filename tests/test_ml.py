import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from tools.dataset import audit, dataset_yaml, read_dataset, series_rows, targets
from tools.metrics import average_precision, choose_threshold, measure
from tools.ml import parser, verify_freeze


class DatasetTests(unittest.TestCase):
    def test_actual_yaml_order_missing_labels_empty_labels_and_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            variant = root / "detect"
            for split in ("train", "val"):
                for folder in ("images", "labels"):
                    (variant / split / folder).mkdir(parents=True)
                Image.new("RGB", (32, 32), "green").save(variant / split / "images/a.png")
            Image.new("RGB", (32, 32), "red").save(variant / "val/images/b.png")
            Image.new("RGB", (32, 32), "blue").save(variant / "train/images/missing.png")
            (variant / "train/labels/a.txt").write_text("0 .5 .5 .3 .3\n", encoding="utf-8")
            (variant / "val/labels/a.txt").write_text("1 .5 .5 .3 .3\n", encoding="utf-8")
            (variant / "val/labels/b.txt").write_text("", encoding="utf-8")
            (variant / "data.yaml").write_text(
                "train: ../train/images\nval: ../val/images\nnames: [pear, apple, orange, banana]\n"
                "download: https://example.invalid/should-never-be-used.zip\n", encoding="utf-8")
            metadata = root / "series.csv"
            metadata.write_text("image,series\n"
                                "detect/train/images/a.png,group1\n"
                                "detect/val/images/a.png,group1\n", encoding="utf-8")
            data = read_dataset(dataset_yaml(root, "detect"), root)
            self.assertEqual([item["id"] for item in data.classes], [3, 1, 4, 2])
            result = audit(data, full=True, series=series_rows(metadata))
            self.assertEqual(result["issue_counts"]["series_overlap"], 1)
            self.assertEqual(result["issue_counts"]["missing_label"], 1)
            self.assertEqual(result["issue_counts"]["duplicate_pixels"], 1)
            self.assertEqual(result["splits"]["val"]["verified_empty_txt"], 1)
            self.assertEqual(result["splits"]["train"]["by_class"]["pear"]["known_series"], 1)
            yaml_path = data.config
            yaml_path.write_text(yaml_path.read_text(encoding="utf-8") + "test: missing-kitchen/images\n",
                                 encoding="utf-8")
            training = read_dataset(yaml_path, root, requested=("train", "val"))
            self.assertEqual(list(training.splits), ["train", "val"])
            with self.assertRaisesRegex(ValueError, "missing-kitchen"):
                read_dataset(yaml_path, root)

    def test_polygons_and_invalid_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "label.txt"
            path.write_text("0 .1 .1 .6 .1 .3 .6\n", encoding="utf-8")
            self.assertEqual(len(targets(path, [{"key": "apple"}], segment=True)[0]["polygon"]), 3)
            path.write_text("0 .1 .1 .6 .3\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "границы"):
                targets(path, [{"key": "apple"}])


class MetricTests(unittest.TestCase):
    def test_count_iou_and_ap(self):
        apple = {"key": "apple", "xyxy": [0, 0, 10, 10], "confidence": .9}
        distant = {**apple, "xyxy": [20, 20, 30, 30], "confidence": .2}
        sample = [("dish", [apple], [apple, distant]), ("empty", [], [])]
        keys = ["apple", "banana", "pear", "orange"]
        baseline = measure(sample, keys, .1, .5)
        self.assertEqual(baseline["classes"]["apple"]["precision"], .5)
        self.assertEqual(baseline["count_mae"], .125)
        self.assertEqual(baseline["exact_count_rate"], .5)
        selected, _ = choose_threshold(sample, keys, [.1, .4], .5)
        self.assertEqual(selected["exact_count_rate"], 1)
        self.assertEqual(average_precision(sample, keys, .001)["map50_95"], 1.0)
        shifted = {**apple, "xyxy": [6, 0, 16, 10]}
        self.assertEqual(measure([("dish", [apple], [shifted])], keys, .5, .5)["classes"]["apple"]["recall"], 0)

    def test_frozen_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            path.write_bytes(b"test checkpoint")
            record = path.with_suffix(".json")
            record.write_text(json.dumps({"sha256": "wrong", "config": {}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify_freeze(record, path)
