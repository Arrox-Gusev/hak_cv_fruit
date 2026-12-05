import io
import unittest
from unittest.mock import Mock
from uuid import uuid4

from fastapi.testclient import TestClient
from PIL import Image

from fruitbasket.app import create_app
from fruitbasket.capture import CaptureError, Captures
from fruitbasket.domain import digest
from fruitbasket.nutrition import calculate
from fruitbasket.predict import FixtureDetector, predict_frame

TARGET = {"apple": 2, "banana": 1, "pear": 0, "orange": 0}


def sample(color="green", file_format="PNG"):
    output = io.BytesIO()
    Image.new("RGB", (48, 32), color).save(output, format=file_format)
    return output.getvalue()


def fake_inference(image, frame, profile, *, live=False, masks=True):
    return predict_frame(image, frame, FixtureDetector())


class RecordSpy:
    def __init__(self):
        self.records = {}

    def by_key(self, key):
        record = self.records.get(key)
        return record and record["id"]

    def save(self, record):
        if record["idempotency_key"] in self.records:
            raise AssertionError("Duplicate save reached the repository")
        self.records[record["idempotency_key"]] = record
        return record["id"]


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.captures = Captures(fake_inference, clock=lambda: self.now)
        self.store = RecordSpy()

    def test_photo_capture_is_opt_in_and_frame_bound(self):
        result = self.captures.process(sample(file_format="JPEG"), "core")
        self.assertEqual(result["counts"], TARGET)
        self.assertEqual([box["id"] for box in result["detections"]], [1, 1, 2])
        self.assertEqual(self.store.records, {})
        identity = self.captures.save_manual(result["frame_id"], self.store)
        self.assertEqual(self.captures.save_manual(result["frame_id"], self.store), identity)
        record = next(iter(self.store.records.values()))
        self.assertEqual(digest(record["image"]), result["sha256"])
        self.assertEqual(record["detections"], result["detections"])

    def test_auto_candidate_is_frozen_across_retries(self):
        attempt = self.captures.start("core", TARGET, 3, 1)
        for index, color in enumerate(["red", "green", "blue", "green", "green", "green", "red"], 1):
            self.now = index / 2
            result = self.captures.process(sample(color), "core", attempt, index)
            if index < 6:
                self.assertIsNone(result["candidate_id"])
            elif index == 6:
                candidate = result["frame_id"]
                self.assertEqual(result["candidate_id"], candidate)
            else:
                self.assertEqual(result["candidate_id"], candidate)
                with self.assertRaises(CaptureError):
                    self.captures.save_auto(attempt, result["frame_id"], self.store)
        identity = self.captures.save_auto(attempt, candidate, self.store)
        self.assertEqual(self.captures.save_auto(attempt, candidate, self.store), identity)
        self.assertEqual(len(self.store.records), 1)
        self.assertEqual(next(iter(self.store.records.values()))["target"], TARGET)
        self.captures.stop(attempt)
        with self.assertRaises(CaptureError):
            self.captures.process(sample(), "core", attempt, 9)

    def test_mismatched_inference_result_is_rejected(self):
        def wrong_frame(image, frame, profile, **kwargs):
            return {**fake_inference(image, frame, profile), "sha256": "wrong"}

        with self.assertRaisesRegex(CaptureError, "другому кадру"):
            Captures(wrong_frame).process(sample(), "core")

    def test_photo_and_camera_send_source_and_mask_preference(self):
        calls = []

        def track_options(image, frame, profile, **options):
            calls.append(options)
            return fake_inference(image, frame, profile, **options)

        captures = Captures(track_options)
        captures.process(sample(), "core", masks=False)
        attempt = captures.start("core", TARGET, 3, 1)
        captures.process(sample(), "core", attempt, 1, masks=True)
        self.assertEqual(calls, [{"live": False, "masks": False}, {"live": True, "masks": True}])

    def test_contours_enrich_the_same_camera_frame_without_recounting(self):
        def segment(image, frame, profile, *, live, masks):
            self.assertTrue(live)
            result = fake_inference(image, frame, profile)
            if masks:
                box = result["detections"][0]
                result["contours"] = [{**box, "polygon": [[3, 6], [9, 6], [9, 24]]}]
                result["mask_model"] = {"file": "fixture-seg"}
                result["detections"] = [box]
            return result

        captures = Captures(segment)
        attempt = captures.start("core", TARGET, 3, 1)
        frame = captures.process(sample(), "core", attempt, 1, masks=False)
        captures.stop(attempt)
        enriched = captures.add_contours(frame["frame_id"])
        self.assertEqual(enriched["sha256"], frame["sha256"])
        self.assertEqual(enriched["counts"], frame["counts"])
        self.assertEqual(len(enriched["contours"]), 1)

    def test_nutrition_uses_user_mass(self):
        card = calculate({"apple": 150, "banana": 100}, TARGET)
        self.assertEqual(card["totals"]["kcal"], 167.0)
        self.assertIn("fdc.nal.usda.gov", card["portions"]["apple"]["source_url"])
        with self.assertRaises(ValueError):
            calculate({"pear": 100}, TARGET)

    def test_history_can_be_cleared(self):
        store = Mock()
        with TestClient(create_app(lambda: store)) as client:
            response = client.delete("/api/history")
        self.assertEqual(response.status_code, 204)
        self.assertEqual(response.content, b"")
        store.clear_history.assert_called_once_with()

    def test_nutrition_references_available_before_calculating_extended_fruits(self):
        snapshot_id = str(uuid4())
        store = Mock()
        store.get.return_value = {
            "id": snapshot_id, "counts": {"strawberry": 4, "apple": 0}, "nutrition": None,
        }
        path = "/api/history/" + snapshot_id
        with TestClient(create_app(lambda: store)) as client:
            reference = client.get(path).json()["nutrition_reference"]
            self.assertEqual(reference["basis_grams"], 100)
            self.assertEqual(reference["source"], "USDA FoodData Central, SR Legacy")
            self.assertEqual(set(reference["foods"]), {"strawberry"})
            strawberry = reference["foods"]["strawberry"]
            self.assertEqual(strawberry["per_100g"]["kcal"], 32)
            self.assertIn("/167762/", strawberry["source_url"])
            self.assertEqual(client.post(path + "/nutrition", json={"masses": {"apple": 100}}).status_code, 400)
            reply = client.post(path + "/nutrition", json={"masses": {"strawberry": 125.5}})
            self.assertEqual(reply.status_code, 200)
            self.assertEqual(reply.json()["totals"]["kcal"], 40.16)
            self.assertEqual(reply.json()["portions"]["strawberry"]["grams"], 125.5)
            store.set_nutrition.assert_called_once_with(snapshot_id, reply.json())
