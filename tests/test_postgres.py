import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from uuid import uuid4

from test_capture import TARGET, fake_inference, sample

URL = os.getenv("TEST_DATABASE_URL")


@unittest.skipUnless(URL, "TEST_DATABASE_URL не задан")
class PostgresTests(unittest.TestCase):
    def test_migrations_capture_idempotency_restart_and_json(self):
        from alembic import command
        from alembic.config import Config
        from fastapi.testclient import TestClient
        from sqlalchemy import delete

        from fruitbasket.app import create_app
        from fruitbasket.db import Store, postgres_url, snapshots

        url = postgres_url(URL)
        self.assertTrue(url.database and url.database.endswith("_test"),
                        "Используйте отдельную БД с суффиксом _test.")
        self.assertNotEqual(URL, os.environ.get("DATABASE_URL"))
        config = Config("alembic.ini")
        config.attributes["database_url"] = URL
        command.upgrade(config, "head")
        store = Store(url)
        self.addCleanup(store.engine.dispose)
        keys = []
        self.addCleanup(self.delete_test_records, store, snapshots, delete, keys)
        store.ready()
        with patch("fruitbasket.app.InferenceClient.predict", side_effect=fake_inference):
            with TestClient(create_app(lambda: store)) as client:
                start = client.post("/api/attempts", json={"target": TARGET, "frames": 2, "seconds": .3}).json()
                attempt = start["attempt_id"]
                keys.append("auto:" + attempt)
                clock = iter(range(100))
                client.app.state.captures.clock = lambda: next(clock)
                for sequence in (1, 2):
                    reply = client.post("/api/frames", params={"attempt_id": attempt, "sequence": sequence},
                                        content=sample(), headers={"Content-Type": "application/octet-stream"})
                    self.assertEqual(reply.status_code, 200, reply.text)
                frame = reply.json()
                self.assertEqual(frame["frame_id"], frame["candidate_id"])
                with ThreadPoolExecutor(max_workers=4) as executor:
                    replies = list(executor.map(lambda _: client.post("/api/attempts/" + attempt + "/save",
                                                                       json={"frame_id": frame["frame_id"]}), range(4)))
                self.assertTrue(all(reply.status_code == 200 for reply in replies), [r.text for r in replies])
                ids = {reply.json()["id"] for reply in replies}
                self.assertEqual(len(ids), 1)
                snapshot_id = ids.pop()
                duplicate_record = client.app.state.captures.frame(frame["frame_id"]).record(keys[0], "auto")
                with ThreadPoolExecutor(max_workers=4) as executor:
                    saved = list(executor.map(lambda _: store.save({**duplicate_record, "id": str(uuid4())}), range(4)))
                self.assertEqual(set(saved), {snapshot_id})
        with TestClient(create_app(lambda: store)) as restarted:
            detail = restarted.get("/api/history/" + snapshot_id).json()
            self.assertEqual(detail["counts"], TARGET)
            self.assertEqual(detail["frame_sha256"], frame["sha256"])
            self.assertEqual(detail["model"]["file"], "fixture")
            self.assertTrue(restarted.get(detail["image_url"]).content.startswith(b"\xff\xd8"))
            nutrition = restarted.post("/api/history/" + snapshot_id + "/nutrition",
                                       json={"masses": {"apple": 100, "banana": 50}})
            self.assertEqual(nutrition.status_code, 200)
            self.assertEqual(nutrition.json()["totals"]["kcal"], 96.5)
            exported = restarted.get("/export/" + snapshot_id + ".json").json()["snapshot"]
            self.assertEqual(exported["id"], snapshot_id)
            self.assertEqual(exported["nutrition"], nutrition.json())
            history = restarted.get("/export/history.json").json()["snapshots"]
            self.assertEqual(sum(record["id"] == snapshot_id for record in history), 1)
            self.assertEqual(restarted.get("/ready").json(), {"postgres": True})
            self.assertIn(snapshot_id, restarted.get("/export/history.csv").text)

    @staticmethod
    def delete_test_records(store, table, delete, keys):
        with store.engine.begin() as connection:
            connection.execute(delete(table).where(table.c.idempotency_key.in_(keys)))
