import json
import os
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

from src.session_store import (
    SESSION_TTL_SECONDS,
    SessionConflict,
    SQLiteSessionStore,
    UpstashSessionStore,
    create_session_store,
)


SESSION_A = "3020e290-003a-4a56-9d0b-13f1ac8aa221"
SESSION_B = "9fc8b90b-8993-42d2-a5df-cbc41194aa99"


class SQLiteSessionStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.temp.name, "sessions.sqlite3")
        self.store = SQLiteSessionStore(self.path)

    def tearDown(self):
        self.temp.cleanup()

    def test_state_is_isolated_and_survives_store_recreation(self):
        state = self.store.load(SESSION_A)
        state["brief"] = {"brand": "A"}
        saved = self.store.save(SESSION_A, state)

        other = self.store.load(SESSION_B)
        reopened = SQLiteSessionStore(self.path).load(SESSION_A)

        self.assertIsNone(other["brief"])
        self.assertEqual(reopened["brief"], {"brand": "A"})
        self.assertEqual(reopened["_revision"], saved["_revision"])

    def test_stale_write_does_not_replace_newer_state(self):
        first = self.store.load(SESSION_A)
        stale = self.store.load(SESSION_A)
        first["brief"] = {"brand": "new"}
        self.store.save(SESSION_A, first)
        stale["brief"] = {"brand": "stale"}

        with self.assertRaises(SessionConflict):
            self.store.save(SESSION_A, stale)
        self.assertEqual(self.store.load(SESSION_A)["brief"], {"brand": "new"})

    def test_active_reads_refresh_the_session_expiration(self):
        store = SQLiteSessionStore(self.path, ttl_seconds=60)
        store.save(SESSION_A, store.load(SESSION_A))
        with sqlite3.connect(self.path) as db:
            before = db.execute(
                "SELECT expires_at FROM sessions WHERE session_id = ?", (SESSION_A,)
            ).fetchone()[0]

        with patch("src.session_store.time.time", return_value=time.time() + 10):
            store.load(SESSION_A)

        with sqlite3.connect(self.path) as db:
            after = db.execute(
                "SELECT expires_at FROM sessions WHERE session_id = ?", (SESSION_A,)
            ).fetchone()[0]
        self.assertEqual(after, before + 10)


class UpstashSessionStoreTests(unittest.TestCase):
    def test_save_uses_compare_and_set_with_ttl(self):
        store = UpstashSessionStore("https://example.upstash.io", "test-token")
        commands = []
        stored = {"revision": 4, "plan_id": 0}
        def fake_command(command):
            commands.append(command)
            return json.dumps(stored) if command[0] == "GET" else 1
        store._command = fake_command
        state = store.load(SESSION_A)
        state["plan_id"] = 1

        saved = store.save(SESSION_A, state)

        self.assertEqual(saved["_revision"], 5)
        self.assertEqual(commands[0][0], "GET")
        self.assertEqual(commands[1], ["EXPIRE", "spend-it-right:session:" + SESSION_A,
                                       str(SESSION_TTL_SECONDS)])
        self.assertEqual(commands[2][0], "EVAL")
        self.assertEqual(commands[2][3], "spend-it-right:session:" + SESSION_A)
        self.assertEqual(commands[2][4], "4")
        self.assertEqual(commands[2][-1], str(SESSION_TTL_SECONDS))
        self.assertEqual(json.loads(commands[2][5])["plan_id"], 1)

    def test_vercel_without_durable_store_fails_closed(self):
        self.assertIsNone(create_session_store({"VERCEL": "1"}))
        with tempfile.TemporaryDirectory() as temp_dir:
            local = create_session_store({"SIR_SESSION_DB": os.path.join(temp_dir, "sessions.sqlite3")})
            self.assertIsInstance(local, SQLiteSessionStore)


if __name__ == "__main__":
    unittest.main()
