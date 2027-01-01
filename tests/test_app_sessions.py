import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from http.cookies import SimpleCookie
from unittest.mock import patch


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import app
from session_store import SQLiteSessionStore


class AppSessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.temp.name, "sessions.sqlite3")
        self.previous_store = app.SESSION_STORE
        self.previous_art = app.ART
        app.SESSION_STORE = SQLiteSessionStore(self.path)
        app.ART = {"inputs": {}, "baseline": {}, "plan_date": "2026-01-01"}
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.daemon = True
        self.thread.start()
        self.base_url = "http://127.0.0.1:%d" % self.server.server_port

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        app.SESSION_STORE = self.previous_store
        app.ART = self.previous_art
        self.temp.cleanup()

    def request(self, path, body=None, cookie=None):
        headers = {}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if cookie:
            headers["Cookie"] = cookie
        req = urllib.request.Request(self.base_url + path, data=data, headers=headers)
        try:
            response = urllib.request.urlopen(req, timeout=5)
        except urllib.error.HTTPError as error:
            response = error
        payload = json.loads(response.read().decode("utf-8"))
        set_cookie = response.headers.get("Set-Cookie")
        if set_cookie:
            parsed = SimpleCookie(set_cookie)
            cookie = "%s=%s" % (next(iter(parsed.values())).key, next(iter(parsed.values())).value)
        return response.status, payload, cookie

    @staticmethod
    def fake_plan(inputs, brief, budget, baseline, for_app=False):
        return {
            "brief_brand": brief["brand"],
            "budget": budget,
            "spent": budget // 2,
            "left": budget // 2,
        }

    def test_plans_and_approval_are_isolated_and_persist_across_restart(self):
        with patch.object(app.llm, "parse_brief", side_effect=lambda text, hint: {
            "brand": text, "brief_text": text, "budget": hint or 1_000_000,
        }), patch.object(app, "make_plan", side_effect=self.fake_plan):
            _, plan_a, cookie_a = self.request("/api/plan", {"brief_text": "Brand A", "budget": 100000})
            _, plan_b, cookie_b = self.request("/api/plan", {"brief_text": "Brand B", "budget": 200000})
            self.assertNotEqual(cookie_a, cookie_b)

            _, _, _ = self.request("/api/approve", {}, cookie_a)
            _, state_a, _ = self.request("/api/state", cookie=cookie_a)
            _, state_b, _ = self.request("/api/state", cookie=cookie_b)

        self.assertEqual(plan_a["state"]["brief"]["brand"], "Brand A")
        self.assertEqual(plan_b["state"]["brief"]["brand"], "Brand B")
        self.assertEqual(state_a["brief"]["brand"], "Brand A")
        self.assertIsNotNone(state_a["approved"])
        self.assertEqual(state_b["brief"]["brand"], "Brand B")
        self.assertIsNone(state_b["approved"])

        app.SESSION_STORE = SQLiteSessionStore(self.path)
        _, restored_a, _ = self.request("/api/state", cookie=cookie_a)
        self.assertEqual(restored_a["plan"]["brief_brand"], "Brand A")
        self.assertEqual(restored_a["approved"]["plan_id"], restored_a["plan_id"])

    def test_api_refuses_ephemeral_sessions_when_durable_storage_is_missing(self):
        app.SESSION_STORE = None
        health_status, health, _ = self.request("/api/health")
        plan_status, plan, _ = self.request("/api/plan", {"brief_text": "Brand A"})

        self.assertEqual(health_status, 503)
        self.assertFalse(health["ok"])
        self.assertEqual(plan_status, 503)
        self.assertIn("Persistent session storage", plan["error"])

    def test_explicit_invalid_budgets_are_rejected_without_creating_plan(self):
        cookie = None
        invalid_budgets = ["not a number", 999, 100_000_001, 1_000.5, True, float("inf")]
        with patch.object(app.llm, "parse_brief") as parse_brief:
            for budget in invalid_budgets:
                status, result, cookie = self.request(
                    "/api/plan", {"brief_text": "Brand A", "budget": budget}, cookie
                )
                self.assertEqual(status, 400)
                self.assertIn("whole number", result["error"])

        parse_brief.assert_not_called()
        _, state, _ = self.request("/api/state", cookie=cookie)
        self.assertIsNone(state["plan"])


if __name__ == "__main__":
    unittest.main()
