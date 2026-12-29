"""Per-visitor state storage for local and Vercel deployments."""
import json
import os
import re
import sqlite3
import time
import urllib.request


SESSION_TTL_SECONDS = 30 * 24 * 60 * 60
SESSION_COOKIE = "sir_session"
SESSION_ID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")


class SessionConflict(Exception):
    """Raised when a stale request attempts to overwrite newer session state."""


class SessionStoreUnavailable(Exception):
    """Raised when durable session storage is required but not configured."""


def empty_state():
    return {
        "brief": None,
        "budget": 1_000_000,
        "exclude": [],
        "plan": None,
        "plan_meta": None,
        "plan_id": 0,
        "approved": None,
        "prev_budget": 1_000_000,
        "history": [],
        "_revision": 0,
    }


def _validate_session_id(session_id):
    if not SESSION_ID_RE.fullmatch(str(session_id)):
        raise ValueError("Invalid session identifier")


def _state_with_revision(value, revision):
    if not isinstance(value, dict):
        raise ValueError("Stored session state is not an object")
    state = dict(value)
    state["_revision"] = int(revision)
    return state


class SQLiteSessionStore:
    def __init__(self, path, ttl_seconds=SESSION_TTL_SECONDS):
        self.path = os.path.abspath(path)
        self.ttl_seconds = int(ttl_seconds)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with self._connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS sessions ("
                "session_id TEXT PRIMARY KEY, revision INTEGER NOT NULL, "
                "expires_at INTEGER NOT NULL, state_json TEXT NOT NULL)"
            )

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def load(self, session_id):
        _validate_session_id(session_id)
        now = int(time.time())
        with self._connect() as db:
            db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
            row = db.execute(
                "SELECT revision, state_json FROM sessions "
                "WHERE session_id = ? AND expires_at > ?",
                (session_id, now),
            ).fetchone()
            if row is not None:
                db.execute(
                    "UPDATE sessions SET expires_at = ? WHERE session_id = ?",
                    (now + self.ttl_seconds, session_id),
                )
        if row is None:
            return empty_state()
        return _state_with_revision(json.loads(row["state_json"]), row["revision"])

    def save(self, session_id, state):
        _validate_session_id(session_id)
        expected_revision = int(state.get("_revision", 0))
        clean_state = {key: value for key, value in state.items() if key != "_revision"}
        state_json = json.dumps(clean_state, separators=(",", ":"), ensure_ascii=False)
        now = int(time.time())
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT revision FROM sessions WHERE session_id = ? AND expires_at > ?",
                (session_id, now),
            ).fetchone()
            current_revision = int(row["revision"]) if row else 0
            if current_revision != expected_revision:
                raise SessionConflict("This session changed in another request. Reload and try again.")
            revision = current_revision + 1
            db.execute(
                "INSERT INTO sessions (session_id, revision, expires_at, state_json) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET "
                "revision=excluded.revision, expires_at=excluded.expires_at, "
                "state_json=excluded.state_json",
                (session_id, revision, now + self.ttl_seconds, state_json),
            )
        return _state_with_revision(clean_state, revision)


class UpstashSessionStore:
    _SAVE_SCRIPT = (
        "local raw = redis.call('GET', KEYS[1]); "
        "local rev = 0; "
        "if raw then rev = tonumber(cjson.decode(raw).revision or 0) end; "
        "if rev ~= tonumber(ARGV[1]) then return 0 end; "
        "local state = cjson.decode(ARGV[2]); "
        "state.revision = rev + 1; "
        "redis.call('SET', KEYS[1], cjson.encode(state), 'EX', ARGV[3]); "
        "return 1"
    )

    def __init__(self, url, token, ttl_seconds=SESSION_TTL_SECONDS):
        if not url.startswith("https://"):
            raise ValueError("Upstash Redis must use HTTPS")
        self.url = url.rstrip("/")
        self.token = token
        self.ttl_seconds = int(ttl_seconds)

    def _command(self, command):
        request = urllib.request.Request(
            self.url + "/",
            data=json.dumps(command).encode("utf-8"),
            headers={
                "Authorization": "Bearer " + self.token,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if payload.get("error"):
            raise RuntimeError("Upstash session store error: " + str(payload["error"]))
        return payload.get("result")

    @staticmethod
    def _key(session_id):
        _validate_session_id(session_id)
        return "spend-it-right:session:" + session_id

    def load(self, session_id):
        raw = self._command(["GET", self._key(session_id)])
        if raw is None:
            return empty_state()
        if int(self._command(["EXPIRE", self._key(session_id), str(self.ttl_seconds)]) or 0) != 1:
            return empty_state()
        stored = json.loads(raw)
        revision = int(stored.pop("revision", 0))
        return _state_with_revision(stored, revision)

    def save(self, session_id, state):
        expected_revision = int(state.get("_revision", 0))
        clean_state = {key: value for key, value in state.items() if key != "_revision"}
        stored = dict(clean_state)
        stored["revision"] = expected_revision + 1
        result = self._command([
            "EVAL",
            self._SAVE_SCRIPT,
            "1",
            self._key(session_id),
            str(expected_revision),
            json.dumps(stored, separators=(",", ":"), ensure_ascii=False),
            str(self.ttl_seconds),
        ])
        if int(result or 0) != 1:
            raise SessionConflict("This session changed in another request. Reload and try again.")
        return _state_with_revision(clean_state, expected_revision + 1)


def create_session_store(environ=None):
    env = os.environ if environ is None else environ
    url = env.get("KV_REST_API_URL") or env.get("UPSTASH_REDIS_REST_URL")
    token = env.get("KV_REST_API_TOKEN") or env.get("UPSTASH_REDIS_REST_TOKEN")
    if url and token:
        return UpstashSessionStore(url, token)
    if env.get("VERCEL"):
        return None
    path = env.get("SIR_SESSION_DB") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data",
        "sessions.sqlite3",
    )
    return SQLiteSessionStore(path)
