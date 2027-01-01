"""Spend It Right web prototype: brief -> spending plan -> manager questions.

Run:  python src/app.py   then open http://127.0.0.1:8765
"""
import json
import math
import os
import threading
import time
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from config import (ART_DIR, DATA_DIR, DATA_END, LIVE_DATE, RATE_CARD,
                    DEFAULT_BUDGET, ROOT, WEB_DIR, price_for)
import llm
from planner import fmt_inr, make_plan
from session_store import (SESSION_COOKIE, SESSION_ID_RE, SESSION_TTL_SECONDS,
                           SessionConflict, create_session_store)

PORT = int(os.environ.get("PORT") or os.environ.get("SIR_PORT") or 8765)
if PORT <= 0:
    PORT = 8765
LLM_LOCK = threading.Lock()
SESSION_STORE = create_session_store()

SAMPLE_BRIEFS = [
    {"name": "Sunscreen for daily use", "text": "Sunscreen for daily use. Goal: reach first-time buyers. Audience: ages 18 to 30; topics: skincare, beauty, outdoor life. Avoid: medical claims."},
    {"name": "Gaming headset launch", "text": "Gaming headset launch awareness. Audience: students; topics: gaming, technology reviews. Avoid: violent or adult content."},
    {"name": "High-protein snack", "text": "High-protein snack. Goal: repeat purchase. Audience: working adults; topics: fitness, cooking, daily routines. Avoid: extreme dieting."},
]

ART = {}


def load_artifacts():
    def jread(name, default=None):
        p = os.path.join(ART_DIR, name)
        if not os.path.exists(p):
            return default
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    ART["train_metrics"] = jread("train_metrics.json", {})
    ART["results"] = jread("results.json", {})
    ART["split"] = jread("split.json", {})
    ART["trend"] = jread("trend.json", {})
    ART["plan_inputs"] = jread("plan_inputs.json", {})
    ART["meta"] = jread("../data/dataset_meta.json", {})
    if os.path.exists(os.path.join(DATA_DIR, "dataset_meta.json")):
        with open(os.path.join(DATA_DIR, "dataset_meta.json"), encoding="utf-8") as f:
            ART["meta"] = json.load(f)
    live_key = LIVE_DATE.isoformat()
    if live_key in ART["plan_inputs"]:
        ART["plan_date"] = live_key
    elif ART["plan_inputs"]:
        ART["plan_date"] = sorted(ART["plan_inputs"].keys())[-1]
    else:
        ART["plan_date"] = live_key
    ART["inputs"] = ART["plan_inputs"].get(ART["plan_date"], {})
    ART["baseline"] = ART["train_metrics"].get("baseline_range", {"q10": -0.5, "q90": 0.5})


def usage_snapshot():
    return llm.LLM_INSTANCE.usage()


def usage_delta(before, after):
    d = dict(after)
    d["calls"] = after["calls"] - before["calls"]
    d["prompt_tokens"] = after["prompt_tokens"] - before["prompt_tokens"]
    d["completion_tokens"] = after["completion_tokens"] - before["completion_tokens"]
    d["cost_usd"] = round(after["cost_usd"] - before["cost_usd"], 6)
    d["cost_inr"] = round(after["cost_inr"] - before["cost_inr"], 4)
    return d


def state_payload(state):
    return {key: value for key, value in state.items() if key != "_revision"}


def do_plan(body, state):
    text = (body.get("brief_text") or "").strip()
    if not text:
        return {"error": "Write a campaign brief first."}, 400
    budget_field = body.get("budget")
    budget_hint = None
    if "budget" in body and budget_field is not None:
        try:
            numeric_budget = float(budget_field)
        except (TypeError, ValueError, OverflowError):
            return {"error": "Budget must be a whole number from ₹1,000 to ₹1,00,00,000."}, 400
        if (isinstance(budget_field, bool) or not math.isfinite(numeric_budget)
                or not numeric_budget.is_integer() or not 1000 <= numeric_budget <= 100_000_000):
            return {"error": "Budget must be a whole number from ₹1,000 to ₹1,00,00,000."}, 400
        budget_hint = int(numeric_budget)
    t0 = time.time()
    with LLM_LOCK:
        before = usage_snapshot()
        brief = llm.parse_brief(text, budget_hint)
        after = usage_snapshot()
    budget = budget_hint if budget_hint is not None else brief.get("budget", DEFAULT_BUDGET)
    budget = int(max(1000, min(budget, 100_000_000)))
    brief["budget"] = budget
    plan = make_plan(ART["inputs"], brief, budget, ART["baseline"], for_app=True)
    elapsed = (time.time() - t0) * 1000
    llm_meta = usage_delta(before, after)
    llm_meta["mode"] = "llm" if llm.LLM_INSTANCE.available else "rules"
    llm_meta["model"] = llm.LLM_INSTANCE.cfg["model"] if llm.LLM_INSTANCE.available else "rules-based language layer"
    plan_meta = {"elapsed_ms": round(elapsed, 1), "llm": llm_meta,
                 "plan_date": ART["plan_date"]}
    state["brief"] = brief
    state["budget"] = budget
    state["exclude"] = []
    state["plan"] = plan
    state["plan_meta"] = plan_meta
    state["plan_id"] += 1
    state["approved"] = None
    state["prev_budget"] = budget
    state["history"].append({"role": "manager", "text": text[:800]})
    state["history"] = state["history"][-40:]
    return {
        "brief": brief, "budget": budget, "plan": plan,
        "plan_date": ART["plan_date"],
        "plan_id": state["plan_id"],
        "approved": None,
        "meta": plan_meta,
    }, 200


def do_chat(body, state):
    message = (body.get("message") or "").strip()
    if not message:
        return {"error": "Write a question."}, 400
    if state["plan"] is None:
        return {"error": "Build a plan first."}, 400
    t0 = time.time()
    with LLM_LOCK:
        before = usage_snapshot()
        out = llm.chat_turn(message, state, None, ART["inputs"], ART["baseline"])
        after = usage_snapshot()
    elapsed = (time.time() - t0) * 1000
    if out.get("changed"):
        state["plan_id"] += 1
        state["approved"] = None
        out["plan_id"] = state["plan_id"]
        state["plan_meta"] = {"elapsed_ms": round(elapsed, 1), "llm": usage_delta(before, after),
                              "plan_date": ART["plan_date"]}
    state["history"].append({"role": "manager", "text": message[:800]})
    state["history"].append({"role": "assistant", "text": out["reply"][:2000]})
    state["history"] = state["history"][-40:]
    llm_meta = usage_delta(before, after)
    out["meta"] = {"elapsed_ms": round(elapsed, 1), "llm": llm_meta,
                   "plan_id": state["plan_id"]}
    out["approved"] = state["approved"]
    return out, 200


def do_approve(body, state):
    if state["plan"] is None or "error" in state["plan"]:
        return {"error": "There is no plan to approve."}, 400
    plan = state["plan"]
    state["approved"] = {
        "at": datetime.now().strftime("%d %b %Y, %H:%M:%S"),
        "plan_id": state["plan_id"], "budget": plan["budget"], "spent": plan["spent"],
        "note": "Recorded approval in this prototype. No money was spent and no creator was contacted.",
    }
    return {"approved": state["approved"]}, 200


def meta_payload():
    tm = ART["train_metrics"]
    return {
        "plan_date": ART["plan_date"],
        "data_end": DATA_END.isoformat(),
        "dataset_meta": ART["meta"],
        "split": ART["split"],
        "train_metrics": tm,
        "results": ART["results"],
        "samples": SAMPLE_BRIEFS,
        "rate_card": [{"min": lo, "max": hi, "price": pr, "label": "%s to %s followers" % (fmt_inr(lo), fmt_inr(hi))}
                      for lo, hi, pr in RATE_CARD],
        "constraints": {"budget": DEFAULT_BUDGET, "min_creators": 4, "max_mega": 2,
                        "max_posts_per_creator": 3, "max_share": 0.35,
                        "mega_followers": 1_000_000},
        "llm": usage_snapshot(),
        "llm_mode": "llm" if llm.LLM_INSTANCE.available else "rules",
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _ensure_session(self):
        if hasattr(self, "session_id"):
            return self.session_id
        cookie = None
        try:
            from http.cookies import SimpleCookie
            parsed = SimpleCookie(self.headers.get("Cookie", ""))
            morsel = parsed.get(SESSION_COOKIE)
            cookie = morsel.value if morsel else None
        except Exception:
            cookie = None
        if cookie and SESSION_ID_RE.fullmatch(cookie):
            self.session_id = cookie
        else:
            self.session_id = str(uuid.uuid4())
        return self.session_id

    def _session_cookie(self):
        if not hasattr(self, "session_id"):
            return
        secure = os.environ.get("VERCEL") == "1" or self.headers.get("X-Forwarded-Proto") == "https"
        value = "%s=%s; Path=/; Max-Age=%d; HttpOnly; SameSite=Lax" % (
            SESSION_COOKIE, self.session_id, SESSION_TTL_SECONDS)
        return value + ("; Secure" if secure else "")

    def _load_session(self):
        if SESSION_STORE is None:
            return None
        return SESSION_STORE.load(self._ensure_session())

    def _send(self, code, data, ctype="application/json"):
        if isinstance(data, (dict, list)):
            body = json.dumps(data, default=float).encode("utf-8")
        elif isinstance(data, str):
            body = data.encode("utf-8")
        else:
            body = data
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        cookie = self._session_cookie()
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/meta":
            return self._send(200, meta_payload())
        if path == "/api/health":
            configured = SESSION_STORE is not None
            return self._send(200 if configured else 503, {
                "ok": configured,
                "plan_date": ART.get("plan_date"),
                "session_storage": "durable" if configured else "not_configured",
            })
        if path == "/api/state":
            state = self._load_session()
            if state is None:
                return self._send(503, {"error": "Persistent session storage is not configured."})
            return self._send(200, state_payload(state))
        if path == "/" or path == "/index.html":
            self._ensure_session()
            return self._serve_file("index.html")
        if path.startswith("/static/"):
            return self._serve_file(path[len("/static/"):])
        return self._send(404, {"error": "not found"})

    def _serve_file(self, rel):
        rel = os.path.normpath(rel).lstrip("/")
        full = os.path.join(WEB_DIR, rel)
        if not os.path.abspath(full).startswith(os.path.abspath(WEB_DIR)) or not os.path.isfile(full):
            return self._send(404, {"error": "not found"})
        ctype = {"html": "text/html; charset=utf-8", "js": "application/javascript; charset=utf-8",
                 "css": "text/css; charset=utf-8", "json": "application/json",
                 "svg": "image/svg+xml", "png": "image/png"}.get(rel.rsplit(".", 1)[-1], "application/octet-stream")
        with open(full, "rb") as f:
            data = f.read()
        cache = "no-store" if rel == "index.html" else "public, max-age=60"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        cookie = self._session_cookie()
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        try:
            self.wfile.write(data)
        except BrokenPipeError:
            pass

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ("/api/plan", "/api/chat", "/api/approve"):
            return self._send(404, {"error": "not found"})
        try:
            ln = int(self.headers.get("Content-Length", "0"))
            if ln > 32768:
                return self._send(413, {"error": "Request body is too large."})
            body = json.loads(self.rfile.read(ln).decode("utf-8") or "{}")
        except Exception:
            return self._send(400, {"error": "bad JSON"})
        if not isinstance(body, dict):
            return self._send(400, {"error": "JSON body must be an object."})
        if SESSION_STORE is None:
            return self._send(503, {
                "error": "Persistent session storage is not configured. Set KV_REST_API_URL and KV_REST_API_TOKEN in Vercel."
            })
        try:
            state = self._load_session()
            if path == "/api/plan":
                data, code = do_plan(body, state)
            elif path == "/api/chat":
                data, code = do_chat(body, state)
            else:
                data, code = do_approve(body, state)
            if code == 200:
                state.update(SESSION_STORE.save(self.session_id, state))
                data["state"] = state_payload(state)
        except SessionConflict as e:
            return self._send(409, {"error": str(e)})
        except Exception as e:
            import traceback
            traceback.print_exc()
            data, code = {"error": "server error: %s" % str(e)}, 500
        return self._send(code, data)


def main():
    load_artifacts()
    if not ART["inputs"]:
        print("Artifacts missing. Run: python src/run_all.py")
        raise SystemExit(1)
    server = ThreadingHTTPServer((os.environ.get("SIR_HOST") or ("0.0.0.0" if "PORT" in os.environ else "127.0.0.1"), PORT), Handler)
    print("Spend It Right is running at http://127.0.0.1:%d" % PORT)
    print("plan date: %s | writers: %d | LLM mode: %s" % (
        ART["plan_date"], len(ART["inputs"]),
        "llm (%s)" % llm.LLM_INSTANCE.cfg["model"] if llm.LLM_INSTANCE.available else "rules-based fallback"))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
