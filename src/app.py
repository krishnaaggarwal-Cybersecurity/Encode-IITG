"""Spend It Right web prototype: brief -> spending plan -> manager questions.

Run:  python src/app.py   then open http://127.0.0.1:8765
"""
import json
import os
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from config import (ART_DIR, DATA_DIR, DATA_END, LIVE_DATE, RATE_CARD,
                    DEFAULT_BUDGET, ROOT, WEB_DIR, price_for)
import llm
from planner import fmt_inr, make_plan

PORT = int(os.environ.get("PORT") or os.environ.get("SIR_PORT") or 8765)
if PORT <= 0:
    PORT = 8765
LOCK = threading.Lock()

SAMPLE_BRIEFS = [
    {"name": "Sunscreen for daily use", "text": "Sunscreen for daily use. Goal: reach first-time buyers. Audience: ages 18 to 30; topics: skincare, beauty, outdoor life. Avoid: medical claims."},
    {"name": "Gaming headset launch", "text": "Gaming headset launch awareness. Audience: students; topics: gaming, technology reviews. Avoid: violent or adult content."},
    {"name": "High-protein snack", "text": "High-protein snack. Goal: repeat purchase. Audience: working adults; topics: fitness, cooking, daily routines. Avoid: extreme dieting."},
]

ART = {}
STATE = {
    "brief": None, "budget": DEFAULT_BUDGET, "exclude": [], "plan": None,
    "plan_id": 0, "approved": None, "prev_budget": DEFAULT_BUDGET, "history": [],
}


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


def do_plan(body):
    text = (body.get("brief_text") or "").strip()
    if not text:
        return {"error": "Write a campaign brief first."}, 400
    budget_field = body.get("budget")
    try:
        budget_hint = int(float(budget_field)) if budget_field not in (None, "") else None
    except Exception:
        budget_hint = None
    t0 = time.time()
    before = usage_snapshot()
    brief = llm.parse_brief(text, budget_hint)
    budget = budget_hint if budget_hint else brief.get("budget", DEFAULT_BUDGET)
    budget = int(max(1000, min(budget, 100_000_000)))
    brief["budget"] = budget
    plan = make_plan(ART["inputs"], brief, budget, ART["baseline"], for_app=True)
    elapsed = (time.time() - t0) * 1000
    after = usage_snapshot()
    llm_meta = usage_delta(before, after)
    llm_meta["mode"] = "llm" if llm.LLM_INSTANCE.available else "rules"
    llm_meta["model"] = llm.LLM_INSTANCE.cfg["model"] if llm.LLM_INSTANCE.available else "rules-based language layer"
    with LOCK:
        STATE["brief"] = brief
        STATE["budget"] = budget
        STATE["exclude"] = []
        STATE["plan"] = plan
        STATE["plan_id"] += 1
        STATE["approved"] = None
        STATE["prev_budget"] = budget
        STATE["history"].append({"role": "manager", "text": text[:800]})
    return {
        "brief": brief, "budget": budget, "plan": plan,
        "plan_date": ART["plan_date"],
        "plan_id": STATE["plan_id"],
        "approved": None,
        "meta": {"elapsed_ms": round(elapsed, 1), "llm": llm_meta,
                 "plan_date": ART["plan_date"]},
    }, 200


def do_chat(body):
    message = (body.get("message") or "").strip()
    if not message:
        return {"error": "Write a question."}, 400
    with LOCK:
        if STATE["plan"] is None:
            return {"error": "Build a plan first."}, 400
        t0 = time.time()
        before = usage_snapshot()
        out = llm.chat_turn(message, STATE, None, ART["inputs"], ART["baseline"])
        after = usage_snapshot()
        elapsed = (time.time() - t0) * 1000
        if out.get("changed"):
            STATE["plan_id"] += 1
            STATE["approved"] = None
            out["plan_id"] = STATE["plan_id"]
        STATE["history"].append({"role": "manager", "text": message[:800]})
        STATE["history"].append({"role": "assistant", "text": out["reply"][:2000]})
        llm_meta = usage_delta(before, after)
        out["meta"] = {"elapsed_ms": round(elapsed, 1), "llm": llm_meta,
                       "plan_id": STATE.get("plan_id", 0)}
        out["approved"] = STATE.get("approved")
        return out, 200


def do_approve(body):
    with LOCK:
        if STATE["plan"] is None or "error" in STATE["plan"]:
            return {"error": "There is no plan to approve."}, 400
        p = STATE["plan"]
        STATE["approved"] = {
            "at": datetime.now().strftime("%d %b %Y, %H:%M:%S"),
            "plan_id": STATE["plan_id"], "budget": p["budget"], "spent": p["spent"],
            "note": "Recorded approval in this prototype. No money was spent and no creator was contacted.",
        }
        return {"approved": STATE["approved"]}, 200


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
            return self._send(200, {"ok": True, "plan_date": ART.get("plan_date")})
        if path == "/" or path == "/index.html":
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
        self.end_headers()
        try:
            self.wfile.write(data)
        except BrokenPipeError:
            pass

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8") or "{}")
        except Exception:
            return self._send(400, {"error": "bad JSON"})
        try:
            if path == "/api/plan":
                data, code = do_plan(body)
            elif path == "/api/chat":
                data, code = do_chat(body)
            elif path == "/api/approve":
                data, code = do_approve(body)
            else:
                data, code = {"error": "not found"}, 404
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
