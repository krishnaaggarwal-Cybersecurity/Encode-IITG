"""Language layer: read the brief, settle disagreements, answer the manager.

A language model is used when an OpenAI-compatible key is configured
(LLM_API_KEY or OPENAI_API_KEY, LLM_MODEL, LLM_BASE_URL). Without a key a
deterministic rules-based layer does the same job. The rules layer never
invents a number: every figure comes from the planner, models or the data.
"""
import json
import math
import os
import re
import urllib.request

from config import DEFAULT_BUDGET
from features import AVOID_KEYWORDS, CATEGORY_KEYWORDS, TOPIC_CAT
from planner import fmt_inr, make_plan

USD_INR = float(os.environ.get("USD_INR", "84"))

DEFAULT_PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.0),
}


def llm_config():
    key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    base = os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    model = os.environ.get("LLM_MODEL") or "gpt-4o-mini"
    return {"key": key, "base": base.rstrip("/"), "model": model}


def price_for_model(model):
    for k, v in DEFAULT_PRICES.items():
        if model.startswith(k):
            return v
    return (0.50, 1.50)


class LLM:
    def __init__(self):
        self.cfg = llm_config()
        self.available = bool(self.cfg["key"])
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.last_error = None
        self.cost_inr = 0.0

    def usage(self):
        pin, pout = price_for_model(self.cfg["model"])
        return {
            "mode": "llm" if self.available else "rules",
            "model": self.cfg["model"] if self.available else "none (rules-based fallback)",
            "calls": self.calls, "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": round((self.prompt_tokens * pin + self.completion_tokens * pout) / 1e6, 6),
            "cost_inr": round((self.prompt_tokens * pin + self.completion_tokens * pout) / 1e6 * USD_INR, 4),
            "last_error": self.last_error,
        }

    def chat(self, messages, max_tokens=450, temperature=0.1):
        """Call the OpenAI-compatible chat completions endpoint. Returns text or None."""
        if not self.available:
            return None
        body = json.dumps({"model": self.cfg["model"], "messages": messages,
                           "temperature": temperature, "max_tokens": max_tokens}).encode("utf-8")
        req = urllib.request.Request(
            self.cfg["base"] + "/chat/completions", data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.cfg["key"]})
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                data = json.loads(r.read().decode("utf-8"))
            usage = data.get("usage") or {}
            self.calls += 1
            self.prompt_tokens += int(usage.get("prompt_tokens", 0))
            self.completion_tokens += int(usage.get("completion_tokens", 0))
            return data["choices"][0]["message"]["content"]
        except Exception as e:  # network, auth, quota: fall back to rules
            self.last_error = str(e)[:200]
            return None


LLM_INSTANCE = LLM()


def parse_amount(s):
    s = s.lower().replace(",", "")
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(lakh|lac|crore|cr|k)?", s)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2) or ""
    if unit in ("lakh", "lac"):
        val *= 1e5
    elif unit in ("crore", "cr"):
        val *= 1e7
    elif unit == "k":
        val *= 1e3
    return int(round(val))


def parse_brief_rules(text, budget_hint=None):
    low = text.lower()
    # budget
    budget = None
    m = re.search(r"(?:budget[^0-9₹]{0,20})?(?:₹|rs\.?|inr)\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*(lakh|lac|crore|cr|k)?", low)
    if not m:
        m = re.search(r"budget[^0-9]{0,20}([0-9][0-9,]*(?:\.[0-9]+)?)\s*(lakh|lac|crore|cr|k)?", low)
    if m:
        budget = parse_amount(m.group(0).replace("budget", " ").replace("₹", " ").replace("rs", " ").replace("inr", " ").replace("of", " ").replace(":", " "))
    if budget is None:
        budget = int(budget_hint) if budget_hint else DEFAULT_BUDGET
    budget = max(1000, min(budget, 100_000_000))

    # goal
    goal = None
    gm = re.search(r"goal\s*[:\-]\s*([^.;\n]+)", text, re.I)
    if gm:
        goal = gm.group(1).strip()
    else:
        if any(k in low for k in ("launch", "awareness", "new product", "introduce")):
            goal = "Launch awareness"
        elif any(k in low for k in ("repeat", "repurchase", "retention", "again", "subscription")):
            goal = "Repeat purchase"
        elif any(k in low for k in ("reach", "first-time", "new buyer", "new customer")):
            goal = "Reach first-time buyers"
        else:
            goal = "Reach and awareness"

    # audience
    audience = "General audience"
    am = re.search(r"audience\s*[:\-]\s*([^.;\n]+)", text, re.I)
    if am:
        audience = am.group(1).strip()

    # brand
    brand = None
    bm = re.search(r"brand\s*[:\-]\s*([^.;\n]+)", text, re.I)
    if bm:
        brand = bm.group(1).strip()
    else:
        fm = re.match(r"\s*([A-Za-z][A-Za-z0-9&'\- ]{2,40}?)\s+for\s+", text)
        brand = fm.group(1).strip() if fm else "Brand"
    brand = re.sub(r"^(?:campaign\s+)?brief\s*[:\-]?\s*", "", brand, flags=re.I).strip() or "Brand"

    # topic categories (match keywords across the whole brief; prefer the "topics" section)
    topic_text = low
    tm = re.search(r"topics?\s*[:\-]\s*([^\n]+)", low)
    if tm:
        topic_text = tm.group(1)
    cats = []
    for cat, kws in CATEGORY_KEYWORDS.items():
        if any(k in topic_text for k in kws):
            cats.append(cat)
    if not cats:
        for cat, kws in CATEGORY_KEYWORDS.items():
            if any(k in low for k in kws):
                cats.append(cat)

    avoid = []
    for risk, kws in AVOID_KEYWORDS.items():
        if any(k in low for k in kws):
            avoid.append(risk)
    return {
        "brief_text": text.strip(),
        "brand": brand,
        "goal": goal,
        "audience": audience,
        "target_categories": cats,
        "avoid_risks": avoid,
        "budget": budget,
        "parsed_by": "rules",
    }


def parse_brief(text, budget_hint=None):
    base = parse_brief_rules(text, budget_hint)
    llm = LLM_INSTANCE
    if llm.available:
        system = (
            "You read a social-media campaign brief and return strict JSON only. "
            "Fields: brand (string), goal (string), audience (string), topics (list of strings, copy the brief words), "
            "target_categories (list chosen only from: skincare, beauty, outdoor, gaming, tech, fitness, cooking, routines), "
            "avoid (list chosen only from: medical_claims, violent_adult, extreme_dieting), budget (integer INR or null). "
            "Do not add facts that are not in the brief."
        )
        out = llm.chat([{"role": "system", "content": system},
                        {"role": "user", "content": text}], max_tokens=300, temperature=0.0)
        if out:
            try:
                m = re.search(r"\{.*\}", out, re.S)
                data = json.loads(m.group(0)) if m else json.loads(out)
                cats = [c for c in data.get("target_categories", []) if c in CATEGORY_KEYWORDS]
                avoid_map = {"medical_claims": "medical_claims", "medical claims": "medical_claims",
                             "violent_adult": "violent_adult", "violent or adult content": "violent_adult",
                             "adult content": "violent_adult", "extreme_dieting": "extreme_dieting",
                             "extreme dieting": "extreme_dieting"}
                avoid = [avoid_map.get(str(a).lower(), "") for a in data.get("avoid", [])]
                avoid = [a for a in avoid if a]
                base.update({
                    "brand": str(data.get("brand") or base["brand"]),
                    "goal": str(data.get("goal") or base["goal"]),
                    "audience": str(data.get("audience") or base["audience"]),
                    "topics": data.get("topics") or [],
                    "target_categories": cats or base["target_categories"],
                    "avoid_risks": avoid or base["avoid_risks"],
                    "budget": int(data["budget"]) if data.get("budget") else base["budget"],
                    "parsed_by": "llm",
                })
            except Exception:
                pass
    return base


def _find_creator(plan, inputs, query):
    q = query.strip().lower()
    if not q:
        return None
    # direct id
    m = re.search(r"c\d{3}", q)
    if m:
        cid = m.group(0).upper()
        for c in plan.get("creators", []):
            if c["creator_id"] == cid:
                return {"where": "chosen", "row": c}
        for r in plan.get("rejected", []):
            if r["creator_id"].upper() == cid:
                return {"where": "rejected", "row": r}
        if cid in inputs:
            return {"where": "ineligible", "row": inputs[cid]}
    # name match
    best = None
    for c in plan.get("creators", []):
        nm = c["name"].lower()
        if nm and (nm in q or (len(q) > 3 and q in nm)):
            return {"where": "chosen", "row": c}
    for r in plan.get("rejected", []):
        nm = (r.get("name") or "").lower()
        if nm and nm in q:
            best = {"where": "rejected", "row": r}
            break
    if best:
        return best
    # handle
    for c in plan.get("creators", []):
        if c.get("handle", "").lower() in q:
            return {"where": "chosen", "row": c}
    return None


def _plan_summary(plan):
    e = plan["expected"]
    return ("Plan: %d creators, %d posts, spend ₹%s of ₹%s (left ₹%s). "
            "Expected views: low %s, base %s, high %s." % (
                plan["n_creators"], sum(c["posts"] for c in plan["creators"]),
                fmt_inr(plan["spent"]), fmt_inr(plan["budget"]), fmt_inr(plan["left"]),
                fmt_inr(e["low"]), fmt_inr(e["base"]), fmt_inr(e["high"])))


def _creator_facts(plan, hit, inputs):
    """Deterministic answer for a creator question: (text, updated_plan_or_None)."""
    row = hit["row"]
    if hit["where"] == "chosen":
        c = row
        lines = ["%s (%s) is in the plan: %d post%s for ₹%s." % (
            c["name"], c["creator_id"], c["posts"], "" if c["posts"] == 1 else "s", fmt_inr(c["cost"]))]
        lines.append("Expected per post: low %s, base %s, high %s views (their usual is %s)." % (
            fmt_inr(c["expected"]["low"]), fmt_inr(c["expected"]["base"]),
            fmt_inr(c["expected"]["high"]), fmt_inr(c["usual_result"])))
        for r in c["reasons"]:
            lines.append("- " + r)
        return " ".join(lines[:2]) + "\n" + "\n".join(lines[2:]), None
    if hit["where"] == "rejected":
        r = row
        why = str(r["reason"]).strip()
        why = why[0].upper() + why[1:] if why else why
        if why and not why.endswith(('.', '!', '?')):
            why += '.'
        text = "%s (%s) is not in the plan. %s" % (r.get("name", r["creator_id"]), r["creator_id"], why)
        if r.get("intel_base") is not None:
            text += " Their Influencer Intel base estimate is %s views per post, at ₹%s per post." % (
                fmt_inr(r["intel_base"]), fmt_inr(r.get("price") or 0))
        return text, None
    # ineligible (not in pool)
    inp = row
    return ("%s (%s) is not in the candidate pool on this plan date: they have %d post%s in the previous 28 days "
            "(minimum 3) and the plan date is %s." % (
                inp["name"], inp["creator_id"], inp.get("recent_posts_28", 0),
                "" if inp.get("recent_posts_28", 0) == 1 else "s", "the dataset end date")), None


def _numbers(text):
    return {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", str(text))}


def numbers_are_grounded(reply, facts):
    """True only if every figure in the reply also appears in the facts."""
    return _numbers(reply) <= _numbers(facts)


def _llm_phrase(facts, user_message, llm):
    """Optional: let the LLM rephrase facts. Falls back to facts on error."""
    if not llm.available:
        return facts
    system = (
        "You are the assistant inside a creator-spend planner. Answer the brand manager in 2-5 short sentences. "
        "Use ONLY the facts given. Do not invent, estimate or round any number. Keep rupee amounts exactly as written."
    )
    out = llm.chat([{"role": "system", "content": system},
                    {"role": "user", "content": "Facts:\n" + facts + "\n\nQuestion: " + user_message}],
                   max_tokens=260, temperature=0.1)
    ok = out and len(out.strip()) > 10 and numbers_are_grounded(out, facts)
    return out.strip() if ok else facts


def chat_turn(message, state, billing, inputs, baseline):
    """Handle one manager message. Returns dict with reply, plan, state changes, meta."""
    msg = message.strip()
    low = msg.lower()
    plan = state["plan"]
    brief = state["brief"]
    exclude = set(state.get("exclude", []))
    changed = False
    actions = []

    # 1) budget change
    budget_words = ("budget", "spend", "spending", "cut", "reduce", "lower", "raise", "increase", "top up", "add")
    money = re.search(r"(?:₹|rs\.?|inr)?\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*(lakh|lac|crore|cr|k)?", msg.lower())
    pct = re.search(r"by\s+([0-9]+(?:\.[0-9]+)?)\s*%", low)
    if any(w in low for w in ("budget", "cut", "reduce", "lower", "raise", "increase")) and (money or pct or "double" in low or "halve" in low):
        new_budget = None
        if pct and any(w in low for w in ("cut", "reduce", "lower", "drop")):
            new_budget = int(round(state["budget"] * (1 - float(pct.group(1)) / 100.0)))
        elif pct and any(w in low for w in ("raise", "increase", "add", "bump")):
            new_budget = int(round(state["budget"] * (1 + float(pct.group(1)) / 100.0)))
        elif "double" in low:
            new_budget = int(state["budget"] * 2)
        elif "halve" in low:
            new_budget = int(state["budget"] / 2)
        elif money:
            new_budget = parse_amount(money.group(0))
        if new_budget and 1000 <= new_budget <= 100_000_000 and abs(new_budget - state["budget"]) > 0.5:
            new_plan = make_plan(inputs, brief, new_budget, baseline, exclude=exclude, for_app=True)
            if "error" not in new_plan:
                old_ids = {c["creator_id"] for c in plan["creators"]}
                new_ids = {c["creator_id"] for c in new_plan["creators"]}
                added = [c["name"] for c in new_plan["creators"] if c["creator_id"] not in old_ids]
                dropped = [c["name"] for c in plan["creators"] if c["creator_id"] not in new_ids]
                state["budget"] = new_budget
                state["plan"] = new_plan
                plan = new_plan
                changed = True
                actions.append({"type": "budget", "budget": new_budget})
                facts = ("Budget changed from ₹%s to ₹%s. %s Creators added: %s. Creators dropped: %s." % (
                    fmt_inr(state.get("prev_budget", new_budget)), fmt_inr(new_budget),
                    _plan_summary(new_plan), ", ".join(added) or "none", ", ".join(dropped) or "none"))
                state["prev_budget"] = new_budget
                reply = _llm_phrase(facts, msg, LLM_INSTANCE)
                if new_plan["disagreements"]:
                    d = new_plan["disagreements"][0]
                    reply += "\nConflict kept in view: %s (%s). %s" % (d["name"], d["split"], d["resolution"])
                return {"reply": reply, "plan": new_plan, "budget": new_budget, "brief": brief,
                        "changed": True, "actions": actions, "meta": {"llm": LLM_INSTANCE.usage()}}
            else:
                return {"reply": "I could not rebuild the plan at ₹%s: %s" % (fmt_inr(new_budget), new_plan["error"]),
                        "plan": plan, "budget": state["budget"], "brief": brief, "changed": False,
                        "actions": [], "meta": {"llm": LLM_INSTANCE.usage()}}

    # 2) exclude / remove a creator
    if any(w in low for w in ("remove", "drop ", "exclude", "do not use", "don't use", "without ")):
        hit = _find_creator(plan, inputs, msg)
        if hit and hit["where"] == "chosen":
            cid = hit["row"]["creator_id"]
            exclude.add(cid)
            new_plan = make_plan(inputs, brief, state["budget"], baseline, exclude=exclude, for_app=True)
            if "error" not in new_plan:
                state["exclude"] = sorted(exclude)
                state["plan"] = new_plan
                state["prev_budget"] = state["budget"]
                facts = ("Removed %s (%s) from the plan. %s" % (hit["row"]["name"], cid, _plan_summary(new_plan)))
                reply = _llm_phrase(facts, msg, LLM_INSTANCE)
                return {"reply": reply, "plan": new_plan, "budget": state["budget"], "brief": brief,
                        "changed": True, "actions": [{"type": "exclude", "creator_id": cid}],
                        "meta": {"llm": LLM_INSTANCE.usage()}}
        elif hit and hit["where"] == "rejected":
            return {"reply": "%s (%s) is already not in the plan: %s" % (
                hit["row"]["name"], hit["row"]["creator_id"], hit["row"]["reason"]),
                "plan": plan, "budget": state["budget"], "brief": brief, "changed": False, "actions": [],
                "meta": {"llm": LLM_INSTANCE.usage()}}

    # 3) why not / why a creator
    hit = _find_creator(plan, inputs, msg)
    if hit and (("why" in low) or ("explain" in low) or ("tell me about" in low) or ("post" in low)):
        facts, _ = _creator_facts(plan, hit, inputs)
        reply = _llm_phrase(facts, msg, LLM_INSTANCE)
        return {"reply": reply, "plan": plan, "budget": state["budget"], "brief": brief, "changed": False,
                "actions": [], "meta": {"llm": LLM_INSTANCE.usage()}}

    # 4) rejection / disagreement / risk / totals questions
    if any(w in low for w in ("reject", "not chosen", "who did you", "strongest")):
        rows = plan["rejected"][:3]
        facts = "Strongest rejected candidates: " + " | ".join(
            "%s (%s): %s" % (r["name"], r["creator_id"], r["reason"]) for r in rows)
        reply = _llm_phrase(facts, msg, LLM_INSTANCE)
        return {"reply": reply, "plan": plan, "budget": state["budget"], "brief": brief, "changed": False,
                "actions": [], "meta": {"llm": LLM_INSTANCE.usage()}}
    if any(w in low for w in ("disagree", "conflict", "settle", "agents")):
        if plan["disagreements"]:
            facts = "Agent disagreements and how the planner settled them: " + " | ".join(
                "%s (%s): %s. %s" % (d["name"], d["creator_id"], d["split"], d["resolution"])
                for d in plan["disagreements"][:3])
        else:
            facts = "The three agents did not disagree on any chosen creator in this plan. Rule: auditor veto below trust 0.30, then trust and trend multipliers change each creator's risk-adjusted value."
        reply = _llm_phrase(facts, msg, LLM_INSTANCE)
        return {"reply": reply, "plan": plan, "budget": state["budget"], "brief": brief, "changed": False,
                "actions": [], "meta": {"llm": LLM_INSTANCE.usage()}}
    if any(w in low for w in ("content risk", "medical", "extreme diet", "violent",
                              "adult content", "safety", "safe")):
        risk_available = any(
            inp.get("risk_assessment_available", True) for inp in inputs.values()
        )
        if not risk_available:
            facts = ("This dataset has no content-risk labels. The planner did not assess creators "
                     "for medical claims, violent or adult content, or extreme dieting. No risk flags "
                     "must not be interpreted as safe; review the source posts before approval.")
        else:
            facts = ("Content-risk screening uses the trained labeled-caption classifier. "
                     "Its estimates are not a guarantee of safety; review source posts before approval.")
        reply = _llm_phrase(facts, msg, LLM_INSTANCE)
        return {"reply": reply, "plan": plan, "budget": state["budget"], "brief": brief, "changed": False,
                "actions": [], "meta": {"llm": LLM_INSTANCE.usage()}}
    if any(w in low for w in ("risk", "range", "uncertain", "low", "safe")):
        e = plan["expected"]
        risky = sorted(plan["creators"], key=lambda c: (c["expected"]["low"] / max(c["expected"]["base"], 1)))[:3]
        facts = ("%s The range shows uncertainty: the low estimate is a conservative 20%% quantile bound. "
                 "Creators with a wide range get less than their base value in the planner. "
                 "Widest downside among chosen: %s." % (_plan_summary(plan), ", ".join(
                     "%s (low %s vs base %s)" % (c["name"], fmt_inr(c["expected"]["low"]), fmt_inr(c["expected"]["base"]))
                     for c in risky)))
        reply = _llm_phrase(facts, msg, LLM_INSTANCE)
        return {"reply": reply, "plan": plan, "budget": state["budget"], "brief": brief, "changed": False,
                "actions": [], "meta": {"llm": LLM_INSTANCE.usage()}}
    if any(w in low for w in ("change", "what if", "what would", "new information")):
        rows = plan.get("what_would_change", [])
        facts = "What new information would change the plan: " + " ".join(rows)
        reply = _llm_phrase(facts, msg, LLM_INSTANCE)
        return {"reply": reply, "plan": plan, "budget": state["budget"], "brief": brief, "changed": False,
                "actions": [], "meta": {"llm": LLM_INSTANCE.usage()}}

    # 5) general summary
    facts = ("%s Brief: %s. Chosen creators: %s. " % (
        _plan_summary(plan), brief.get("goal", ""),
        ", ".join("%s (%d post%s, ₹%s)" % (c["name"], c["posts"], "" if c["posts"] == 1 else "s", fmt_inr(c["cost"]))
                  for c in plan["creators"])))
    facts += "You can ask 'Why not <creator>?', a budget change like 'Cut the budget to ₹6,00,000', or 'What would change the plan?'."
    reply = _llm_phrase(facts, msg, LLM_INSTANCE)
    return {"reply": reply, "plan": plan, "budget": state["budget"], "brief": brief, "changed": False,
            "actions": [], "meta": {"llm": LLM_INSTANCE.usage()}}
