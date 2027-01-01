"""Spending planner: combines the three agents, settles disagreement, splits budget.

The plan is a recommendation only. A person approves it before money is spent.
"""
import math

import numpy as np

from config import (DEFAULT_BUDGET, MAX_MEGA, MAX_POSTS_PER_CREATOR,
                    MAX_SHARE_PER_CREATOR, MEGA_FOLLOWERS, MIN_CREATORS)

FIT_TOPIC_MIN = 0.5      # frozen rule: at least half of recent posts fit brief topics
FIT_RISK_MAX = 0.10      # frozen rule: at most 10% of checked posts carry an avoided claim
TRUST_VETO = 0.30        # Campaign Auditor veto below this trust score
MIN_RECENT_POSTS = 3     # at least 3 posts in the previous 28 days


def fmt_inr(x):
    """Indian digit grouping, e.g. 1000000 -> 10,00,000."""
    x = int(round(x))
    s = str(abs(x))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts) + "," + tail
    return ("-" if x < 0 else "") + s


def brief_fit(inp, brief):
    """Frozen fit rule. Returns (ok, reason, details)."""
    if inp["recent_posts_28"] < MIN_RECENT_POSTS:
        return False, "too few recent posts (%d in the last 28 days, need %d)" % (
            inp["recent_posts_28"], MIN_RECENT_POSTS), {
                "topic_share": 0.0, "risk_share": None,
                "risk_assessment": "unscored" if not inp.get("risk_assessment_available", True) else "available",
            }
    cats = brief.get("target_categories") or []
    topics_recent = inp["recent_topics_28"]
    topic_share = 1.0
    if cats and topics_recent:
        want = set(cats)
        topic_share = sum(1 for cs in topics_recent if want.intersection(cs)) / len(topics_recent)
    risk_share = 0.0 if inp.get("risk_assessment_available", True) else None
    avoid = brief.get("avoid_risks") or []
    risk_available = inp.get("risk_assessment_available", True)
    if avoid and risk_available:
        flagged = sum(inp["risk_flags"].get(a, 0) for a in avoid)
        risk_share = flagged / max(inp["n_risk_checked"], 1)
    elif avoid:
        risk_share = None
    details = {"topic_share": topic_share, "risk_share": risk_share,
               "risk_assessment": "available" if risk_available else "unscored"}
    if cats and topic_share < FIT_TOPIC_MIN:
        return False, "topic fit %.0f%% is below the %d%% rule" % (
            topic_share * 100, FIT_TOPIC_MIN * 100), details
    if avoid and risk_share is not None and risk_share > FIT_RISK_MAX:
        return False, "avoided content in %.0f%% of checked posts" % (risk_share * 100), details
    return True, "", details


def baseline_range(inp, baseline):
    """Usual-result baseline estimate and range (from training target quantiles)."""
    usual = inp["usual"]
    lo = max(0.0, (usual + 1) * math.exp(baseline["q10"]) - 1)
    hi = (usual + 1) * math.exp(baseline["q90"]) - 1
    return {"low": lo, "base": usual, "high": hi}


def evaluate_candidates(inputs, brief, budget, baseline, use_trend=True, use_intel=True,
                        use_auditor=True, exclude=(), trust_override=None):
    """Score every creator that fits the brief. Returns (candidates, rejected_rows, vetoes)."""
    cands, rejected, vetoes = [], [], []
    # Trend Scout: compare each creator's forecast growth with the pool median, so a
    # market-wide fall does not push every creator into the same multiplier clip.
    ln_growth = [math.log(max(inp["trend_growth"], 0.05)) for inp in inputs.values()]
    med_ln_growth = float(np.median(ln_growth)) if ln_growth else 0.0
    for cid, inp in inputs.items():
        if cid in exclude:
            continue
        ok, why, fit = brief_fit(inp, brief)
        if not ok:
            rejected.append({"creator_id": cid, "name": inp["name"], "reason": "does not fit the brief: " + why,
                             "kind": "fit", "intel_base": inp["expected"]["base"],
                             "price": inp["price"], "followers": inp["followers"]})
            continue
        price = inp["price"]
        k_max = min(MAX_POSTS_PER_CREATOR, int(math.floor(MAX_SHARE_PER_CREATOR * budget / price)))
        if k_max <= 0:
            rejected.append({"creator_id": cid, "name": inp["name"],
                             "reason": "one post (₹%s) is over the 35%% per-creator limit for this budget" % fmt_inr(price),
                             "kind": "share_cap", "intel_base": inp["expected"]["base"],
                             "price": price, "followers": inp["followers"]})
            continue
        if not use_intel:
            exp = baseline_range(inp, baseline)
        else:
            exp = inp["expected"]
        trust = inp["trust"]
        if trust_override and cid in trust_override:
            trust = trust_override[cid]
        trend_g = inp["trend_growth"]
        trend_rel = math.log(max(trend_g, 0.05)) - med_ln_growth
        trend_med_growth = math.exp(med_ln_growth)
        if use_auditor and trust < TRUST_VETO:
            vetoes.append({"creator_id": cid, "name": inp["name"], "trust": trust,
                           "flags": inp["flags"], "intel_base": exp["base"],
                           "intel_high": exp["high"], "trend_growth": trend_g,
                           "trend_rel": trend_rel, "trend_median": trend_med_growth,
                           "intel_lift": exp["base"] / max(inp["usual"], 1.0),
                           "price": price, "followers": inp["followers"],
                           "reason": "Campaign Auditor veto: trust %.2f is below %.2f (%s)" % (
                               trust, TRUST_VETO, "; ".join(inp["flags"]) or "anomaly pattern")})
            continue
        trust_mult = (0.55 + 0.45 * trust) if use_auditor else 1.0
        trend_mult = float(np.clip(1.0 + 0.60 * trend_rel, 0.80, 1.25)) if use_trend else 1.0
        risk_value = 0.65 * exp["base"] + 0.35 * exp["low"]
        value = risk_value * trust_mult * trend_mult
        # expected views stated for the chosen posts (unadjusted)
        cands.append({
            "creator_id": cid, "name": inp["name"], "handle": inp["handle"],
            "followers": inp["followers"], "band": inp["band"], "price": price,
            "k_max": k_max, "value": value, "expected": exp, "usual": inp["usual"],
            "trust": trust, "trend_growth": trend_g, "trend_topics": inp["trend_topics"],
            "trend_rel": trend_rel, "trend_median": trend_med_growth,
            "flags": inp["flags"], "fit": fit, "trend_mult": trend_mult,
            "trust_mult": trust_mult, "risk_value": risk_value,
            "latent_score": value / price,
            "intel_lift": exp["base"] / max(inp["usual"], 1.0),
            "inp": inp,
        })
    return cands, rejected, vetoes


def _total(items, by_id):
    return sum(by_id[c]["value"] * items[c]["k"] for c in items)


def _feasible(items, cands, budget, mega_ids):
    if sum(cands[c]["price"] * items[c]["k"] for c in items) > budget + 1e-6:
        return False
    if sum(1 for c in items if items[c]["k"] > 0 and cands[c]["followers"] >= MEGA_FOLLOWERS) > MAX_MEGA:
        return False
    return True


def _greedy(cands, budget, seed_ids=None):
    by_id = {c["creator_id"]: c for c in cands}
    items = {c["creator_id"]: {"k": 0} for c in cands}

    def spent():
        return sum(by_id[c]["price"] * items[c]["k"] for c in items)

    def mega_count():
        return sum(1 for c in items if items[c]["k"] > 0 and by_id[c]["followers"] >= MEGA_FOLLOWERS)

    if seed_ids:
        for cid in seed_ids:
            c = by_id[cid]
            if items[cid]["k"] < c["k_max"] and spent() + c["price"] <= budget + 1e-6:
                if c["followers"] >= MEGA_FOLLOWERS and mega_count() >= MAX_MEGA:
                    continue
                items[cid]["k"] += 1
    while True:
        s = spent()
        mc = mega_count()
        best, best_score = None, 0.0
        for c in cands:
            cid = c["creator_id"]
            if items[cid]["k"] >= c["k_max"]:
                continue
            if s + c["price"] > budget + 1e-6:
                continue
            if c["followers"] >= MEGA_FOLLOWERS and items[cid]["k"] == 0 and mc >= MAX_MEGA:
                continue
            score = c["value"] / c["price"]
            if score > best_score:
                best, best_score = cid, score
        if best is None:
            break
        items[best]["k"] += 1
    return items


def _local_search(items, cands, budget):
    by_id = {c["creator_id"]: c for c in cands}
    cids = list(by_id.keys())

    def spent():
        return sum(by_id[c]["price"] * items[c]["k"] for c in items)

    def valid():
        if spent() > budget + 1e-6:
            return False
        mega = sum(1 for c in items if items[c]["k"] > 0 and by_id[c]["followers"] >= MEGA_FOLLOWERS)
        return mega <= MAX_MEGA

    def distinct():
        return sum(1 for c in items if items[c]["k"] > 0)

    for _ in range(80):
        improved = False
        cur = _total(items, by_id)
        # 1) add one post
        for c in cands:
            cid = c["creator_id"]
            if items[cid]["k"] < c["k_max"] and spent() + c["price"] <= budget + 1e-6:
                items[cid]["k"] += 1
                if valid():
                    improved = True
                    break
                items[cid]["k"] -= 1
        if improved:
            continue
        # 2) move one post from one creator to another (budget may free or cost)
        for a in cids:
            if items[a]["k"] == 0:
                continue
            for b in cids:
                if a == b or items[b]["k"] >= by_id[b]["k_max"]:
                    continue
                if items[a]["k"] - 1 == 0 and distinct() - 1 < MIN_CREATORS:
                    continue
                delta = by_id[b]["value"] - by_id[a]["value"]
                if delta <= 1e-9:
                    continue
                items[a]["k"] -= 1
                items[b]["k"] += 1
                if valid() and _total(items, by_id) > cur + 1e-6:
                    improved = True
                    break
                items[a]["k"] += 1
                items[b]["k"] -= 1
            if improved:
                break
        if improved:
            continue
        # 3) 2-for-1: remove two posts, add one higher-value post (frees budget)
        for a in cids:
            if items[a]["k"] == 0:
                continue
            for a2 in cids:
                if items[a2]["k"] == 0 or (a2 == a and items[a]["k"] < 2):
                    continue
                if items[a]["k"] - (1 if a == a2 else 0) == 0 or False:
                    pass
                if items[a]["k"] - (1 if a == a2 else 0) == 0 or False:
                    pass
                # simulate removing from a and a2
                items[a]["k"] -= 1
                items[a2]["k"] -= 1
                removed_val = by_id[a]["value"] + by_id[a2]["value"]
                if distinct() < MIN_CREATORS:
                    items[a]["k"] += 1
                    items[a2]["k"] += 1
                    continue
                for b in cids:
                    if b in (a, a2) or items[b]["k"] >= by_id[b]["k_max"]:
                        continue
                    if by_id[b]["value"] <= removed_val:
                        continue
                    items[b]["k"] += 1
                    if valid() and _total(items, by_id) > cur + 1e-6:
                        improved = True
                        break
                    items[b]["k"] -= 1
                if improved:
                    break
                items[a]["k"] += 1
                items[a2]["k"] += 1
            if improved:
                break
        if improved:
            continue
        # 4) 1-for-2: remove one post, add two cheaper posts
        for a in cids:
            if items[a]["k"] == 0:
                continue
            items[a]["k"] -= 1
            if distinct() < MIN_CREATORS:
                items[a]["k"] += 1
                continue
            for b in cids:
                if b == a or items[b]["k"] >= by_id[b]["k_max"]:
                    continue
                for b2 in cids:
                    if b2 in (a, b) or items[b2]["k"] >= by_id[b2]["k_max"]:
                        continue
                    if by_id[b]["value"] + by_id[b2]["value"] <= by_id[a]["value"]:
                        continue
                    items[b]["k"] += 1
                    items[b2]["k"] += 1
                    if valid() and _total(items, by_id) > cur + 1e-6:
                        improved = True
                        break
                    items[b]["k"] -= 1
                    items[b2]["k"] -= 1
                if improved:
                    break
            if improved:
                break
            items[a]["k"] += 1
        if not improved:
            break
    return items


def make_plan(inputs, brief, budget=DEFAULT_BUDGET, baseline=None, use_trend=True,
              use_intel=True, use_auditor=True, exclude=(), trust_override=None,
              for_app=False):
    """Build a plan. Returns a JSON-serialisable dict."""
    budget = float(budget)
    if baseline is None:
        baseline = {"q10": -0.5, "q90": 0.5}
    exclude = set(exclude or ())
    cands, rejected, vetoes = evaluate_candidates(
        inputs, brief, budget, baseline, use_trend, use_intel, use_auditor, exclude, trust_override)
    if not cands:
        return {"error": "No creator fits this brief and budget.", "budget": budget,
                "brief": brief, "rejected": _top_rejected(vetoes + rejected, 10)}

    by_id = {c["creator_id"]: c for c in cands}
    # feasibility for at least 4 creators
    cheapest = sorted(c["price"] for c in cands)
    min_cost_4 = sum(cheapest[:MIN_CREATORS]) if len(cheapest) >= MIN_CREATORS else sum(cheapest)
    if len(cands) < MIN_CREATORS or min_cost_4 > budget:
        return {"error": "Budget ₹%s is too small to back %d creators at the rate card." % (fmt_inr(budget), MIN_CREATORS),
                "budget": budget, "brief": brief, "rejected": _top_rejected(vetoes + rejected, 10)}

    items = _greedy(cands, budget)
    if sum(1 for k in items.values() if k["k"] > 0) < MIN_CREATORS:
        # seeded start: best 4 distinct creators by value per cost (cheapest enough to fit)
        order = sorted(cands, key=lambda c: c["value"] / c["price"], reverse=True)
        seed, spent = [], 0.0
        for c in order:
            if len(seed) >= MIN_CREATORS:
                break
            if spent + c["price"] <= budget:
                seed.append(c["creator_id"])
                spent += c["price"]
        if len(seed) >= MIN_CREATORS:
            items = _greedy(cands, budget, seed_ids=seed)
    items = _local_search(items, cands, budget)
    chosen = [cid for cid in items if items[cid]["k"] > 0]
    if len(chosen) < MIN_CREATORS:
        return {"error": "Could not build a plan with %d creators under these limits." % MIN_CREATORS,
                "budget": budget, "brief": brief, "rejected": _top_rejected(vetoes + rejected, 10)}

    creators_out = []
    total = {"cost": 0.0, "low": 0.0, "base": 0.0, "high": 0.0}
    disagreements = []
    for cid in sorted(chosen, key=lambda x: -by_id[x]["expected"]["base"] * items[x]["k"]):
        c = by_id[cid]
        k = items[cid]["k"]
        cost = k * c["price"]
        inp = c["inp"]
        total["cost"] += cost
        total["low"] += c["expected"]["low"] * k
        total["base"] += c["expected"]["base"] * k
        total["high"] += c["expected"]["high"] * k
        reasons, evidence = _creator_reasons(c, k, inp, use_trend, use_intel, use_auditor, budget)
        creators_out.append({
            "creator_id": cid, "name": c["name"], "handle": c["handle"],
            "followers": c["followers"], "band": c["band"], "price": c["price"],
            "posts": k, "cost": cost, "share_of_budget": cost / budget,
            "expected": {"low": round(c["expected"]["low"], 1), "base": round(c["expected"]["base"], 1),
                         "high": round(c["expected"]["high"], 1)},
            "expected_total": {"low": round(c["expected"]["low"] * k, 1),
                               "base": round(c["expected"]["base"] * k, 1),
                               "high": round(c["expected"]["high"] * k, 1)},
            "usual_result": round(c["usual"], 1),
            "agents": {
                "trend_scout": {"growth": round(c["trend_growth"], 3), "topics": c["trend_topics"]},
                "influencer_intel": {"expected_lift": round(c["intel_lift"], 3),
                                     "low": round(c["expected"]["low"], 1), "high": round(c["expected"]["high"], 1)},
                "campaign_auditor": {"trust": round(c["trust"], 3), "flags": c["flags"]},
            },
            "fit": c["fit"],
            "reasons": reasons, "evidence": evidence,
        })
        d = _disagreement_for(c, inp, use_trend, use_intel, use_auditor)
        if d:
            disagreements.append(d)

    for v in vetoes:
        d = _veto_disagreement(v)
        if d and use_trend and use_auditor:
            disagreements.append(d)

    for v in vetoes:
        d = _veto_disagreement(v)
        if d and use_trend and use_auditor:
            disagreements.append(d)

    # rejected candidates
    chosen_set = set(chosen)
    rejected_rows = list(vetoes) + list(rejected)
    for c in cands:
        if c["creator_id"] in chosen_set:
            continue
        k = items[c["creator_id"]]["k"]
        kind, why = _why_rejected(c, cands, items, budget, by_id)
        rejected_rows.append({"creator_id": c["creator_id"], "name": c["name"],
                              "followers": c["followers"], "price": c["price"],
                              "intel_base": c["expected"]["base"], "intel_low": c["expected"]["low"],
                              "intel_high": c["expected"]["high"], "trust": c["trust"],
                              "trend_growth": c["trend_growth"], "flags": c["flags"],
                              "kind": kind, "reason": why})
    rejected_sorted = sorted(rejected_rows, key=lambda r: -(r.get("intel_high") or r.get("intel_base") or 0))
    rejected_top = _top_rejected(rejected_sorted, 8)

    plan = {
        "budget": budget, "spent": total["cost"], "left": budget - total["cost"],
        "expected": {"low": round(total["low"], 1), "base": round(total["base"], 1),
                     "high": round(total["high"], 1)},
        "creators": creators_out,
        "n_creators": len(creators_out),
        "n_mega": sum(1 for c in creators_out if c["followers"] >= MEGA_FOLLOWERS),
        "rejected": rejected_top,
        "n_rejected": len(rejected_rows),
        "disagreements": _top_disagreements(disagreements),
        "n_disagreements": len(disagreements),
        "agents_used": {"trend_scout": use_trend, "influencer_intel": use_intel,
                        "campaign_auditor": use_auditor},
    }
    if for_app:
        plan["what_would_change"] = what_would_change(inputs, brief, budget, baseline, plan,
                                                      use_trend, use_intel, use_auditor,
                                                      exclude, trust_override)
    return plan


def _top_rejected(rows, n):
    seen, out = set(), []
    for r in rows:
        cid = r["creator_id"]
        if cid in seen:
            continue
        seen.add(cid)
        out.append({
            "creator_id": cid, "name": r.get("name", cid),
            "followers": r.get("followers"), "price": r.get("price"),
            "reason": r["reason"], "kind": r.get("kind", "other"),
            "intel_base": _round(r.get("intel_base")), "intel_high": _round(r.get("intel_high")),
            "trust": _round(r.get("trust")), "trend_growth": _round(r.get("trend_growth"), 3),
            "flags": r.get("flags", []),
        })
        if len(out) >= n:
            break
    return out


def _round(x, nd=1):
    return None if x is None else round(float(x), nd)


def _agent_rows(c, inp, use_trend, use_intel, use_auditor):
    return (c.get("trend_growth"), c.get("intel_lift"), c.get("trust"))


def _creator_reasons(c, k, inp, use_trend, use_intel, use_auditor, budget):
    exp = c["expected"]
    reasons = []
    evidence = {}
    evidence["recent_posts_28"] = inp["recent_posts_28"]
    evidence["median_of_last_10_results"] = round(c["usual"], 1)
    evidence["topic_fit"] = "%d%% of last 28 days fit the brief" % round(c["fit"]["topic_share"] * 100)
    if c["fit"]["risk_share"] is None:
        evidence["avoided_content"] = "Not scored: no labeled content-risk data is available."
    else:
        evidence["avoided_content"] = "%d of %d checked posts flagged" % (
            round(c["fit"]["risk_share"] * inp["n_risk_checked"]), inp["n_risk_checked"])
    if use_intel:
        reasons.append("Influencer Intel expects %.0f to %.0f views per post (base %.0f), %.2fx their usual %.0f." % (
            exp["low"], exp["high"], exp["base"], c["intel_lift"], c["usual"]))
    else:
        reasons.append("Influencer Intel is off: using the usual result of %.0f views per post." % c["usual"])
    if use_trend:
        word = "above" if c["trend_rel"] > 0.05 else ("below" if c["trend_rel"] < -0.05 else "near")
        reasons.append("Trend Scout forecasts topic growth ×%.2f over 4 weeks (%s the pool median ×%.2f) for %s." % (
            c["trend_growth"], word, c["trend_median"], ", ".join(c["trend_topics"][:2]) or "their topics"))
    if use_auditor:
        if c["flags"]:
            reasons.append("Campaign Auditor trust %.2f, with notes: %s." % (c["trust"], "; ".join(c["flags"])))
        else:
            reasons.append("Campaign Auditor trust %.2f: no jump, gap or topic break found." % c["trust"])
    reasons.append("₹%s for %d post%s (%.0f%% of the budget); per-creator cap is 35%%." % (
        fmt_inr(k * c["price"]), k, "" if k == 1 else "s", 100.0 * k * c["price"] / budget))
    return reasons, evidence


def _disagreement_for(c, inp, use_trend, use_intel, use_auditor):
    if not (use_trend and use_intel and use_auditor):
        return None
    g, rel, lift, trust = c["trend_growth"], c["trend_rel"], c["intel_lift"], c["trust"]
    trend_txt = "topic growth ×%.2f over 4 weeks (pool median ×%.2f)" % (g, c["trend_median"])
    if trust < 0.65 and (rel >= 0.05 or lift >= 1.05):
        if rel >= 0.05:
            split = "Trend Scout favours, Campaign Auditor doubts"
        else:
            split = "Influencer Intel favours, Campaign Auditor doubts"
        return {
            "creator_id": c["creator_id"], "name": c["name"],
            "split": split,
            "agents": {"trend_scout": trend_txt,
                       "influencer_intel": "expected %.0f views per post (%.2fx usual)" % (c["expected"]["base"], lift),
                       "campaign_auditor": "trust %.2f (%s)" % (trust, "; ".join(c["flags"]) or "below comfort level")},
            "resolution": "Kept, but value cut by trust multiplier %.2f and trend multiplier %.2f. Auditor veto applies below %.2f." % (
                c["trust_mult"], c["trend_mult"], TRUST_VETO),
            "chosen": True,
        }
    if rel <= -0.05 and lift >= 1.08:
        return {
            "creator_id": c["creator_id"], "name": c["name"],
            "split": "Influencer Intel favours, Trend Scout doubts",
            "agents": {"trend_scout": trend_txt,
                       "influencer_intel": "expected %.0f views per post (%.2fx usual)" % (c["expected"]["base"], lift),
                       "campaign_auditor": "trust %.2f" % trust},
            "resolution": "Kept at a reduced value (trend multiplier %.2f); a forecast above the pool median would raise their budget share." % c["trend_mult"],
            "chosen": True,
        }
    if rel >= 0.05 and lift < 0.98:
        return {
            "creator_id": c["creator_id"], "name": c["name"],
            "split": "Trend Scout favours, Influencer Intel doubts",
            "agents": {"trend_scout": trend_txt,
                       "influencer_intel": "expected %.0f views per post (%.2fx usual)" % (c["expected"]["base"], lift),
                       "campaign_auditor": "trust %.2f" % trust},
            "resolution": "Trend bonus (x%.2f) applied but the creator's own expected result stays below their usual; kept for topic reach." % c["trend_mult"],
            "chosen": True,
        }
    return None


def _veto_disagreement(v):
    if v.get("trend_rel", -1.0) >= 0.05:
        return {
            "creator_id": v["creator_id"], "name": v["name"],
            "split": "Trend Scout favours, Campaign Auditor vetoes",
            "agents": {"trend_scout": "topic growth ×%.2f over 4 weeks (pool median ×%.2f)" % (v["trend_growth"], v.get("trend_median", 1.0)),
                       "influencer_intel": "expected %.0f views per post (%.2fx usual)" % (v["intel_base"], v.get("intel_lift", 1.0)),
                       "campaign_auditor": "trust %.2f (%s)" % (v["trust"], "; ".join(v["flags"]) or "anomaly pattern")},
            "resolution": "Rejected. The auditor veto (trust below %.2f) overrides the trend signal; the creator appears in the rejected list." % TRUST_VETO,
            "chosen": False,
        }
    return None


def _why_rejected(c, cands, items, budget, by_id):
    if c["trust"] < TRUST_VETO:
        return "auditor_veto", "Auditor trust %.2f is below the veto line %.2f (%s)." % (
            c["trust"], TRUST_VETO, "; ".join(c["flags"]) or "anomaly pattern")
    best_chosen = min((by_id[x]["value"] / by_id[x]["price"] for x in items if items[x]["k"] > 0), default=0.0)
    if c["value"] / c["price"] >= best_chosen * 0.9:
        return "budget", "Strong score, but the budget is full: value %.0f per ₹1,000 is close to the chosen set." % (
            c["value"] / c["price"] * 1000)
    if c["trend_rel"] <= -0.08:
        return "trend", "Expected %.0f views per post, but Trend Scout forecasts ×%.2f topic growth, below the pool median ×%.2f; value %.0f per ₹1,000." % (
            c["expected"]["base"], c["trend_growth"], c["trend_median"], c["value"] / c["price"] * 1000)
    return "score", "Lower risk-adjusted value per rupee (%.0f per ₹1,000) than the chosen creators." % (
        c["value"] / c["price"] * 1000)


def _top_disagreements(rows, n=6):
    seen, out = set(), []
    # strongest conflicts first
    for r in rows:
        if r["creator_id"] in seen:
            continue
        seen.add(r["creator_id"])
        out.append(r)
        if len(out) >= n:
            break
    return out


def what_would_change(inputs, brief, budget, baseline, plan, use_trend, use_intel,
                      use_auditor, exclude, trust_override):
    out = []
    chosen = {c["creator_id"] for c in plan["creators"]}
    try:
        p2 = make_plan(inputs, brief, budget * 1.5, baseline, use_trend, use_intel,
                       use_auditor, exclude, trust_override)
        if "creators" in p2:
            added = [c for c in p2["creators"] if c["creator_id"] not in chosen]
            if added:
                a = added[0]
                out.append("At a budget of ₹%s, the plan adds %s (%s) with %d post%s for about %s more expected views." % (
                    fmt_inr(budget * 1.5), a["name"], a["creator_id"], a["posts"], "" if a["posts"] == 1 else "s",
                    fmt_inr(a["expected_total"]["base"])))
            else:
                out.append("At ₹%s the chosen set stays the same; extra money would go to more posts from the same creators." % fmt_inr(budget * 1.5))
    except Exception:
        pass
    try:
        p3 = make_plan(inputs, brief, budget * 0.6, baseline, use_trend, use_intel,
                       use_auditor, exclude, trust_override)
        if "creators" in p3:
            kept = {c["creator_id"] for c in p3["creators"]}
            dropped = [c for c in plan["creators"] if c["creator_id"] not in kept]
            if dropped:
                out.append("If the budget is cut to ₹%s, the first cut is %s (%s, saves ₹%s)." % (
                    fmt_inr(budget * 0.6), dropped[0]["name"], dropped[0]["creator_id"],
                    fmt_inr(dropped[0]["cost"])))
            else:
                out.append("If the budget is cut to ₹%s, the same creators get fewer posts." % fmt_inr(budget * 0.6))
    except Exception:
        pass
    vetoed = [r for r in plan["rejected"] if r["kind"] == "auditor_veto"]
    if vetoed:
        v = vetoed[0]
        out.append("New evidence that %s (%s) had a genuine viral moment would raise their trust above %.2f and reopen them: expected %s views per post at ₹%s." % (
            v["name"], v["creator_id"], TRUST_VETO, fmt_inr(v.get("intel_base") or 0), fmt_inr(v.get("price") or 0)))
    fit_rej = [r for r in plan["rejected"] if r["kind"] == "fit"]
    if fit_rej:
        r = fit_rej[0]
        out.append("If the brand accepts creators whose topics only partly fit the brief, %s (%s) would enter the pool (expected %s views per post)." % (
            r["name"], r["creator_id"], fmt_inr(r.get("intel_base") or 0)))
    trend_rej = [r for r in plan["rejected"] if r["kind"] == "trend"]
    if trend_rej:
        r = trend_rej[0]
        out.append("If Trend Scout's topic forecast for %s (%s) turns up to 1.0x, they would compete for budget." % (
            r["name"], r["creator_id"]))
    if not out:
        out.append("A lower budget or a new brief topic would change the plan. Try a budget change in the chat.")
    return out
