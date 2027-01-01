"""Run the challenge test rules and save artifacts/results.json for the app."""
import json
import math
import os
import pickle
import time
from bisect import bisect_left
from collections import Counter
from datetime import date, timedelta

import numpy as np

from config import (ART_DIR, DATASET_META, DATA_END, DATA_SOURCE, FINAL_START,
                    LIVE_DATE, OBSERVATION_LAG_DAYS,
                    MAX_MEGA, MAX_SHARE_PER_CREATOR, MEGA_FOLLOWERS,
                    PLAN_DATES, RATE_CARD, SEED, TUNE_START, ensure_dirs)
from features import (FEATURES, TOPIC_CAT, TOPICS, ContentClassifier,
                      TrendScout, auditor_report, build_topic_dates,
                      group_by_creator, history_row, jump_baseline_score,
                      load_data, make_rows, usual_of)
from llm import LLM_INSTANCE
from planner import brief_fit, fmt_inr, make_plan

BRIEF_BACKTEST = {
    "brand": "Sunscreen for daily use",
    "goal": "Reach first-time buyers",
    "audience": "Ages 18 to 30",
    "topics": ["skincare", "beauty", "outdoor life"],
    "target_categories": ["skincare", "beauty", "outdoor"],
    "avoid_risks": ["medical_claims"],
    "brief_text": "Sunscreen for daily use. Goal: reach first-time buyers. Audience: ages 18 to 30; topics: skincare, beauty, outdoor life. Avoid: medical claims.",
    "parsed_by": "rules",
}
BUDGET = 1_000_000


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def bootstrap_diff(ids, diff_by_id, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    if not ids:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    arr = np.array(ids, dtype=object)
    means = []
    for _ in range(n_boot):
        samp = rng.choice(arr, size=len(arr), replace=True)
        d = sum(diff_by_id[c][0] for c in samp)
        n = sum(diff_by_id[c][1] for c in samp)
        means.append(d / n if n else 0.0)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(np.mean(means)), "ci_low": float(lo), "ci_high": float(hi),
            "clear_win": bool(lo > 0)}


def mae_bootstrap(meta, err_model, err_base, seed=SEED):
    ids = sorted(set(m["creator_id"] for m in meta))
    diff = {}
    for m, em, eb in zip(meta, err_model, err_base):
        s, n = diff.get(m["creator_id"], (0.0, 0))
        diff[m["creator_id"]] = (s + (eb - em), n + 1)
    res = bootstrap_diff(ids, diff, seed=seed)
    res["n_creators"] = len(ids)
    return res


def follower_band_metrics(meta, actual, prediction, baseline_prediction,
                          interval_low, interval_high, creators):
    """Final-test diagnostics by rate-card band; never used for tuning."""
    arrays = (actual, prediction, baseline_prediction, interval_low, interval_high)
    if any(len(values) != len(meta) for values in arrays):
        raise ValueError("slice metrics require aligned predictions and metadata")
    rows = []
    for band, (lower, upper, _) in enumerate(RATE_CARD):
        indices = [
            index for index, item in enumerate(meta)
            if creators[item["creator_id"]]["band"] == band
        ]
        if not indices:
            continue
        y = actual[indices]
        pred = prediction[indices]
        base = baseline_prediction[indices]
        low = interval_low[indices]
        high = interval_high[indices]
        rows.append({
            "follower_band": ("%d+" % lower if band == len(RATE_CARD) - 1
                              else "%d-%d" % (lower, upper)),
            "n_posts": len(indices),
            "n_creators": len({meta[index]["creator_id"] for index in indices}),
            "model_mae": float(np.mean(np.abs(y - pred))),
            "baseline_mae": float(np.mean(np.abs(y - base))),
            "range_coverage": float(np.mean((y >= low) & (y <= high))),
            "range_width": float(np.mean(high - low)),
        })
    return rows


def actual_window_views(by_creator, cid, D_ord, k):
    nxt = [p for p in by_creator.get(cid, []) if D_ord <= p["ord"] < D_ord + 28]
    nxt.sort(key=lambda p: p["ord"])
    return sum(p["views"] for p in nxt[:k])


def realized_plan_views(plan, by_creator, D_ord, zeroed_creator_ids=()):
    """Sum 28-day views, treating selected corrupted creators as earning zero."""
    zeroed = set(zeroed_creator_ids)
    return sum(
        actual_window_views(by_creator, creator["creator_id"], D_ord, creator["posts"])
        for creator in plan.get("creators", [])
        if creator["creator_id"] not in zeroed
    )


def most_followed_plan(inputs, brief, budget):
    elig = []
    for cid, inp in inputs.items():
        ok, _, _ = brief_fit(inp, brief)
        if ok:
            elig.append(inp)
    order = sorted(elig, key=lambda x: (-x["followers"], x["creator_id"]))
    k = {c["creator_id"]: 0 for c in order}
    spent = 0.0
    mega = 0
    for _ in range(3):
        progressed = False
        for c in order:
            cid = c["creator_id"]
            price = c["price"]
            if k[cid] >= 3:
                continue
            if spent + price > budget + 1e-6:
                continue
            if (k[cid] + 1) * price > MAX_SHARE_PER_CREATOR * budget + 1e-6:
                continue
            if c["followers"] >= MEGA_FOLLOWERS and k[cid] == 0 and mega >= MAX_MEGA:
                continue
            if c["followers"] >= MEGA_FOLLOWERS and k[cid] == 0:
                mega += 1
            k[cid] += 1
            spent += price
            progressed = True
        if not progressed:
            break
    return {cid: kk for cid, kk in k.items() if kk > 0}


# ---------------------------------------------------------------------------
# alteration for Campaign Auditor tests
# ---------------------------------------------------------------------------

def alter_spike(rng, hist):
    if len(hist) < 2:
        raise ValueError("spike corruption requires at least two posts")
    ords = [p["ord"] for p in hist]
    starts = [
        start for start in range(ords[0], ords[-1] - 12)
        if bisect_left(ords, start + 14) - bisect_left(ords, start) >= 2
    ]
    if not starts:
        raise ValueError("spike corruption requires two posts in a 14-day window")
    start = int(rng.choice(starts))
    return [
        {**p, "views": p["views"] * 5} if start <= p["ord"] < start + 14 else dict(p)
        for p in hist
    ]


def alter_delete(rng, hist):
    if len(hist) < 2:
        raise ValueError("deletion corruption requires at least two posts")
    ords = [p["ord"] for p in hist]
    width = max(1, math.ceil((ords[-1] - ords[0] + 1) / 3))
    starts = []
    for start in range(ords[0], ords[-1] - width + 2):
        first = bisect_left(ords, start)
        after = bisect_left(ords, start + width)
        if first < after and (first > 0 or after < len(ords)):
            starts.append(start)
    if not starts:
        raise ValueError("deletion corruption requires a removable one-third history window")
    start = int(rng.choice(starts))
    end = start + width
    return [dict(p) for p in hist if not start <= p["ord"] < end]


def alter_swap(rng, hist, cid, creators, by_creator):
    target = creators[cid]
    donor_ids = [oc for oc, oc_obj in creators.items()
                 if oc != cid and oc_obj["main_category"] != target["main_category"]
                 and len(by_creator.get(oc, [])) >= 5]
    donor = by_creator[donor_ids[int(rng.integers(0, len(donor_ids)))]]
    out = [dict(p) for p in hist]
    base = max(0, len(out) - 5)
    idx_d = int(rng.integers(0, max(1, len(donor) - 5)))
    repl = donor[idx_d: idx_d + 5]
    for j, src in enumerate(repl):
        pos = base + j
        if pos >= len(out):
            break
        d_ord = out[pos]["ord"]
        d_obj = out[pos]["date"]
        out[pos]["caption"] = src["caption"]
        out[pos]["topics"] = list(src["topics"])
        out[pos]["category"] = src.get("category", "other")
        out[pos]["views"] = src["views"]
        out[pos]["likes"] = src["likes"]
        out[pos]["date"] = d_obj
        out[pos]["ord"] = d_ord
    return out


def make_altered(rng, hist, cid, kind, creators, by_creator):
    if kind == "spike":
        return alter_spike(rng, hist)
    if kind == "delete":
        return alter_delete(rng, hist)
    return alter_swap(rng, hist, cid, creators, by_creator)


def alteration_kinds(count, rng):
    """Allocate altered creators in the protocol's 3:3:4 proportions."""
    if count < 0:
        raise ValueError("alteration count cannot be negative")
    weights = {"spike": 3, "delete": 3, "swap": 4}
    exact = {kind: count * weight / 10 for kind, weight in weights.items()}
    allocated = {kind: math.floor(value) for kind, value in exact.items()}
    remaining = count - sum(allocated.values())
    order = sorted(weights, key=lambda kind: (exact[kind] - allocated[kind], weights[kind]), reverse=True)
    for kind in order[:remaining]:
        allocated[kind] += 1
    kinds = [kind for kind, number in allocated.items() for _ in range(number)]
    rng.shuffle(kinds)
    return kinds


# ---------------------------------------------------------------------------
# rebuild one creator's plan inputs from a modified history
# ---------------------------------------------------------------------------

class InputBuilder:
    def __init__(self, creators, by_creator, topic_dates, pack, trend, clf, post_risk):
        self.creators = creators
        self.by = by_creator
        self.topic_dates = topic_dates
        self.m_med, self.m_lo, self.m_hi = pack["median"], pack["lo"], pack["hi"]
        self.Q, self.SCALE = pack["Q"], pack["scale"]
        self.trend = trend
        self.clf = clf
        self.post_risk = post_risk

    def build(self, cid, hist, D_ord, fc):
        c = self.creators[cid]
        if len(hist) < 10:
            return None
        hist = sorted(hist, key=lambda p: (p["ord"], p["post_id"]))
        usual = usual_of(hist)
        pseudo = hist[-10:]
        Xp = np.array([history_row(hist, usual, q["caption"], q["topics"], D_ord, self.topic_dates)
                       for q in pseudo])
        pb = self.m_med.predict(Xp)
        pl = self.m_lo.predict(Xp)
        ph = self.m_hi.predict(Xp)

        def to_views(yv):
            return max(0.0, (usual + 1.0) * math.exp(float(yv)) - 1.0)

        lo_adj = pb + self.SCALE * (pl - pb) - self.Q
        hi_adj = pb + self.SCALE * (ph - pb) + self.Q
        exp_views = {"low": to_views(np.mean(lo_adj)), "base": to_views(np.mean(pb)),
                     "high": to_views(np.mean(hi_adj))}
        if exp_views["low"] > exp_views["base"]:
            exp_views["low"] = exp_views["base"] * 0.9
        if exp_views["high"] < exp_views["base"]:
            exp_views["high"] = exp_views["base"] * 1.1
        mix = Counter()
        for p in hist[-20:]:
            for t in p["topics"]:
                mix[t] += 1
        total_mix = sum(mix.values()) or 1
        gv, gw = [], []
        for t, n in mix.items():
            if t in fc:
                gv.append(fc[t] * n)
                gw.append(n)
        trend_growth = float(sum(gv) / sum(gw)) if gw else 1.0
        recent = [p for p in hist if p["ord"] > D_ord - 28]
        recent_topics = [sorted(set(TOPIC_CAT.get(t, "other") for t in p["topics"])) for p in recent]
        risk_counts = {}
        risk_checked = 0
        for p in hist[-20:]:
            lab = self.post_risk.get(p["post_id"])
            if lab is not None:
                risk_checked += 1
            if lab is not None and lab != "safe":
                risk_counts[lab] = risk_counts.get(lab, 0) + 1
        ar = auditor_report(hist)
        return {
            "creator_id": cid, "name": c["name"], "handle": c["handle"],
            "followers": c["followers"], "band": c["band"], "price": c["price"],
            "main_category": c["main_category"],
            "usual": round(usual, 2), "expected": {k: round(v, 2) for k, v in exp_views.items()},
            "trust": round(ar["trust"], 4), "flags": ar["flags"],
            "risk_components": {"spike": round(ar["spike"], 3), "gap": round(ar["gap"], 3),
                                "shift": round(ar["shift"], 3)},
            "trend_growth": round(trend_growth, 4), "trend_topics": [t for t, _ in mix.most_common(3)],
            "topic_mix": [{"topic": t, "share": round(n / total_mix, 3)} for t, n in mix.most_common(5)],
            "recent_posts_28": len(recent), "recent_topics_28": recent_topics,
            "risk_flags": risk_counts, "n_risk_checked": risk_checked,
            "risk_assessment_available": self.clf is not None,
            "last_post_date": hist[-1]["date"].isoformat(),
        }


def main():
    t0 = time.time()
    ensure_dirs()
    creators, posts = load_data()
    if len(TOPICS) < 50:
        raise ValueError("Trend Scout evaluation requires at least 50 fixed topics")
    by = group_by_creator(posts)
    with open(os.path.join(ART_DIR, "split.json"), encoding="utf-8") as f:
        split = json.load(f)
    unseen = set(split["unseen_creators"])
    train_ids = [c for c in sorted(creators) if c not in unseen]
    with open(os.path.join(ART_DIR, "model.pkl"), "rb") as f:
        pack = pickle.load(f)
    m_med, m_lo, m_hi, Q, SCALE = pack["median"], pack["lo"], pack["hi"], pack["Q"], pack["scale"]
    baseline = pack["baseline"]
    with open(os.path.join(ART_DIR, "trend.json"), encoding="utf-8") as f:
        trend_info = json.load(f)
    with open(os.path.join(ART_DIR, "plan_inputs.json"), encoding="utf-8") as f:
        plan_inputs = json.load(f)
    with open(os.path.join(ART_DIR, "content_clf.json"), encoding="utf-8") as f:
        clf_data = json.load(f)
    clf = None if clf_data.get("status") == "unavailable" else ContentClassifier.from_json(clf_data)
    post_risk = ({p["post_id"]: clf.predict_one(p["caption"]) for p in posts}
                 if clf is not None else {})
    topic_dates = build_topic_dates(posts, train_ids)
    trend = TrendScout(posts, method=trend_info["chosen"])
    builder = InputBuilder(creators, by, topic_dates, pack, trend, clf, post_risk)
    results = {
        "generated_at": date.today().isoformat(),
        "data": {
            "source": DATA_SOURCE,
            "collection_date": DATASET_META.get("collection_date"),
            "data_end": DATA_END.isoformat(),
            "observation_lag_days": OBSERVATION_LAG_DAYS,
            "risk_labels_available": bool(DATASET_META.get("risk_labels_available", False)),
        },
    }

    # ---------------- Influencer Intel ----------------
    print("== Influencer Intel ==")
    Xtr, ytr, mtr = make_rows(by, train_ids, topic_dates, date_max=TUNE_START.toordinal() - 1)
    Xte, yte, mte = make_rows(by, train_ids, topic_dates,
                              date_min=FINAL_START.toordinal() - 1)
    pb_te = m_med.predict(Xte)
    err_model = np.abs(yte - pb_te)
    err_base = np.abs(yte)
    lo_te = pb_te + SCALE * (m_lo.predict(Xte) - pb_te) - Q
    hi_te = pb_te + SCALE * (m_hi.predict(Xte) - pb_te) + Q
    cov_te = float(np.mean((yte >= lo_te) & (yte <= hi_te)))
    width_te = float(np.mean(hi_te - lo_te))
    base_width = baseline["q90"] - baseline["q10"]
    cov_base = float(np.mean((yte >= baseline["q10"]) & (yte <= baseline["q90"])))
    intel = {
        "trained_creators": {
            "n_posts": int(len(yte)), "n_creators": len(set(m["creator_id"] for m in mte)),
            "model_mae": float(err_model.mean()), "baseline_mae": float(err_base.mean()),
            "bootstrap": mae_bootstrap(mte, err_model, err_base, seed=SEED + 1),
            "range_coverage": cov_te, "range_width": width_te,
            "baseline_range_width": base_width, "baseline_range_coverage": cov_base,
        }
    }
    intel["trained_creator_follower_band_slices"] = follower_band_metrics(
        mte, yte, pb_te, np.zeros_like(yte), lo_te, hi_te, creators
    )
    Xun, yun, mun = make_rows(by, unseen, topic_dates,
                              date_min=FINAL_START.toordinal() - 1)
    pb_un = m_med.predict(Xun)
    em_un, eb_un = np.abs(yun - pb_un), np.abs(yun)
    lo_un = pb_un + SCALE * (m_lo.predict(Xun) - pb_un) - Q
    hi_un = pb_un + SCALE * (m_hi.predict(Xun) - pb_un) + Q
    intel["unseen_creators"] = {
        "n_posts": int(len(yun)), "n_creators": len(unseen),
        "model_mae": float(em_un.mean()), "baseline_mae": float(eb_un.mean()),
        "bootstrap": mae_bootstrap(mun, em_un, eb_un, seed=SEED + 2),
        "range_coverage": float(np.mean((yun >= lo_un) & (yun <= hi_un))),
        "range_width": float(np.mean(hi_un - lo_un)),
    }
    intel["unseen_creator_follower_band_slices"] = follower_band_metrics(
        mun, yun, pb_un, np.zeros_like(yun), lo_un, hi_un, creators
    )
    Xun3, yun3, mun3 = make_rows(by, unseen, topic_dates,
                                 date_min=FINAL_START.toordinal() - 1, max_prior=3)
    pb_un3 = m_med.predict(Xun3)
    lo_un3 = pb_un3 + SCALE * (m_lo.predict(Xun3) - pb_un3) - Q
    hi_un3 = pb_un3 + SCALE * (m_hi.predict(Xun3) - pb_un3) + Q
    intel["unseen_three_posts_only"] = {
        "n_posts": int(len(yun3)), "model_mae": float(np.mean(np.abs(yun3 - pb_un3))),
        "baseline_mae": float(np.mean(np.abs(yun3))),
        "range_coverage": float(np.mean((yun3 >= lo_un3) & (yun3 <= hi_un3))),
        "note": "report-only limited-history diagnostic: features use the latest three allowed posts; the official target remains normalized by the latest-10 usual result.",
    }
    intel["llm_baseline"] = run_llm_baseline(creators, by, mte, mun, yte, pb_te, yun, pb_un, unseen)
    print("  trained: model %.4f vs base %.4f, coverage %.3f width %.3f (base width %.3f)" % (
        intel["trained_creators"]["model_mae"], intel["trained_creators"]["baseline_mae"],
        cov_te, width_te, base_width))
    print("  unseen: model %.4f vs base %.4f | 3-post model %.4f" % (
        intel["unseen_creators"]["model_mae"], intel["unseen_creators"]["baseline_mae"],
        intel["unseen_three_posts_only"]["model_mae"]))
    results["intel"] = intel

    # ---------------- Trend Scout ----------------
    print("== Trend Scout ==")
    rows = [trend.score_date(d.toordinal()) for d in PLAN_DATES]
    trend_eval = {
        "method": trend_info["chosen"],
        "n_fixed_topics": len(TOPICS),
        "dates": [{"date": r["date"], "hits": r["hits"], "momentum_hits": r["momentum_hits"],
                   "random_expected": r["random_expected"], "n_eligible": r["n_eligible"]} for r in rows],
        "avg_hits": float(np.mean([r["hits"] for r in rows])),
        "momentum_avg_hits": float(np.mean([r["momentum_hits"] for r in rows])),
        "random_avg": float(np.mean([r["random_expected"] for r in rows])),
        "topics_key": [r["top10"] for r in rows],
        "split_note": "top 10 of eligible topics vs actual fastest-growing 20%",
    }
    print("  avg hits %.2f | momentum baseline %.2f | random %.2f" % (
        trend_eval["avg_hits"], trend_eval["momentum_avg_hits"], trend_eval["random_avg"]))
    results["trend"] = trend_eval

    # ---------------- Campaign Auditor ----------------
    print("== Campaign Auditor ==")
    all_ids = sorted(creators)
    audit = {
        "protocol": {
            "draws": 20, "creators_per_draw": 50, "altered_per_draw": 10,
            "altered_types_per_draw": {"spike": 3, "delete": 3, "swap": 4},
            "spike": "multiply views by 5 in a random 14-day window with at least two posts",
            "delete": "remove posts in a random continuous date window covering one third of the history",
            "swap": "replace the last five posts with posts from an unrelated category",
        },
        "ours": {"by_type": {}, "draws": []},
        "baseline": {"by_type": {}, "draws": []},
    }
    totals = {"ours": [], "baseline": []}
    type_tot = {"ours": Counter(), "baseline": Counter()}
    n_draws = 20
    for draw in range(n_draws):
        rng = np.random.default_rng(7000 + draw)
        picked = sorted(rng.choice(all_ids, size=50, replace=False).tolist())
        altered_idx = rng.choice(50, size=10, replace=False)
        kinds = ["spike"] * 3 + ["delete"] * 3 + ["swap"] * 4
        rng.shuffle(kinds)
        altered = {picked[altered_idx[j]]: kinds[j] for j in range(10)}
        histories = {}
        for cid in picked:
            hist = [dict(p) for p in by[cid]]
            if cid in altered:
                hist = make_altered(rng, hist, cid, altered[cid], creators, by)
            histories[cid] = hist
        trust = {cid: auditor_report(histories[cid])["trust"] for cid in picked}
        jump = {cid: jump_baseline_score(histories[cid]) for cid in picked}
        for name, score in (("ours", trust), ("baseline", jump)):
            ranked = sorted(picked, key=lambda c: score[c])
            flagged = set(ranked[:10]) if name == "ours" else set(sorted(picked, key=lambda c: -score[c])[:10])
            caught = [cid for cid in altered if cid in flagged]
            totals[name].append(len(caught))
            for cid in caught:
                type_tot[name][altered[cid]] += 1
            audit[name]["draws"].append({"caught": len(caught),
                                         "by_type": dict(Counter(altered[c] for c in caught))})
    for name in ("ours", "baseline"):
        audit[name]["avg_caught"] = float(np.mean(totals[name]))
        audit[name]["avg_caught_out_of_10"] = float(np.mean(totals[name]))
        audit[name]["draws_with_6_or_more"] = int(sum(1 for x in totals[name] if x >= 6))
        for kind in ("spike", "delete", "swap"):
            denom = n_draws * (3 if kind != "swap" else 4)
            audit[name]["by_type"][kind] = round(type_tot[name][kind] / denom * 10.0, 2)
    print("  ours %.2f/10 (6+ in %d draws) vs baseline %.2f/10 | by type ours %s baseline %s" % (
        audit["ours"]["avg_caught"], audit["ours"]["draws_with_6_or_more"],
        audit["baseline"]["avg_caught"], audit["ours"]["by_type"], audit["baseline"]["by_type"]))
    results["auditor"] = audit

    # ---------------- Spending plan ----------------
    print("== Spending plan ==")
    variants = ["full", "no_trend", "no_intel", "no_auditor", "planner_baseline", "most_followed"]
    earned = {v: {cid: 0.0 for cid in all_ids} for v in variants}
    per_date = []
    eligible_union = set()
    timing = []
    for D in PLAN_DATES:
        D_ord = D.toordinal()
        inputs = plan_inputs[D.isoformat()]
        row = {"date": D.isoformat()}
        for cid, inp in inputs.items():
            ok, _, _ = brief_fit(inp, BRIEF_BACKTEST)
            if ok:
                eligible_union.add(cid)
        t = time.time()
        plans = {}
        plans["full"] = make_plan(inputs, BRIEF_BACKTEST, BUDGET, baseline, True, True, True)
        timing.append((time.time() - t) * 1000)
        plans["no_trend"] = make_plan(inputs, BRIEF_BACKTEST, BUDGET, baseline, False, True, True)
        plans["no_intel"] = make_plan(inputs, BRIEF_BACKTEST, BUDGET, baseline, True, False, True)
        plans["no_auditor"] = make_plan(inputs, BRIEF_BACKTEST, BUDGET, baseline, True, True, False)
        plans["planner_baseline"] = make_plan(inputs, BRIEF_BACKTEST, BUDGET, baseline, False, False, False)
        mf = most_followed_plan(inputs, BRIEF_BACKTEST, BUDGET)
        plans["most_followed"] = {"creators": [{"creator_id": c, "posts": k} for c, k in mf.items()]}
        for v in variants:
            p = plans[v]
            total = 0.0
            for c in p.get("creators", []):
                val = actual_window_views(by, c["creator_id"], D_ord, c["posts"])
                earned[v][c["creator_id"]] += val
                total += val
        row["totals"] = {}
        for v in variants:
            row["totals"][v] = sum(actual_window_views(by, c["creator_id"], D_ord, c["posts"])
                                   for c in plans[v].get("creators", []))
        row["plans"] = {v: [{"creator_id": c["creator_id"], "posts": c["posts"]}
                            for c in plans[v].get("creators", [])] for v in variants}
        row["disagreements"] = plans["full"].get("disagreements", [])
        row["full_expected"] = plans["full"].get("expected", {})
        row["full_spent"] = plans["full"].get("spent", 0)
        per_date.append(row)
        print("  %s full %.0f | no_trend %.0f | no_intel %.0f | no_auditor %.0f | planner_base %.0f | most_followed %.0f" % (
            D.isoformat(), row["totals"]["full"], row["totals"]["no_trend"], row["totals"]["no_intel"],
            row["totals"]["no_auditor"], row["totals"]["planner_baseline"], row["totals"]["most_followed"]))
    totals_by_variant = {v: sum(r["totals"][v] for r in per_date) for v in variants}
    boot = {}
    ids = sorted(eligible_union)
    for v in variants:
        if v == "full":
            continue
        diff = {cid: (earned["full"][cid] - earned[v][cid], 1) for cid in ids}
        boot[v] = bootstrap_diff(ids, diff, n_boot=1000, seed=SEED + 7)
    print("  totals:", {k: round(v) for k, v in totals_by_variant.items()})

    # altered-creator test: 20% of eligible creators altered in history before each plan date
    print("  altered-creator test ...")
    altered_rows = []
    alt_tot = {"with_auditor": 0.0, "without_auditor": 0.0}
    alteration_cases = []
    for D in PLAN_DATES:
        D_ord = D.toordinal()
        inputs = plan_inputs[D.isoformat()]
        ok_ids = [cid for cid, inp in inputs.items() if brief_fit(inp, BRIEF_BACKTEST)[0]]
        rng = np.random.default_rng(D_ord + 99)
        n_alt = max(1, int(round(0.2 * len(ok_ids))))
        alt_ids = set(rng.choice(ok_ids, size=n_alt, replace=False).tolist())
        alteration_cases.append((D, inputs, ok_ids, alt_ids, rng))
    all_kinds = alteration_kinds(
        sum(len(case[3]) for case in alteration_cases),
        np.random.default_rng(SEED + 99),
    )
    kind_offset = 0
    for D, inputs, ok_ids, alt_ids, rng in alteration_cases:
        n_alt = len(alt_ids)
        kinds = all_kinds[kind_offset:kind_offset + n_alt]
        kind_offset += n_alt
        rng.shuffle(kinds)
        altered_creators = dict(zip(sorted(alt_ids), kinds))
        type_counts = dict(Counter(kinds))
        fc = trend.forecast(D_ord)
        mod_inputs = dict(inputs)
        for cid, kind in altered_creators.items():
            history_cutoff = D_ord - max(1, OBSERVATION_LAG_DAYS)
            hist = [dict(p) for p in by[cid] if p["ord"] <= history_cutoff]
            hist = make_altered(rng, hist, cid, kind, creators, by)
            new_inp = builder.build(cid, hist, D_ord, fc)
            if new_inp is not None:
                mod_inputs[cid] = new_inp
        p_with = make_plan(mod_inputs, BRIEF_BACKTEST, BUDGET, baseline, True, True, True)
        p_without = make_plan(mod_inputs, BRIEF_BACKTEST, BUDGET, baseline, True, True, False)
        row = {"date": D.isoformat(), "n_eligible": len(ok_ids), "n_altered": n_alt,
               "altered_type_counts": type_counts, "altered_creators": altered_creators}
        for name, p in (("with_auditor", p_with), ("without_auditor", p_without)):
            tot = realized_plan_views(p, by, D_ord, alt_ids)
            bought_alt = [c["creator_id"] for c in p.get("creators", []) if c["creator_id"] in alt_ids]
            alt_spend = sum(
                inputs[c["creator_id"]]["price"] * c["posts"]
                for c in p.get("creators", []) if c["creator_id"] in alt_ids
            )
            row[name] = round(tot, 1)
            row[name + "_altered_chosen"] = bought_alt
            row[name + "_altered_spend_inr"] = int(alt_spend)
            alt_tot[name] += tot
        altered_rows.append(row)
        print("    %s altered %d: with auditor %.0f (chose %d altered) vs without %.0f (chose %d altered)" % (
            D.isoformat(), n_alt, row["with_auditor"], len(row["with_auditor_altered_chosen"]),
            row["without_auditor"], len(row["without_auditor_altered_chosen"])))

    results["spending"] = {
        "brief": BRIEF_BACKTEST, "budget": BUDGET,
        "per_date": [{"date": r["date"], "totals": r["totals"],
                      "plans": r["plans"], "disagreements": r["disagreements"],
                      "full_expected": r["full_expected"], "full_spent": r["full_spent"]} for r in per_date],
        "selection_changes": {
            variant: {
                "dates": [
                    row["date"] for row in per_date
                    if sorted((p["creator_id"], p["posts"]) for p in row["plans"]["full"])
                    != sorted((p["creator_id"], p["posts"]) for p in row["plans"][variant])
                ],
                "n_changed_dates": sum(
                    sorted((p["creator_id"], p["posts"]) for p in row["plans"]["full"])
                    != sorted((p["creator_id"], p["posts"]) for p in row["plans"][variant])
                    for row in per_date
                ),
            }
            for variant in variants if variant != "full"
        },
        "live_example": {
            "date": LIVE_DATE.isoformat(),
            "disagreements": make_plan(
                plan_inputs[LIVE_DATE.isoformat()], BRIEF_BACKTEST, BUDGET, baseline
            ).get("disagreements", []),
        },
        "totals": totals_by_variant,
        "bootstrap_full_vs": boot,
        "altered_test": {
            "per_date": altered_rows,
            "totals": alt_tot,
            "note": "For this protocol test, any selected altered creator earns zero observed views; their chosen post costs remain spent.",
        },
        "planner_timing_ms": {"mean": float(np.mean(timing)), "max": float(np.max(timing))},
        "llm_cost_per_plan_inr": 0.0,
        "llm_cost_note": "Rules-based language layer has zero API cost. With an LLM key, cost is reported per plan in the app.",
    }
    results["meta"] = {
        "train_seconds": pack.get("train_seconds"),
        "trend_helpers": trend_info["backtest"],
        "test_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(ART_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, default=float)
    print("saved results.json in %.1fs" % (time.time() - t0))


def run_llm_baseline(creators, by, mte, mun, yte, pb_te, yun, pb_un, unseen):
    """Prompted language model baseline on 200 final-test posts (100 trained + 100 unseen)."""
    llm = LLM_INSTANCE
    if not llm.available:
        return {"status": "missing",
                "reason": "No LLM API key set (set LLM_API_KEY). The rules fallback is not a prompted language model.",
                "n_requested": 200, "n_posts": 0}
    if len(mte) < 100 or len(mun) < 100:
        return {"status": "insufficient_final_rows",
                "reason": "The frozen final test does not contain 100 posts in each creator group.",
                "n_requested": 200, "n_posts": 0,
                "trained_final_rows": len(mte), "unseen_final_rows": len(mun)}
    started = time.time()
    usage_before = llm.usage()
    rng = np.random.default_rng(SEED + 11)
    idx_t = rng.choice(len(mte), size=min(100, len(mte)), replace=False).tolist()
    idx_u = rng.choice(len(mun), size=min(100, len(mun)), replace=False).tolist()
    samples = []
    for idxs, meta, ys, preds, source in ((idx_t, mte, yte, pb_te, "trained"),
                                           (idx_u, mun, yun, pb_un, "unseen")):
        for i in idxs:
            m = meta[i]
            cid = m["creator_id"]
            prediction_ord = date.fromisoformat(m["date"]).toordinal()
            history_cutoff = prediction_ord - max(1, OBSERVATION_LAG_DAYS)
            hist = [p for p in by[cid] if p["ord"] <= history_cutoff]
            prev10 = [int(p["views"]) for p in hist[-10:]]
            samples.append({"post_id": m["post_id"], "creator_id": cid, "source": source,
                            "date": m["date"], "caption": next(p["caption"] for p in by[cid] if p["post_id"] == m["post_id"]),
                            "earlier": prev10, "usual": m["usual"], "y": float(ys[i]),
                            "model_pred": float(preds[i])})
    preds_llm, parsed = [], 0
    batch_size = 10
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        lines = []
        for j, s in enumerate(batch):
            lines.append("%d. caption=%r date=%s earlier_results=%s usual=%s" % (
                j + 1, s["caption"], s["date"], s["earlier"], round(s["usual"], 1)))
        system = ("You predict how social media posts will perform. For each numbered post return strict JSON lines: "
                  '{"i": number, "pred": number, "low": number, "high": number}. Target = log((views+1)/(usual+1)). '
                  "pred is your point forecast, low-high is an 80% range for the target. Use only the caption, date and earlier results.")
        out = llm.chat([{"role": "system", "content": system},
                        {"role": "user", "content": "\n".join(lines)}], max_tokens=700, temperature=0.0)
        got = {}
        if out:
            import re
            for m in re.finditer(r"\{[^{}]*\}", out):
                try:
                    d = json.loads(m.group(0))
                    got[int(d["i"]) - 1] = d
                except Exception:
                    continue
        for j, s in enumerate(batch):
            d = got.get(j)
            if d and all(k in d for k in ("pred", "low", "high")):
                preds_llm.append((s, float(d["pred"]), float(d["low"]), float(d["high"])))
                parsed += 1
    if not preds_llm:
        usage_after = llm.usage()
        return {"status": "failed", "reason": "LLM returned no parsable answers",
                "last_error": llm.last_error, "n_requested": len(samples),
                "n_posts": 0, "usage": _usage_delta(usage_before, usage_after),
                "elapsed_seconds": round(time.time() - started, 2)}
    err_llm = float(np.mean([abs(y - p) for _, y, p, _, _ in preds_llm]))
    err_model = float(np.mean([abs(s["y"] - s["model_pred"]) for s, _, _, _ in preds_llm]))
    cov = float(np.mean([lo <= s["y"] <= hi for s, _, lo, hi in preds_llm]))
    usage_after = llm.usage()
    usage = _usage_delta(usage_before, usage_after)
    elapsed = time.time() - started
    return {"status": "done", "model": llm.cfg["model"], "n_requested": len(samples),
            "n_posts": len(preds_llm),
            "llm_mae": err_llm, "our_model_same_posts_mae": err_model,
            "llm_range_coverage": cov,
            "prompt": "See src/evaluate.py run_llm_baseline (caption, date, 10 earlier results, usual; no creator name)",
            "usage": usage, "elapsed_seconds": round(elapsed, 2),
            "posts_per_second": round(len(preds_llm) / elapsed, 3) if elapsed else 0.0,
            "parsed": parsed}


def _usage_delta(before, after):
    return {
        "calls": after["calls"] - before["calls"],
        "prompt_tokens": after["prompt_tokens"] - before["prompt_tokens"],
        "completion_tokens": after["completion_tokens"] - before["completion_tokens"],
        "cost_usd": round(after["cost_usd"] - before["cost_usd"], 6),
        "cost_inr": round(after["cost_inr"] - before["cost_inr"], 4),
    }


if __name__ == "__main__":
    main()
