"""Train the three agents and freeze the split. Writes artifacts/ for the app and tests."""
import json
import math
import os
import pickle
import time
from collections import Counter
from datetime import timedelta

import numpy as np

from config import (ART_DIR, DATASET_META, DATA_END, DATA_SOURCE, DATA_START,
                    FINAL_START, LIVE_DATE, OBSERVATION_LAG_DAYS, PLAN_DATES,
                    SEED, TUNE_START, ensure_dirs)
from features import (FEATURES, NF, TOPICS, TOPIC_CAT, ContentClassifier,
                      TrendScout, auditor_report, build_topic_dates,
                      forecast_growth, group_by_creator, history_row, load_data,
                      load_risk_labels, make_rows, usual_of, TREND_METHODS)
from model import GBDT


def minmax_clip(x, lo, hi):
    return float(np.clip(x, lo, hi))


def main():
    t0 = time.time()
    ensure_dirs()
    creators, posts = load_data()
    risk_labels = load_risk_labels()
    by = group_by_creator(posts)
    all_ids = sorted(creators)
    rng = np.random.default_rng(SEED)
    unseen = sorted(rng.choice(all_ids, size=int(round(0.1 * len(all_ids))), replace=False).tolist())
    train_ids = [c for c in all_ids if c not in unseen]
    print("creators %d, unseen %d, training creators %d" % (len(all_ids), len(unseen), len(train_ids)))

    split = {
        "seed": SEED,
        "data_source": DATA_SOURCE,
        "data_start": DATA_START.isoformat(),
        "data_end": DATA_END.isoformat(),
        "collection_date": DATASET_META.get("collection_date"),
        "snapshot_cutoff_days": DATASET_META.get("snapshot_cutoff_days"),
        "observation_lag_days": OBSERVATION_LAG_DAYS,
        "risk_labels_available": bool(DATASET_META.get("risk_labels_available", False)),
        "train_end": (TUNE_START - timedelta(days=1)).isoformat(),
        "tuning_start": TUNE_START.isoformat(),
        "tuning_end": (FINAL_START - timedelta(days=1)).isoformat(),
        "final_start": FINAL_START.isoformat(),
        "final_end": DATA_END.isoformat(),
        "plan_dates": [d.isoformat() for d in PLAN_DATES],
        "unseen_creators": unseen,
        "frozen": "split, unseen creators and seeds are fixed and must not change",
    }
    with open(os.path.join(ART_DIR, "split.json"), "w", encoding="utf-8") as f:
        json.dump(split, f, indent=1)

    topic_dates = build_topic_dates(posts, train_ids)

    Xtr, ytr, mtr = make_rows(by, train_ids, topic_dates, date_max=TUNE_START.toordinal() - 1)
    Xtu, ytu, mtu = make_rows(by, train_ids, topic_dates, date_min=TUNE_START.toordinal() - 1,
                              date_max=FINAL_START.toordinal() - 1)
    Xte, yte, mte = make_rows(by, train_ids, topic_dates, date_min=FINAL_START.toordinal() - 1)
    Xun, yun, mun = make_rows(by, unseen, topic_dates, date_min=FINAL_START.toordinal() - 1)
    Xun3, yun3, mun3 = make_rows(by, unseen, topic_dates,
                                 date_min=FINAL_START.toordinal() - 1, max_prior=3)
    print("rows train %d tuning %d final %d | unseen final %d, unseen 3-post %d" % (
        len(ytr), len(ytu), len(yte), len(yun), len(yun3)))
    print("train dates", mtr[0]["date"], "->", mtr[-1]["date"], "| final", mte[0]["date"], "->", mte[-1]["date"])

    # ---------------- Influencer Intel ----------------
    print("training median model ...")
    m_med = GBDT(loss="quantile", alpha=0.5, n_trees=220, lr=0.06, max_depth=3, min_leaf=50,
                 subsample=0.8, colsample=0.8, seed=SEED).fit(
        Xtr, ytr, Xtu, ytu, early_stopping=25)
    print("  trees kept:", len(m_med.trees), "tuning MAE %.4f (baseline %.4f)" % (
        float(np.mean(np.abs(ytu - m_med.predict(Xtu)))), float(np.mean(np.abs(ytu)))))
    print("training q10 / q90 models ...")
    m_lo = GBDT(loss="quantile", alpha=0.10, n_trees=220, lr=0.06, max_depth=3, min_leaf=60,
                subsample=0.8, colsample=0.8, seed=SEED + 1).fit(Xtr, ytr, Xtu, ytu, early_stopping=25)
    m_hi = GBDT(loss="quantile", alpha=0.90, n_trees=220, lr=0.06, max_depth=3, min_leaf=60,
                subsample=0.8, colsample=0.8, seed=SEED + 2).fit(Xtr, ytr, Xtu, ytu, early_stopping=25)
    print("  trees kept q10 %d q90 %d" % (len(m_lo.trees), len(m_hi.trees)))
    lo_tu, hi_tu = m_lo.predict(Xtu), m_hi.predict(Xtu)
    pb_tu = m_med.predict(Xtu)
    # width scale c around the point forecast, then conformal offset on tuning
    best_cal = None
    for c in np.linspace(0.15, 1.15, 41):
        lo_c = pb_tu + c * (lo_tu - pb_tu)
        hi_c = pb_tu + c * (hi_tu - pb_tu)
        sc = np.maximum(lo_c - ytu, ytu - hi_c)
        qc = float(np.quantile(sc, 0.80))
        cov = float(np.mean((ytu >= lo_c - qc) & (ytu <= hi_c + qc)))
        width = float(np.mean(hi_c - lo_c + 2 * qc))
        if 0.79 <= cov <= 0.84:
            if best_cal is None or width < best_cal[2]:
                best_cal = (float(c), qc, width, cov)
    if best_cal is None:
        c = 1.0
        qc = float(np.quantile(np.maximum(lo_tu - ytu, ytu - hi_tu), 0.80))
        cov = float(np.mean((ytu >= lo_tu - qc) & (ytu <= hi_tu + qc)))
        width = float(np.mean(hi_tu - lo_tu + 2 * qc))
        best_cal = (c, qc, width, cov)
    SCALE, Q, width_tu, cov_tu = best_cal
    print("  range scale %.2f, conformal offset %.4f, tuning coverage %.3f, mean width %.3f" % (
        SCALE, Q, cov_tu, width_tu))
    # baseline range: 10th-90th percentile of training targets
    bq10, bq90 = float(np.quantile(ytr, 0.10)), float(np.quantile(ytr, 0.90))
    baseline = {"q10": bq10, "q90": bq90}
    print("  baseline range [%.3f, %.3f] width %.3f" % (bq10, bq90, bq90 - bq10))

    # ---------------- Trend Scout ----------------
    print("selecting Trend Scout method on tuning backtest ...")
    backtest_dates = [TUNE_START + timedelta(days=7 * i) for i in range(8)
                      if TUNE_START + timedelta(days=7 * i + 28) <= FINAL_START]
    # TrendScout uses all posts for topic counts (aggregate popularity), only earlier dates used per date
    trend_results = {}
    for method in TREND_METHODS:
        ts = TrendScout(posts, method=method)
        rows = [ts.score_date(d.toordinal()) for d in backtest_dates]
        avg_hits = float(np.mean([r["hits"] for r in rows]))
        avg_mom = float(np.mean([r["momentum_hits"] for r in rows]))
        trend_results[method] = {"avg_hits": avg_hits, "momentum_avg_hits": avg_mom,
                                 "per_date": [{"date": r["date"], "hits": r["hits"],
                                               "momentum_hits": r["momentum_hits"],
                                               "random_expected": r["random_expected"]} for r in rows]}
        print("  %-8s avg hits %.2f | momentum baseline %.2f" % (method, avg_hits, avg_mom))
    # choose the best backtest method; tie-break prefers smooth, longer-window models
    preference = {"smooth12": 8, "weighted16": 7, "weighted12": 6, "weighted": 5, "blend": 4,
                  "damped12": 3, "damped": 2, "loglin": 1, "momentum": 0}
    best_hits = max(v["avg_hits"] for v in trend_results.values())
    best_method = max([m for m in TREND_METHODS if trend_results[m]["avg_hits"] == best_hits],
                      key=lambda m: preference[m])
    trend = TrendScout(posts, method=best_method)
    print("  chosen method:", best_method)

    # ---------------- Campaign Auditor + content classifier ----------------
    print("preparing content-risk assessment ...")
    labels_complete = bool(DATASET_META.get("risk_labels_complete", False))
    risk_available = bool(DATASET_META.get("risk_labels_available", bool(risk_labels)))
    clf = None
    clf_eval = {"status": "unavailable", "n_final_posts": 0, "n_labeled_final_posts": 0,
                "reason": "No content-risk labels are supplied by this dataset."}
    if risk_available:
        clf = ContentClassifier()
        texts, ys = [], []
        training_ids = set(train_ids)
        risk_train_posts = [p for p in posts if p["creator_id"] in training_ids
                            and p["ord"] < TUNE_START.toordinal()]
        for p in risk_train_posts:
            if p["post_id"] in risk_labels:
                texts.append(p["caption"])
                ys.append(risk_labels[p["post_id"]])
            elif labels_complete:
                texts.append(p["caption"])
                ys.append("safe")
        if texts:
            clf.fit(texts, ys)
            final_posts = [p for p in posts if p["creator_id"] in training_ids
                           and p["ord"] >= FINAL_START.toordinal()]
            labeled_final = [p for p in final_posts
                             if labels_complete or p["post_id"] in risk_labels]
            clf_eval = {"status": "evaluated", "n_final_posts": len(final_posts),
                        "n_labeled_final_posts": len(labeled_final)}
            for lab in clf.labels:
                tp = fp = fn = 0
                for p in labeled_final:
                    true = risk_labels.get(p["post_id"], "safe")
                    pred = clf.predict_one(p["caption"])
                    if pred == lab and true == lab:
                        tp += 1
                    elif pred == lab and true != lab:
                        fp += 1
                    elif pred != lab and true == lab:
                        fn += 1
                clf_eval[lab] = {"tp": tp, "fp": fp, "fn": fn}
            print("  classifier final-test counts:",
                  {k: v for k, v in clf_eval.items() if isinstance(v, dict)})
        else:
            clf_eval["reason"] = "No labeled training examples were available before tuning."
            clf = None
    else:
        print("  unavailable: no dataset risk labels; risk is not treated as safe.")

    # ---------------- plan inputs for the five test dates + live date ----------------
    print("building plan inputs ...")
    post_risk = ({p["post_id"]: clf.predict_one(p["caption"]) for p in posts}
                 if clf is not None else {})

    def trust_for(hist):
        return auditor_report(hist)

    def build_plan_inputs(D):
        D_ord = D.toordinal()
        fc = trend.forecast(D_ord)
        out = {}
        for cid, c in creators.items():
            hist_all = by.get(cid, [])
            history_cutoff = D_ord - max(1, OBSERVATION_LAG_DAYS)
            hist = [p for p in hist_all if p["ord"] <= history_cutoff]
            if len(hist) < 10:
                continue
            usual = usual_of(hist)
            pseudo = hist[-10:]
            Xp = np.array([history_row(hist, usual, q["caption"], q["topics"], D_ord, topic_dates)
                           for q in pseudo])
            pb = m_med.predict(Xp)
            pl = m_lo.predict(Xp)
            ph = m_hi.predict(Xp)
            def to_views(yv):
                return max(0.0, (usual + 1.0) * math.exp(float(yv)) - 1.0)
            lo_adj = pb + SCALE * (pl - pb) - Q
            hi_adj = pb + SCALE * (ph - pb) + Q
            exp_views = {
                "low": to_views(np.mean(lo_adj)),
                "base": to_views(np.mean(pb)),
                "high": to_views(np.mean(hi_adj)),
            }
            if exp_views["low"] > exp_views["base"]:
                exp_views["low"] = exp_views["base"] * 0.9
            if exp_views["high"] < exp_views["base"]:
                exp_views["high"] = exp_views["base"] * 1.1
            # topic mix from last 20 posts
            mix = Counter()
            for p in hist[-20:]:
                for t in p["topics"]:
                    mix[t] += 1
            total_mix = sum(mix.values()) or 1
            topic_mix = [{"topic": t, "share": round(n / total_mix, 3)} for t, n in mix.most_common(5)]
            growth_vals, growth_w = [], []
            for t, n in mix.items():
                if t in fc:
                    growth_vals.append(fc[t] * n)
                    growth_w.append(n)
            trend_growth = float(sum(growth_vals) / sum(growth_w)) if growth_vals else 1.0
            recent_all = [p for p in hist if p["ord"] > D_ord - 28]
            recent_28 = [p for p in hist_all if D_ord - 28 < p["ord"] < D_ord + 28 and p["ord"] >= D_ord]
            # kept below as helper for the app's live "previous 28 days" view
            recent = recent_all
            recent_topics = []
            for p in recent:
                cats = set(TOPIC_CAT.get(t, "other") for t in p["topics"])
                recent_topics.append(sorted(cats))
            n_l20 = len(hist[-20:])
            risk_counts = {}
            risk_checked = 0
            for p in hist[-20:]:
                lab = post_risk.get(p["post_id"])
                if lab is not None:
                    risk_checked += 1
                if lab is not None and lab != "safe":
                    risk_counts[lab] = risk_counts.get(lab, 0) + 1
            # auditor trust on history at this date
            ar = trust_for(hist)
            # recent median for evidence
            out[cid] = {
                "creator_id": cid, "name": c["name"], "handle": c["handle"],
                "followers": c["followers"], "band": c["band"], "price": c["price"],
                "main_category": c["main_category"],
                "usual": round(usual, 2), "expected": {k: round(v, 2) for k, v in exp_views.items()},
                "trust": round(ar["trust"], 4), "flags": ar["flags"],
                "risk_components": {"spike": round(ar["spike"], 3), "gap": round(ar["gap"], 3),
                                    "shift": round(ar["shift"], 3)},
                "trend_growth": round(trend_growth, 4), "trend_topics": [t for t, _ in mix.most_common(3)],
                "topic_mix": topic_mix,
                "recent_posts_28": len(recent),
                "recent_topics_28": recent_topics,
                "risk_flags": risk_counts, "n_risk_checked": risk_checked,
                "risk_assessment_available": clf is not None,
                "last_post_date": hist[-1]["date"].isoformat(),
            }
        return out

    plan_inputs = {}
    for D in list(PLAN_DATES) + [LIVE_DATE]:
        plan_inputs[D.isoformat()] = build_plan_inputs(D)
        print("  plan inputs", D.isoformat(), "creators with history:", len(plan_inputs[D.isoformat()]))

    model_pack = {
        "median": m_med, "lo": m_lo, "hi": m_hi, "Q": Q, "scale": SCALE,
        "baseline": baseline, "features": FEATURES, "trend_method": best_method,
        "importances": m_med.importances.tolist(),
    }
    with open(os.path.join(ART_DIR, "model.pkl"), "wb") as f:
        pickle.dump(model_pack, f)
    with open(os.path.join(ART_DIR, "content_clf.json"), "w", encoding="utf-8") as f:
        json.dump(clf.to_json() if clf is not None else {
            "status": "unavailable",
            "reason": "No content-risk labels are supplied by this dataset.",
        }, f)
    with open(os.path.join(ART_DIR, "trend.json"), "w", encoding="utf-8") as f:
        json.dump({"chosen": best_method, "backtest": trend_results,
                   "backtest_dates": [d.isoformat() for d in backtest_dates]}, f, indent=1)
    with open(os.path.join(ART_DIR, "plan_inputs.json"), "w", encoding="utf-8") as f:
        json.dump(plan_inputs, f)
    train_metrics = {
        "n_rows": {"train": len(ytr), "tuning": len(ytu), "final": len(yte),
                   "unseen_final": len(yun), "unseen_3post": len(yun3)},
        "trees": {"median": len(m_med.trees), "lo": len(m_lo.trees), "hi": len(m_hi.trees)},
        "tuning_mae": {"model": float(np.mean(np.abs(ytu - m_med.predict(Xtu)))),
                       "baseline": float(np.mean(np.abs(ytu)))},
        "calibration_offset": Q, "range_scale": SCALE, "tuning_coverage": cov_tu,
        "baseline_range": baseline,
        "content_classifier": clf_eval,
        "trend_method": best_method,
        "feature_importances": {FEATURES[i]: round(float(m_med.importances[i]), 2)
                                for i in range(NF)},
        "train_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(ART_DIR, "train_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(train_metrics, f, indent=1)
    print("done in %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
