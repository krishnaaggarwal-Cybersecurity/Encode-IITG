"""Shared data loading, feature building, trend forecasting and content checks.

Everything in this module uses only information that existed before the
prediction date. The later follower snapshot is never a model input.
"""
import bisect
import csv
import json
import math
import os
from collections import defaultdict
from datetime import date

import numpy as np

from config import (DATA_DIR, DATA_END, DATA_START, OBSERVATION_LAG_DAYS, PLAN_DATES,
                    RATE_CARD, band_index, price_for)

EMOJI_CHARS = "✨🔥☀️🎮💪🍳🌿😍📌🎧🥤🏕️"

FEATURES = [
    "log_usual", "log_n_hist", "recent3_ratio", "recent5_ratio", "slope10", "slope20", "std10",
    "last_ratio", "gap_days", "posts28", "topic_lift", "topic_momentum_mean",
    "topic_momentum_max", "caption_len", "hashtags", "has_question", "has_emoji",
    "has_video", "has_review", "has_tutorial", "has_unboxing", "has_routine",
    "has_giveaway", "weekend", "usual_vs_mean", "topic_share", "log_creator_mean",
]
NF = len(FEATURES)


def load_data():
    creators = {}
    with open(os.path.join(DATA_DIR, "creators.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["followers"] = int(r["followers"])
            r["band"] = band_index(r["followers"])
            r["price"] = price_for(r["followers"])
            creators[r["creator_id"]] = r
    posts = []
    with open(os.path.join(DATA_DIR, "posts.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = date.fromisoformat(r["date"])
            r["date"] = d
            r["ord"] = d.toordinal()
            r["views"] = int(r["views"])
            r["likes"] = int(r["likes"]) if r.get("likes") else None
            r["topics"] = [t for t in r["topics"].split("|") if t]
            r["category"] = TOPIC_CAT.get(r["topics"][0], "other") if r["topics"] else "other"
            r["week"] = (d - DATA_START).days // 7
            posts.append(r)
    posts.sort(key=lambda p: (p["ord"], p["post_id"]))
    return creators, posts


TOPIC_CAT = {}
CATEGORIES = {}
_tj = os.path.join(DATA_DIR, "topics.json")
if os.path.exists(_tj):
    with open(_tj, encoding="utf-8") as f:
        _t = json.load(f)
        CATEGORIES = _t["categories"]
        TOPIC_CAT = {"#" + x: c for c, xs in CATEGORIES.items() for x in xs}

TOPICS = []
for _c, _xs in CATEGORIES.items():
    TOPICS += ["#" + x for x in _xs]


def load_risk_labels():
    labels = {}
    p = os.path.join(DATA_DIR, "risk_labels.csv")
    if os.path.exists(p):
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                labels[r["post_id"]] = r["risk"]
    return labels


def caption_feats(caption):
    low = caption.lower()
    return [
        math.log1p(len(caption)),
        min(caption.count("#"), 8),
        1.0 if "?" in caption else 0.0,
        1.0 if any(ch in caption for ch in EMOJI_CHARS) else 0.0,
        1.0 if any(k in low for k in ("video", "watch", "reel")) else 0.0,
        1.0 if "review" in low else 0.0,
        1.0 if "tutorial" in low else 0.0,
        1.0 if "unboxing" in low else 0.0,
        1.0 if "routine" in low else 0.0,
        1.0 if "giveaway" in low else 0.0,
    ]


def build_topic_dates(posts, creator_ids):
    """Sorted post ordinals per topic, from the given creators only."""
    topic_dates = {t: [] for t in TOPICS}
    cid_set = set(creator_ids)
    for p in posts:
        if p["creator_id"] in cid_set:
            for t in p["topics"]:
                topic_dates.setdefault(t, []).append(p["ord"])
    for t in topic_dates:
        topic_dates[t].sort()
    return topic_dates


def _count_between(sorted_ords, lo, hi):
    return bisect.bisect_left(sorted_ords, hi) - bisect.bisect_left(sorted_ords, lo)


def history_row(hist, usual, caption, topics, date_ord, topic_dates):
    """Feature vector for a post at date_ord; hist holds only earlier posts."""
    hv = [p["views"] for p in hist]
    n = len(hv)
    log_usual = math.log1p(usual)
    if n >= 3:
        recent3 = float(np.median(hv[-3:]))
        recent5 = float(np.median(hv[-5:]))
        r3 = math.log((recent3 + 1) / (usual + 1))
        r5 = math.log((recent5 + 1) / (usual + 1))
    else:
        r3 = r5 = 0.0
    if n >= 4:
        lp = np.log1p(np.array(hv[-10:], dtype=float))
        x = np.arange(len(lp), dtype=float)
        xc = x - x.mean()
        denom = float((xc * xc).sum())
        slope = float((xc * (lp - lp.mean())).sum() / denom) if denom > 0 else 0.0
        slope = float(np.clip(slope, -0.6, 0.6))
        std10 = float(lp.std()) if len(lp) >= 3 else 0.0
        mean_lp = float(lp.mean())
    else:
        slope = 0.0
        std10 = 0.0
        mean_lp = log_usual
    if n >= 8:
        lp20 = np.log1p(np.array(hv[-20:], dtype=float))
        x2 = np.arange(len(lp20), dtype=float)
        x2c = x2 - x2.mean()
        d2 = float((x2c * x2c).sum())
        slope20 = float(np.clip((x2c * (lp20 - lp20.mean())).sum() / d2, -0.4, 0.4)) if d2 > 0 else 0.0
    else:
        slope20 = 0.0
    last_ratio = math.log((hv[-1] + 1) / (usual + 1)) if n else 0.0
    gap = (date_ord - hist[-1]["ord"]) if n else 30
    gap_days = math.log1p(max(gap, 0))
    posts28 = sum(1 for p in hist[-40:] if p["ord"] > date_ord - 28)
    # creator's own lift on the same topics (last 25 earlier posts)
    tset = set(topics)
    ratios, n_topic = [], 0
    for p in hist[-25:]:
        shares = 0
        for t in p["topics"]:
            if t in tset:
                shares += 1
        if shares:
            n_topic += 1
            ratios.append(math.log((p["views"] + 1) / (usual + 1)))
    topic_lift = (float(np.median(ratios)) * len(ratios) / (len(ratios) + 3.0)) if ratios else 0.0
    # global topic momentum (previous 4 weeks vs the 4 weeks before that)
    moms = []
    observed_ord = date_ord - OBSERVATION_LAG_DAYS
    for t in topics:
        arr = topic_dates.get(t, [])
        b = _count_between(arr, observed_ord - 28, observed_ord)
        a = _count_between(arr, observed_ord - 56, observed_ord - 28)
        moms.append(math.log((b + 5.0) / (a + 5.0)))
    mom_mean = float(np.mean(moms)) if moms else 0.0
    mom_max = float(np.max(moms)) if moms else 0.0
    share_n = sum(1 for p in hist[-20:] if tset.intersection(p["topics"]))
    topic_share = share_n / min(len(hist), 20) if hist else 0.0
    creator_mean = float(np.mean([math.log1p(v) for v in hv[-50:]])) if n else 0.0
    weekday = date.fromordinal(date_ord).weekday()
    row = [
        log_usual, math.log1p(n), r3, r5, slope, slope20, std10, last_ratio, gap_days,
        math.log1p(posts28), topic_lift, mom_mean, mom_max,
    ] + caption_feats(caption) + [
        1.0 if weekday >= 5 else 0.0, log_usual - creator_mean, topic_share, creator_mean,
    ]
    return row


def usual_of(hist):
    """Median of the latest 10 earlier results."""
    return float(np.median([p["views"] for p in hist[-10:]]))


def group_by_creator(posts):
    by = defaultdict(list)
    for p in posts:
        by[p["creator_id"]].append(p)
    return by


def make_rows(by_creator, creator_ids, topic_dates, date_min=None, date_max=None,
              min_prior=10, max_prior=None):
    """Build (X, y, meta) rows for creators, strictly causal."""
    X, y, meta = [], [], []
    for cid in creator_ids:
        hist = []
        pending = []
        cur_ord = None
        for p in by_creator.get(cid, []):
            if cur_ord is None or p["ord"] != cur_ord:
                if pending:
                    hist.extend(pending)
                    pending = []
                cur_ord = p["ord"]
            if not (date_min is None or p["ord"] > date_min):
                pending.append(p)
                continue
            if date_max is not None and p["ord"] > date_max:
                pending.append(p)
                continue
            available_hist = hist
            if OBSERVATION_LAG_DAYS:
                available_hist = [q for q in hist if q["ord"] <= p["ord"] - OBSERVATION_LAG_DAYS]
            if len(available_hist) >= min_prior:
                use_hist = available_hist if max_prior is None else available_hist[-max_prior:]
                usual = usual_of(available_hist)
                feature_usual = usual if max_prior is None else usual_of(use_hist)
                row = history_row(use_hist, feature_usual, p["caption"], p["topics"],
                                  p["ord"], topic_dates)
                X.append(row)
                y.append(math.log((p["views"] + 1) / (usual + 1)))
                meta.append({"post_id": p["post_id"], "creator_id": cid, "ord": p["ord"],
                             "date": p["date"].isoformat(), "views": p["views"], "usual": usual})
            pending.append(p)
    return np.array(X, dtype=float) if X else np.zeros((0, NF)), np.array(y, dtype=float), meta


# ---------------------------------------------------------------------------
# Trend Scout: forecast weekly topic counts
# ---------------------------------------------------------------------------

def _fit_loglin(weekly, damping=1.0, decay=0.0):
    """Fit log(count+1) linear trend on 8 weekly counts, forecast next 4 weeks."""
    y = np.log(np.array(weekly, dtype=float) + 1.0)
    x = np.arange(len(y), dtype=float)
    w = np.exp(decay * (x - (len(y) - 1))) if decay else np.ones(len(y))
    xm = float((w * x).sum() / w.sum())
    ym = float((w * y).sum() / w.sum())
    denom = float((w * (x - xm) ** 2).sum())
    b = float((w * (x - xm) * (y - ym)).sum() / denom) if denom > 0 else 0.0
    a = ym - b * xm
    fut = []
    step = 0.0
    for j in range(1, 5):
        step += damping ** j
        fut.append(max(0.0, math.exp(a + b * (len(y) - 1 + step)) - 1.0))
    return float(sum(fut))


METHOD_LOOKBACK = {"momentum": 8, "loglin": 8, "damped": 8, "weighted": 8, "blend": 8,
                   "weighted12": 12, "weighted16": 16, "damped12": 12, "smooth12": 12}
TREND_METHODS = ["momentum", "loglin", "damped", "weighted", "blend", "weighted12",
                 "weighted16", "damped12", "smooth12"]


def forecast_growth(weekly, method):
    """weekly: counts ending at the prediction date (oldest first, >= 8 values)."""
    last4 = float(sum(weekly[-4:]))
    prev4 = float(sum(weekly[-8:-4]))
    if method == "momentum":
        return (last4 + 5.0) / (prev4 + 5.0)
    if method == "loglin":
        next4 = _fit_loglin(weekly, damping=1.0)
    elif method == "damped":
        next4 = _fit_loglin(weekly, damping=0.65)
    elif method == "weighted":
        next4 = _fit_loglin(weekly, damping=0.85, decay=0.22)
    elif method == "blend":
        next4 = 0.5 * _fit_loglin(weekly, damping=0.85, decay=0.22) + 0.5 * _fit_loglin(weekly, damping=0.65)
    elif method == "weighted12":
        next4 = _fit_loglin(weekly, damping=0.88, decay=0.18)
    elif method == "weighted16":
        next4 = _fit_loglin(weekly, damping=0.90, decay=0.12)
    elif method == "damped12":
        next4 = _fit_loglin(weekly, damping=0.80)
    elif method == "smooth12":
        next4 = _fit_loglin(weekly, damping=0.92, decay=0.08)
    else:
        raise ValueError(method)
    return (next4 + 5.0) / (last4 + 5.0)


class TrendScout:
    def __init__(self, posts, method="blend", topics=None):
        self.method = method
        self.topics = topics or TOPICS
        self.ords = {}
        for t in self.topics:
            self.ords[t] = []
        for p in posts:
            for t in p["topics"]:
                if t in self.ords:
                    self.ords[t].append(p["ord"])
        for t in self.ords:
            self.ords[t].sort()
        self.topic_cat = {t: TOPIC_CAT.get(t, "other") for t in self.topics}
        # first day with no data: later days are unknown, not zero-post days
        self.data_until = max((p["ord"] for p in posts), default=0) + 1

    def weekly_counts(self, t, D, n_weeks=None):
        if n_weeks is None:
            n_weeks = max(8, METHOD_LOOKBACK.get(self.method, 8))
        arr = self.ords[t]
        out = []
        for k in range(n_weeks, 0, -1):
            hi = D - (k - 1) * 7
            lo = hi - 7
            out.append(_count_between(arr, lo, hi))
        return out

    def eligible(self, D):
        """Topics with at least 10 posts in the previous 8 weeks."""
        res = {}
        for t in self.topics:
            n8 = _count_between(self.ords[t], D - 56, D)
            if n8 >= 10:
                res[t] = n8
        return res

    def actual_growth(self, t, D):
        arr = self.ords[t]
        last4 = _count_between(arr, D - 28, D)
        next4 = _count_between(arr, D, D + 28)
        return (next4 + 5.0) / (last4 + 5.0)

    def forecast(self, D):
        """Return {topic: predicted growth} for all eligible topics at date D."""
        D = min(D - OBSERVATION_LAG_DAYS, self.data_until)
        elig = self.eligible(D)
        out = {}
        nw = max(8, METHOD_LOOKBACK.get(self.method, 8))
        for t in elig:
            out[t] = forecast_growth(self.weekly_counts(t, D, nw), self.method)
        return out

    def score_date(self, D):
        observed_D = D - OBSERVATION_LAG_DAYS
        elig = self.eligible(observed_D)
        pred = self.forecast(D)
        actual = {t: self.actual_growth(t, D) for t in elig}
        n_fast = max(1, int(math.ceil(0.2 * len(elig)))) if elig else 0
        top_n = min(10, len(elig))
        fast = set(sorted(elig, key=lambda t: actual[t], reverse=True)[:n_fast])
        top_pred = sorted(elig, key=lambda t: pred[t], reverse=True)[:top_n]
        mom = {t: self.actual_growth_prev(t, observed_D) for t in elig}
        top_mom = sorted(elig, key=lambda t: mom[t], reverse=True)[:top_n]
        hits = sum(1 for t in top_pred if t in fast)
        mom_hits = sum(1 for t in top_mom if t in fast)
        d_obj = date.fromordinal(D) if isinstance(D, int) else D
        return {"date": d_obj.isoformat(), "hits": hits, "momentum_hits": mom_hits,
                "random_expected": round(top_n * n_fast / len(elig), 2) if elig else 0.0,
                "n_eligible": len(elig), "n_fast": n_fast,
                "top10": top_pred, "fast": sorted(fast)}

    def actual_growth_prev(self, t, D):
        """Last month's growth: previous 4 weeks vs the 4 weeks before that."""
        arr = self.ords[t]
        last4 = _count_between(arr, D - 28, D)
        prev4 = _count_between(arr, D - 56, D - 28)
        return (last4 + 5.0) / (prev4 + 5.0)


# ---------------------------------------------------------------------------
# Content classifier (multinomial naive Bayes) for avoid categories
# ---------------------------------------------------------------------------
import re

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokens(text):
    ws = TOKEN_RE.findall(text.lower())
    uni = ws
    bi = [ws[i] + "_" + ws[i + 1] for i in range(len(ws) - 1)]
    return uni + bi


class ContentClassifier:
    def __init__(self, labels=("safe", "medical_claims", "violent_adult", "extreme_dieting")):
        self.labels = list(labels)
        self.counts = {l: defaultdict(float) for l in labels}
        self.totals = {l: 0.0 for l in labels}
        self.vocab = set()
        self.fitted = False

    def fit(self, texts, ys):
        for text, y in zip(texts, ys):
            for tok in tokens(text):
                self.counts[y][tok] += 1.0
                self.totals[y] += 1.0
                self.vocab.add(tok)
        self.fitted = True
        return self

    def predict_one(self, text):
        v = max(len(self.vocab), 1)
        best, best_score = "safe", None
        toks = tokens(text)
        for l in self.labels:
            denom = self.totals[l] + v
            score = 0.0
            for tok in toks:
                score += math.log((self.counts[l].get(tok, 0.0) + 1.0) / denom)
            if best_score is None or score > best_score:
                best, best_score = l, score
        return best

    def predict(self, texts):
        return [self.predict_one(t) for t in texts]

    def to_json(self):
        return {"labels": self.labels, "counts": {l: dict(self.counts[l]) for l in self.labels},
                "totals": self.totals, "vocab": sorted(self.vocab)}

    @classmethod
    def from_json(cls, d):
        obj = cls(d["labels"])
        for l in obj.labels:
            obj.counts[l] = defaultdict(float, d["counts"][l])
            obj.totals[l] = d["totals"][l]
        obj.vocab = set(d["vocab"])
        obj.fitted = True
        return obj


# ---------------------------------------------------------------------------
# Campaign Auditor: anomaly features -> trust score
# ---------------------------------------------------------------------------

def auditor_report(hist):
    """Compute anomaly components for a creator's post history (chronological)."""
    n = len(hist)
    if n < 5:
        return {"trust": 0.35, "spike": 0.0, "gap": 0.0, "shift": 0.0, "flags": ["too few posts"]}
    views = np.array([p["views"] for p in hist], dtype=float)
    ords = np.array([p["ord"] for p in hist], dtype=float)
    # 1) spikes: posts at >= 3x the creator's median of the previous 10 posts
    ratios = np.ones(n)
    for i in range(n):
        prev = views[max(0, i - 10):i]
        if len(prev) >= 3:
            ratios[i] = views[i] / max(float(np.median(prev)), 1.0)
    bad = ratios >= 3.0
    max_bad_14 = 0
    j = 0
    for i in range(n):
        while ords[i] - ords[j] > 14:
            j += 1
        max_bad_14 = max(max_bad_14, int(bad[j:i + 1].sum()))
    spike = float(np.clip((max_bad_14 - 0.5) / 2.0, 0.0, 1.0))
    if ratios.max() >= 8.0:
        spike = max(spike, 0.85)
    # 2) holes: largest gap relative to history span
    gaps = np.diff(ords)
    span = max(ords[-1] - ords[0], 1.0)
    max_gap = float(gaps.max())
    gap = float(np.clip((max_gap / max(span / 10.0, 10.0) - 1.0) / 2.0, 0.0, 1.0))
    # 3) topic shift: last 5 posts vs earlier posts
    def vec(ps):
        v = np.zeros(len(TOPICS))
        idx = {t: i for i, t in enumerate(TOPICS)}
        for p in ps:
            for t in p["topics"]:
                if t in idx:
                    v[idx[t]] += 1.0
        nv = np.linalg.norm(v)
        return v / nv if nv > 0 else v
    v_last = vec(hist[-5:])
    v_prev = vec(hist[:-5][-25:])
    cos = float(np.dot(v_last, v_prev)) if v_last.any() and v_prev.any() else 1.0
    shift = float(np.clip((0.55 - cos) / 0.55, 0.0, 1.0))
    # extra: caption overlap between last 5 and earlier captions (style break)
    flags = []
    if spike > 0.3:
        flags.append("sudden jump: %d post(s) at 3x or more of usual within 14 days" % max_bad_14)
    if gap > 0.3:
        flags.append("missing stretch: largest gap %d days" % int(max_gap))
    if shift > 0.3:
        flags.append("topic break: last 5 posts barely match earlier topics (cosine %.2f)" % cos)
    anomaly = 0.50 * spike + 0.32 * gap + 0.42 * shift
    trust = float(np.clip(1.0 - anomaly, 0.0, 1.0))
    return {"trust": trust, "spike": spike, "gap": gap, "shift": shift, "flags": flags,
            "max_bad_14": max_bad_14, "max_gap_days": int(max_gap)}


def jump_baseline_score(hist):
    """Baseline: largest jump, lower of two consecutive posts vs usual result."""
    views = [p["views"] for p in hist]
    n = len(views)
    best = 0.0
    for i in range(1, n):
        hist_prev = views[max(0, i - 10):i]
        if len(hist_prev) < 3:
            continue
        usual = float(np.median(hist_prev))
        r = min(views[i - 1], views[i]) / max(usual, 1.0)
        best = max(best, r)
    return best


# ---------------------------------------------------------------------------
# Brief helpers
# ---------------------------------------------------------------------------

CATEGORY_KEYWORDS = {
    "skincare": ["skincare", "skin care", "sunscreen", "spf", "moistur", "acne"],
    "beauty": ["beauty", "makeup", "cosmetic"],
    "outdoor": ["outdoor", "hiking", "camping", "travel", "beach"],
    "gaming": ["gaming", "gamer", "esports", "games"],
    "tech": ["tech", "gadget", "review of devices", "technology"],
    "fitness": ["fitness", "workout", "gym", "protein", "exercise"],
    "cooking": ["cooking", "food", "recipe", "snack"],
    "routines": ["routine", "daily life", "lifestyle", "habits", "wellness"],
}
AVOID_KEYWORDS = {
    "medical_claims": ["medical claim", "medical claims", "health claim", "cure"],
    "violent_adult": ["violent", "violence", "adult content", "adult", "nsfw"],
    "extreme_dieting": ["extreme diet", "dieting", "crash diet", "detox"],
}
