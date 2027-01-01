"""Generate a realistic synthetic creator/post dataset (deterministic, seed 42).

The challenge says teams must find their own data. This script creates a
reproducible stand-in dataset that has the required shape: 320 creators,
40+ posts each over ~16 months, captions, views, follower snapshot, all five
price bands. It is synthetic, not real creator data, and the data note says so.
"""
import csv
import json
import math
import os
from datetime import date, timedelta

import numpy as np

from config import (RATE_CARD, SEED, SYNTHETIC_DATA_DIR as DATA_DIR,
                    SYNTHETIC_DATA_END as DATA_END, SYNTHETIC_DATA_START as DATA_START,
                    ensure_dirs)

CATEGORIES = {
    "skincare": ["skincare", "skincareroutine", "sunscreen", "spf", "moisturizer",
                 "cleanser", "acne", "glowyskin", "antiaging", "serum"],
    "beauty": ["beauty", "makeup", "makeuptutorial", "grwm", "lipstick",
               "haircare", "nailart", "beautytips", "foundation", "eyeliner"],
    "outdoor": ["outdoorlife", "hiking", "camping", "travel", "beach",
                "sunprotection", "adventure", "trekking", "nature", "cycling"],
    "gaming": ["gaming", "gamingheadset", "esports", "gamer", "pcgaming",
               "mobilegaming", "gamesetup", "streamer", "fpsgames", "gaminggear"],
    "tech": ["tech", "techreviews", "gadgets", "unboxing", "smartphone",
             "laptop", "earbuds", "headphones", "techtips", "review"],
    "fitness": ["fitness", "workout", "gym", "homeworkout", "running",
                "yoga", "hiit", "fitlife", "protein", "strengthtraining"],
    "cooking": ["cooking", "recipe", "cookwithme", "snack", "highprotein",
                "healthyfood", "mealprep", "baking", "foodie", "easyrecipes"],
    "routines": ["dailyroutine", "morningroutine", "nightroutine", "selfcare",
                 "productivity", "lifestyle", "vlog", "dayinmylife", "habits", "wellness"],
}
CAT_NAMES = list(CATEGORIES.keys())
TOPICS = ["#" + t for c in CAT_NAMES for t in CATEGORIES[c]]
TOPIC_CAT = { "#" + t: c for c in CAT_NAMES for t in CATEGORIES[c] }

OBJECTS = {
    "skincare": ["sunscreen SPF 50", "vitamin C serum", "gel moisturizer", "foaming cleanser", "night cream"],
    "beauty": ["new lipstick shade", "everyday makeup look", "hair oil", "nail art set", "foundation"],
    "outdoor": ["weekend hike", "camping setup", "beach day kit", "trekking route", "cycling trip"],
    "gaming": ["budget gaming headset", "new game setup", "FPS aim guide", "streaming desk", "mobile controller"],
    "tech": ["wireless earbuds", "new smartphone", "budget laptop", "smart watch", "power bank"],
    "fitness": ["home workout plan", "morning run", "protein shake", "yoga flow", "gym routine"],
    "cooking": ["high-protein snack", "meal prep box", "15-minute recipe", "protein pancake", "easy dinner"],
    "routines": ["morning routine", "night skincare routine", "study routine", "self-care Sunday", "daily habits"],
}
OUTDOORS = ["hiking", "camping", "beach", "travel", "cycling", "trekking", "adventure"]
TEMPLATES = [
    "My honest {obj} routine for {adj} days {emoji} {tags}",
    "Testing {obj} for a week - does it actually work? {tags}",
    "5 things to know about {obj} {emoji} {tags}",
    "Step by step {obj} tutorial {tags}",
    "New video: {obj} review {emoji} {tags}",
    "Unboxing my new {obj} - first impressions {tags}",
    "{obj} giveaway - watch till the end {emoji} {tags}",
    "Quick {obj} routine you can try today? {tags}",
    "Before you buy {obj} - my honest review {tags}",
    "Day in my life with {obj} {emoji} {tags}",
    "This {obj} changed my week - here is why {tags}",
    "Save this {obj} tutorial for later {emoji} {tags}",
]
ADJS = ["glowy", "calm", "busy", "sunny", "cozy", "simple", "active", "fresh"]
EMOJIS = ["✨", "🔥", "☀️", "🎮", "💪", "🍳", "🌿", "😍", "📌", "🎧", "🥤", "🏕️"]
RISK_PHRASES = {
    "medical_claims": ["cures acne", "treats eczema", "clinically proven to cure", "kills 99% of bacteria",
                       "heals scars overnight", "dermatologist approved cure"],
    "violent_adult": ["killing spree", "bloody headshot", "18+ only", "nsfw", "explicit content",
                      "graphic violence"],
    "extreme_dieting": ["detox tea", "lose 10 kg in 3 days", "water fast", "zero calorie diet",
                        "skip meals to lose weight", "crash diet"],
}
LAST_NAMES = ["Sharma", "Verma", "Patel", "Reddy", "Nair", "Iyer", "Khan", "Singh", "Gupta", "Mehta",
              "Rao", "Das", "Joshi", "Kaur", "Bose", "Kapoor", "Menon", "Chopra", "Jain", "Pillai"]
FIRST_NAMES = ["Aarav", "Diya", "Ishaan", "Ananya", "Vivaan", "Meera", "Kabir", "Sara", "Arjun", "Riya",
               "Dev", "Tara", "Rohan", "Kavya", "Aditya", "Nisha", "Karan", "Pooja", "Rahul", "Sneha"]

WEEKS = (DATA_END - DATA_START).days / 7.0
N_WEEKS = int(WEEKS)


def make_topic_dynamics(rng):
    """Each topic follows a persistent growth regime (autocorrelated weekly trend).

    This matches how social topics behave: a topic that is growing now tends to
    keep growing for some weeks before it turns. A small weekly shock adds noise
    so that the task is not trivial.
    """
    dyn = {}
    horizon = N_WEEKS + 6
    for t in TOPICS:
        g = float(rng.normal(0.0, 0.05))
        rho = float(rng.uniform(0.86, 0.93))
        sd = float(rng.uniform(0.015, 0.032))
        level = 0.0
        levels = [0.0]
        for w in range(1, horizon + 1):
            g = rho * g + float(rng.normal(0.0, sd))
            g = float(np.clip(g, -0.16, 0.16))
            if rng.random() < 0.010:          # occasional regime turn
                g = -0.5 * g + float(rng.normal(0.0, 0.025))
            level = level + g
            if abs(level) > 1.05:             # reflect back toward the centre
                level = float(np.clip(level, -1.05, 1.05))
                g *= -0.3
            levels.append(level)
        arr = np.array(levels, dtype=float)
        arr = arr - arr[:N_WEEKS + 2].mean()
        dyn[t] = {"levels": arr.tolist()}
    return dyn


def topic_factor(dyn, topic, w):
    arr = dyn[topic]["levels"]
    i = int(min(max(round(w), 0), len(arr) - 1))
    return math.exp(arr[i])


def build_captions(rng, obj, cat, tags, want=None):
    want = want or {}
    if want.get("giveaway"):
        tpl = TEMPLATES[6]
    elif want.get("unboxing"):
        tpl = TEMPLATES[5]
    elif want.get("review"):
        tpl = TEMPLATES[4]
    elif want.get("tutorial"):
        tpl = TEMPLATES[3]
    elif want.get("routine"):
        tpl = TEMPLATES[0]
    elif want.get("video"):
        tpl = TEMPLATES[4]
    else:
        tpl = TEMPLATES[int(rng.integers(0, len(TEMPLATES)))]
    cap = tpl.format(obj=obj, adj=ADJS[int(rng.integers(0, len(ADJS)))],
                     emoji=EMOJIS[int(rng.integers(0, len(EMOJIS)))],
                     tags=" ".join(tags))
    return cap


def generate(seed=SEED, n_creators=320):
    ensure_dirs(DATA_DIR)
    rng = np.random.default_rng(seed)
    dyn = make_topic_dynamics(rng)

    band_probs = [0.45, 0.27, 0.17, 0.08, 0.03]
    creators = []
    for i in range(n_creators):
        cid = "C%03d" % (i + 1)
        b = int(rng.choice(5, p=band_probs))
        lo, hi = RATE_CARD[b][0], RATE_CARD[b][1]
        lo = max(lo, 1500)
        followers = int(math.exp(rng.uniform(math.log(lo), math.log(min(hi, 4_500_000)))))
        followers = min(max(followers, lo), hi)
        main = CAT_NAMES[i % len(CAT_NAMES)] if i < 80 else CAT_NAMES[int(rng.integers(0, len(CAT_NAMES)))]
        secondary = CAT_NAMES[int(rng.choice([j for j in range(len(CAT_NAMES)) if CAT_NAMES[j] != main]))]
        # trajectory: small creators more often rising, big accounts more often declining
        u = rng.random()
        if b >= 3:
            u += 0.15
        if u < 0.28:
            slope = -rng.uniform(0.015, 0.035)       # audiences stopped responding
        elif u < 0.55:
            slope = rng.uniform(0.015, 0.035)        # rising creator
        else:
            slope = rng.uniform(-0.005, 0.007)
        # persistent short-term momentum (a good week tends to be followed by good weeks)
        mom = np.zeros(N_WEEKS + 6)
        for w in range(1, len(mom)):
            mom[w] = float(np.clip(0.82 * mom[w - 1] + rng.normal(0.0, 0.09), -0.38, 0.38))
        rate = float(np.clip(rng.normal(2.9 - 0.22 * b, 0.55), 1.3, 4.8))
        reach = float(math.exp(rng.normal(math.log(0.55), 0.42)))
        sigma = float(rng.uniform(0.24, 0.40))
        # some creators go quiet before the end
        dormant_week = None
        if rng.random() < 0.06:
            dormant_week = int(rng.integers(40, N_WEEKS - 2))
        creators.append({
            "creator_id": cid,
            "name": FIRST_NAMES[int(rng.integers(0, len(FIRST_NAMES)))] + " " + LAST_NAMES[int(rng.integers(0, len(LAST_NAMES)))],
            "handle": "@" + cid.lower() + "_" + CAT_NAMES[i % len(CAT_NAMES)][:4],
            "followers": followers,
            "band": b,
            "main": main,
            "secondary": secondary,
            "slope": slope,
            "mom": mom,
            "rate": rate,
            "reach": reach,
            "sigma": sigma,
            "dormant_week": dormant_week,
            "obj": OBJECTS[main][int(rng.integers(0, len(OBJECTS[main])))],
        })

    # base topic popularity (independent per topic)
    base_pop = {t: float(math.exp(rng.normal(0, 0.35))) for t in TOPICS}
    # correlated topic popularity: topics in a category share a small common lift
    cat_pop = {c: float(math.exp(rng.normal(0, 0.2))) for c in CAT_NAMES}

    posts = []
    seen_caps = set()
    for c in creators:
        if c["dormant_week"] is not None:
            end_week = c["dormant_week"]
        else:
            end_week = N_WEEKS
        c_posts = []
        for w in range(end_week):
            lam = c["rate"] * (1.0 + 0.12 * math.sin(2 * math.pi * w / 26.0 + 0.7))
            k = int(rng.poisson(lam))
            if k == 0:
                continue
            day_offsets = rng.integers(0, 7, size=k)
            for d_off in day_offsets:
                d = DATA_START + timedelta(days=int(w * 7 + d_off))
                if d > DATA_END:
                    continue
                c_posts.append((d, w))
        # ensure at least 40 posts; extend early weeks slightly if rare
        while len(c_posts) < 42:
            w = int(rng.integers(0, max(1, end_week)))
            d = DATA_START + timedelta(days=int(w * 7 + rng.integers(0, 7)))
            if d <= DATA_END:
                c_posts.append((d, w))
        c_posts.sort()
        for d, w in c_posts:
            # choose topics: mostly from creator's main/secondary categories, weighted by popularity at w
            n_top = 2 if rng.random() < 0.65 else 3
            chosen = []
            for _ in range(n_top):
                if rng.random() < 0.07:
                    t = TOPICS[int(rng.integers(0, len(TOPICS)))]
                else:
                    cat = c["main"] if rng.random() < 0.68 else c["secondary"]
                    cand = ["#" + x for x in CATEGORIES[cat]]
                    wt = np.array([base_pop[x] * cat_pop[TOPIC_CAT[x]] * topic_factor(dyn, x, w) for x in cand])
                    wt = wt / wt.sum()
                    t = cand[int(rng.choice(len(cand), p=wt))]
                if t not in chosen:
                    chosen.append(t)
            # caption features, chosen with realistic probabilities
            want = {
                "review": rng.random() < 0.14,
                "tutorial": rng.random() < 0.12,
                "unboxing": rng.random() < 0.05,
                "routine": rng.random() < 0.12,
                "giveaway": rng.random() < 0.025,
                "video": rng.random() < 0.18,
            }
            base_cap = build_captions(rng, c["obj"], c["main"], chosen, want)
            risk = None
            if rng.random() < 0.025:
                risk = ["medical_claims", "violent_adult", "extreme_dieting"][int(rng.choice(3, p=[0.4, 0.3, 0.3]))]
                base_cap = base_cap + " " + RISK_PHRASES[risk][int(rng.integers(0, 6))]
            caption = base_cap
            low = caption.lower()
            emoji_present = any(ch in caption for ch in "✨🔥☀️🎮💪🍳🌿😍📌🎧🥤🏕️")
            mult = 1.0
            if "?" in caption: mult *= 1.10
            if emoji_present: mult *= 1.06
            if any(k in low for k in ["video", "watch"]): mult *= 1.10
            if "review" in low: mult *= 1.20
            if "tutorial" in low: mult *= 1.18
            if "unboxing" in low: mult *= 1.10
            if "routine" in low: mult *= 1.12
            if "giveaway" in low: mult *= 1.35
            if len(caption) > 120: mult *= 1.06
            if risk: mult *= 0.80
            tf = float(np.exp(np.mean([math.log(topic_factor(dyn, t, w)) for t in chosen])))
            weekend_boost = 1.07 if d.weekday() >= 5 else 1.0
            seasonal = 1.0 + 0.08 * math.sin(2 * math.pi * w / 26.0 + 0.3)
            views = (c["followers"] * c["reach"] * 0.35
                     * math.exp(c["slope"] * (w - N_WEEKS * 0.5) + c["mom"][min(w, len(c["mom"]) - 1)]) * tf * mult
                     * weekend_boost * seasonal * math.exp(rng.normal(0, c["sigma"])))
            views = int(max(80, round(views)))
            likes = int(max(1, round(views * rng.uniform(0.03, 0.11))))
            c_posts_item = {
                "creator_id": c["creator_id"],
                "date": d.isoformat(),
                "caption": caption,
                "views": views,
                "likes": likes,
                "topics": "|".join(chosen),
                "risk": risk or "",
            }
            c_posts_item["week"] = w
            posts.append(c_posts_item)
        # store creator actual posting object for output

    # sort all posts by date and assign ids
    posts.sort(key=lambda p: (p["date"], p["creator_id"]))
    for i, p in enumerate(posts):
        p["post_id"] = "P%06d" % (i + 1)

    # write posts csv
    with open(os.path.join(DATA_DIR, "posts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["post_id", "creator_id", "date", "caption", "views", "likes", "topics"])
        w.writeheader()
        for p in sorted(posts, key=lambda x: x["post_id"]):
            w.writerow({k: p[k] for k in w.fieldnames})

    # risk labels for the content classifier (labelled sample used to train it)
    with open(os.path.join(DATA_DIR, "risk_labels.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["post_id", "risk"])
        w.writeheader()
        for p in posts:
            if p["risk"]:
                w.writerow({"post_id": p["post_id"], "risk": p["risk"]})

    # creators csv (follower snapshot at DATA_END)
    with open(os.path.join(DATA_DIR, "creators.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["creator_id", "name", "handle", "followers", "main_category"])
        w.writeheader()
        for c in creators:
            w.writerow({"creator_id": c["creator_id"], "name": c["name"], "handle": c["handle"],
                        "followers": c["followers"], "main_category": c["main"]})

    # per-creator private generation params (only for error analysis, never model input)
    with open(os.path.join(DATA_DIR, "creator_generative_params.json"), "w", encoding="utf-8") as f:
        json.dump([{k: c[k] for k in ["creator_id", "band", "slope", "rate", "sigma", "dormant_week", "main", "secondary"]}
                   for c in creators], f, indent=1)

    # topics meta
    with open(os.path.join(DATA_DIR, "topics.json"), "w", encoding="utf-8") as f:
        json.dump({"topics": TOPICS, "categories": CATEGORIES,
                   "risk_phrases": RISK_PHRASES}, f, indent=1)

    # quick facts
    counts = {}
    for p in posts:
        counts[p["creator_id"]] = counts.get(p["creator_id"], 0) + 1
    dates = sorted(p["date"] for p in posts)
    meta = {
        "source": "synthetic",
        "risk_labels_available": True,
        "risk_labels_complete": True,
        "n_creators": len(creators),
        "n_posts": len(posts),
        "min_posts_per_creator": min(counts.values()),
        "max_posts_per_creator": max(counts.values()),
        "first_post_date": dates[0],
        "last_post_date": dates[-1],
        "n_topics": len(TOPICS),
        "bands": {str(RATE_CARD[b][2]): sum(1 for c in creators if c["band"] == b) for b in range(5)},
        "seed": seed,
    }
    with open(os.path.join(DATA_DIR, "dataset_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))
    return meta


if __name__ == "__main__":
    generate()
