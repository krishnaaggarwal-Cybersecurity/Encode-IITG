"""Compare a few Influencer Intel settings using the tuning window only."""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from config import ART_DIR, FINAL_START, SEED, TUNE_START
from features import build_topic_dates, group_by_creator, load_data, make_rows
from model import GBDT


CONFIGS = [
    ("current", 50, 3, 0.8),
    ("depth_2", 50, 2, 0.8),
    ("min_leaf_100", 100, 3, 0.8),
    ("all_features", 50, 3, 1.0),
]


def paired_creator_bootstrap_gain(meta, actual, current, alternative, seed):
    """Return CI for current MAE minus alternative MAE, resampling creators."""
    grouped = {}
    for row, y, base, candidate in zip(meta, actual, current, alternative):
        creator_id = row["creator_id"]
        gain, count = grouped.get(creator_id, (0.0, 0))
        gain += abs(y - base) - abs(y - candidate)
        grouped[creator_id] = (gain, count + 1)

    creator_ids = np.array(sorted(grouped), dtype=object)
    if not len(creator_ids):
        return [0.0, 0.0], 0
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(5000):
        sample = rng.choice(creator_ids, size=len(creator_ids), replace=True)
        gain = sum(grouped[cid][0] for cid in sample)
        count = sum(grouped[cid][1] for cid in sample)
        draws.append(gain / count if count else 0.0)
    return [float(x) for x in np.percentile(draws, [2.5, 97.5])], len(creator_ids)


def main():
    with open(os.path.join(ART_DIR, "split.json"), encoding="utf-8") as f:
        split = json.load(f)
    creators, posts = load_data()
    by_creator = group_by_creator(posts)
    heldout_ids = set(split["unseen_creators"])
    train_ids = [cid for cid in sorted(creators) if cid not in heldout_ids]
    topic_dates = build_topic_dates(posts, train_ids)

    X_train, y_train, _ = make_rows(
        by_creator, train_ids, topic_dates,
        date_max=TUNE_START.toordinal() - 1,
    )
    X_tune, y_tune, meta_tune = make_rows(
        by_creator, train_ids, topic_dates,
        date_min=TUNE_START.toordinal() - 1,
        date_max=FINAL_START.toordinal() - 1,
    )
    X_heldout, y_heldout, meta_heldout = make_rows(
        by_creator, heldout_ids, topic_dates,
        date_min=TUNE_START.toordinal() - 1,
        date_max=FINAL_START.toordinal() - 1,
    )
    print("tuning only: train=%d seen=%d heldout=%d" %
          (len(y_train), len(y_tune), len(y_heldout)))

    predictions = {}
    start = time.time()
    for name, min_leaf, depth, colsample in CONFIGS:
        model = GBDT(
            loss="quantile", alpha=0.5, n_trees=220, lr=0.06,
            max_depth=depth, min_leaf=min_leaf, subsample=0.8,
            colsample=colsample, seed=SEED,
        ).fit(X_train, y_train, X_tune, y_tune, early_stopping=25)
        predictions[name] = (
            model.predict(X_tune),
            model.predict(X_heldout),
        )

    current_seen, current_heldout = predictions["current"]
    for name, _, _, _ in CONFIGS:
        seen, heldout = predictions[name]
        seen_mae = float(np.mean(np.abs(y_tune - seen)))
        heldout_mae = float(np.mean(np.abs(y_heldout - heldout)))
        print("%s seen_mae=%.5f heldout_mae=%.5f" %
              (name, seen_mae, heldout_mae))
        if name != "current":
            seen_ci, seen_creators = paired_creator_bootstrap_gain(
                meta_tune, y_tune, current_seen, seen, SEED + 20,
            )
            heldout_ci, heldout_creators = paired_creator_bootstrap_gain(
                meta_heldout, y_heldout, current_heldout, heldout, SEED + 21,
            )
            print("  gain_ci_seen=%s creators=%d gain_ci_heldout=%s creators=%d" %
                  (seen_ci, seen_creators, heldout_ci, heldout_creators))
    print("elapsed_seconds=%.1f" % (time.time() - start))


if __name__ == "__main__":
    main()
