"""Shared configuration for Spend It Right."""
import json
import os
from datetime import date, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNTHETIC_DATA_DIR = os.path.join(ROOT, "data")
REAL_DATA_DIR = os.path.join(ROOT, "data_real")
_requested_source = os.environ.get("SIR_DATA_SOURCE", "auto").lower()
if _requested_source not in ("auto", "real", "synthetic"):
    raise ValueError("SIR_DATA_SOURCE must be auto, real or synthetic")
if _requested_source == "real" or (
        _requested_source == "auto" and os.path.isdir(REAL_DATA_DIR)):
    DATA_SOURCE = "real"
    DATA_DIR = REAL_DATA_DIR
else:
    DATA_SOURCE = "synthetic"
    DATA_DIR = SYNTHETIC_DATA_DIR
if DATA_SOURCE == "real":
    required_data = ("creators.csv", "posts.csv", "topics.json", "dataset_meta.json")
    missing_data = [name for name in required_data if not os.path.isfile(os.path.join(DATA_DIR, name))]
    if missing_data:
        raise FileNotFoundError("real data is incomplete; missing: %s" % ", ".join(missing_data))
    with open(os.path.join(DATA_DIR, "dataset_meta.json"), encoding="utf-8") as source:
        DATASET_META = json.load(source)
    if DATASET_META.get("source") != "YouNiverse":
        raise ValueError("data_real/dataset_meta.json must identify the YouNiverse source")
else:
    DATASET_META = {}
ART_DIR = os.path.join(ROOT, "artifacts")
WEB_DIR = os.path.join(ROOT, "web")

SEED = 42
SYNTHETIC_DATA_START = date(2025, 8, 25)
SYNTHETIC_DATA_END = date(2026, 12, 24)
if DATA_SOURCE == "real":
    DATA_START = date.fromisoformat(DATASET_META["data_start"])
    DATA_END = date.fromisoformat(DATASET_META["data_end"])
    OBSERVATION_LAG_DAYS = int(DATASET_META["observation_lag_days"])
else:
    DATA_START = SYNTHETIC_DATA_START
    DATA_END = SYNTHETIC_DATA_END
    OBSERVATION_LAG_DAYS = 0
    DATASET_META = {"source": "synthetic", "risk_labels_available": True,
                    "risk_labels_complete": True}
FINAL_DAYS = 56                          # last 8 weeks = final test
TUNE_DAYS = 56                           # 8 weeks before that = tuning
FINAL_START = DATA_END - timedelta(days=FINAL_DAYS - 1)
TUNE_START = FINAL_START - timedelta(days=TUNE_DAYS)
PLAN_DATES = [FINAL_START + timedelta(days=7 * i) for i in range(5)]  # 5 weekly dates
LIVE_DATE = DATA_END

# Rate card (invented by the challenge; INR per post)
RATE_CARD = [
    (0, 9_999, 5_000),
    (10_000, 49_999, 12_000),
    (50_000, 249_999, 40_000),
    (250_000, 999_999, 120_000),
    (1_000_000, 10**12, 300_000),
]
MEGA_FOLLOWERS = 1_000_000
MIN_CREATORS = 4
MAX_MEGA = 2
MAX_POSTS_PER_CREATOR = 3
MAX_SHARE_PER_CREATOR = 0.35
DEFAULT_BUDGET = 1_000_000


def price_for(followers):
    for lo, hi, price in RATE_CARD:
        if lo <= followers <= hi:
            return price
    return RATE_CARD[-1][2]


def band_index(followers):
    for i, (lo, hi, _) in enumerate(RATE_CARD):
        if lo <= followers <= hi:
            return i
    return len(RATE_CARD) - 1


def ensure_dirs(data_dir=None):
    os.makedirs(data_dir or DATA_DIR, exist_ok=True)
    os.makedirs(ART_DIR, exist_ok=True)
