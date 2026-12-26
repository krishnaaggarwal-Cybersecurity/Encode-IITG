"""Shared configuration for Spend It Right."""
import os
from datetime import date, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
ART_DIR = os.path.join(ROOT, "artifacts")
WEB_DIR = os.path.join(ROOT, "web")

SEED = 42
DATA_START = date(2025, 8, 25)
DATA_END = date(2026, 12, 24)          # collection date (follower snapshot date)
FINAL_DAYS = 56                          # last 8 weeks = final test
TUNE_DAYS = 56                           # 8 weeks before that = tuning
FINAL_START = DATA_END - timedelta(days=FINAL_DAYS)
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


def ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(ART_DIR, exist_ok=True)
