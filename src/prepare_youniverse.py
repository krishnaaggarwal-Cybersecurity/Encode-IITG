"""Prepare an attributed, single-snapshot YouNiverse sample.

Usage:
    python src/prepare_youniverse.py CHANNELS.tsv.gz VIDEOS.jsonl.gz

The video archive is streamed twice; only aggregated channel/date statistics
and the final sampled posts are held in memory. Raw archives are never copied
into the repository.
"""
import csv
import gzip
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from datetime import date, timedelta

try:
    import orjson as fast_json
except ImportError:
    fast_json = None


SEED = 42
TARGET_CREATORS = 320
MIN_CREATORS = 300
MAX_POSTS = 200
MIN_POSTS = 40
MIN_SPAN_DAYS = 365
COLLECTION_START = date(2019, 10, 29)
COLLECTION_END = date(2019, 11, 23)
PRICE_BANDS = [
    (10_000, 50_000),
    (50_000, 250_000),
    (250_000, 1_000_000),
    (1_000_000, 10**12),
]
CHANNEL_FIELDS = {"channel", "name_cc", "subscribers_cc"}
VIDEO_FIELDS = {
    "channel_id", "crawl_date", "display_id", "upload_date", "view_count",
    "like_count", "title", "tags", "description",
}
SOURCE_ARCHIVES = {
    "df_channels_en.tsv.gz": {
        "size_bytes": 5_960_728,
        "md5": "aa4d90892aeaae40089b5825c87607c8",
    },
    "yt_metadata_en.jsonl.gz": {
        "size_bytes": 13_636_127_630,
        "md5": "0514b2ee52ffaa2c9c27c539038feb60",
    },
}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_date(value):
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def subscriber_band(value):
    try:
        subscribers = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(subscribers):
        return None
    subscribers = int(subscribers)
    for index, (lower, upper) in enumerate(PRICE_BANDS):
        if lower <= subscribers < upper:
            return index
    return None


def read_channels(path):
    channels = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source, delimiter="\t")
        missing = CHANNEL_FIELDS.difference(rows.fieldnames or [])
        if missing:
            raise ValueError("channel file is missing required fields: %s" % sorted(missing))
        channel_fields = list(rows.fieldnames or [])
        for row in rows:
            band = subscriber_band(row.get("subscribers_cc"))
            channel_id = row.get("channel")
            if band is not None and channel_id:
                row["_band"] = band
                row["_followers"] = int(float(row["subscribers_cc"]))
                channels[channel_id] = row
    if not channels:
        raise ValueError("channel file has no rows in the supported price bands")
    return channels, channel_fields


def valid_result(row):
    views = row.get("view_count")
    return (
        row.get("display_id")
        and not isinstance(views, bool)
        and isinstance(views, (int, float))
        and math.isfinite(views)
        and views >= 0
        and parse_date(row.get("upload_date")) is not None
    )


def parse_json_line(line):
    return fast_json.loads(line) if fast_json is not None else json.loads(line)


def verify_archive(path):
    name = os.path.basename(path)
    expected = SOURCE_ARCHIVES.get(name)
    if expected is None:
        raise ValueError("unexpected archive filename: %s" % name)
    actual_size = os.path.getsize(path)
    if actual_size != expected["size_bytes"]:
        raise ValueError("%s has %d bytes; Zenodo record expects %d" % (
            name, actual_size, expected["size_bytes"]))
    digest = hashlib.md5()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    actual_md5 = digest.hexdigest()
    if actual_md5 != expected["md5"]:
        raise ValueError("%s MD5 does not match the Zenodo record" % name)
    return {"file": name, "size_bytes": actual_size, "md5": actual_md5}


def collect_snapshot_stats(video_path, channels):
    stats = {}
    video_fields = None
    lines = 0
    missing_required = 0
    started = time.time()
    with gzip.open(video_path, "rb") as source:
        for line in source:
            lines += 1
            row = parse_json_line(line)
            if video_fields is None:
                video_fields = sorted(row)
                missing = VIDEO_FIELDS.difference(video_fields)
                if missing:
                    raise ValueError("video file is missing required fields: %s" % sorted(missing))
            channel_id = row.get("channel_id")
            if channel_id not in channels:
                continue
            collection_day = parse_date(row.get("crawl_date"))
            if collection_day is None or not COLLECTION_START <= collection_day <= COLLECTION_END:
                continue
            if not valid_result(row):
                missing_required += 1
                continue
            data_end = collection_day - timedelta(days=30)
            upload_day = parse_date(row["upload_date"])
            if upload_day > data_end:
                continue
            day_stats = stats.setdefault(collection_day, {})
            ord_day = upload_day.toordinal()
            channel_stats = day_stats.get(channel_id)
            if channel_stats is None:
                day_stats[channel_id] = [1, ord_day, ord_day]
            else:
                channel_stats[0] += 1
                channel_stats[1] = min(channel_stats[1], ord_day)
                channel_stats[2] = max(channel_stats[2], ord_day)
            if lines % 1_000_000 == 0:
                elapsed = max(time.time() - started, 0.001)
                print("video rows %d (%.0f rows/s)" % (lines, lines / elapsed), flush=True)
    if video_fields is None:
        raise ValueError("video file is empty")
    return stats, video_fields, lines, missing_required


def eligible_by_band(day_stats, channels):
    counts = [0] * len(PRICE_BANDS)
    eligible = []
    for channel_id, (count, first_ord, last_ord) in day_stats.items():
        if count >= MIN_POSTS and last_ord - first_ord >= MIN_SPAN_DAYS:
            eligible.append(channel_id)
            counts[channels[channel_id]["_band"]] += 1
    return eligible, counts


def choose_collection_date(stats, channels):
    candidates = []
    diagnostics = []
    for collection_day, day_stats in stats.items():
        eligible, counts = eligible_by_band(day_stats, channels)
        candidates.append((len(eligible), collection_day, eligible, counts))
        diagnostics.append({
            "date": collection_day.isoformat(),
            "eligible_creators": len(eligible),
            "eligible_by_band": counts,
        })
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    for total, day, eligible, counts in candidates:
        if total >= MIN_CREATORS and sum(count > 0 for count in counts) >= 3:
            return day, eligible, counts, diagnostics
    best = candidates[0] if candidates else (0, None, [], [0] * len(PRICE_BANDS))
    raise ValueError(
        "No collection date meets the requirement: best cohort has %d eligible creators "
        "in %d price bands (%s). No data_real output was written."
        % (best[0], sum(n > 0 for n in best[3]), best[1])
    )


def sample_counts(counts, target):
    total = sum(counts)
    if total < MIN_CREATORS:
        raise ValueError("fewer than %d eligible creators (%d)" % (MIN_CREATORS, total))
    active = [i for i, count in enumerate(counts) if count]
    if len(active) < 3:
        raise ValueError("eligible creators span fewer than three price bands")
    target = min(target, total)
    allocated = [0] * len(counts)
    for band in sorted(active, key=lambda i: (-counts[i], i))[:3]:
        allocated[band] = 1
    while sum(allocated) < target:
        remaining = target - sum(allocated)
        capacities = [counts[i] - allocated[i] for i in range(len(counts))]
        candidates = [i for i, capacity in enumerate(capacities) if capacity > 0]
        if not candidates:
            break
        weights = sum(counts[i] for i in candidates)
        shares = {i: remaining * counts[i] / weights for i in candidates}
        additions = {i: min(capacities[i], int(shares[i])) for i in candidates}
        if not any(additions.values()):
            chosen = max(candidates, key=lambda i: (shares[i] - int(shares[i]), counts[i], -i))
            additions[chosen] = 1
        for i, amount in additions.items():
            allocated[i] += amount
    return allocated


def select_channels(eligible, counts, channels):
    target = min(TARGET_CREATORS, len(eligible))
    allocations = sample_counts(counts, target)
    eligible_by_band = [[] for _ in PRICE_BANDS]
    for channel_id in eligible:
        eligible_by_band[channels[channel_id]["_band"]].append(channel_id)
    rng = random.Random(SEED)
    selected = []
    for band, amount in enumerate(allocations):
        pool = sorted(eligible_by_band[band])
        selected.extend(rng.sample(pool, amount))
    rng.shuffle(selected)
    return selected, allocations


def load_topic_patterns():
    path = os.path.join(ROOT, "data", "topics.json")
    with open(path, encoding="utf-8") as source:
        categories = json.load(source)["categories"]
    patterns = []
    topic_category = {}
    for category, terms in categories.items():
        for term in terms:
            topic = "#" + term
            patterns.append((topic, re.compile(r"(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(term), re.I)))
            topic_category[topic] = category
    return categories, patterns, topic_category


def topics_in(text, patterns):
    return [topic for topic, pattern in patterns if pattern.search(text)]


def collect_sample_posts(video_path, selected, collection_day, patterns):
    selected_set = set(selected)
    data_end = collection_day - timedelta(days=30)
    found = {channel_id: {} for channel_id in selected}
    lines = 0
    started = time.time()
    with gzip.open(video_path, "rb") as source:
        for line in source:
            lines += 1
            if lines % 5_000_000 == 0:
                elapsed = max(time.time() - started, 0.001)
                print("output scan rows %d (%.0f rows/s)" % (lines, lines / elapsed), flush=True)
            row = parse_json_line(line)
            channel_id = row.get("channel_id")
            if channel_id not in selected_set or parse_date(row.get("crawl_date")) != collection_day:
                continue
            if not valid_result(row):
                continue
            upload_day = parse_date(row["upload_date"])
            if upload_day > data_end:
                continue
            post_id = row["display_id"]
            if post_id in found[channel_id]:
                continue
            title = str(row.get("title") or "").strip()
            text = " ".join((title, str(row.get("tags") or ""), str(row.get("description") or "")))
            found[channel_id][post_id] = {
                "post_id": post_id,
                "date": upload_day.isoformat(),
                "ord": upload_day.toordinal(),
                "caption": title,
                "views": int(row["view_count"]),
                "likes": (int(row["like_count"])
                          if not isinstance(row.get("like_count"), bool)
                          and isinstance(row.get("like_count"), (int, float))
                          and math.isfinite(row["like_count"]) and row["like_count"] >= 0 else ""),
                "topics": topics_in(text, patterns),
            }
    return found, lines


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def downsample_timeline(posts, limit=MAX_POSTS):
    if len(posts) <= limit:
        return posts
    last_index = len(posts) - 1
    return [posts[i * last_index // (limit - 1)] for i in range(limit)]


def main(channel_file, video_file):
    output_dir = os.path.join(ROOT, "data_real")
    if os.path.exists(output_dir):
        raise FileExistsError("refusing to overwrite existing data_real directory")
    verified_archives = [verify_archive(channel_file), verify_archive(video_file)]
    channels, channel_fields = read_channels(channel_file)
    print("valid channels in supported bands:", len(channels), flush=True)
    stats, video_fields, scanned_rows, missing_required = collect_snapshot_stats(video_file, channels)
    collection_day, eligible, band_counts, diagnostics = choose_collection_date(stats, channels)
    selected, allocations = select_channels(eligible, band_counts, channels)
    categories, patterns, topic_category = load_topic_patterns()
    print("selected collection date:", collection_day.isoformat(), flush=True)
    print("eligible by band:", band_counts, "| selected:", allocations, flush=True)
    found, output_scan_rows = collect_sample_posts(
        video_file, selected, collection_day, patterns
    )

    creators = []
    posts = []
    failed_qualifiers = []
    for channel_id in selected:
        channel_posts = sorted(found[channel_id].values(), key=lambda post: (post["ord"], post["post_id"]))
        if len(channel_posts) < MIN_POSTS or channel_posts[-1]["ord"] - channel_posts[0]["ord"] < MIN_SPAN_DAYS:
            failed_qualifiers.append(channel_id)
            continue
        channel_posts = downsample_timeline(channel_posts)
        category_counts = Counter(
            topic_category[topic] for post in channel_posts for topic in post["topics"]
        )
        main_category = min(category_counts, key=lambda key: (-category_counts[key], key)) if category_counts else "other"
        creator_id = "C%04d" % (len(creators) + 1)
        creators.append({
            "creator_id": creator_id,
            "name": channels[channel_id].get("name_cc") or channel_id,
            "handle": channel_id,
            "followers": channels[channel_id]["_followers"],
            "main_category": main_category,
        })
        for post in channel_posts:
            posts.append({
                "post_id": post["post_id"],
                "creator_id": creator_id,
                "date": post["date"],
                "caption": post["caption"],
                "views": post["views"],
                "likes": post["likes"],
                "topics": "|".join(post["topics"]),
            })
    if failed_qualifiers:
        raise ValueError("selected channels failed exact-output qualification: %s" % failed_qualifiers[:10])
    if len(creators) < MIN_CREATORS:
        raise ValueError("only %d creators remain after output verification" % len(creators))
    output_bands = Counter(
        next(i for i, (lower, upper) in enumerate(PRICE_BANDS)
             if lower <= creator["followers"] < upper)
        for creator in creators
    )
    if len(output_bands) < 3:
        raise ValueError("verified output spans fewer than three price bands")
    first_post = min(post["date"] for post in posts)
    last_post = max(post["date"] for post in posts)
    posts_per_creator = Counter(post["creator_id"] for post in posts)
    posts_before_sampling = sum(len(found[channel_id]) for channel_id in selected)
    posts_without_likes = sum(post["likes"] == "" for post in posts)
    posts_without_topics = sum(not post["topics"] for post in posts)
    post_dates_by_creator = {}
    for post in posts:
        post_dates_by_creator.setdefault(post["creator_id"], []).append(date.fromisoformat(post["date"]))
    spans = [
        (max(post_dates) - min(post_dates)).days
        for post_dates in post_dates_by_creator.values()
    ]
    meta = {
        "source": "YouNiverse",
        "source_doi": "10.5281/zenodo.4650046",
        "source_record_url": "https://zenodo.org/records/4650046",
        "license": "CC BY 4.0",
        "attribution": "Manoel Horta Ribeiro and Robert West, YouNiverse: Large-Scale Channel and Video Metadata from English YouTube, Zenodo, 2021, DOI 10.5281/zenodo.4650046.",
        "changes": "Filtered to one crawl_date, supported subscriber price bands and qualifying channels; retained up to 200 posts per creator using deterministic evenly spaced timeline sampling; retained titles, counts and rule-based topic matches; omitted full descriptions, tags and other source fields.",
        "channel_file": os.path.basename(channel_file),
        "video_file": os.path.basename(video_file),
        "verified_source_archives": verified_archives,
        "channel_fields": channel_fields,
        "video_fields": video_fields,
        "collection_window": {
            "start": COLLECTION_START.isoformat(),
            "end": COLLECTION_END.isoformat(),
        },
        "collection_date": collection_day.isoformat(),
        "collection_date_selection": "Highest qualifying creator count within the documented window; latest date wins ties.",
        "data_start": first_post,
        "data_end": (collection_day - timedelta(days=30)).isoformat(),
        "snapshot_cutoff_days": 30,
        "observation_lag_days": 7,
        "n_creators": len(creators),
        "n_eligible_creators_before_sample": len(eligible),
        "n_posts": len(posts),
        "n_posts_before_timeline_sampling": posts_before_sampling,
        "min_posts_per_creator": min(posts_per_creator.values()),
        "max_posts_per_creator": max(posts_per_creator.values()),
        "n_posts_without_likes": posts_without_likes,
        "n_posts_without_topic_matches": posts_without_topics,
        "min_creator_span_days": min(spans),
        "max_creator_span_days": max(spans),
        "first_post_date": first_post,
        "last_post_date": last_post,
        "price_bands": {
            "labels": ["10000-49999", "50000-249999", "250000-999999", "1000000+"],
            "eligible_before_sample": band_counts,
            "sampled": [output_bands.get(i, 0) for i in range(len(PRICE_BANDS))],
            "rate_card_prices_inr": [12000, 40000, 120000, 300000],
        },
        "topic_method": "Case-insensitive whole-term matches against the repository topic taxonomy in video title, tags and description; these are inferred features, not source labels.",
        "json_parser": "orjson" if fast_json is not None else "Python json",
        "risk_labels_available": False,
        "risk_labels_complete": False,
        "risk_label_note": "YouNiverse does not provide content-risk labels; no risk labels were inferred or generated.",
        "seed": SEED,
        "max_posts_per_creator": MAX_POSTS,
        "video_rows_scanned_first_pass": scanned_rows,
        "video_rows_scanned_output_pass": output_scan_rows,
        "candidate_rows_missing_required_fields": missing_required,
        "observed_collection_dates": diagnostics,
    }

    temp_dir = tempfile.mkdtemp(prefix=".data_real.", dir=ROOT)
    try:
        write_csv(os.path.join(temp_dir, "creators.csv"),
                  ["creator_id", "name", "handle", "followers", "main_category"], creators)
        write_csv(os.path.join(temp_dir, "posts.csv"),
                  ["post_id", "creator_id", "date", "caption", "views", "likes", "topics"], posts)
        with open(os.path.join(temp_dir, "topics.json"), "w", encoding="utf-8") as output:
            json.dump({"topics": ["#" + topic for items in categories.values() for topic in items],
                       "categories": categories}, output, indent=1)
        with open(os.path.join(temp_dir, "dataset_meta.json"), "w", encoding="utf-8") as output:
            json.dump(meta, output, indent=1)
        os.replace(temp_dir, output_dir)
        temp_dir = None
    finally:
        if temp_dir and os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
    print("%d creators, %d posts; data_end %s; wrote data_real/" % (
        len(creators), len(posts), meta["data_end"]), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python src/prepare_youniverse.py CHANNELS.tsv.gz VIDEOS.jsonl.gz")
    main(*sys.argv[1:])
