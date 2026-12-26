"""Collect real public data with the official YouTube Data API v3 (no scraping).

Usage: YT_API_KEY=... python src/fetch_youtube.py channels.txt
channels.txt has one channel ID per line. Writes data_real/ in the same CSV shape as data/.
Check the YouTube API Services Terms (storage and refresh limits) before committing any data.
"""
import csv, json, os, re, sys, urllib.parse, urllib.request
from datetime import date

from data_gen import CATEGORIES

API = "https://www.googleapis.com/youtube/v3/"
TOPIC_CAT = {t: c for c, ts in CATEGORIES.items() for t in ts}


def get(path, **params):
    params["key"] = os.environ["YT_API_KEY"]
    with urllib.request.urlopen(API + path + "?" + urllib.parse.urlencode(params), timeout=30) as r:
        return json.load(r)


def topics_in(text):
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    return [t for t in TOPIC_CAT if t in words]


def channel_rows(channel_id, cid, max_posts=200):
    items = get("channels", part="snippet,statistics,contentDetails", id=channel_id).get("items")
    if not items or items[0]["statistics"].get("hiddenSubscriberCount"):
        return None, []
    ch = items[0]
    ids, token = [], ""
    while len(ids) < max_posts:
        page = get("playlistItems", part="contentDetails", maxResults=50, pageToken=token,
                   playlistId=ch["contentDetails"]["relatedPlaylists"]["uploads"])
        ids += [i["contentDetails"]["videoId"] for i in page["items"]]
        token = page.get("nextPageToken")
        if not token:
            break
    posts = []
    for i in range(0, len(ids), 50):
        for v in get("videos", part="snippet,statistics", id=",".join(ids[i:i + 50]))["items"]:
            sn, st = v["snippet"], v["statistics"]
            if "viewCount" not in st:
                continue
            found = topics_in(sn["title"] + " " + sn.get("description", ""))
            posts.append({"post_id": v["id"], "creator_id": cid, "date": sn["publishedAt"][:10],
                          "caption": sn["title"], "views": st["viewCount"],
                          "likes": st.get("likeCount", ""), "topics": "|".join("#" + t for t in found)})
    cats = [TOPIC_CAT[t[1:]] for p in posts for t in p["topics"].split("|") if t]
    creator = {"creator_id": cid, "name": ch["snippet"]["title"],
               "handle": ch["snippet"].get("customUrl", channel_id),
               "followers": ch["statistics"]["subscriberCount"],
               "main_category": max(set(cats), key=cats.count) if cats else "routines"}
    return creator, posts


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(listing):
    creators, posts = [], []
    for line in open(listing, encoding="utf-8"):
        if not line.strip():
            continue
        try:
            c, p = channel_rows(line.strip(), "C%03d" % (len(creators) + 1))
        except Exception as e:  # keep what is already collected (quota, bad ID)
            print("skipped", line.strip(), type(e).__name__)
            continue
        if c and len(p) >= 40:
            creators.append(c)
            posts += p
    if not creators:
        sys.exit("No channel had 40+ posts; nothing written.")
    os.makedirs("data_real", exist_ok=True)
    write("data_real/creators.csv", creators)
    write("data_real/posts.csv", posts)
    print(len(creators), "creators,", len(posts), "posts, collected", date.today())


if __name__ == "__main__":
    main(sys.argv[1])
