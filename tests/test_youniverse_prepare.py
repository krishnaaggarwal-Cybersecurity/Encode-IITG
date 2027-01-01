import gzip
import json
import os
import re
import sys
import tempfile
import unittest
from datetime import date
from unittest import mock


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import prepare_youniverse as prepare


class YouNiversePreparationTests(unittest.TestCase):
    @staticmethod
    def video_row(video_id, crawl_date, upload_date, views=100, like_count=2):
        return {
            "categories": "Gaming",
            "channel_id": "UC1",
            "crawl_date": crawl_date,
            "description": "gaming",
            "dislike_count": None,
            "display_id": video_id,
            "duration": 120,
            "like_count": like_count,
            "tags": "gaming",
            "title": "Gaming post",
            "upload_date": upload_date,
            "view_count": views,
        }

    def test_reads_documented_channel_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, "channels.tsv.gz")
            with gzip.open(path, "wt", encoding="utf-8", newline="") as output:
                output.write("category_cc\tjoin_date\tchannel\tname_cc\tsubscribers_cc\tvideos_cc\tsubscriber_rank_sb\tweights\n")
                output.write("Gaming\t2010-01-01\tUC1\tChannel One\t12000\t100\t1\t1\n")

            channels, fields = prepare.read_channels(path)

        self.assertIn("subscriber_rank_sb", fields)
        self.assertEqual(channels["UC1"]["_followers"], 12000)
        self.assertEqual(channels["UC1"]["_band"], 0)

    def test_video_processing_uses_one_crawl_date_and_thirty_day_cutoff(self):
        collection_day = date(2019, 11, 23)
        rows = [
            self.video_row("old", "2019-11-23 09:00:00", "2018-11-01 00:00:00"),
            self.video_row("cutoff-day", "2019-11-23 09:00:00", "2019-10-24 00:00:00"),
            self.video_row("other-day", "2019-11-22 09:00:00", "2018-11-01 00:00:00"),
            self.video_row("after-cutoff", "2019-11-23 09:00:00", "2019-10-25 00:00:00"),
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, "videos.jsonl.gz")
            with gzip.open(path, "wt", encoding="utf-8") as output:
                for row in rows:
                    output.write(json.dumps(row) + "\n")

            stats, fields, count, missing = prepare.collect_snapshot_stats(path, {"UC1": {}})
            patterns = [("#gaming", re.compile(r"(?<![a-z0-9])gaming(?![a-z0-9])", re.I))]
            found, _ = prepare.collect_sample_posts(path, ["UC1"], collection_day, patterns)

        self.assertEqual(count, 4)
        self.assertEqual(missing, 0)
        self.assertIn("crawl_date", fields)
        self.assertEqual(stats[collection_day]["UC1"][0], 2)
        self.assertEqual(set(found["UC1"]), {"old", "cutoff-day"})

    def test_snapshot_scan_resumes_from_last_durable_checkpoint(self):
        rows = [
            self.video_row("one", "2019-11-23", "2018-11-01"),
            self.video_row("two", "2019-11-23", "2018-11-02"),
            self.video_row("three", "2019-11-23", "2018-11-03"),
            self.video_row("four", "2019-11-23", "2018-11-04"),
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, "videos.jsonl.gz")
            checkpoint = os.path.join(temp, "snapshot.json")
            with gzip.open(path, "wt", encoding="utf-8") as output:
                for row in rows:
                    output.write(json.dumps(row) + "\n")

            original = prepare.parse_json_line
            calls = [0]

            def fail_after_checkpoint(line):
                calls[0] += 1
                if calls[0] == 3:
                    raise RuntimeError("simulated interruption")
                return original(line)

            with mock.patch.object(prepare, "parse_json_line", fail_after_checkpoint):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    prepare.collect_snapshot_stats(
                        path, {"UC1": {}}, checkpoint_path=checkpoint,
                        checkpoint_interval=2,
                    )

            stats, _, count, _ = prepare.collect_snapshot_stats(
                path, {"UC1": {}}, checkpoint_path=checkpoint,
                checkpoint_interval=2,
            )

        self.assertEqual(count, 4)
        self.assertEqual(stats[date(2019, 11, 23)]["UC1"][0], 4)

    def test_sample_scan_resumes_without_losing_checkpointed_posts(self):
        rows = [
            self.video_row(str(index), "2019-11-23", "2018-11-%02d" % index)
            for index in range(1, 5)
        ]
        patterns = [("#gaming", re.compile(r"(?<![a-z0-9])gaming(?![a-z0-9])", re.I))]
        collection_day = date(2019, 11, 23)
        with tempfile.TemporaryDirectory() as temp:
            path = os.path.join(temp, "videos.jsonl.gz")
            checkpoint = os.path.join(temp, "sample.json")
            spool = os.path.join(temp, "sample.jsonl")
            with gzip.open(path, "wt", encoding="utf-8") as output:
                for row in rows:
                    output.write(json.dumps(row) + "\n")

            original = prepare.parse_json_line
            calls = [0]

            def fail_after_checkpoint(line):
                calls[0] += 1
                if calls[0] == 3:
                    raise RuntimeError("simulated interruption")
                return original(line)

            with mock.patch.object(prepare, "parse_json_line", fail_after_checkpoint):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    prepare.collect_sample_posts(
                        path, ["UC1"], collection_day, patterns,
                        checkpoint_path=checkpoint, spool_path=spool,
                        checkpoint_interval=2,
                    )

            found, count = prepare.collect_sample_posts(
                path, ["UC1"], collection_day, patterns,
                checkpoint_path=checkpoint, spool_path=spool,
                checkpoint_interval=2,
            )

        self.assertEqual(count, 4)
        self.assertEqual(set(found["UC1"]), {"1", "2", "3", "4"})

    def test_selects_largest_qualifying_date_and_latest_tie(self):
        channels = {}
        stats = {}
        dates = [date(2019, 11, 1), date(2019, 11, 2), date(2019, 11, 3)]
        for band in range(3):
            for index in range(110):
                channel_id = "%d-%03d" % (band, index)
                channels[channel_id] = {"_band": band}
        for collection_day, size in zip(dates, (300, 303, 303)):
            day_stats = {}
            for band in range(3):
                for index in range(size // 3):
                    channel_id = "%d-%03d" % (band, index)
                    day_stats[channel_id] = [40, 100, 465]
            stats[collection_day] = day_stats

        chosen, eligible, counts, _ = prepare.choose_collection_date(stats, channels)

        self.assertEqual(chosen, dates[2])
        self.assertEqual(len(eligible), 303)
        self.assertEqual(counts, [101, 101, 101, 0])

    def test_sample_allocations_keep_three_bands_and_cap_at_available_counts(self):
        allocations = prepare.sample_counts([220, 100, 80, 5], 320)

        self.assertEqual(sum(allocations), 320)
        self.assertGreaterEqual(sum(value > 0 for value in allocations), 3)
        self.assertLessEqual(allocations[3], 5)

    def test_timeline_sampling_keeps_endpoints_and_unique_posts(self):
        posts = [{"post_id": str(index)} for index in range(500)]

        sampled = prepare.downsample_timeline(posts)

        self.assertEqual(len(sampled), 200)
        self.assertEqual(sampled[0]["post_id"], "0")
        self.assertEqual(sampled[-1]["post_id"], "499")
        self.assertEqual(len({post["post_id"] for post in sampled}), 200)

    def test_topic_matching_is_whole_term_and_case_insensitive(self):
        patterns = [("#gaming", re.compile(r"(?<![a-z0-9])gaming(?![a-z0-9])", re.I))]

        self.assertEqual(prepare.topics_in("New GAMING setup", patterns), ["#gaming"])
        self.assertEqual(prepare.topics_in("engaming content", patterns), [])


if __name__ == "__main__":
    unittest.main()
