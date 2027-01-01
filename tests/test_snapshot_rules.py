import math
import os
import sys
import unittest
from datetime import date, timedelta
from unittest.mock import patch

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import features
from config import DATA_END, DATASET_META, FINAL_START, TUNE_START
from evaluate import alter_spike
from planner import brief_fit


class SingleSnapshotRuleTests(unittest.TestCase):
    def test_dataset_metadata_does_not_claim_youtube_authorization(self):
        authorization = DATASET_META["youtube_authorization"].lower()
        self.assertIn("no authorization from youtube", authorization)
        self.assertIn("cc by 4.0", authorization)
        self.assertNotIn("permissions have been granted", authorization)

    def test_calendar_split_uses_exact_eight_week_windows(self):
        self.assertEqual((DATA_END - FINAL_START).days + 1, 56)
        self.assertEqual((FINAL_START - TUNE_START).days, 56)

    def test_feature_history_excludes_posts_inside_seven_day_lag(self):
        start = date(2020, 1, 1)
        posts = []
        for index in range(20):
            day = start + timedelta(days=index)
            posts.append({
                "post_id": "P%02d" % index,
                "creator_id": "C1",
                "date": day,
                "ord": day.toordinal(),
                "views": 100 + index,
                "likes": None,
                "caption": "post",
                "topics": [],
            })
        topic_dates = features.build_topic_dates(posts, ["C1"])
        target_ord = posts[-1]["ord"]

        with patch.object(features, "OBSERVATION_LAG_DAYS", 7):
            X, y, meta = features.make_rows(
                {"C1": posts}, ["C1"], topic_dates, date_min=target_ord - 1
            )

        self.assertEqual(len(y), 1)
        self.assertEqual(meta[0]["post_id"], "P19")
        self.assertAlmostEqual(X[0][1], math.log1p(13))

    def test_missing_risk_labels_are_unscored_not_safe(self):
        inputs = {
            "C1": {
                "recent_posts_28": 3,
                "recent_topics_28": [["skincare"], ["skincare"], ["skincare"]],
                "risk_flags": {},
                "n_risk_checked": 0,
                "risk_assessment_available": False,
            }
        }
        brief = {"target_categories": ["skincare"], "avoid_risks": ["medical_claims"]}

        ok, reason, details = brief_fit(inputs["C1"], brief)

        self.assertTrue(ok, reason)
        self.assertIsNone(details["risk_share"])
        self.assertEqual(details["risk_assessment"], "unscored")

    def test_auditor_stress_mutation_preserves_missing_likes(self):
        start = date(2020, 1, 1)
        history = []
        for index in range(20):
            day = start + timedelta(days=index)
            history.append({
                "post_id": "P%02d" % index,
                "creator_id": "C1",
                "date": day,
                "ord": day.toordinal(),
                "views": 100 + index,
                "likes": None,
                "caption": "post",
                "topics": [],
            })

        altered = alter_spike(np.random.default_rng(42), history)

        self.assertTrue(all(post["likes"] is None for post in altered))


if __name__ == "__main__":
    unittest.main()
