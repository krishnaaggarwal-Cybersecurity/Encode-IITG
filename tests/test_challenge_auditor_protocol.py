import os
import sys
import unittest
from collections import Counter
from datetime import date
import math

import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evaluate import (alter_delete, alteration_kinds, alter_spike,
                      realized_plan_views)
from features import make_rows


def history(ordinals):
    return [{"ord": ordinal, "views": 100, "likes": 5, "post_id": str(index)}
            for index, ordinal in enumerate(ordinals)]


class AuditorProtocolTests(unittest.TestCase):
    def test_spike_is_fivefold_in_a_valid_14_day_window(self):
        source = history(range(0, 100, 5))

        altered = alter_spike(np.random.default_rng(42), source)

        changed = [post for post, original in zip(altered, source)
                   if post["views"] != original["views"]]
        self.assertGreaterEqual(len(changed), 2)
        self.assertEqual({post["views"] for post in changed}, {500})
        self.assertLess(max(post["ord"] for post in changed)
                        - min(post["ord"] for post in changed), 14)
        self.assertEqual([post["likes"] for post in altered],
                         [post["likes"] for post in source])

    def test_deletion_removes_posts_from_one_third_of_history_by_time(self):
        source = history(range(0, 90, 3))

        altered = alter_delete(np.random.default_rng(7), source)

        remaining_ids = {post["post_id"] for post in altered}
        removed = [post for post in source if post["post_id"] not in remaining_ids]
        window_days = 30
        self.assertTrue(removed)
        self.assertTrue(altered)
        self.assertEqual(len(removed), 10)
        self.assertLess(max(post["ord"] for post in removed)
                        - min(post["ord"] for post in removed), window_days)
        self.assertEqual(len(source), len(altered) + len(removed))

    def test_plan_protocol_corruption_mix_is_three_three_four(self):
        kinds = alteration_kinds(10, np.random.default_rng(9))

        self.assertEqual(Counter(kinds), {"spike": 3, "delete": 3, "swap": 4})

    def test_fractional_plan_draws_distribute_all_three_corruption_types(self):
        kinds = alteration_kinds(9, np.random.default_rng(10))

        self.assertEqual(Counter(kinds), {"spike": 3, "delete": 3, "swap": 3})

    def test_altered_selected_creators_earn_zero_in_plan_test(self):
        plan = {"creators": [
            {"creator_id": "C1", "posts": 2},
            {"creator_id": "C2", "posts": 1},
        ]}
        by_creator = {
            "C1": [{"ord": 100, "views": 100}, {"ord": 101, "views": 200}],
            "C2": [{"ord": 100, "views": 40}],
        }

        score = realized_plan_views(plan, by_creator, 100, {"C1"})

        self.assertEqual(score, 40)

    def test_three_post_diagnostic_features_use_only_latest_three_rows(self):
        target_ord = date(2020, 1, 1).toordinal()

        def make_history(early_views):
            values = list(early_views) + [80, 90, 100]
            rows = []
            for index, views in enumerate(values):
                ordinal = target_ord - (10 - index) * 10
                rows.append({
                    "post_id": str(index),
                    "creator_id": "C1",
                    "date": date.fromordinal(ordinal),
                    "ord": ordinal,
                    "views": views,
                    "caption": "sample post",
                    "topics": [],
                })
            rows.append({
                "post_id": "target",
                "creator_id": "C1",
                "date": date.fromordinal(target_ord),
                "ord": target_ord,
                "views": 200,
                "caption": "sample target",
                "topics": [],
            })
            return rows

        first = make_rows(
            {"C1": make_history([1, 2, 3, 4, 5, 6, 7])},
            ["C1"], {}, date_min=target_ord - 1, max_prior=3,
        )
        second = make_rows(
            {"C1": make_history([100, 200, 300, 400, 500, 600, 700])},
            ["C1"], {}, date_min=target_ord - 1, max_prior=3,
        )

        np.testing.assert_array_equal(first[0], second[0])
        self.assertAlmostEqual(first[2][0]["usual"], 5.5)
        self.assertAlmostEqual(second[2][0]["usual"], 250.0)
        self.assertNotAlmostEqual(first[1][0], second[1][0])
        self.assertAlmostEqual(first[0][0, 0], math.log1p(90))


if __name__ == "__main__":
    unittest.main()
