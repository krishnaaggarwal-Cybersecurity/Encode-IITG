import os
import sys
import unittest

import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evaluate import follower_band_metrics


class FollowerBandMetricTests(unittest.TestCase):
    def test_top_follower_band_label_is_open_ended(self):
        rows = follower_band_metrics(
            [{"creator_id": "C1"}],
            np.array([1.0]),
            np.array([0.5]),
            np.array([0.0]),
            np.array([0.0]),
            np.array([2.0]),
            {"C1": {"band": 4}},
        )

        self.assertEqual(rows[0]["follower_band"], "1000000+")

    def test_metrics_are_grouped_by_creator_band_and_keep_sample_counts(self):
        creators = {
            "C1": {"band": 0},
            "C2": {"band": 0},
            "C3": {"band": 2},
        }
        meta = [
            {"creator_id": "C1"},
            {"creator_id": "C1"},
            {"creator_id": "C2"},
            {"creator_id": "C3"},
        ]
        actual = np.array([1.0, -1.0, 0.0, 2.0])
        prediction = np.array([0.0, 0.0, 0.0, 1.0])
        baseline = np.zeros(4)
        lower = np.array([-0.5, -0.5, -0.5, 0.0])
        upper = np.array([0.5, 0.5, 0.5, 3.0])

        rows = follower_band_metrics(
            meta, actual, prediction, baseline, lower, upper, creators
        )

        self.assertEqual([row["follower_band"] for row in rows],
                         ["0-9999", "50000-249999"])
        self.assertEqual(rows[0]["n_posts"], 3)
        self.assertEqual(rows[0]["n_creators"], 2)
        self.assertAlmostEqual(rows[0]["model_mae"], 2.0 / 3.0)
        self.assertAlmostEqual(rows[0]["baseline_mae"], 2.0 / 3.0)
        self.assertAlmostEqual(rows[0]["range_coverage"], 1.0 / 3.0)
        self.assertEqual(rows[1]["n_posts"], 1)
        self.assertEqual(rows[-1]["range_coverage"], 1.0)

    def test_misaligned_arrays_raise_instead_of_reporting_bad_slices(self):
        with self.assertRaisesRegex(ValueError, "aligned"):
            follower_band_metrics(
                [{"creator_id": "C1"}],
                np.array([1.0]),
                np.array([]),
                np.array([0.0]),
                np.array([0.0]),
                np.array([2.0]),
                {"C1": {"band": 0}},
            )


if __name__ == "__main__":
    unittest.main()
