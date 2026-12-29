import json
import os
import unittest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class AgentDisagreementArtifactTests(unittest.TestCase):
    def test_spending_evaluation_preserves_agent_conflicts_and_resolution(self):
        path = os.path.join(ROOT, "artifacts", "results.json")
        with open(path, encoding="utf-8") as f:
            results = json.load(f)

        per_date = results["spending"]["per_date"]
        first_date = per_date[0]
        self.assertTrue(first_date["disagreements"])
        conflict = first_date["disagreements"][0]
        self.assertTrue(conflict["split"])
        self.assertTrue(conflict["resolution"])
        self.assertEqual(
            {"trend_scout", "influencer_intel", "campaign_auditor"},
            set(conflict["agents"]),
        )

        live_example = results["spending"]["live_example"]
        self.assertTrue(live_example["disagreements"])
        self.assertTrue(live_example["disagreements"][0]["resolution"])

    def test_trend_scout_ablation_preserves_each_selected_plan(self):
        path = os.path.join(ROOT, "artifacts", "results.json")
        with open(path, encoding="utf-8") as f:
            results = json.load(f)

        for date_result in results["spending"]["per_date"]:
            with self.subTest(date=date_result["date"]):
                full = {(p["creator_id"], p["posts"]) for p in date_result["plans"]["full"]}
                no_trend = {(p["creator_id"], p["posts"]) for p in date_result["plans"]["no_trend"]}
                self.assertEqual(full, no_trend)
