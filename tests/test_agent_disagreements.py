import json
import os
import unittest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class AgentDisagreementArtifactTests(unittest.TestCase):
    def test_spending_evaluation_records_conflicts_without_fabricating_them(self):
        path = os.path.join(ROOT, "artifacts", "results.json")
        with open(path, encoding="utf-8") as f:
            results = json.load(f)

        per_date = results["spending"]["per_date"]
        conflicts = [conflict for row in per_date for conflict in row["disagreements"]]
        conflicts.extend(results["spending"]["live_example"]["disagreements"])
        if results.get("data", {}).get("source") != "real":
            self.assertTrue(conflicts)
        for conflict in conflicts:
            with self.subTest(creator=conflict["creator_id"]):
                self.assertTrue(conflict["split"])
                self.assertTrue(conflict["resolution"])
                self.assertEqual(
                    {"trend_scout", "influencer_intel", "campaign_auditor"},
                    set(conflict["agents"]),
                )

    def test_agent_removal_summary_matches_saved_plan_sets(self):
        path = os.path.join(ROOT, "artifacts", "results.json")
        with open(path, encoding="utf-8") as f:
            results = json.load(f)

        summaries = results["spending"]["selection_changes"]
        for date_result in results["spending"]["per_date"]:
            for variant, summary in summaries.items():
                with self.subTest(date=date_result["date"], variant=variant):
                    full = {(p["creator_id"], p["posts"]) for p in date_result["plans"]["full"]}
                    ablated = {(p["creator_id"], p["posts"]) for p in date_result["plans"][variant]}
                    changed = full != ablated
                    self.assertEqual(date_result["date"] in summary["dates"], changed)
