# Two-minute prototype demo

**State up front:** the shipped corpus and all benchmark numbers are synthetic. YouNiverse's CC BY license and fields were checked, but the project's authorization to reuse its YouTube-originated metadata was not verified, so it was not downloaded or evaluated.

| Time | Demo action and narration |
|---|---|
| 0:00–0:15 | Open Spend It Right. “This is a reviewable campaign-planning prototype. Its current creator records and scores are synthetic, not claims about real creators.” |
| 0:15–0:35 | Select **Sunscreen for daily use** and build the plan. Point out budget, expected-view range and plan date. The rules-mode example is dated 2026-12-24. |
| 0:35–0:55 | Open the agent disagreement. Read the saved example: “Intel expects C283 at 1.06× usual; the Auditor assigns 0.56 trust and flags two large spikes. Because trust remains above the 0.30 veto, the planner keeps C283 but discounts value by 0.80.” Show the same record in `artifacts/results.json` → `spending.live_example.disagreements[0]`. This is a generated synthetic example. |
| 0:55–1:15 | Open a selected creator's evidence panel, then the strongest rejected candidate. Point to recent-post evidence, fit, risk flags and the rejection reason; do not imply those are verified real-world findings. |
| 1:15–1:35 | Ask “Why not [a creator shown in Strongest rejected]?” Check that the answer uses the displayed rejection reason and plan values. |
| 1:35–1:50 | Change the budget to ₹6,00,000 and rebuild. Point out that the approval resets when the plan changes. |
| 1:50–2:00 | Approve the plan. “This records human approval in the prototype only; it spends nothing and contacts no creator.” |

The prompted LLM baseline was not run because no API key was configured. The rules-based layer handles the demo questions at ₹0 API cost; do not describe it as an LLM.
