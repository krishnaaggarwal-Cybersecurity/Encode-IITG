# Spend It Right — interim competition report

**Status:** Not a final competition submission. This concise Markdown report records the repository's existing synthetic-data results and the verified data-use blocker. It is not a PDF, and it must not be presented as a real-creator evaluation.

## Data and compliance

The checked-in dataset is a deterministic synthetic generator output: 320 simulated creators, 58,943 posts, about 16 months, and five simulated rate-card bands. It includes planted content-risk phrases and generated view outcomes; it contains no collected creator records. The current policy review found the planned cross-creator YouTube API collection and derived campaign scores incompatible absent explicit YouTube compliance approval. The proposal requires more than the 30-day non-authorized-data retention window, and cross-owner aggregation is restricted. No YouTube data was collected or used for this work.

UCI Facebook Metrics is a CC BY 4.0 alternative for limited tests, but covers one cosmetics-brand page and 500 posts from 2014. It does not satisfy the challenge's minimum creator count, per-creator post count, 12-month coverage or price-band requirements. It has not been adopted. The one-collection-date split rule does not apply to the existing synthetic records; no real-data split is claimed.

## Method

Influencer Intel is a numpy gradient-boosted model trained within this repository. It predicts the log ratio of a post's result to the creator's recent usual result, with an 80% interval. Trend Scout uses a weekly topic-growth forecast. Campaign Auditor combines spike, gap and topic-shift signals with a caption classifier. A deterministic planner applies the rate card, brief fit, risk and budget constraints. The checked-in split uses training, tuning and final-test date windows plus a held-out creator group. These are all synthetic-data methods and scores.

The rules-based language fallback parses and answers from planner facts at zero API cost. The required prompted-language-model baseline on 200 final-test posts is **not run**: the saved artifact says no API key was set. The fallback is not a language-model baseline, and the planner's deterministic disagreement resolution does not establish that an LLM settled conflicts.

## Existing saved results

The figures below are copied from the repository's pre-existing `artifacts/results.json` (generated 2026-12-26); training metadata is in `artifacts/train_metrics.json`. The evaluation was not rerun for this change because the intended external data path is blocked. These scores are synthetic and are not independently validated on real creator data.

| Test | Saved result | Comparison and interpretation |
|---|---:|---|
| Later-post Influencer Intel MAE | 0.3611 vs 0.4023 usual-result baseline | 5,079 posts, 275 creators; creator-bootstrap gain CI [0.0365, 0.0461] |
| Unseen-creator MAE | 0.3610 vs 0.4051 baseline | 596 posts, 32 held-out creators; saved bootstrap uses 31 creators, CI [0.0288, 0.0578] |
| Unseen, latest-three-post-only MAE | 0.3880 | Report-only; saved coverage is 74.2%, below the 75% minimum |
| 80% range, later posts | 78.0% covered; mean width 1.090 | Baseline width 1.193 and coverage 76.4% |
| Trend Scout top-10 hits | 2.60 of 10 | Momentum and random baselines are both 2.00 |
| Campaign Auditor altered creators caught | 8.30 of 10 | Largest-jump baseline 5.15; by type: 9.17 spike, 6.17 deletion, 9.25 swap |
| Spending plan total over five dates | 27,361,885 | Planner baseline 27,191,054; most-followed 20,719,335; no-Trend plan is also 27,361,885 |
| Auditor stress test total | 21,490,237 with auditor; 19,722,132 without | Synthetic 20%-altered eligible-creator test |

The saved spending-plan bootstrap comparisons are **not clear wins**: every interval includes zero, including the comparison to the planner baseline (mean difference 806; 95% interval [-2,398, 4,607]). The five-date point total is higher, but does not support a reliable performance claim. The saved plan timing is 288 ms mean / 535 ms maximum; saved language-layer API cost is ₹0 because it used the rules fallback. No prompted-LLM speed or cost was measured.

## Agent limits, errors and engineering

Trend Scout's plan ablation is exactly unchanged across the saved five dates. The code applies a capped multiplier to topic growth relative to the pool median; the repository's prior explanation is that similarly below-median topic forecasts shifted candidate values without changing the rank order. It may add explanation, but this test shows no selected-plan lift. The checked-in evaluation does not preserve a concrete, auditable disagreement example, so none is claimed here.

Risk labels are planted in templated captions, not human-annotated real content. Creator behaviors and topics are generated; actual campaign outcomes, audience demographics and creator rates are absent. Five plan dates are too few to establish real-world spending gains. The results should be treated as software-development diagnostics only.

Browser plans, chat history and approvals now use isolated per-cookie state. Local runs use SQLite; Vercel requires Upstash Redis REST environment variables and fails closed if they are missing. The repository has no production Upstash credentials, so durable Vercel deployment has not been exercised. Approval remains a record only; it spends no money and contacts no creator.

## Reproduction and submission gap

`python src/run_all.py` regenerates the synthetic data, trains the models and writes the evaluation artifacts. It was not run during this update. The 200-post prompted LLM baseline, a real disagreement record, real licensed creator data, and the final PDF remain missing. Do not claim this report satisfies the challenge dataset requirement.
