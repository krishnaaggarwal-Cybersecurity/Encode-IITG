# Spend It Right — competition readiness report

**Status: incomplete for competition submission.** This report records a verified synthetic-data run and a compliance hold on the proposed real-data source. Synthetic results are not evidence of performance on real creators.

## Data source, licence and use decision

The requested [YouNiverse dataset](https://doi.org/10.5281/zenodo.4650046) declares **CC BY 4.0**. Its README and [paper](https://arxiv.org/abs/2012.10378) document video fields for channel ID, crawl date, title, description, tags, upload date, views, likes, dislikes, duration and category; channel fields include channel ID, name, subscriber count, video count, join date and category. The README documents 72,924,794 English-filtered videos from 136,470 channels and video crawl dates from 2019-10-29 through 2019-11-23.

The paper says video metadata was crawled from YouTube. The current [YouTube Terms of Service](https://www.youtube.com/t/terms) prohibit automated service access except for public search engines following `robots.txt` or with YouTube's prior written permission, and restrict use of Service content to uses authorized by YouTube or with prior written permission. The paper does not document such permission and this project has no evidence of it. CC BY from the dataset publisher does not establish YouTube authorization. To avoid relying on unverified permission, **YouNiverse was not downloaded, filtered, retained or used for training or evaluation**. The README and paper also give different ChannelCrawler collection dates. No exact-crawl-date counts were measured, so the required 300 channels, 40+ posts each, 12+ months and 3+ price bands are not verified. See [`DATA_NOTE.md`](../DATA_NOTE.md) for the documented fields and provenance details.

All reported model results below come from the repository's deterministic **synthetic** corpus: 320 generated creators, 58,943 posts, 80 topics, five generated rate bands and dates from 2025-08-25 to 2026-12-20. No real creator records are included. The one-collection-date rule was not applied to synthetic post outcomes.

## Method and evaluation

`python src/run_all.py` regenerates the data, trains the numeric model, selects the Trend Scout method on tuning data, and evaluates on the frozen final window. The split uses training data through 2026-09-03, eight tuning weeks through 2026-10-29, and the final eight weeks from 2026-10-30 through 2026-12-20; 32 creators are held out from training and tuning. The final test was not used for tuning. The reproduced run took about five minutes on this machine; time is host-dependent.

| Synthetic final-test check | Measured result |
|---|---|
| Later-post Influencer Intel | MAE 0.3611 vs 0.4023 usual-result baseline; 5,079 posts from 275 creators. Creator-bootstrap mean gain 0.0412, 95% CI [0.0365, 0.0461]. |
| Unseen creators | MAE 0.3610 vs 0.4051 baseline; 596 posts from 32 creators. Bootstrap gain CI [0.0288, 0.0578] across 31 resampled creators. |
| Calibrated 80% interval | 78.05% coverage, mean width 1.090; baseline width 1.193 and coverage 76.35%. |
| Unseen creators, latest three posts only | MAE 0.3880; coverage 74.16%. Report-only result, below the 75% minimum used by this project. |
| Trend Scout top-10 topic hits | 2.60 of 10 vs 2.00 momentum and 2.00 random baselines across five dates. |
| Campaign Auditor altered-history test | 8.30 altered creators caught on average vs 5.15 for the largest-jump baseline; 20 synthetic draws. |
| Spending-plan ablation | 27,361,885 simulated views for the full plan vs 27,191,054 for the planner baseline. Bootstrap mean difference 806; 95% CI [-2,398, 4,607], which includes zero. |

These are simulation results only. The spending-plan point estimate is not a reliable lift claim. The five-date Trend Scout ablation selected the same creator/post pairs with or without Trend Scout on every date; its cumulative simulated views were identical at 27,361,885. Trend Scout was selected on tuning data (weighted method: 3.375 hits vs 3.125 for momentum), but did not change these plan selections. This evaluation shows no measured spending-plan benefit from it.

The evaluation now preserves selected creator/post sets and conflict records in `artifacts/results.json`. One live rules-mode plan record (`spending.live_example`, 2026-12-24) shows a genuine generated disagreement: Influencer Intel expects synthetic creator C283 (Kabir Patel) at 1.06× usual; Campaign Auditor assigns trust 0.56 and flags two ≥3× spikes in 14 days; Trend Scout is neutral at 0.89×, equal to the pool median. The planner keeps C283 because trust exceeds its 0.30 veto threshold, but applies a 0.80 trust multiplier. This is a recorded software output, not a real creator case.

## Language layer and app

Neither `LLM_API_KEY` nor `OPENAI_API_KEY` was configured. The prompted LLM baseline on 200 final-test posts therefore has **0 posts evaluated**; its cost and speed are **not measured**. The deterministic rules-based fallback costs ₹0 in API fees and is not an LLM result. One direct rules-mode live plan call, including sensitivity checks, measured 7,103.4 ms; the separate evaluation measured planner-only mean 837 ms and max 1,648 ms across five dates. These are local timings, not LLM speed results.

Browser plans, chat and approval are isolated by a random HttpOnly browser cookie. Local persistence uses SQLite; Vercel requires Upstash Redis REST settings and fails closed if they are absent. Approval records a decision but spends no money and contacts no creator. The nine local unit tests pass, including persistence across store recreation, visitor isolation, stale-write rejection, fail-closed deployment behavior, the saved agent disagreement and the unchanged Trend Scout ablation. A live Vercel/Upstash deployment was not available, so production persistence is not integration-verified.

## Requirement status

| Requirement | Status | Evidence |
|---|---|---|
| 300+ creators, 40+ posts, 12+ months, 3+ bands from authorized public data | **Missing** | YouNiverse license and documented fields checked; underlying platform permission not verified; no data processed and no coverage counts measured. |
| Train and run baselines, intervals and agent removals | **Weak** | Reproduced on synthetic data only; final-test intervals and all ablations saved; no real-data validation. |
| LLM brief/question layer and 200-post baseline | **Missing** | No API key; prompted baseline has 0 evaluated posts and no cost/speed result. Rules fallback is available. |
| Recorded agent conflict and honest Trend Scout assessment | **Weak** | A real generated plan conflict and resolution are saved; Trend Scout changes no selected plan in five backtest dates. Both are synthetic. |
| Per-visitor app state, risk/evidence/rejections and approval | **Weak** | Implemented and covered by local tests; live Vercel/Upstash persistence remains unverified. |
| Reproduction, report, demo and judge Q&A | **Done for the synthetic prototype** | `python src/run_all.py`; this report and PDF are at most six pages; demo and Q&A are in `docs/`. Does not satisfy the missing real-data and LLM requirements. |

## Actions requiring the project owner

Provide written YouTube/platform authorization or an applicable official data permission before processing YouNiverse. If the language-model baseline is required, configure `LLM_API_KEY` and the selected model in the local environment, then rerun the documented command and record actual cost and speed. For production persistence, configure Upstash secrets in Vercel and verify the deployed health endpoint and visitor-isolation behavior. Do not put credentials in the repository.
