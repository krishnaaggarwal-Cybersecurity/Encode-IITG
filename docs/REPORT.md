# Spend It Right — competition readiness report

**Status: real-data prototype evaluated.** Results use the filtered YouNiverse sample, not the repository's synthetic data. The publisher licenses the dataset under CC BY 4.0, but **we do not have authorization from YouTube itself**; the dataset license does not establish platform or competition authorization. Results are historical backtests, not current creator forecasts or causal campaign evidence.

## Dataset and provenance

Source: [YouNiverse](https://doi.org/10.5281/zenodo.4650046), by Manoel Horta Ribeiro and Robert West, Zenodo 2021, licensed by the publisher under **CC BY 4.0**. The English-only archives inspected were `df_channels_en.tsv.gz` and `yt_metadata_en.jsonl.gz`. Channel fields include `channel`, `name_cc`, and `subscribers_cc`; video fields include `channel_id`, `crawl_date`, `display_id`, `upload_date`, `view_count`, `like_count`, `title`, `tags`, and `description`. Full provenance and checksums are in [`DATA_NOTE.md`](../DATA_NOTE.md).

One exact crawl date was used: **2019-11-03**, in the required 2019-10-29–2019-11-23 window. Applying the 30-day cutoff gives observations through **2019-10-04**; the model also applies a seven-day observation lag. The prepared sample has **320 creators, 52,878 posts, at least 43 posts per creator, 387+ days of coverage, and four populated follower-price bands** (169 / 96 / 39 / 16). Missing likes and unmatched topics remain missing. YouNiverse has no content-risk labels, so none were generated and missing labels are not treated as safe. Data is historical and English-only.

**Authorization:** we do not have authorization from YouTube itself. CC BY 4.0 is the dataset publisher's license, not a platform authorization or competition permission.

### Alternative-source screen

YouNiverse was retained because it is CC BY 4.0 and the prepared sample meets the creator, post-history, time-span, and four-tier requirements. The [TikTok 1M panel](https://huggingface.co/datasets/lingbow/tiktok-video-engagement-1m) has useful daily engagement and follower fields, but its card declares CC BY-NC 4.0 and covers about nine months; the 200K release is shorter. The reviewed [YouTube trending time series](https://huggingface.co/datasets/jettisonthenet/timeseries_trending_youtube_videos_2019-04-15_to_2020-04-15) is trending-only, lacks displayed creator/follower fields, and had no visible license on its card. Neither was imported. These are dataset-card screening observations, not legal determinations; public availability does not establish platform authorization.

## Evaluation protocol and results

The split is frozen: training through 2019-06-14; tuning 2019-06-15–2019-08-09; final test 2019-08-10–2019-10-04. Thirty-two creators are held out from training/tuning. Model early stopping, trend-method selection, and model-setting comparisons use tuning data only; the final window is not used for tuning. The taxonomy has **80 fixed topics**, above the challenge minimum of 50.

### Tuning-only model-setting check

Four median-model configurations were compared using the tuning window only (41,060 training rows; 1,478 seen-creator and 200 held-out-creator tuning posts). The current model uses 220 maximum trees, learning rate 0.06, depth 3, minimum leaf 50, 0.8 row subsampling, and 0.8 feature subsampling. Alternatives changed depth to 2, minimum leaf to 100, or feature subsampling to 1.0.

| Setting | Seen tuning MAE | Held-out tuning MAE | Paired creator-bootstrap 95% gain interval: seen / held-out |
|---|---:|---:|---:|
| Current | 0.93211 | 1.24001 | reference |
| Depth 2 | 0.93517 | 1.25700 | [-0.0079, 0.0011] / [-0.0597, 0.0135] |
| Minimum leaf 100 | 0.93151 | 1.25163 | [-0.0027, 0.0039] / [-0.0492, 0.0124] |
| All features sampled | 0.93157 | 1.24838 | [-0.0042, 0.0056] / [-0.0347, 0.0127] |

Gain is current MAE minus alternative MAE; positive favors the alternative. Intervals use 5,000 paired creator-level resamples (227 seen and 27 held-out creators). Every interval includes zero, and each alternative has worse held-out tuning MAE than current. This exploratory comparison did not change model settings. Reproduce with `python tools/compare_tuning_models.py`.

| Final-test measure | Result |
|---|---|
| Seen creators | 1,417 posts / 231 creators; MAE 0.8442 vs 0.8862 usual-result baseline; creator-bootstrap gain 0.0417, 95% CI [0.0153, 0.0765] |
| Held-out creators | 175 posts / 32 creators; MAE 0.8034 vs 0.8270 baseline; gain 95% CI [-0.0247, 0.0674] across 23 bootstrap creators, including zero |
| Held-out, latest three prior posts | MAE 0.8343 vs 0.8270 baseline; 72% interval coverage; report-only limited-history diagnostic |
| Seen-creator 80% interval | 81.86% coverage; mean width 2.791 vs baseline width 3.640 |
| Trend Scout | Tuning selected `smooth12`; final top-10 hit rate 1.00 vs momentum 1.80 and random expectation 2.10 |
| Spending plans, five dates | Full plan: 2,694,240 observed views; planner and most-followed baselines: 4,045,952 each |

### Final-test diagnostics by follower/rate band

These are descriptive slices of the frozen final test, not tuning signals. Coverage is against the model's nominal 80% range.

| Follower band | Seen creators: posts / creators | MAE model / usual baseline | 80% coverage |
|---|---:|---:|---:|
| 10k–49,999 | 628 / 118 | 0.711 / 0.725 | 87.1% |
| 50k–249,999 | 511 / 70 | 1.018 / 1.100 | 74.8% |
| 250k–999,999 | 183 / 31 | 0.759 / 0.782 | 83.1% |
| 1m+ | 95 / 12 | 0.951 / 0.999 | 83.2% |

The 50k–249,999 segment undercovers relative to the nominal 80%, a material calibration weakness not tuned away using final data. Held-out band counts (110/15, 43/4, 14/3, and 8/1 posts/creators) are too small for strong conclusions.

### Agent tests and recorded disagreement

Removing Trend Scout or Influencer Intel changed no selected creator/post sets over the five dates; removing the Auditor changed selections on all five. Trend multipliers were non-neutral (0.80 to 1.14 across candidate pools), but did not change the discrete selection under tested budgets and constraints. The ablation shows no demonstrated selection benefit for Trend Scout on these dates; it does not prove the agent can never matter. The full planner underperformed the planner and most-followed baselines, so no spending-lift claim is supported.

The Auditor test follows the challenge protocol: 20 draws of 50 creators, 10 altered per draw (3 spikes, 3 deletions, 4 unrelated-category swaps). Spikes multiply views by five in a 14-day window with at least two posts; deletions remove a continuous one-third-of-history period; swaps replace the last five posts. It caught 3.95/10 altered histories on average versus 2.20 for the largest-jump heuristic; 3/20 draws caught six or more. Normalized 0–10 capture scores by type were 1.67 spike, 5.83 deletion, and 4.25 swap (baseline 2.17, 1.67, and 2.62). This is an injected-corruption test, not labeled real-world audit accuracy.

The separate altered-plan test had only 5–10 eligible creators per date, so it perturbed 9 creators across five dates, not 10 per date. Any selected altered creator earned zero observed views while its post cost remained spent: 783,563 views with Auditor vs 1,050,891 without; altered-post spend was ₹120,000 vs ₹240,000. This is a limited artificial scenario, not observed fraud.

An actual recorded disagreement is in `artifacts/results.json` → `spending.live_example` (2019-10-04): Influencer Intel favored creator C0015 at 11,805 expected views/post (1.10× usual), while the Auditor assigned trust 0.50 due to four sudden-jump posts in 14 days. The planner kept the creator but reduced value with trust multiplier 0.78 and trend multiplier 1.01. This shows a recorded conflict and rule-based resolution, not proof either agent is accurate.

## LLM, app, and reproduction

No `LLM_API_KEY` or `OPENAI_API_KEY` was configured. The prompted LLM baseline evaluated **0/200 posts**; quality, speed, and cost are unmeasured. The rules-based language fallback is not an LLM result. All 32 local unit tests passed. Locally, SQLite persistence and cookie-scoped visitor state are configured. Vercel/Upstash production persistence was not integration-tested and needs a deployed two-visitor/restart check; deployment requires the documented Upstash settings.

Run `python src/run_all.py` to train and evaluate using `data_real/`; run `python -m unittest discover -s tests -v` for tests. The synthetic dataset under `data/` is separate and is not used for these results.

## Remaining owner actions

1. Obtain and document any YouTube/platform and competition authorization required for submission or deployment; no authorization from YouTube itself is held.
2. If the prompted 200-post baseline is required, provide an LLM API key and run it; report measured cost and latency.
3. Configure Vercel/Upstash and verify deployed persistence and visitor isolation.
