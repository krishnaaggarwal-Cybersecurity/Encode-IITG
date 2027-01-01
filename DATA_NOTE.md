# Data note — Spend It Right

## Status and source

The active benchmark uses a filtered sample of the YouNiverse public dataset, not the generated data in `data/`. The source is the English-language YouNiverse release by Manoel Horta Ribeiro and Robert West, Zenodo DOI [10.5281/zenodo.4650046](https://doi.org/10.5281/zenodo.4650046), published under **CC BY 4.0**. Cite the authors and source and describe changes when reusing the sample.

The dataset is English-only and its YouTube metadata is from 2019. **We do not have authorization from YouTube itself.** CC BY 4.0 is the dataset publisher's license; it does not establish YouTube authorization or permission from competition organizers. Do not describe the data as current or representative of today's creators.

## Alternative dataset review (2027-01-01)

The following public alternatives were screened but are not part of the benchmark. Public access or a dataset license does not by itself establish the rights to collect or reuse platform data.

| Candidate | Relevant fields and coverage reported by its publisher | Decision |
|---|---|---|
| [TikTok Creator and Video Engagement (1M)](https://huggingface.co/datasets/lingbow/tiktok-video-engagement-1m) | Publisher reports 1,035,817 videos, 4,926 creators, video dates 2024-06-09–2025-03-20, daily video engagement through day 30, and daily creator follower counts. A fixed-age forecast could use day-7 signals to predict day-30 plays. | Technically promising, but its card declares CC BY-NC 4.0, it covers about nine months rather than 12+, and the card does not establish that 300 creators each meet the 40-post rule or that all follower tiers are populated. The license is non-commercial and does not establish TikTok authorization. Not imported. |
| [TikTok Creator and Video Engagement (200K)](https://huggingface.co/datasets/lingbow/tiktok-video-engagement-200k) | Smaller release from the same project, with model-derived content features and shorter video-date coverage (2024-06-24–2024-11-09). | Also CC BY-NC 4.0; shorter coverage and derived fields make it a weaker substitute. Not imported. |
| [YouTube trending-video time series](https://huggingface.co/datasets/jettisonthenet/timeseries_trending_youtube_videos_2019-04-15_to_2020-04-15) | Dataset card displays 1.54M rows and video ID, timestamp, views, likes, and comments over 2019-04-15–2020-04-15. | Trending-only sample; the displayed schema has no creator ID or follower count for creator history or rate tiers. No license was visible on the card during this review. Not used pending rights clarification. |

YouNiverse remains the active benchmark because its Zenodo record is open under CC BY 4.0 and the prepared sample meets the project's historical creator-count, post-count, time-span, and four-tier requirements. This is a dataset-selection rationale, not a claim that YouNiverse is current or that its publisher's license grants YouTube permissions. No alternative data was downloaded or added.

## Source archives and inspected fields

The raw archives are not committed. The checked-in preparation manifest records these source archive sizes and checksums, and the preparation code verifies them before writing `data_real/`. The live Zenodo record reports the same values. In this session, the 5.96 MB channel archive was downloaded, fully MD5-checked, and its header inspected. The 13.6 GB video archive was not fully re-downloaded or rehashed in this session; only its first JSONL record was inspected from a partial range. Its committed manifest records a checksum match and two full scans of 72,924,794 rows from the earlier preparation run.

| Archive | Bytes | MD5 |
|---|---:|---|
| `df_channels_en.tsv.gz` | 5,960,728 | `aa4d90892aeaae40089b5825c87607c8` |
| `yt_metadata_en.jsonl.gz` | 13,636,127,630 | `0514b2ee52ffaa2c9c27c539038feb60` |

The channel TSV header inspected by the preparation code is `category_cc`, `join_date`, `channel`, `name_cc`, `subscribers_cc`, `videos_cc`, `subscriber_rank_sb`, `weights`. The video JSONL records contain `categories`, `channel_id`, `crawl_date`, `description`, `dislike_count`, `display_id`, `duration`, `like_count`, `tags`, `title`, `upload_date`, `view_count`. The script validates required fields and archive size/checksum before preparing a sample.

The prepared sample retains channel ID/name/subscriber count and video ID, upload date, title, views, likes, plus inferred topic matches. Topics are whole-term matches against the repository taxonomy in title, tags, and description; they are not source-provided labels. Full descriptions, tags, dislikes, duration, and other source fields are not retained in `data_real/`.

## Sample construction and coverage

The preparation script streams the video archive, selects one exact `crawl_date` within 2019-10-29 through 2019-11-23, and chooses the date with the most qualifying channels (latest date wins ties). It applies a 30-day snapshot cutoff, requires at least 40 posts over at least 365 days, samples channels across available follower-price bands, and keeps at most 200 evenly spaced posts per channel with a fixed seed. The selected collection date is **2019-11-03**; eligible observations end **2019-10-04**. The model additionally applies a seven-day observation lag.

| Measure | Prepared sample |
|---|---:|
| Creators | 320 |
| Posts | 52,878 |
| Posts per creator | 43–200 |
| Creator observation span | 387–4,863 days |
| Date range | 2006-06-10–2019-10-04 |
| Qualifying creators before sampling | 7,179 |
| Sample by follower-price band | 10,000–49,999: 169; 50,000–249,999: 96; 250,000–999,999: 39; 1,000,000+: 16 |
| Posts without likes | 1,227 (left missing) |
| Posts without a topic match | 36,927 (left without a topic) |

The under-10,000 follower band has no source channels because of the source archive's inclusion threshold. The four populated bands meet the three-band minimum; no missing observations or risk labels were invented.

## Split and evaluation

The split is frozen in `artifacts/split.json`. Of 320 creators, 32 are held out from training and tuning. The temporal split is training through 2019-06-14, tuning 2019-06-15–2019-08-09, and final test 2019-08-10–2019-10-04. Trend-method selection and model early stopping use tuning only; final-test data is not used for tuning. The saved plan-ablation dates are 2019-08-10, 2019-08-17, 2019-08-24, 2019-08-31, and 2019-09-07.

| Final-test measure | Result |
|---|---|
| Later-post model, 231 creators / 1,417 posts | MAE 0.8442 vs 0.8862 usual-result baseline; creator-bootstrap gain 0.0417, 95% CI [0.0153, 0.0765] |
| Held-out creators, 32 / 175 posts | MAE 0.8034 vs 0.8270 baseline; gain CI [-0.0247, 0.0674] across 23 bootstrap creators, so the interval includes zero |
| Held-out creators with only the latest three prior posts | MAE 0.8343 vs 0.8270 baseline; 72% range coverage; report-only diagnostic |
| Trained-creator 80% interval | 81.86% coverage; mean width 2.791 vs baseline width 3.640 |
| Trend Scout | Tuning selected `smooth12`; final top-10 hit rate 1.00 vs momentum 1.80 and random expectation 2.10 |
| Spending plans, five dates | 2,694,240 observed views for the full plan vs 4,045,952 for planner-baseline and most-followed plans |
| Altered-plan zero-payout test | 783,563 views with Auditor vs 1,050,891 without; selected altered-post spend ₹120,000 vs ₹240,000 |

Trend Scout and Influencer Intel removals changed no selected creator/post sets in these five plans. Trend multipliers ranged from 0.80 to 1.14 across the candidate pools, but those score changes did not change the discrete selection under the tested budgets and constraints. This describes the observed ablation, not proof Trend Scout can never affect a plan. Removing the Auditor changed selections on all five dates. The full plan's observed view total is lower than those two baselines; this evaluation does not support a spending-lift claim. The sample contains only five plan dates, so treat plan comparisons as limited.

The Auditor's separate stress test follows the challenge's 20 draws of 50 creators, with 10 corrupted creators per draw (3 spikes, 3 deletions, 4 topic swaps). A spike multiplies views by five in a 14-day window that contains at least two posts; deletion removes a continuous one-third-of-history time span; swap replaces the last five posts with an unrelated category. The Auditor caught 3.95 of 10 on average versus 2.20 for the largest-jump heuristic, and caught six or more in 3/20 draws. The normalized 0–10 capture scores by corruption type were 1.67 for spikes, 5.83 for deletions, and 4.25 for swaps; the corresponding baseline scores were 2.17, 1.67, and 2.62. This is a controlled algorithmic stress test, not a labeled real-world audit evaluation.

The separate altered-plan test selected 9 altered creators total across five dates (one or two per date because the eligible pool had only 5–10 creators). If an altered creator was selected, its realized views were set to zero while its post cost remained spent. This conservative scoring yielded 783,563 views with the Auditor and 1,050,891 without; altered-post spend was ₹120,000 and ₹240,000 respectively. It is a small, synthetic perturbation test, not observed fraud or real-world detection accuracy.

The prepared topic taxonomy has **80 fixed topics**, exceeding the challenge minimum of 50. Trend Scout reached 1.00 top-10 hits versus 1.80 for momentum and 2.10 random expectation on the five final plan dates.

## Labels, LLM and known gaps

- The source supplies no content-risk labels. `risk_labels_available` is false; the classifier is unavailable and missing labels are not treated as safe. No risk labels were inferred or generated.
- No `LLM_API_KEY` or `OPENAI_API_KEY` was set for this run. The prompted LLM baseline evaluated 0 of 200 posts; its quality, speed, and cost are unmeasured. The deterministic rules layer is not an LLM baseline.
- Results apply only to this English-only, historical, filtered sample. They do not establish current reach, audience demographics, YouTube authorization, or causal campaign lift. No authorization from YouTube itself is held.
- The generated dataset under `data/` remains a separate synthetic fallback. It was not used for the current model/evaluation artifacts.

## Reproduction

`python src/run_all.py` uses `data_real/` automatically when present and writes the model, split, plan inputs, and evaluation results under `artifacts/`. Run `python -m unittest discover -s tests -v` for the local test suite. `src/prepare_youniverse.py` documents the resumable, streaming preparation command; keep both source archives and its checkpoint directory outside the repository.
