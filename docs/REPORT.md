# Spend It Right — competition readiness report

**Status: real-data prototype evaluated.** The project owner reports that required platform and competition permissions have been granted; authorization documents are not included in this repository, so the statement is not independently verified here. The current artifacts use a sampled YouNiverse dataset, not the repository's synthetic data. Results below are measured from this sample and are not claims about current YouTube performance or causal campaign lift.

## Dataset and provenance

Source: [YouNiverse](https://doi.org/10.5281/zenodo.4650046), by Manoel Horta Ribeiro and Robert West, Zenodo 2021, licensed by the publisher under **CC BY 4.0**. The English-only source files inspected were `df_channels_en.tsv.gz` and `yt_metadata_en.jsonl.gz`. Their fields include channel `channel`, `name_cc`, `subscribers_cc`, and video `channel_id`, `crawl_date`, `display_id`, `upload_date`, `view_count`, `like_count`, `title`, `tags`, and `description`, among others. See [`DATA_NOTE.md`](../DATA_NOTE.md) for all field names, attribution, archive checksums, filtering, and coverage.

One exact video crawl date was used: **2019-11-03**, within the required 2019-10-29–2019-11-23 window. Applying the 30-day cutoff gives data through **2019-10-04**. The output has **320 creators, 52,878 posts, at least 43 posts per creator, 387+ days of coverage, and four populated follower-price bands** (169 / 96 / 39 / 16). Missing likes and unmatched topics remain missing; YouNiverse has no content-risk labels, so none were generated and no absent label is treated as “safe.”

**Authorization status:** the project owner reports that all required YouTube/platform and competition permissions have been granted (2027-01-01). Supporting documents are not in this repository; this remains an owner report rather than independently verified evidence. CC BY 4.0 is the dataset publisher's license and does not itself establish YouTube authorization. The data is historical and English-only.

### Alternative-source screen

The active benchmark uses YouNiverse because its Zenodo record is open under CC BY 4.0 and the prepared sample satisfies this project's creator, post-history, time-span, and four-tier requirements. Two public alternatives were checked but not imported:

- The [TikTok 1M creator/video panel](https://huggingface.co/datasets/lingbow/tiktok-video-engagement-1m) reports daily engagement through day 30 and creator-day follower counts, but declares CC BY-NC 4.0 and covers about nine months. The [200K release](https://huggingface.co/datasets/lingbow/tiktok-video-engagement-200k) is shorter and adds model-derived content fields. Neither is an unrestricted-use replacement or establishes TikTok authorization.
- The [YouTube trending time series](https://huggingface.co/datasets/jettisonthenet/timeseries_trending_youtube_videos_2019-04-15_to_2020-04-15) reports views, likes, comments, timestamps, and video IDs, but is trending-only; the displayed fields do not support creator/follower tiers, and no license was visible on its card during review.

These are screening conclusions from the linked cards and project documentation, not legal determinations. No alternative dataset was downloaded. Public availability is not by itself proof of permission to reuse underlying platform data. See [`DATA_NOTE.md`](../DATA_NOTE.md) for the recorded comparison.

## Evaluation protocol and results

The split is frozen: training through 2019-06-14; tuning 2019-06-15–2019-08-09; final test 2019-08-10–2019-10-04. Thirty-two creators are held out from training/tuning. The seven-day observation lag is applied. Model early stopping and trend-method selection use tuning data only; the final window is not used for tuning.

### Tuning-only model-setting check

After the final-test report was frozen, four median-model configurations were compared using the tuning window only (41,060 training rows; 1,478 seen-creator and 200 held-out-creator tuning posts). The current model uses 220 maximum trees, learning rate 0.06, depth 3, minimum leaf 50, 0.8 row subsampling and 0.8 feature subsampling. The alternatives changed only depth to 2, minimum leaf to 100, or feature subsampling to 1.0. All used the same training rows, seed and early-stopping validation.

| Setting | Seen tuning MAE | Held-out tuning MAE | Paired creator-bootstrap 95% gain interval vs current: seen / held-out |
|---|---:|---:|---:|
| Current | 0.93211 | 1.24001 | reference |
| Depth 2 | 0.93517 | 1.25700 | [-0.0079, 0.0011] / [-0.0597, 0.0135] |
| Minimum leaf 100 | 0.93151 | 1.25163 | [-0.0027, 0.0039] / [-0.0492, 0.0124] |
| All features sampled | 0.93157 | 1.24838 | [-0.0042, 0.0056] / [-0.0347, 0.0127] |

Gain is current MAE minus alternative MAE; positive favors the alternative. Intervals use 5,000 paired creator-level resamples (227 seen and 27 held-out creators). Every interval includes zero, and every alternative has worse held-out tuning MAE than the current setting. This small, exploratory check does not establish a universally best configuration; no model setting was changed. The frozen final-test window was not consulted. Reproduce this diagnostic with `python tools/compare_tuning_models.py`.

| Final-test measure | Result |
|---|---|
| Influencer Intel, training-seen creators | 1,417 posts / 231 creators; MAE 0.8439 vs 0.8862 usual-result baseline; creator-bootstrap gain 0.0419, 95% CI [0.0156, 0.0762] |
| Held-out creators | 175 posts / 32 creators; MAE 0.7987 vs 0.8270 baseline; gain 95% CI [-0.0175, 0.0709] across 23 bootstrap creators, including zero |
| Held-out creators, latest three prior posts only | MAE 0.8313 vs 0.8270 baseline |
| Trained-creator 80% interval | 81.37% coverage; mean width 2.797 vs baseline width 3.640 |
| Trend Scout | Tuning selected `smooth12`; final top-10 hit rate 1.00 vs momentum 1.80 and random expectation 2.10 |
| Spending plan, five dates | Full plan: 2,694,240 observed views; planner baseline and most-followed baseline: 4,045,952 each |

### Final-test model diagnostics by follower/rate band

These slices are descriptive diagnostics of the already-frozen final test. They were not used to select or change the model. Range coverage is the fraction inside the model's nominal 80% interval; small groups, especially held-out creators, are highly uncertain.

| Follower band | Seen creators: posts / creators | MAE model / usual baseline | 80% range coverage |
|---|---:|---:|---:|
| 10k–49,999 | 628 / 118 | 0.709 / 0.725 | 87.1% |
| 50k–249,999 | 511 / 70 | 1.020 / 1.100 | 74.2% |
| 250k–999,999 | 183 / 31 | 0.757 / 0.782 | 82.0% |
| 1m+ | 95 / 12 | 0.951 / 0.999 | 81.1% |

The 50k–249,999 group falls below nominal 80% coverage, despite lower MAE than its baseline. This is a material calibration weakness, not a result to tune away using the final window. For held-out creators, the four band sample sizes are only 110/15, 43/4, 14/3, and 8/1 posts/creators respectively; those slice scores are too small for strong conclusions.

Trend Scout and Influencer Intel removals changed no selected creator/post sets over the five dates. Removing the Auditor changed selections on all five. The full planner underperformed the planner and most-followed baselines by observed views; these results do not support a spending-lift claim. Only five plan dates were evaluated.

In a distinct Auditor stress test, 20 artificial spike/deletion/topic-swap perturbations caught 3.45 of 10 altered histories on average versus 2.10 for the largest-jump heuristic; it caught six or more in 0/20 draws. This tests algorithm behavior under injected corruption, not real-world labeled audit accuracy.

## LLM, app and validation

No `LLM_API_KEY` or `OPENAI_API_KEY` was configured. The prompted LLM baseline evaluated **0/200 posts**; LLM quality, speed, and cost are unmeasured. The rules-based language fallback is not an LLM result. Twenty-one local tests passed. Vercel/Upstash production persistence was not integration-tested; deployment requires the documented Upstash settings.

Run `python src/run_all.py` to train and evaluate using `data_real/`; run `python -m unittest discover -s tests -v` for tests. The generated synthetic dataset under `data/` is separate and was not used for these results.

## Remaining owner actions

1. Include the supporting permission documents with the official submission if required; this repository records the owner's report but does not contain those documents.
2. If the prompted 200-post baseline is required, provide an LLM API key and run it; report measured cost and latency.
3. Before production, configure Vercel/Upstash and verify deployed persistence and visitor isolation.
