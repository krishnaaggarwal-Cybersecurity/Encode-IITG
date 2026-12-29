# Data note — Spend It Right

Frozen before the final test; the split, seed and unseen-creator list do not change without approval.

## Data-use decision and current blocker (checked 2026-12-29)

The checked-in dataset is generated synthetic data. This work did not run `src/fetch_youtube.py`, download YouNiverse, or collect YouTube data. Two distinct paths are blocked:

### YouTube API collection path

The planned YouTube API workflow is blocked pending explicit YouTube API compliance approval:

- The [YouTube API Developer Policies, III.E.2](https://developers.google.com/youtube/terms/developer-policies#e.-handling-youtube-data-and-content) prohibit aggregating API Data across unrelated content owners, except for channels under the same YouTube-recognized content owner and viewable only by that owner.
- Under [III.E.4](https://developers.google.com/youtube/terms/developer-policies#e.-handling-youtube-data-and-content), non-authorized API data can be stored for no more than 30 calendar days. A 12-month historical dataset and final evaluation cannot be retained as requested on that basis.
- The [Developer Policies Guide](https://developers.google.com/youtube/terms/developer-policies-guide#additional-policies-for-derived-metrics-and-data-storage) restricts additional derived metrics and data storage to audited developers with explicit approval (policy text says this applies starting 2026-06-01). No such approval is documented for this project. The proposed cross-creator view forecasting, creator scoring and campaign recommendations fall within the intended derived/aggregated use.

### YouNiverse static-dataset path

**YouNiverse was checked as a public-dataset candidate but not processed.** Its [Zenodo record](https://doi.org/10.5281/zenodo.4650046) declares CC BY 4.0, and the dataset README and [associated paper](https://arxiv.org/abs/2012.10378) describe the fields and collection. The paper says video metadata was downloaded from YouTube for channels selected from ChannelCrawler and was crawled from 2019-10-29 to 2019-11-23. YouTube's [Terms of Service](https://www.youtube.com/t/terms) prohibit automated access to the service except by public search engines following `robots.txt` or with YouTube's prior written permission, and restrict use of Service content to uses authorized by YouTube or with prior written permission. The paper describes collection but does not document such permission; this repository has no evidence of it. The dataset publisher's CC BY license does not itself establish permission from YouTube to use the underlying service data. To avoid relying on an authorization we cannot verify, we did not download, filter, retain, train on, or evaluate with YouNiverse. This is a compliance hold, not a claim that the dataset publisher's license is invalid.

### YouNiverse fields and coverage checked from its documentation

- The Zenodo record declares CC BY 4.0. Attribute Manoel Horta Ribeiro and Robert West, *YouNiverse: Large-Scale Channel and Video Metadata from English-Speaking YouTube* (ICWSM 2021), DOI `10.5281/zenodo.4650046`, and describe changes if the data is ever authorized for use.
- Video metadata documentation lists `channel_id`, `crawl_date`, `title`, `description`, `tags`, `upload_date`, `view_count`, `like_count`, `dislike_count`, `duration`, `categories`, and `display_id`; the English-filtered file is documented as 72,924,794 videos from 136,470 channels, with video crawl dates 2019-10-29 through 2019-11-23.
- Channel metadata documentation lists `channel`, `name_cc`, `subscribers_cc`, `videos_cc`, `join_date`, `category_cc`, `subscriber_rank_sb`, and `weights`. The README says the English channel file contains 136,470 rows, collected from ChannelCrawler on 2019-10-27, with over 10,000 subscribers and over 10 videos. The paper instead dates ChannelCrawler collection to 2019-09-12 through 2019-09-17 and SocialBlade rank collection to 2019-09-27; this provenance discrepancy is unresolved.
- Weekly time-series documentation lists `channel`, `category`, `datetime`, `views`, `delta_views`, `subs`, `delta_subs`, `videos`, `delta_videos`, and `activity`. The README reports 18,872,499 points from 153,550 channels, from early January 2015 through September 2019, with uneven coverage averaging 2.8 years per channel.
- Since channels below 10,000 subscribers are excluded, the lowest challenge rate band is absent. Documentation alone does not establish that the remaining data contains 300 channels with 40+ posts spanning at least 12 months in three rate bands. Nor does it establish that one exact video crawl date contains that coverage. Those counts require a permitted data inspection and were not measured.
- The challenge's single-collection-date rule would require an exact `crawl_date` cohort, a split cutoff 30 days before that snapshot, and the required seven-day history lag. No cohort was selected and no split was produced.

No YouTube collection, training, or evaluation was attempted. The YouNiverse candidate remains on hold until written platform authorization or an applicable official data permission can be verified. This is not permission to silently switch datasets. A possible limited alternative is [UCI Facebook Metrics](https://archive.ics.uci.edu/dataset/368/facebook+metrics), licensed CC BY 4.0: 500 posts from one cosmetics-brand Facebook page during 2014. It is useful only for limited code experiments; it fails the minimum creator count, per-creator post count, time-span and price-band requirements. It has not been downloaded or adopted.

The problem statement's one-collection-date split rule was not applied: these are synthetic per-post outcomes, not observations collected on one date. If a future licensed, approved source is collected once, the split origin must be 30 days before collection; report the snapshot date and only use earlier-post results published at least 7 days before each prediction date, as the problem statement requires. Do not infer this note as permission to collect data.

## Source and licence

- **Source.** A synthetic dataset generated by `src/data_gen.py`. YouNiverse was later reviewed as a candidate but not used because platform authorization could not be verified (see the data-use decision above). No real public dataset is included in this branch.
- **Licence.** Team-owned synthetic data, free to share and reproduce. It contains no real person's data, no real handles and no private information.
- **Deterministic.** Generated with seed `42`; rerunning `python src/data_gen.py` recreates the same files.

## Size and coverage

| Item | Value |
|---|---|
| Creators | 320 |
| Posts | 58,943 |
| Posts per creator | 65 to 311 |
| Dates covered | 2025-08-25 to 2026-12-20 (about 16 months) |
| Follower snapshot date | 2026-12-24 |
| Topics | 80 hashtag topics in 8 categories (skincare, beauty, outdoor, gaming, tech, fitness, cooking, routines) |
| Result measure | views (likes also stored; not used as a target) |
| Price bands | ₹5,000: 129 creators · ₹12,000: 93 · ₹40,000: 59 · ₹1,20,000: 28 · ₹3,00,000: 11 |
| Risk-labelled captions | `data/risk_labels.csv`: captions with planted medical-claim, violent/adult or extreme-dieting phrases (training signal for the content classifier) |

Files: `data/creators.csv` (creator_id, name, handle, followers, main_category), `data/posts.csv` (post_id, creator_id, date, caption, views, likes, topics), `data/topics.json`, `data/risk_labels.csv`, `data/dataset_meta.json`.

## What the generator simulates

- Topic popularity follows a persistent growth regime (autocorrelated weekly trend, occasional regime turn), so topic growth is forecastable from history and topic growth is partly predictable. Post volume by topic follows popularity.
- Each creator has a follower band, a long-run trajectory (rising, falling or flat), persistent short-run momentum (a good week tends to be followed by good weeks), a posting rate, a reach factor and per-post noise.
- Caption features (question, emoji, video/review/tutorial/unboxing/routine/giveaway words, length) change results, so the model can learn from text-derived signals.
- A small share of captions carry planted claim phrases for the avoid-content classifier.

## Known gaps

- Synthetic data: absolute accuracy and totals do not transfer to real campaigns.
- No audience ages, gender or demographics; brief audience details guide topics and wording only. The system never claims audience facts.
- One follower snapshot at the end; follower growth over time is not observed.
- No platform column, no paid-promotion label, no creator contact or private data.
- Caption vocabulary is template-based and topic mix follows creator interests; real creators drift across topics more freely.
- The planted claim phrases are cleaner than real claim language.

## Split (frozen)

- **Training:** posts up to 2026-09-03.
- **Tuning:** 2026-09-03 to 2026-10-29 (8 weeks).
- **Final test:** 2026-10-30 to 2026-12-20 (the last 8 weeks; follower snapshot 2026-12-24).
- **Trend Scout / spending-plan dates:** 2026-10-29, 2026-11-05, 2026-11-12, 2026-11-19, 2026-11-26.
- **Random seed:** 42.
- **Unseen creators (10%, 32):** C026, C029, C040, C057, C060, C073, C115, C127, C129, C139, C142, C144, C155, C157, C158, C173, C191, C203, C207, C218, C222, C225, C230, C239, C245, C253, C258, C260, C290, C293, C295, C315. They are left out of training and tuning rows.

## Causality rules followed

- A model row for a post uses only that creator's posts published before the post date.
- Topic momentum uses only training-creator posts from the 4 weeks and 4 weeks before the prediction date.
- Trend Scout and plan builds use only posts dated before the prediction date.
- Follower counts are used only for the rate card and the most-followed baseline; they are never a model input.
- A post counts for scoring only when the creator has at least 10 allowed earlier posts.
