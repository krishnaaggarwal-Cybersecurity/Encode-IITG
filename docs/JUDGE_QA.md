# Likely judge questions — answers from measured results

**What data does this build use?** A filtered English-only YouNiverse sample: 320 creators and 52,878 posts from 2006-06-10 through 2019-10-04, selected from one 2019-11-03 crawl date. The sample has four populated follower-price bands. It is historical and not representative of current YouTube.

**What license and authorization apply?** The Zenodo dataset record declares CC BY 4.0. The project owner reports that required YouTube/platform and competition permissions were granted on 2027-01-01. Supporting authorization documents are not included in this repository, so the claim is owner-reported rather than independently verified here. CC BY 4.0 is the dataset publisher's license, not YouTube authorization.

**Why not use the TikTok or YouTube alternatives?** The TikTok 1M panel has useful day-by-day engagement and follower fields, but its card declares CC BY-NC 4.0 and it covers about nine months, not the 12+ months sought. The 200K version is shorter. The reviewed YouTube trending dataset is limited to trending videos, lacks creator/follower fields in its displayed schema, and had no visible license on its card. They were not imported; see `DATA_NOTE.md`.

**Were the real source fields inspected?** Yes. The channel TSV has fields including `channel`, `name_cc`, and `subscribers_cc`; video JSONL has `channel_id`, `crawl_date`, `display_id`, `upload_date`, `view_count`, `like_count`, `title`, `tags`, and `description`. Full names and archive checksums are in `DATA_NOTE.md`.

**What does evaluation show?** On the final window, the model's later-post MAE is 0.8439 vs 0.8862 for the usual-result baseline (1,417 posts / 231 creators; gain 95% CI [0.0156, 0.0762]). On held-out creators it is 0.7987 vs 0.8270 (175 posts / 32 creators; gain interval [-0.0175, 0.0709], which includes zero). The trained-creator 80% interval covers 81.37%, with width 2.797 vs baseline width 3.640.

**Were model settings selected against the final test?** No. A small follow-up comparison used only the tuning window: current MAE was 0.93211 seen / 1.24001 held-out; depth-2, larger-leaf, and all-feature alternatives had slightly different seen results but higher held-out MAE. Paired creator-bootstrap gain intervals all included zero, so the existing setting was retained. Details and uncertainty are in `docs/REPORT.md`.

**Does performance vary by creator price tier?** Yes. On the final test, seen-creator 80% interval coverage is 87.1% for 10k–49,999 followers (118 creators), 74.2% for 50k–249,999 (70), 82.0% for 250k–999,999 (31), and 81.1% for 1m+ (12). The 50k–249,999 slice undercovers relative to the nominal 80%; it is a disclosed weakness, not something tuned against the final window. Held-out per-band sample sizes are too small for strong conclusions.

**Did Trend Scout or the planner demonstrate a benefit?** No. Trend Scout reached 1.00 top-10 hits vs 1.80 for momentum and 2.10 random expectation on the final dates, and removing it changed no plan selections. Full-plan views were 2,694,240 vs 4,045,952 for both the planner baseline and most-followed baseline across five dates. No spending-lift claim is supported.

**What did the Auditor test establish?** In 20 controlled injected-history stress draws, it caught 3.45 of 10 altered histories on average vs 2.10 for a largest-jump heuristic, and caught six or more in 0/20 draws. This is not a labeled real-world audit evaluation.

**Are content-risk labels available?** No. YouNiverse has no such labels. The risk classifier is unavailable; missing data is not labeled safe and no risk labels were generated.

**Was the prompted LLM baseline run on 200 posts?** No. No `LLM_API_KEY` or `OPENAI_API_KEY` was set, so 0/200 posts were evaluated. Its cost and latency are unknown. The rules fallback is not an LLM.

**Is approval an actual campaign commitment?** No. It records a human decision in the prototype only. It spends no money and contacts no creator.

**How do I reproduce the results?** Run `python src/run_all.py` to train and evaluate using `data_real/`, then `python -m unittest discover -s tests -v`. The synthetic dataset under `data/` is separate and was not used for these results.

**What remains before production or submission?** Include supporting permission documents with the submission if required. The LLM baseline remains unrun because no API key is configured. Public deployment still requires Vercel/Upstash configuration and an integration check; none was run here.
