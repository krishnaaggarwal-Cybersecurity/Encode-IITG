# Likely judge questions — measured answers

**What data does this build use?** A filtered English-only YouNiverse sample: 320 creators and 52,878 posts dated 2006-06-10 through 2019-10-04, selected from one 2019-11-03 crawl date. It contains four populated follower-price bands. It is historical and not representative of current YouTube.

**What license and authorization apply?** The Zenodo dataset record declares CC BY 4.0. We do not have authorization from YouTube itself. That dataset license does not establish YouTube authorization or competition permission.

**Why use YouNiverse instead of other public data?** The screened TikTok 1M panel has daily engagement and follower fields, but its card declares CC BY-NC 4.0 and it covers about nine months; the 200K release is shorter. The reviewed YouTube trending dataset is trending-only, lacks displayed creator/follower fields, and had no visible license on its card. Neither was imported; see `DATA_NOTE.md`.

**What are the one-snapshot and split rules?** The sample uses only crawl date 2019-11-03, with the 30-day cutoff at 2019-10-04 and a seven-day observation lag. Training ends 2019-06-14, tuning is 2019-06-15–2019-08-09, and final test is 2019-08-10–2019-10-04. Thirty-two creators are held out. Final-test data was not used for tuning.

**What does the model show?** On seen creators, MAE was 0.8442 vs 0.8862 for the usual-result baseline (1,417 posts / 231 creators; gain 95% CI [0.0153, 0.0765]). On held-out creators it was 0.8034 vs 0.8270 (175 posts / 32 creators; gain CI [-0.0247, 0.0674], including zero). Seen-creator 80% interval coverage was 81.86%, with mean width 2.791 vs 3.640 baseline.

**Does performance vary by price tier?** Yes. Seen-creator interval coverage was 87.1% for 10k–49,999 followers, 74.8% for 50k–249,999, 83.1% for 250k–999,999, and 83.2% for 1m+. The 50k–249,999 band undercovers the nominal 80%. Held-out per-band counts are too small for strong conclusions.

**Did Trend Scout help the plans? Why did it not change selections?** Not in this five-date ablation: removing Trend Scout changed zero creator/post selections. Its multipliers were non-neutral (0.80 to 1.14 across candidate pools), but did not change the discrete selection under the evaluated budget and constraints; the test does not identify a stronger causal explanation. Trend Scout hit 1.00 top-10 topics vs 1.80 momentum and 2.10 random expectation. The full plan also produced fewer observed views (2,694,240) than planner and most-followed baselines (4,045,952 each). No spending-lift claim is supported.

**What did the Auditor test establish?** Across 20 draws of 50 creators, 10 altered per draw (3 spike, 3 deletion, 4 topic swaps), it caught 3.95/10 altered histories on average vs 2.20 for the largest-jump heuristic; 3/20 draws caught six or more. This is controlled injected corruption, not labeled real-world audit accuracy.

**What happened in the altered-plan test?** Only 5–10 creators were eligible per date, so 9 were altered across five dates. Selected altered creators were scored at zero views while their costs remained spent. The Auditor variant scored 783,563 views and spent ₹120,000 on selected altered posts; without Auditor it scored 1,050,891 views and spent ₹240,000. This is a limited artificial scenario.

**Can you show a real agent disagreement?** Yes. `artifacts/results.json` → `spending.live_example` records a 2019-10-04 conflict for C0015: Intel expected 11,805 views/post (1.10x usual); Auditor trust was 0.50 due to four sudden-jump posts in 14 days. The planner kept the creator but reduced value with trust 0.78 and trend 1.01 multipliers.

**Are content-risk labels available?** No. YouNiverse has no content-risk labels. The classifier is unavailable, no labels were inferred, and missing labels are not treated as safe.

**Was the prompted LLM baseline run on 200 posts?** No. No LLM API key was configured, so 0/200 posts were evaluated; cost and latency are unknown. The deterministic rules layer is not an LLM result.

**Is approval an actual campaign commitment?** No. It records a human decision in the prototype only; it spends no money and contacts no creator.

**How do I reproduce the benchmark?** Run `python src/run_all.py` to train and evaluate using `data_real/`, then `python -m unittest discover -s tests -v`. The separate synthetic corpus under `data/` is not used for these results.

**What remains before production or submission?** Obtain any required YouTube/platform and competition authorization; no authorization from YouTube itself is held. An LLM key is needed to run the optional 200-post baseline. Vercel/Upstash must be configured and deployed persistence and visitor isolation must be checked.
