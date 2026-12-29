# Likely judge questions — evidence-backed answers

**Is this ready for the competition data requirement?** No. The checked-in corpus is synthetic: 320 simulated creators, 58,943 posts and five simulated rate bands. It is not publicly collected creator data. YouTube API terms block the planned cross-creator historical use absent explicit approval; no YouTube data was collected for this work.

**Why not use UCI Facebook Metrics instead?** It is CC BY 4.0 and useful for limited testing, but it contains 500 posts from one page in 2014. It cannot provide 300 creators, 40 posts each, 12 months or three price bands. It has not been adopted as a replacement.

**What does the existing model test show?** The saved synthetic evaluation reports MAE 0.3611 vs 0.4023 on later posts and 0.3610 vs 0.4051 on unseen creators. The saved creator-bootstrap intervals are above zero, and later-post range coverage is 78.0% with width 1.090 vs 1.193 for the baseline. These are not real-creator results and were not rerun during this update.

**Did Trend Scout improve the spending plan?** No in the saved ablation: removing it leaves the five-date total unchanged at 27,361,885. Its forecast changes candidate values, but did not change their order enough to alter the selected plans. It scores 2.60/10 on topic hits vs 2.00 for momentum and random, so its value is limited to this synthetic task and its explanations.

**Did the agents prove a spending lift?** No. The full plan's saved total is higher than the planner baseline, but the bootstrap interval for that difference is [-2,398, 4,607], which includes zero. The test has only five simulated plan dates. The auditor stress test reports 21,490,237 vs 19,722,132 under synthetic alteration, but that is not evidence about real campaigns.

**Can you show a real agent disagreement?** The planner records agent views and a resolution when a disagreement occurs, and the UI displays it. The saved artifacts do not preserve a specific example. I will not invent one; a populated live plan must be captured and checked before claiming this requirement is met.

**Was the prompted LLM baseline run on 200 posts?** No. The saved result says it was skipped because no LLM API key was set. The rules fallback is not a prompted model. Existing rules-mode API cost is ₹0; saved planner timing is 288 ms mean and 535 ms maximum. No LLM-baseline speed or cost is available.

**How does state survive Vercel restarts?** The app stores each browser's plan, chat and approval under a random HttpOnly cookie. Local runs use SQLite. Vercel requires an Upstash Redis REST URL and token; without them, state-changing requests return 503 instead of sharing in-memory state. The repository does not contain production credentials, so a deployed Vercel persistence test is still outstanding.

**Does approval execute a campaign?** No. It records a timestamp and plan totals only. It spends no money and contacts no creator.
