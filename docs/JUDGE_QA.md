# Likely judge questions — answers from verified results

**Is this ready for the competition's real-data requirement?** No. The checked-in corpus is synthetic: 320 generated creators, 58,943 posts, about 16 months and five generated rate bands. The required licensed, real creator sample was not assembled.

**Why was YouNiverse not used after its license was verified?** Zenodo declares CC BY 4.0 and the dataset README/paper document the relevant fields. The paper also says metadata was crawled from YouTube. YouTube's current Terms of Service restrict automated access and use of Service content absent authorization; the paper and repository do not document written permission. The dataset publisher's CC BY license does not establish that platform permission. We did not download or use it. The exact-date cohort and required coverage remain unmeasured.

**What does the model evaluation show?** On the synthetic final test, later-post MAE is 0.3611 vs 0.4023 for the usual-result baseline (5,079 posts, 275 creators; bootstrap gain CI [0.0365, 0.0461]). For unseen creators, MAE is 0.3610 vs 0.4051 (596 posts, 32 creators; bootstrap gain CI [0.0288, 0.0578], resampling 31 creators). The calibrated 80% range covers 78.05% with width 1.090. These results do not demonstrate real-creator accuracy.

**Can you show an actual recorded agent disagreement?** Yes, as a generated synthetic plan output. The live example saved in `artifacts/results.json` is dated 2026-12-24: Intel expects C283 at 1.06× usual; the Auditor assigns trust 0.56 and flags two ≥3× spikes in 14 days; the planner keeps C283 because trust exceeds the 0.30 veto threshold and reduces value with a 0.80 trust multiplier.

**Did Trend Scout change plans?** No in the measured spending ablation. With and without Trend Scout, the selected creator/post sets are identical on all five backtest dates, and both totals are 27,361,885 simulated views. Its topic-hit score is 2.60 of 10 vs 2.00 for the momentum and random baselines, but this evaluation does not show spending-plan lift.

**Did the planner prove a spending lift?** No. The full plan's synthetic total is 27,361,885 vs 27,191,054 for the planner baseline, but the bootstrap interval for the difference is [-2,398, 4,607] and includes zero. There are only five simulated plan dates.

**Was the prompted LLM baseline run on 200 posts?** No. Neither `LLM_API_KEY` nor `OPENAI_API_KEY` was configured, so 0 posts were evaluated. LLM baseline cost and speed are unknown. The rules fallback costs ₹0 in API fees and is not a prompted LLM.

**How does browser state behave across restarts?** Plans, chat and approvals are stored per random HttpOnly browser cookie. Local use persists via SQLite. Vercel requires Upstash Redis REST configuration and fails closed if durable storage is missing. Nine local tests pass; no deployed Vercel/Upstash integration test was run.

**Does approval execute a campaign?** No. It records human approval in the prototype only; it does not spend money or contact a creator.

**How do I reproduce the reported measurements?** Run `python src/run_all.py`. It deterministically regenerates the synthetic data, trains and evaluates the model, and writes the artifacts. The command does not fetch YouNiverse.

**What is still needed from the project owner?** Written platform authorization or an applicable official data permission for the chosen YouNiverse use; an LLM API key if the 200-post baseline is required; and Upstash/Vercel configuration plus a live persistence verification for production.
