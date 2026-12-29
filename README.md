# Spend It Right — creator spending planner

> **Competition status: incomplete.** The checked-in dataset and saved scores are synthetic, not publicly collected creator data. On 2026-12-29, the intended YouTube API collection/use was checked against YouTube's current policies and found incompatible absent explicit compliance approval. No YouTube data was collected in this work. Do not present the synthetic results as evidence on real creators.

An AI system that takes a campaign brief and a fixed budget, and returns a creator spending plan a brand manager can question, trust and approve. Three agents (Trend Scout, Influencer Intel, Campaign Auditor) answer different questions, a planner settles their disagreements and splits the budget, and a language layer reads the brief and answers follow-up questions.

Run it: `python src/app.py` → open http://127.0.0.1:8765

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate   # any Python 3.10+
pip install -r requirements.txt                      # numpy only
python src/run_all.py        # synthetic data -> models -> tests -> artifacts (~5 min on the verified run)
python src/app.py            # web prototype on http://127.0.0.1:8765
python -m unittest discover -s tests -v
```

`python src/run_all.py` is the one command that reproduces the checked-in **synthetic** benchmark (writes `artifacts/results.json`, including plan ablations and recorded disagreements). The verified run took about five minutes on this machine; time varies by host. To run only the app, `artifacts/` is already populated.

## Deploy to Vercel

Import this repository in Vercel with the repository root (`./`) as the project root and the **Other** framework preset. No build command is needed: Vercel installs `requirements.txt` and serves `api/index.py`. The checked-in `vercel.json` routes the frontend and API through that function, and includes the app's data and artifacts in its bundle. After deployment, `/api/health` should return `{"ok":true,...}`.

**Persistent visitor state is required on Vercel.** Create an Upstash Redis database (for example through the Vercel marketplace integration) and set `KV_REST_API_URL` and `KV_REST_API_TOKEN` for the deployment. `UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN` are also accepted. Do not commit these values. Without durable storage, `/api/health` returns 503 and plan/chat/approval writes fail closed rather than sharing ephemeral process state. Locally, sessions use the ignored `data/sessions.sqlite3` file. Plans expire after 30 days; the browser identifier is a random, HttpOnly, SameSite cookie (Secure on HTTPS). There is no account login: state is isolated per browser cookie, not synchronized across a visitor's devices.

## What the app does

1. **Read the brief** — plain language box. You can pick one of the three sample briefs (sunscreen, gaming headset, high-protein snack) or write your own. The parsed goal, audience, topics and avoid rules are shown as chips.
2. **Build the spending plan** — creators to back, posts and rupees for each, expected views with an 80% low–high range, reasons and evidence, strongest rejected candidates and why, agent disagreements and how they were settled, and what new information would change the plan.
3. **Approve** — the plan is a recommendation; the button records a human approval and spends nothing.
4. **Ask the manager desk** — plain-language questions and changes:
   - `Why not <a creator shown in Strongest rejected>?` — uses the rejected list, the fit rule and the planner numbers.
   - `Cut the budget to ₹6,00,000` / `raise budget by 20%` / `double the budget` — re-runs the planner and says who was added or dropped; approval resets.
   - `Remove C002` / `drop <name>` — excludes that creator and rebuilds.
   - `Where do the agents disagree?`, `What would change the plan?`, risk/range questions and general summaries.
5. **Tabs** — *Test results* shows every test-rule score and baseline; *Data & method* shows the data note, split, features, rules, limits and reproduce steps.

Every figure shown or spoken comes from the trained models, the data or the planner. The language layer never invents a number.

## The three agents

| Agent | Question | Method | Where |
|---|---|---|---|
| **Trend Scout** | Which topics will grow over the next 4 weeks? | Weekly topic post counts → recency-weighted, damped log-linear trend on recent weeks, projected 4 weeks; growth = (next 4 weeks + 5) / (last 4 weeks + 5). Method picked on the tuning-period backtest from 9 candidates. | `src/features.py` (`TrendScout`) |
| **Influencer Intel** | How will this creator's next posts do vs their usual posts? | **Trained in this project**: gradient-boosted decision trees in numpy (`src/model.py`). Target `log((views+1)/(usual+1))`. L1/median model for the point forecast, quantile models at 10% and 90%, conformal 80% range calibrated on tuning. 26 features from earlier posts (usual level, recency ratios, slopes, volatility, gaps, cadence, own-topic lift, topic momentum, caption features, fit) — no follower count. Works for unseen creators from their own earlier posts. | `src/model.py`, `src/features.py` |
| **Campaign Auditor** | Can we trust this creator's numbers, and do they fit the brief? | Anomaly score from three signals: spike (posts at ≥3× the previous median inside 14 days), hole (largest gap vs history span), topic break (cosine shift between last 5 posts and earlier history). Trust = 1 − (0.50·spike + 0.32·gap + 0.42·shift); planner veto below 0.30. Content classifier: multinomial naive Bayes on caption words/bigrams (trained on training-period risk labels) flags avoided content; fit rule frozen: ≥3 posts in the last 28 days, ≥50% topic fit, ≤10% avoided content. | `src/features.py` (`auditor_report`, `ContentClassifier`) |
| **Planner** | Who gets how many posts and rupees? | Value per post = (0.65·base + 0.35·low) × trust multiplier (0.55–1.00) × trend multiplier (0.80–1.25 vs the pool median forecast). Greedy value-per-rupee selection + local search (add / move / 2-for-1 / 1-for-2) under: ≥4 creators, ≤2 mega creators (10,00,000+), ≤3 posts per creator, ≤35% of budget per creator, total ≤ budget. Uncertainty matters: equal expected results with different risk get different value. | `src/planner.py` |

## How disagreements are settled (recorded in each plan)

- **Campaign Auditor veto** below trust 0.30 overrides a positive trend or Intel signal; the creator is rejected and the conflict is shown.
- Above 0.30, **trust multiplier** `0.55 + 0.45·trust` cuts value for doubted creators; a positive **trend multiplier** raises value for topics forecast to grow faster than the pool median.
- Conflicts are recorded when: Trend Scout or Influencer Intel favours a creator the auditor doubts (trust < 0.65); Intel favours a creator Trend Scout doubts; or Trend Scout favours a creator whose own expected result is below usual. Each record lists all three agents' views and the rule applied.
- Ablations in *Test results* show the plan with each agent removed, plus the planner baseline. `artifacts/results.json` preserves selected creator/post sets and full disagreement records, including agent evidence and the planner's resolution.

## Language layer and cost

- Default: a **rules-based language layer** (`src/llm.py`) reads the brief, detects budget changes, answers questions and composes replies. API cost: **₹0**; the app reports elapsed time per plan.
- Optional LLM: set `LLM_API_KEY` (or `OPENAI_API_KEY`), `LLM_MODEL`, optional `LLM_BASE_URL` (any OpenAI-compatible chat completions API, e.g. OpenAI or BytePlus ModelArk). Then a language model reads the brief and rephrases answers from planner facts only, and the app reports tokens and rupee cost for each plan. See `.env.example`.
- The current checked-in benchmark has **not** run the required prompted-language-model baseline on 200 final-test posts. The rules fallback is not that baseline. Do not claim otherwise.

## Data-use blocker

The official [YouTube API Developer Policies](https://developers.google.com/youtube/terms/developer-policies#e.-handling-youtube-data-and-content) restrict cross-owner aggregation, non-authorized API-data retention, and additional derived metrics/storage. The policy guide says some uses require an audited developer and explicit approval. No such approval is documented here, so `src/fetch_youtube.py` was not run.

The requested [YouNiverse dataset](https://doi.org/10.5281/zenodo.4650046) declares CC BY 4.0, and its README and [paper](https://arxiv.org/abs/2012.10378) document channel, video and time-series fields. The paper says its video metadata was crawled from YouTube from 2019-10-29 through 2019-11-23. YouTube's [Terms of Service](https://www.youtube.com/t/terms) prohibit automated service access except public search engines following `robots.txt` or access with prior written permission, and restrict use of Service content to authorized uses or prior written permission. The paper does not document such permission, and this repository has no evidence of it. The dataset publisher's CC BY license does not independently establish platform authorization. We therefore did not download, filter, retain or train on YouNiverse. Exact-date cohort counts and required 300-channel/40-post/12-month/three-band coverage were not measured. The paper and README also report different ChannelCrawler collection dates. See [`DATA_NOTE.md`](DATA_NOTE.md) for the fields and source discrepancy.

The [UCI Facebook Metrics dataset](https://archive.ics.uci.edu/dataset/368/facebook+metrics) is documented only as a limited alternative; it has not been downloaded or adopted because it fails the creator, post-count, time-span and price-band requirements. No substitute dataset was silently selected.

## Synthetic test results (final test, last 8 weeks; rerun 2026-12-29)

These are reproducible results on repository-generated data, **not real creator evidence**. The report explains the split, limits and saved example disagreement.

| Rule | Result | Baseline | Verdict |
|---|---|---|---|
| Influencer Intel — error on later posts (MAE, log target) | **0.3611** | usual result 0.4023 | clear win: 95% bootstrap CI of gain [+0.0365, +0.0461] (275 creators) |
| Influencer Intel — unseen creators (full earlier history) | **0.3610** | usual result 0.4051 | clear win: CI [+0.0288, +0.0578] (31 creators with posts) |
| Influencer Intel — unseen creators, only latest 3 earlier posts (reported) | **0.3880** | 0.4051 | report only |
| 80% ranges | **78.0%** inside, width **1.090** | width 1.193 (covers 76.4%) | inside 75–85% and narrower |
| Prompted LLM baseline (200 posts) | not run | — | skipped: no LLM key was set; the rules layer is not a prompted language model. Run `evaluate.py` with `LLM_API_KEY` to fill this row. |
| Trend Scout — average hits in top 10 (of 10) | **2.60** | last-month growers 2.00; random 2.00 | beats both baselines |
| Campaign Auditor — altered creators caught (avg of 10) | **8.30** | largest-jump baseline 5.15 | beats baseline; 6+ caught in 20/20 draws (by type: spike 9.17, delete 6.17, swap 9.25) |
| Spending plan — total simulated views, 5 plan dates | **2,73,61,885** | planner baseline 2,71,91,054; most-followed 2,07,19,335 | point estimate higher; planner-baseline bootstrap CI includes zero |
| Campaign Auditor stress test (20% of eligible creators altered before each plan date) | **2,14,90,237** scored | without auditor: 1,97,22,132 | higher in this synthetic test; altered creators are assigned zero views by the test |

Ablation totals (5 dates, simulated actual views): full 2,73,61,885 · Trend Scout removed 2,73,61,885 · Intel removed 2,71,67,063 · Auditor removed 2,68,38,978 · planner baseline 2,71,91,054 · most-followed 2,07,19,335. The selected creator/post sets are identical with and without Trend Scout on all five dates.

**What the ablation says, plainly.** Campaign Auditor changes the selected plan on two backtest dates and earns more in the synthetic altered-history test. Influencer Intel changes the selected set on two dates. Trend Scout does not change any selected creator/post set across the five backtest dates; summed simulated views are unchanged. Its forecasts still appear in explanations, but this evaluation does not demonstrate a spending-plan benefit. The spending-plan bootstrap interval against the planner baseline includes zero, so the point total is not evidence of a reliable lift.

One recorded rules-mode live-plan disagreement is saved at `artifacts/results.json` → `spending.live_example.disagreements[0]`: for the synthetic Sunscreen plan dated 2026-12-24, Intel expects C283 (Kabir Patel) to perform at 1.06× usual, while the Auditor assigns trust 0.56 and flags two ≥3× spikes within 14 days. The plan keeps the creator because trust is above the 0.30 veto threshold, but cuts value by a 0.80 trust multiplier. This demonstrates recorded conflict handling only on synthetic data.

## Reproduce and project layout

```bash
python src/run_all.py     # data_gen.py -> train.py -> evaluate.py (~5 min on the verified run)
python src/app.py         # web app (default http://127.0.0.1:8765; set SIR_PORT to change)
```

```
.
  api/
    index.py      Vercel Python entry point
  src/
    config.py      constants, rate card, dates, limits
    data_gen.py    deterministic synthetic dataset generator (seed 42)
    features.py    loading, causal features, Trend Scout, ContentClassifier, auditor
    model.py       histogram gradient-boosted trees (L2 / quantile) in numpy
    train.py       split freeze, model training + calibration, trend method backtest, plan inputs
    planner.py     fit rule, scoring, disagreement settlement, greedy + local search
    evaluate.py    all test rules, baselines, bootstrap, ablations, stress test
    llm.py         rules-based language layer + optional OpenAI-compatible LLM
    app.py         HTTP server + API (/api/meta, /api/plan, /api/chat, /api/approve)
    run_all.py     one command to reproduce main results
  data/            generated dataset + data note inputs
  artifacts/       split.json, model.pkl, plan_inputs.json, results.json, train_metrics.json
  web/             index.html, styles.css, app.js (no build step)
  requirements.txt numpy dependency
  vercel.json      Python function bundle and frontend/API routing
  DATA_NOTE.md     sources, licence, dates, gaps, split dates, seed, unseen creators
```

## Declared tools, libraries and models

- Python 3.10+, numpy (all models and the server use the standard library otherwise); browser client is vanilla HTML/CSS/JavaScript.
- Session persistence: SQLite locally; Upstash Redis REST API on Vercel (deployment configuration required).
- No pre-trained model is used for the numeric predictions; Influencer Intel is trained from scratch in this repository.
- Optional language model for reading/phrasing: whatever the user configures through `LLM_API_KEY` / `LLM_MODEL` (none configured by default; the rules layer runs).
- Dataset: synthetic, generated by `src/data_gen.py` (see `DATA_NOTE.md`).
- AI coding tools: Freebuff (original prototype, as documented) and GitHub Copilot App (this readiness work).
- PDF output: Python Markdown plus Microsoft Edge headless print-to-PDF; install `requirements-report.txt`, then run `python tools/build_report_pdf.py`.
- Validation and submission tools: Python `unittest` and `py_compile`, Node.js syntax checking, Poppler `pdftotext` for PDF inspection, Git/GitHub CLI, and Microsoft Edge for PDF rendering. No LLM API was called in the verified run.

## Submission notes

- Reproduction command: `python src/run_all.py` (rebuilds the synthetic dataset, models and saved evaluations; rerun on 2026-12-29).
- Evidence report and PDF, two-minute demo script and judge Q&A: `docs/REPORT.md`, `docs/REPORT.pdf`, `docs/DEMO_SCRIPT.md`, `docs/JUDGE_QA.md`. They state the real-data and LLM gaps; the report is not a final real-creator evaluation.

## Limits stated plainly

- Past posts suggest what may work; they do not prove what will. The plan is a recommendation for a person to approve.
- The dataset is synthetic, so scores show the method beats the baselines on this dataset, not on live campaigns.
- Audience details guide topic choice and wording only; the data has no audience demographics.
- The LLM baseline row stays "skipped" until an LLM key is set.
- Trend Scout's forecasts are noisy by design (weekly counts with a persistent trend); its average top-10 hit is 2.6 of 10, better than both baselines but far from perfect.
