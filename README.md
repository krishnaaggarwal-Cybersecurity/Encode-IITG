# Spend It Right — creator spending planner

> **Competition status: real-data prototype evaluated.** The YouNiverse publisher licenses this dataset under CC BY 4.0. We do not have authorization from YouTube itself; the dataset license does not grant platform authorization. Results are historical sample backtests, not current creator forecasts or causal campaign evidence. See [DATA_NOTE.md](DATA_NOTE.md).

An AI system that takes a campaign brief and a fixed budget, and returns a creator spending plan a brand manager can question, trust and approve. Three agents (Trend Scout, Influencer Intel, Campaign Auditor) answer different questions, a planner settles their disagreements and splits the budget, and a language layer reads the brief and answers follow-up questions.

Run it: `python src/app.py` → open http://127.0.0.1:8765

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate   # any Python 3.10+
pip install -r requirements.txt                      # numpy only
python src/run_all.py        # data_real/ -> models and evaluation artifacts
python src/app.py            # web prototype on http://127.0.0.1:8765
python -m unittest discover -s tests -v
```

`python src/run_all.py` uses `data_real/` when present, trains and evaluates the sample, and writes model/split/evaluation artifacts. The separate generated corpus under `data/` is available only when explicitly selected with `SIR_DATA_SOURCE=synthetic`; it is not mixed into current results. To run only the app, `artifacts/` is already populated.

The supplementary model-setting sensitivity check uses tuning data only: `python tools/compare_tuning_models.py`.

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
| **Campaign Auditor** | Can we trust this creator's numbers, and do they fit the brief? | Anomaly score from three signals: spike (posts at ≥3× the previous median inside 14 days), hole (largest gap vs history span), topic break (cosine shift between last 5 posts and earlier history). Trust = 1 − (0.50·spike + 0.32·gap + 0.42·shift); planner veto below 0.30. Content classifier can run only when risk labels exist; YouNiverse supplies none, so content-risk assessment is unavailable and missing labels are not treated as safe. | `src/features.py` (`auditor_report`, `ContentClassifier`) |
| **Planner** | Who gets how many posts and rupees? | Value per post = (0.65·base + 0.35·low) × trust multiplier (0.55–1.00) × trend multiplier (0.80–1.25 vs the pool median forecast). Greedy value-per-rupee selection + local search (add / move / 2-for-1 / 1-for-2) under: ≥4 creators, ≤2 mega creators (10,00,000+), ≤3 posts per creator, ≤35% of budget per creator, total ≤ budget. Uncertainty matters: equal expected results with different risk get different value. | `src/planner.py` |

## How disagreements are settled (recorded in each plan)

- **Campaign Auditor veto** below trust 0.30 overrides a positive trend or Intel signal; the creator is rejected and the conflict is shown.
- Above 0.30, **trust multiplier** `0.55 + 0.45·trust` cuts value for doubted creators; a positive **trend multiplier** raises value for topics forecast to grow faster than the pool median.
- Conflicts are recorded when: Trend Scout or Influencer Intel favours a creator the auditor doubts (trust < 0.65); Intel favours a creator Trend Scout doubts; or Trend Scout favours a creator whose own expected result is below usual. Each record lists all three agents' views and the rule applied.
- Ablations in *Test results* show the plan with each agent removed, plus the planner baseline. `artifacts/results.json` preserves selected creator/post sets and full disagreement records, including agent evidence and the planner's resolution.

## Language layer and cost

- Default: a **rules-based language layer** (`src/llm.py`) reads the brief, detects budget changes, answers questions and composes replies. API cost: **₹0**; the app reports elapsed time per plan.
- Optional LLM: set `LLM_API_KEY` (or `OPENAI_API_KEY`), `LLM_MODEL`, optional `LLM_BASE_URL` (any OpenAI-compatible chat completions API, e.g. OpenAI or BytePlus ModelArk). Then a language model reads the brief and rephrases answers from planner facts only, and the app reports tokens and rupee cost for each plan. See `.env.example`.
- The prompted-language-model baseline evaluated **0/200** final-test posts because no API key was set. Its cost and latency are unknown. The rules fallback is not that baseline.

## Data source, license and limits

The active data is a filtered [YouNiverse dataset](https://doi.org/10.5281/zenodo.4650046) by Manoel Horta Ribeiro and Robert West, published under **CC BY 4.0**. The sample uses the English-only `df_channels_en.tsv.gz` and `yt_metadata_en.jsonl.gz` archives. Their actual source field names, checksums, attribution, filtering and coverage are recorded in [`DATA_NOTE.md`](DATA_NOTE.md).

The sample uses one video crawl date, 2019-11-03, inside the 2019-10-29–2019-11-23 window. After the 30-day cutoff, it contains 320 channels and 52,878 posts dated through 2019-10-04, at least 43 posts per channel, and four populated follower-price bands. `data_real/` contains the prepared sample, not the original compressed archives.

We do not have authorization from YouTube itself. CC BY 4.0 is the dataset publisher's license and does not establish YouTube authorization or permission from competition organizers. The source is historical and English-only; do not imply current performance, demographics, or causal lift. The synthetic corpus in `data/` remains separate and is not used for current artifacts.

Other public datasets were screened but not mixed into the benchmark: the TikTok longitudinal release is CC BY-NC 4.0 and covers less than 12 months, while a YouTube trending series lacks displayed creator/follower fields and had no visible license on its card. Details and links are in [`DATA_NOTE.md`](DATA_NOTE.md). The current YouNiverse sample is free to download under CC BY 4.0 with attribution, but that license is not YouTube authorization.

## Real-data test results (frozen final window)

The split is training through 2019-06-14, tuning 2019-06-15–2019-08-09, and final test 2019-08-10–2019-10-04. Thirty-two creators are held out from training/tuning; the seven-day observation lag is applied. Model and trend choices use tuning data, never the final test.

| Test | Result | Interpretation |
|---|---|---|
| Seen creators, 1,417 posts / 231 creators | MAE 0.8442 vs 0.8862 usual-result baseline; gain 95% creator-bootstrap CI [0.0153, 0.0765] | Improvement on this final sample |
| Held-out creators, 175 posts / 32 creators | MAE 0.8034 vs 0.8270 baseline; gain CI [-0.0247, 0.0674] | Interval includes zero |
| Held-out, latest three prior posts | MAE 0.8343 vs 0.8270 baseline; 72% range coverage | Report-only; limited-history feature uses latest three, target stays on official latest-10 usual |
| Trained-creator 80% interval | 81.86% coverage; width 2.791 vs baseline width 3.640 | Coverage in this test window |
| Trend Scout top-10 hits | 1.00 vs momentum 1.80 and random expectation 2.10 | Underperforms both on final dates |
| Plan views across five dates | Full: 2,694,240; planner baseline: 4,045,952; most-followed: 4,045,952 | Full plan underperforms the baselines |
| Auditor injected-history stress test | 3.95 / 10 altered histories caught vs 2.20 baseline; 3 / 20 draws caught 6+ | Controlled corruption test only, not labeled real-world audit accuracy |
| Altered-plan zero-payout test | 783,563 views with Auditor vs 1,050,891 without; ₹1,20,000 vs ₹2,40,000 spent on selected altered posts | Nine alterations across five dates because only 5–10 creators were eligible per date |

Final-test diagnostics are also split by follower/rate band; they were not used for model selection. Among seen creators, 50k–249,999 coverage is **74.8%**, below the nominal 80% interval target (70 creators, 511 posts). This is a material calibration weakness. Held-out band slices have very small samples; details and counts are in [`docs/REPORT.md`](docs/REPORT.md).

Removing Trend Scout and Influencer Intel changed no selected creator/post sets across the five dates; removing the Auditor changed selections on all five. Trend multipliers were non-neutral (0.80–1.14 across the candidate pools), but did not change the discrete selected sets under these budgets and constraints. That is the measured outcome, not proof that Trend Scout can never matter. A recorded disagreement and its resolution are saved under `artifacts/results.json` → `spending.live_example`: for example, on 2019-10-04 Intel expected 11,805 views/post (1.10× usual), while the Auditor assigned trust 0.50 due to four sudden-jump posts; the planner kept the creator but reduced value with a 0.78 trust multiplier. The full planner underperformed the planner and most-followed baselines by observed views; this evaluation does not support a spending-lift claim.

## Reproduce and project layout

```bash
python src/run_all.py     # uses data_real/ -> train.py -> evaluate.py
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
  data/            separate generated synthetic dataset and risk-label fixture
  data_real/       filtered YouNiverse sample used by current artifacts
  artifacts/       split.json, model.pkl, plan_inputs.json, results.json, train_metrics.json
  web/             index.html, styles.css, app.js (no build step)
  requirements.txt numpy dependency
  vercel.json      Python function bundle and frontend/API routing
  DATA_NOTE.md     source fields, license, authorization status, sample, split and results
```

## Declared tools, libraries and models

- Python 3.10+, numpy (all models and the server use the standard library otherwise); browser client is vanilla HTML/CSS/JavaScript.
- Session persistence: SQLite locally; Upstash Redis REST API on Vercel (deployment configuration required).
- No pre-trained model is used for the numeric predictions; Influencer Intel is trained from scratch in this repository.
- Optional language model for reading/phrasing: whatever the user configures through `LLM_API_KEY` / `LLM_MODEL` (none configured by default; the rules layer runs).
- Dataset: prepared YouNiverse sample under `data_real/`; separate synthetic generator is `src/data_gen.py`.
- AI coding tools: Freebuff (original prototype, as documented) and GitHub Copilot App (this readiness work).
- PDF output: Python Markdown plus Microsoft Edge headless print-to-PDF; install `requirements-report.txt`, then run `python tools/build_report_pdf.py`.
- Validation and submission tools: Python `unittest` and `py_compile`, Node.js syntax checking, Poppler `pdftotext` for PDF inspection, Git/GitHub CLI, and Microsoft Edge for PDF rendering. No LLM API was called in this run.

## Submission notes

- Reproduction command: `python src/run_all.py` (uses `data_real/`, then trains and evaluates).
- Evidence report and PDF, two-minute demo script and judge Q&A: `docs/REPORT.md`, `docs/REPORT.pdf`, `docs/DEMO_SCRIPT.md`, `docs/JUDGE_QA.md`.

## Limits stated plainly

- Past posts suggest what may work; they do not prove what will. The plan is a recommendation for a person to approve.
- The source is filtered, historical, and English-only; scores do not establish current performance, YouTube authorization, demographics, or causal lift.
- Audience details guide topic choice and wording only; the data has no audience demographics.
- The LLM baseline evaluated 0/200 posts because no key was set.
- Trend Scout reached 1.00 top-10 hits versus 1.80 for momentum and 2.10 random expectation on the final dates.
