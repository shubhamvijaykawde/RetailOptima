# RetailOptima — Project Brief for Claude Code

Retail demand forecasting, causal price elasticity and promotion optimization on the
M5 (Walmart) dataset. Portfolio project for a data engineering / data science job search.
Owner: Shubham Vijay Kawde.

---

## 0. Hard rules (read first, never break)

1. **No git or GitHub writes.** The owner does all committing, pushing, branching and
   anything on GitHub. Never run `git add`, `commit`, `push`, `pull`, `fetch`, `merge`,
   `rebase`, `reset`, `checkout`, `switch`, `restore`, `stash`, `branch`, `tag`, `remote`,
   `init`, `rm`, `mv`, `clean`, `config`, or any `gh` command, in any form (including
   `git -C ...` or wrapped in `sh -c` / PowerShell). Read-only `git status`, `git diff`
   and `git log` are fine. `.claude/settings.json` also blocks these.
2. At the end of each phase, **suggest** a commit message for the owner to use. Plain
   conventional-commit style. **Never** add `Co-Authored-By`, "Generated with Claude" or
   any other attribution line.
3. **No credentials.** Never read, create or edit `kaggle.json`, `.env` files or tokens.
   The owner downloads the data manually.
4. **One phase at a time.** Start each phase in plan mode, show the plan, wait for
   approval, build, run the tests, then stop with a short summary: what was built,
   key numbers, open issues, suggested commit message.
5. **Never invent results.** Every number in the README, reports or app must come from
   an actual run (MLflow run id or a file under `reports/`).
6. No `pre-commit install` (it writes git hooks) and no `dvc push` to any cloud remote.

## 1. Environment

- Machine: Lenovo LOQ, Ryzen 7 7435HS, 16 GB RAM, RTX 4060 (GPU not needed here),
  Windows 11 host. The project runs in **WSL2 Ubuntu**; shell is **bash**. Project path:
  `~/projects/RetailOptima` (Linux filesystem, not `/mnt/c`, for I/O speed). It moved off
  native Windows because Smart App Control blocked native DLLs.
- Python **3.11** (safest for EconML, statsforecast/numba, LightGBM together), installed
  with `uv python install 3.11`. Environment managed with `uv` (`uv venv --python 3.11`,
  `uv pip install -e ".[dev]"`); fall back to `python3.11 -m venv` + pip if uv is missing.
  Dependencies declared in `pyproject.toml`.
- Use `pathlib` for all paths; no hard-coded absolute paths (`/home/...`, `/mnt/c/...`)
  outside configs.
- Memory budget: WSL is capped at **12 GB**, so keep peak RAM under **~9 GB**. Never load
  the full wide sales CSV into pandas. Use Polars (lazy `scan_csv`, filter early),
  `float32`/`int16` dtypes, categoricals, and Parquet for every intermediate file.

## 2. Data

- Source: Kaggle competition **M5 Forecasting – Accuracy**. The owner places the files in
  `data/raw/`: `calendar.csv`, `sales_train_evaluation.csv` (d_1 … d_1941,
  2011-01-29 → 2016-05-22), `sell_prices.csv`.
- **Scope: FOODS category in California** (stores CA_1–CA_4, depts FOODS_1/2/3):
  ~5.7k item-store series × 1,941 days ≈ 11M rows. For fast iteration, a config switch
  `data.subset=dev` limits to one store (CA_1). Final results use the full CA FOODS scope.
- Known properties to handle (document them in `docs/data_notes.md` during Phase 1):
  - **Many zero-sales days** (intermittent demand).
  - **No promotion column exists in M5.** Derive a promotion / temporary price reduction
    flag from prices, e.g. `promo = price < 0.95 × rolling 8-week max price` (threshold in
    config). Say clearly in the README that promotions are inferred.
  - Prices are **weekly** (`wm_yr_wk`) and missing before an item launches; drop
    pre-launch days rather than treating them as zero demand.
  - **No product costs in M5.** Margin needs an assumed cost ratio (config, e.g. cost =
    70 % of regular price). Label it as an assumption everywhere it is used.
  - Events and `snap_CA` from `calendar.csv` are the holiday / benefit-day signals.

## 3. Modules

### 3.1 Forecasting (daily demand per item-store, 28-day horizon)
- **Backtesting:** rolling-origin, 4 folds, horizon 28 days, origins 28 days apart, last
  fold ending at d_1941. A splitter function with a test proving no leakage.
- **Models:**
  1. Seasonal naive (season 7) — baseline.
  2. statsforecast: AutoETS (season 7), plus intermittent-demand models CrostonOptimized,
     TSB and ADIDA. AutoARIMA only on aggregated (dept-store) series if time allows.
  3. LightGBM global model, Tweedie objective for the point forecast. Features: lags and
     rolling stats with lag ≥ 28 (direct 28-day horizon, no recursion), calendar, events,
     SNAP, price, relative price to regular price, price change, promo flag, item/dept/
     store categoricals.
- **Prediction intervals:** quantiles 0.05, 0.1, 0.5, 0.9, 0.95 via LightGBM quantile
  objective (or conformal intervals); report empirical coverage of the 80 % and 90 % bands.
- **Metrics:** pinball loss (all quantiles), WAPE, RMSSE, and MAPE. MAPE is undefined on
  zero-sales days, so compute it on aggregated levels (dept-store daily, item-store
  weekly) and state that in the results. Also report per-dept and per-store breakdowns.
- Log every run to MLflow (params, metrics, fold-level metrics, artifacts).

### 3.2 Price elasticity (causal)
- Work on a **weekly item-store panel** (prices are weekly; aggregation reduces zeros).
  Outcome `log(1 + units)`, treatment `log(price / regular price)`.
- Keep items with enough within-item price variation (≥ N price changes, config);
  report how many items qualify.
- Step 1 — show the bias: pooled OLS of log units on log price (cross-item confounding:
  item quality, popularity, pricing in response to expected demand), then OLS with
  item-store fixed effects. Explain in the report why the naive estimate is wrong.
- Step 2 — **EconML `LinearDML`** with LightGBM nuisance models, cross-fitting, controls
  W = seasonality (week of year), events, SNAP days, store, trend, item-store historical
  mean demand; heterogeneity X = department (and optionally store). Report elasticity per
  department (FOODS_1/2/3) with 95 % confidence intervals. Optional cross-check with
  DoubleML PLR.
- Sanity checks: placebo test (next week's price should not affect this week's sales),
  elasticities should be negative, compare to naive estimates in one table + forest plot.
- Synthetic-data unit test: simulate data with known elasticity and confounding; DML must
  recover it within tolerance while naive OLS is biased.

### 3.3 Promotion optimization
- Decision: for each item (per store or all CA stores, config) over the next 4 weeks,
  choose one discount level from {0, 5, 10, 15, 20, 25} %, capped at the largest discount
  observed historically for that department (no extrapolation beyond the data).
- Demand response: `q(d) = q0 × (1 − d)^ε`, where q0 = baseline forecast at regular price
  (LightGBM median with price features set to regular price) and ε = department
  elasticity from 3.2. Note: the what-if uses the **causal** elasticity, not LightGBM's
  correlational price response; show both in the report as a talking point.
- Objective: revenue or margin (config). Budget constraint: total markdown spend
  `Σ d × p × q(d) ≤ B`. Optional: max number of promoted items per department.
- Formulate as a multiple-choice knapsack MILP in **Pyomo**, solved with **HiGHS**
  (`highspy`, pip-installable, no separate solver install). SciPy `milp` as a fallback.
- Output: **"recommended promotion plan vs status quo"** table (status quo = regular
  prices / historical promo pattern), plus a naive "10 % off everything" policy. Show
  revenue, margin, units, spend. Robustness: re-solve with elasticity CI bounds and
  forecast quantiles.
- Limitations to state: no cannibalization or halo effects, no stockouts, constant
  elasticity, assumed costs.

### 3.4 Streamlit app (`app/`)
- Pages: Forecast explorer (series, forecast, intervals), Price what-if ("cut this price
  by 10 %: what happens to demand, revenue and margin?", with uncertainty from the CI),
  Promotion plan (budget slider → re-run optimizer, plan vs status quo).
- Reads precomputed Parquet / MLflow artifacts; never retrains inside the app.

## 4. Tooling

- **Hydra** configs in `conf/` with groups: `data`, `forecast`, `backtest`, `elasticity`,
  `optimization`. All thresholds and assumptions live there.
- **MLflow** local tracking: `sqlite:///mlflow.db`, artifacts in `mlruns/`.
- **DVC** pipeline (`dvc.yaml`): ingest → features → backtest → elasticity → optimize.
  Raw and processed data tracked by DVC, not git. Set `dvc config core.autostage false`.
  No cloud remote. (`dvc init` needs an existing git repo: the owner runs `git init`.)
- **pytest** for every module; **ruff** for lint and format.
- **GitHub Actions** (`.github/workflows/ci.yml`): ruff + pytest on a tiny synthetic
  fixture dataset (no Kaggle data in CI). Write the file only; never trigger or inspect
  workflows.
- `.gitignore`: `data/`, `mlruns/`, `mlflow.db`, `outputs/`, `multirun/`, `.venv/`,
  caches, `.claude/settings.local.json`.

## 5. Layout

```
RetailOptima/
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── dvc.yaml
├── conf/                     # Hydra configs
├── data/{raw,interim,processed}/   # DVC-tracked, gitignored
├── src/retailoptima/
│   ├── data/                 # ingest, filtering, promo flag, panels
│   ├── features/
│   ├── forecasting/          # backtest, baselines, statsforecast, lightgbm, metrics
│   ├── elasticity/           # naive OLS, DML, checks
│   ├── optimization/         # Pyomo model, scenarios
│   └── utils/
├── app/                      # Streamlit
├── tests/
├── notebooks/                # EDA only, optional
├── reports/                  # figures + results tables from real runs
├── docs/                     # data_notes.md, methodology.md
└── .github/workflows/ci.yml
```

## 6. Phases

| Phase | Deliverable | Done when |
|---|---|---|
| 0 | Setup: pyproject, uv env, layout, ruff, pytest, Hydra skeleton, MLflow config, .gitignore, CI file | `pytest` and `ruff check` pass on an empty skeleton |
| 1 | Data: ingest + filter CA FOODS → long Parquet, promo flag, weekly panel, DVC stage, `docs/data_notes.md` (zero share, price-change frequency, launch dates) | Parquet files exist, memory peak reported, tests for promo flag and filtering |
| 2 | Forecast baselines: backtest splitter, metrics module, seasonal naive, statsforecast models, MLflow logging | Results table for all baselines across 4 folds |
| 3 | LightGBM + quantiles + coverage; model comparison table and plots | LightGBM vs baselines table in `reports/` |
| 4 | Elasticity: naive OLS vs FE vs LinearDML, per-dept CIs, placebo, synthetic test | Comparison table + forest plot in `reports/` |
| 5 | Optimization: Pyomo/HiGHS model, plan vs status quo vs naive, robustness | Plan table + summary in `reports/`, toy-problem tests pass |
| 6 | Streamlit app (3 pages) | App runs locally with `streamlit run app/streamlit_app.py` |
| 7 | Finish: full DVC pipeline, README with real results, methodology doc, architecture diagram | `dvc repro` runs end to end; README numbers match `reports/` |

## 7. Coding standards

- Type hints, small pure functions, docstrings on public functions.
- Config over constants; seeds fixed in config.
- Each module gets tests: metrics on hand-computed examples, splitter leakage test,
  promo-flag edge cases, DML on synthetic data, optimizer budget respected and optimum on
  a toy problem.
- Keep notebooks out of the pipeline; logic lives in `src/`.

## 8. Decisions log

Decisions taken after Phase 1. They override anything above that conflicts with them.

### D1 — Promo flag vs. permanent price cuts
- The `promo` flag (trailing 8-week max price) mostly captures **permanent price cuts**:
  82.4 % of flagged weeks (see `docs/data_notes.md`).
- Keep `promo` as a forecasting feature (it has no look-ahead).
- Add a second flag `tpr` in the data stage: `price < threshold × regular_price` **and** the
  price returns to at least `threshold × that regular_price` within 4 weeks.
  `tpr` uses future prices: **analysis only, never a forecasting feature.**
- Phase 4 treatment: **log price with item-store fixed effects** (within-series demeaning),
  which does not reset after permanent cuts. Add a robustness check restricted to `tpr`
  episodes.
- The README must say the elasticity mainly reflects **shelf-price changes**, since M5 has no
  display, feature or ad data.

### D2 — Discount cap
- Phase 5 caps discounts per department at the **95th percentile of observed discounts**,
  read from `reports/data/data_profile.json`. Not the maximum, which outliers drive (e.g. a
  $0.01 price).
- Never hard-code the cap values.

### D3 — Suspected stock-outs
- Add a `suspect_oos` day flag in the data stage. In a series with mean daily sales λ (over its
  priced days), a zero-sales run of length L is flagged when `exp(−λ × L) < 0.001` (threshold
  in config).
- Exclude flagged days from LightGBM training.
- Drop weekly-panel weeks that are fully flagged from the elasticity data.
- Report forecast metrics twice: on all days and on non-flagged days.
- statsforecast models train on the full series.

### Timing
Implement D1's `tpr` flag and D3 at the **start of Phase 2**, as an extension of the ingest
stage, with tests.
