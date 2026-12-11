# RetailOptima

Retail demand forecasting, causal price elasticity and promotion optimization on the
M5 (Walmart) dataset, scoped to the FOODS category in California (stores CA_1–CA_4).

> **Status: work in progress.** The project skeleton (Phase 0) is in place. There are no
> results yet; every number added here later will come from a logged run or a file under
> `reports/`.

## Planned modules

- **Forecasting:** 28-day daily demand per item-store with seasonal naive, statsforecast
  (ETS and intermittent-demand models) and a global LightGBM model with quantile intervals,
  evaluated by rolling-origin backtesting.
- **Price elasticity:** naive OLS vs fixed effects vs EconML `LinearDML` on a weekly panel,
  with per-department confidence intervals and placebo checks.
- **Promotion optimization:** a multiple-choice knapsack MILP (Pyomo + HiGHS) that picks a
  discount level per item under a markdown budget.
- **Streamlit app:** forecast explorer, price what-if, promotion plan.

Promotions and product costs are not in M5. Promotions are **inferred** from price drops,
and margins rely on an **assumed** cost ratio (see `conf/data/default.yaml`).

## Setup (Linux / WSL2 Ubuntu, bash)

Developed on WSL2 Ubuntu (on Windows, keep the project in the Linux filesystem, e.g.
`~/projects/RetailOptima`, not under `/mnt/c`). Requires [uv](https://docs.astral.sh/uv/).

```bash
uv python install 3.11
uv venv --python 3.11
uv pip install -e ".[dev]"
source .venv/bin/activate   # optional: `uv run ...` works without activating
```

Place the Kaggle *M5 Forecasting – Accuracy* files `calendar.csv`,
`sales_train_evaluation.csv` and `sell_prices.csv` in `data/raw/`.

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Configuration lives in `conf/` (Hydra). Example override: `data.subset=dev` limits the data to
store CA_1. Experiments are tracked with MLflow in `mlflow.db`, with artifacts in `mlruns/`.
