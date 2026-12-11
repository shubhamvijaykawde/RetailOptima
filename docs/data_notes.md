# Data notes: M5, California FOODS

Every number on this page comes from one full run of the DVC `ingest` stage. The numbers live in
two files:

- `reports/data/data_profile.json` (written by `src/retailoptima/data/profile.py`), cited as **[P]**
- `reports/data/ingest_steps.json` (peak RAM and wall time per step), cited as **[S]**

A percentage that is not stored in those files is computed from two counts that are, and the
counts are shown next to it. To regenerate everything, run `dvc repro ingest` with the project
venv active.

## 1. Scope and outputs

| | Value | Source |
|---|---|---|
| Stores | CA_1, CA_2, CA_3, CA_4 | [P] `scope.stores` |
| Departments | FOODS_1, FOODS_2, FOODS_3 | [P] `scope.depts` |
| Items | 1,437 | [P] `scope.n_items` |
| Item-store series | 5,748 (216 / 398 / 823 per store for FOODS_1 / 2 / 3) | [P] `scope.n_series`, `scope.series_by_store_dept` |
| Sales days | d_1 … d_1941, 2011-01-29 → 2016-05-22 | [P] `dates` |
| Calendar days | 1,969 (to 2016-06-19; the extra days are the M5 test horizon) | [P] `dates.calendar_days` |
| Walmart weeks with sales | 278, of which 1 is partial | [P] `dates.n_weeks_with_sales`, `dates.n_partial_weeks_in_panel` |

| File | Grain | Rows | Source |
|---|---|---|---|
| `data/interim/calendar.parquet` | day | 1,969 | [S] `calendar.rows_out` |
| `data/interim/prices_ca_foods.parquet` | item-store-week (incl. the 4 test-horizon weeks) | 1,253,433 | [S] `prices.rows_out` |
| `data/processed/sales_daily.parquet` | item-store-day, after launch | 8,584,347 | [S] `sales.rows_out` |
| `data/processed/weekly_panel.parquet` | item-store-week, after launch | 1,230,441 | [S] `panel.rows_out` |

Store and department columns are `pl.Enum` with the full configured category lists and
`item_id` is `pl.Categorical`, so every file uses the same encoding. Units are `Int16`, prices
`Float32` and day/week indices `Int16`. The maximum daily unit count is 763 ([P]
`intermittency.daily_units.max`), which fits comfortably in `Int16`.

## 2. Peak memory per step

Each step runs in its own process, so `ru_maxrss` is that step's own peak. Baseline is the
process RSS after imports (58.9–59.0 MiB, [S] `baseline_rss_mb`). Budget: 9 GB.

| Step | Peak RSS (MiB) | Wall (s) | Source |
|---|---|---|---|
| calendar | 95.5 | 0.02 | [S] |
| prices | 856.7 | 0.54 | [S] |
| sales (wide → long, join prices) | 1,448.4 | 1.77 | [S] |
| panel | 1,022.2 | 0.46 | [S] |
| profile | 1,850.2 | 1.95 | [S] |

The full wide sales CSV is never loaded. The CA/FOODS filter runs inside Polars' lazy CSV scan,
and every day column is read as `Int16`.

## 3. Pre-launch days (dropped, not zero demand)

Prices are weekly and missing before an item-store launches. Days in weeks with no price are
dropped (`data.drop_prelaunch: true`).

| | Value | Source |
|---|---|---|
| Full grid (series × 1,941 days) | 11,156,868 rows | [P] `rows.rows_full_grid` |
| Dropped as pre-launch | 2,572,521 rows (23.06 %) | [P] `rows.rows_dropped_prelaunch`, `rows.share_rows_dropped` |
| Units sold on dropped days | 0 | [P] `rows.units_on_dropped_days` |
| Series priced from day 1 | 2,292 | [P] `launch.n_from_first_day` |
| Series launched later | 3,456 (60.1 % = 3,456 / 5,748) | [P] `launch.n_launched_later` |
| Later launches by year | 2011: 883, 2012: 704, 2013: 779, 2014: 676, 2015: 409, 2016: 5 | [P] `launch.launched_later_by_year` |
| Later launch dates | first 2011-02-05, median 2013-02-16, last 2016-02-13 | [P] `launch.late_launch_date_*` |
| Days from first price to first sale | median 1, p90 6, max 1,578 | [P] `launch.days_first_price_to_first_sale` |

Zero units fall on the dropped days, which confirms that "no price" means "not on sale yet"
rather than "on sale but unsold". Keeping those days would push the zero share from 48.15 % up
to 60.11 % ([P] `rows.zero_share_*`) and teach the models a false pattern. No series has a
missing price week between launch and its last listed week ([P]
`price_changes.n_series_with_price_gap_after_launch` = 0), so the inner join on price removes
only pre-launch days.

The first sale normally comes within a week of the first price (p99 = 6 days). The maximum of
1,578 days is a series that was listed long before it sold anything.

## 4. Zero sales (intermittent demand)

| Level | Zero share | Source |
|---|---|---|
| Daily, all | 48.15 % | [P] `zero_share.daily_overall` |
| Daily by dept | FOODS_1 51.87 %, FOODS_2 54.83 %, FOODS_3 44.26 % | [P] `zero_share.daily_by_dept` |
| Daily by store | CA_1 46.84 %, CA_2 50.13 %, CA_3 40.86 %, CA_4 55.26 % | [P] `zero_share.daily_by_store` |
| Daily by year | 2011 42.74 %, 2012 44.63 %, 2013 48.37 %, 2014 50.92 %, 2015 51.25 %, 2016 45.90 % | [P] `zero_share.daily_by_year` |
| Weekly panel | 18.23 % (full weeks only: 18.22 %) | [P] `zero_share.weekly_*` |
| Weekly by dept | FOODS_1 19.78 %, FOODS_2 20.65 %, FOODS_3 16.77 % | [P] `zero_share.weekly_by_dept` |

The median series sells 1 unit a day (p90 6, p99 24; [P] `intermittency.daily_units`).

**Syntetos–Boylan classes** (ADI = days / non-zero days, cut-off 1.32; CV² of non-zero sizes,
cut-off 0.49; [P] `intermittency.classes`, `intermittency.classes_by_dept`):

| Class | All | FOODS_1 | FOODS_2 | FOODS_3 |
|---|---|---|---|---|
| intermittent | 3,359 (58.4 %) | 404 | 1,243 | 1,712 |
| lumpy | 1,574 (27.4 %) | 369 | 235 | 970 |
| smooth | 541 (9.4 %) | 29 | 103 | 409 |
| erratic | 274 (4.8 %) | 62 | 11 | 201 |

Most series (85.8 % = (3,359 + 1,574) / 5,748) are intermittent or lumpy, which is why Phase 2
adds Croston, TSB and ADIDA alongside ETS. It is also why MAPE is reported only on aggregated
levels.

**Long zero runs:** the median series's longest run of consecutive zero days is 82 days (p90
328, max 1,608). 2,619 series (45.6 %) have a run of at least 90 days ([P]
`intermittency.longest_zero_run_days`, `n_series_with_long_zero_run`). M5 has no stock data, so
these runs mix genuinely low demand with likely stock-outs or delistings. The forecasts and
the optimizer cannot tell the two apart (see §7).

## 5. Prices and price changes

Price statistics cover only the weeks with sales (1,230,441 item-store-weeks; [P]
`rows_prices_in_sales_range`).

| | Value | Source |
|---|---|---|
| Sell price | median $2.68, p10 $1.25, p90 $5.98, min $0.01, max $19.48 | [P] `price_levels.sell_price` |
| Median price by dept | FOODS_1 $2.64, FOODS_2 $2.98, FOODS_3 $2.50 | [P] `price_levels.sell_price_by_dept_median` |
| Week-to-week changes per series | median 2, p75 5, p90 9, max 38 | [P] `price_changes.changes_per_series` |
| Distinct prices per series | median 3, max 17 | [P] `price_changes.distinct_prices_per_series` |
| Weeks with a price change | 1.56 % | [P] `price_changes.share_weeks_with_change` |
| Median changes by dept | FOODS_1 2, FOODS_2 3, FOODS_3 2 | [P] `price_changes.median_changes_by_dept` |

Series with at least *k* price changes ([P] `price_changes.n_series_with_at_least`); these are
the candidates for Phase 4's `elasticity.min_price_changes`:

| k | Series | Share |
|---|---|---|
| ≥ 1 | 4,430 | 77.07 % |
| ≥ 3 | 2,538 | 44.15 % |
| ≥ 5 | 1,517 | 26.39 % |
| ≥ 10 | 399 | 6.94 % |

Changes are counted in whole cents, so float noise never counts as a change. 22.9 %
(1,318 = 5,748 − 4,430) of series never change price and carry no within-series price
variation for elasticity estimation.

## 6. Inferred promotions (M5 has no promotion column)

**Definition** (`conf/data/default.yaml → promo`): `regular_price` is the maximum sell price over
the trailing 8 weeks, current week included (no look-ahead; the window counts calendar weeks, so
a missing week shortens it rather than stretching it). A week is a promotion when
`sell_price < 0.95 × regular_price`. Promotions are **inferred from prices**, not observed.

| | Value | Source |
|---|---|---|
| Promo item-store-weeks | 3.04 % (37,445 weeks) | [P] `promo.share_weeks_promo`, `promo.discount_depth_overall.n` |
| By dept | FOODS_1 2.19 %, FOODS_2 4.10 %, FOODS_3 2.84 % | [P] `promo.share_weeks_promo_by_dept` |
| By store | CA_1 2.19 %, CA_2 2.10 %, CA_3 5.56 %, CA_4 2.14 % | [P] `promo.share_weeks_promo_by_store` |
| Series ever flagged | 2,893 (50.3 %) | [P] `promo.n_series_ever_promo` |
| Discount depth in promo weeks | median 12.0 %, p90 25.1 %, p99 34.7 %, max 99 % | [P] `promo.discount_depth_overall` |

Discount depth by department ([P] `promo.discount_depth_by_dept`):

| Dept | Median | p90 | p95 | p99 | Max |
|---|---|---|---|---|---|
| FOODS_1 | 12.2 % | 20.2 % | 23.5 % | 50.0 % | 90.1 % |
| FOODS_2 | 11.2 % | 23.5 % | 31.6 % | 38.4 % | 74.8 % |
| FOODS_3 | 12.0 % | 26.5 % | 27.5 % | 34.6 % | 99.0 % |

### Most flagged weeks are permanent price cuts, not temporary promotions

A promo **episode** is a run of consecutive flagged weeks. Each episode is classified by what
happens the week after it ends ([P] `promo.episodes.by_end`):

| How the episode ends | Episodes | Promo weeks | Share of promo weeks | Median length | Median max discount |
|---|---|---|---|---|---|
| `expired`: price stays down; the trailing max catches up (a **permanent cut**) | 4,363 | 30,855 | 82.4 % | 7 wk | 11.4 % |
| `price_up`: price goes back up (a **temporary reduction**) | 1,755 | 6,352 | 17.0 % | 3 wk | 19.0 % |
| `censored`: still running at the end of the data | 53 | 238 | 0.6 % | 4 wk | 11.0 % |

Of the expired episodes, 4,292 of 4,363 (98.4 %) last exactly window − 1 = 7 weeks ([P]
`promo.episodes.expired_length_equals_window_minus_1`), the signature of a permanent price cut
that a trailing-max rule keeps flagging until the old price leaves the window. M5 price
movements in this scope are therefore **mostly permanent repricings**. Genuine temporary
reductions are fewer, shorter and deeper.

What this means for later phases:
- **Phase 3 (features):** the `promo` flag mixes the two kinds. Relative price, price change and
  time since the last change carry more information than the binary flag alone.
- **Phase 4 (elasticity):** with a trailing-max regular price, the treatment
  `log(price / regular price)` is non-zero for only 7 weeks after a permanent cut and then
  resets to 0. Phase 4 should check the estimates against a definition that does not reset this
  way, e.g. log price with item-store fixed effects (part of the plan already).
- **Phase 5 (optimizer):** the "largest historical discount per department" is driven by
  outliers. The raw maxima are 90 % / 75 % / 99 %, and the minimum sell price is $0.01. 155 promo
  weeks show a discount above 50 % ([P] `promo.n_promo_weeks_discount_over_50pct`). The raw
  maximum never constrains the {0 … 25 %} grid. Phase 5 should cap at a robust quantile (e.g. p95:
  23.5 % / 31.6 % / 27.5 %) or at the depth of `price_up` episodes instead.

## 7. Assumptions and limitations

- **Promotions are inferred** from prices (§6); M5 has no promotion, display or feature data.
- **No product costs** in M5. Margin uses an assumed cost of 70 % of the regular price
  (`data.cost_ratio`); every margin number must be labelled as resting on this assumption.
- **No stock or availability data.** Long zero runs (§4) may be stock-outs, which would bias
  demand downward.
- Prices are weekly; daily rows inherit the week's price.
- SNAP (`snap_CA`) and the named events from `calendar.csv` are the only holiday and
  benefit signals; the weekly panel counts them per week (`n_snap_days`, `n_event_days`).
- The last sales week has 2 days (d_1940–d_1941). It stays in the weekly panel with
  `n_days = 2`; filter on `n_days == 7` where full weeks are needed.
- `data.subset=dev` (CA_1 only) writes to `data/{interim,processed}/dev/`. It never overwrites the
  DVC outputs or `reports/`.
