"""Tiny synthetic M5-format CSVs for tests (no Kaggle data needed).

Layout
------
- Calendar: 23 days from Saturday 2011-01-29 (``d_1`` .. ``d_23``), Walmart weeks
  11101 (d_1-7), 11102 (d_8-14), 11103 (d_15-21), 11104 (d_22-23, future days only).
  Event on d_3; SNAP_CA on d_1, d_2, d_10; SNAP_TX on d_5 only.
- Sales: 16 days (d_1 .. d_16), so week 11103 is a partial week with 2 sales days.
- Series (``id``):
  * FOODS_1_001 at CA_1 and CA_2: priced all weeks, 10 % price dip in week 11102 at CA_1.
  * FOODS_3_002 at CA_1: launches in week 11102 (no price in 11101, zero sales there).
  * FOODS_2_003 at CA_1: priced all weeks, constant price.
  * Out of scope: HOBBIES_1_001 at CA_1, FOODS_1_001 at TX_1, HOUSEHOLD_1_001 at CA_2.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

N_CAL_DAYS = 23
N_SALES_DAYS = 16
WEEKS = [11101, 11102, 11103, 11104]

# (item_id, dept_id, cat_id, store_id, state_id)
SERIES = [
    ("FOODS_1_001", "FOODS_1", "FOODS", "CA_1", "CA"),
    ("FOODS_1_001", "FOODS_1", "FOODS", "CA_2", "CA"),
    ("FOODS_3_002", "FOODS_3", "FOODS", "CA_1", "CA"),
    ("FOODS_2_003", "FOODS_2", "FOODS", "CA_1", "CA"),
    ("HOBBIES_1_001", "HOBBIES_1", "HOBBIES", "CA_1", "CA"),
    ("FOODS_1_001", "FOODS_1", "FOODS", "TX_1", "TX"),
    ("HOUSEHOLD_1_001", "HOUSEHOLD_1", "HOUSEHOLD", "CA_2", "CA"),
]

# Weekly prices per (store, item); a missing week means "not yet launched".
PRICES: dict[tuple[str, str], dict[int, float]] = {
    ("CA_1", "FOODS_1_001"): {11101: 2.00, 11102: 1.80, 11103: 2.00, 11104: 2.00},
    ("CA_2", "FOODS_1_001"): {11101: 2.00, 11102: 2.00, 11103: 2.00, 11104: 2.00},
    ("CA_1", "FOODS_3_002"): {11102: 5.00, 11103: 5.00, 11104: 5.00},
    ("CA_1", "FOODS_2_003"): {11101: 3.50, 11102: 3.50, 11103: 3.50, 11104: 3.50},
    ("CA_1", "HOBBIES_1_001"): {w: 9.99 for w in WEEKS},
    ("TX_1", "FOODS_1_001"): {w: 1.99 for w in WEEKS},
    ("CA_2", "HOUSEHOLD_1_001"): {w: 4.99 for w in WEEKS},
}


def units(item: str, store: str, d: int) -> int:
    """Deterministic daily units for a series on day ``d`` (1-based)."""
    if item == "FOODS_3_002":
        return 0 if d <= 7 else d % 4  # pre-launch week is all zeros
    if item == "FOODS_1_001" and store == "CA_1":
        return d % 3
    if item == "FOODS_2_003":
        return 0 if d % 2 else 1
    return d % 5 + 1


def week_of_day(d: int) -> int:
    """Walmart week of day index ``d`` in this fixture."""
    return WEEKS[(d - 1) // 7]


def write_tiny_m5(raw_dir: Path) -> Path:
    """Write ``calendar.csv``, ``sales_train_evaluation.csv`` and ``sell_prices.csv``.

    Parameters
    ----------
    raw_dir
        Directory to write into (created if missing).

    Returns
    -------
    Path
        ``raw_dir``.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    start = date(2011, 1, 29)
    weekdays = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

    cal = [
        "date,wm_yr_wk,weekday,wday,month,year,d,event_name_1,event_type_1,"
        "event_name_2,event_type_2,snap_CA,snap_TX,snap_WI"
    ]
    for d in range(1, N_CAL_DAYS + 1):
        day = start + timedelta(days=d - 1)
        event = "SuperBowl,Sporting" if d == 3 else ","
        snap_ca = int(d in (1, 2, 10))
        snap_tx = int(d == 5)
        cal.append(
            f"{day.isoformat()},{week_of_day(d)},{weekdays[(d - 1) % 7]},{(d - 1) % 7 + 1},"
            f"{day.month},{day.year},d_{d},{event},,,{snap_ca},{snap_tx},0"
        )
    (raw_dir / "calendar.csv").write_text("\n".join(cal) + "\n")

    day_cols = ",".join(f"d_{d}" for d in range(1, N_SALES_DAYS + 1))
    sales = [f"id,item_id,dept_id,cat_id,store_id,state_id,{day_cols}"]
    for item, dept, cat, store, state in SERIES:
        vals = ",".join(str(units(item, store, d)) for d in range(1, N_SALES_DAYS + 1))
        sales.append(f"{item}_{store}_evaluation,{item},{dept},{cat},{store},{state},{vals}")
    (raw_dir / "sales_train_evaluation.csv").write_text("\n".join(sales) + "\n")

    prices = ["store_id,item_id,wm_yr_wk,sell_price"]
    for (store, item), weekly in PRICES.items():
        prices += [f"{store},{item},{wk},{p:.2f}" for wk, p in weekly.items()]
    (raw_dir / "sell_prices.csv").write_text("\n".join(prices) + "\n")
    return raw_dir
