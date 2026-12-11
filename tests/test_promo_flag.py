import polars as pl
import pytest

from retailoptima.data.prices import add_price_changes, add_promo_flag


def series(prices, weeks=None, store="CA_1", item="A"):
    weeks = list(range(len(prices))) if weeks is None else weeks
    return pl.DataFrame(
        {
            "store_id": [store] * len(prices),
            "item_id": [item] * len(prices),
            "week_idx": pl.Series(weeks, dtype=pl.Int16),
            "sell_price": pl.Series(prices, dtype=pl.Float64),
        }
    )


def flag(df, threshold=0.95, window=8, strict=True):
    return add_promo_flag(df, threshold=threshold, window_weeks=window, strict=strict)


def test_constant_price_never_promo():
    out = flag(series([3.0] * 12))
    assert not out["promo"].any()
    assert out["regular_price"].to_list() == [3.0] * 12
    assert out["rel_price"].to_list() == [1.0] * 12


def test_ten_percent_dip_is_promo():
    out = flag(series([10.0, 10.0, 9.0, 10.0]))
    assert out["promo"].to_list() == [False, False, True, False]
    assert out["discount"][2] == pytest.approx(0.10)


def test_four_percent_dip_is_not_promo():
    out = flag(series([10.0, 10.0, 9.6, 10.0]))
    assert not out["promo"].any()


def test_exactly_at_threshold_is_not_promo_when_strict():
    df = series([10.0, 9.5])
    assert flag(df, strict=True)["promo"].to_list() == [False, False]
    assert flag(df, strict=False)["promo"].to_list() == [False, True]


def test_first_week_of_series_is_never_promo():
    out = flag(series([4.0, 5.0, 5.0]))
    assert out["promo"][0] is False
    assert out["regular_price"][0] == 4.0


def test_price_increase_is_not_promo():
    out = flag(series([10.0, 12.0, 12.0]))
    assert not out["promo"].any()
    assert out["regular_price"].to_list() == [10.0, 12.0, 12.0]


def test_regular_price_never_uses_future_weeks():
    # A later, higher price must not make earlier weeks look discounted.
    out = flag(series([8.0, 8.0, 10.0, 10.0]))
    assert out["regular_price"].to_list() == [8.0, 8.0, 10.0, 10.0]
    assert not out["promo"].any()


def test_permanent_cut_flagged_for_window_minus_one_weeks():
    window = 8
    prices = [10.0] * 5 + [8.0] * 16
    out = flag(series(prices), window=window)
    promo_weeks = out.filter(pl.col("promo"))["week_idx"].to_list()
    assert promo_weeks == list(range(5, 5 + window - 1))


def test_window_is_measured_in_weeks_not_rows():
    # Weeks 0-1 at 10.0, then a gap; week 10 at 9.0 is outside the 8-week window of week 0-1.
    out = flag(series([10.0, 10.0, 9.0], weeks=[0, 1, 10]))
    assert out["regular_price"].to_list() == [10.0, 10.0, 9.0]
    assert not out["promo"].any()
    # Inside the window the earlier max still applies.
    out2 = flag(series([10.0, 10.0, 9.0], weeks=[0, 1, 7]))
    assert out2["promo"].to_list() == [False, False, True]


def test_series_do_not_bleed_into_each_other():
    a = series([10.0] * 4, item="A")
    b = series([5.0] * 4, item="B")
    out = flag(pl.concat([a, b]).sample(fraction=1.0, shuffle=True, seed=0))
    assert not out["promo"].any()
    assert out.filter(pl.col("item_id") == "B")["regular_price"].to_list() == [5.0] * 4


def test_invalid_window_raises():
    with pytest.raises(ValueError):
        flag(series([1.0]), window=0)


def test_price_changes_counted_in_cents():
    out = add_price_changes(series([2.00, 2.00, 1.80, 1.8000001, 2.00]))
    assert out["price_changed"].to_list() == [False, False, True, False, True]


def test_price_changes_reset_per_series():
    df = pl.concat([series([1.0, 1.0], item="A"), series([2.0, 2.0], item="B")])
    assert not add_price_changes(df)["price_changed"].any()
