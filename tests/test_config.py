from retailoptima.utils.config import load_config

GROUPS = ["data", "forecast", "backtest", "elasticity", "optimization"]


def test_all_groups_present(cfg):
    for group in GROUPS:
        assert group in cfg, f"missing config group: {group}"


def test_defaults_match_brief(cfg):
    assert cfg.data.subset == "full"
    assert list(cfg.data.stores) == ["CA_1", "CA_2", "CA_3", "CA_4"]
    assert list(cfg.data.depts) == ["FOODS_1", "FOODS_2", "FOODS_3"]
    assert cfg.data.promo.threshold == 0.95
    assert cfg.backtest.n_folds == 4
    assert cfg.backtest.horizon == 28
    assert cfg.backtest.last_day == 1941
    assert list(cfg.forecast.quantiles) == [0.05, 0.1, 0.5, 0.9, 0.95]
    assert cfg.forecast.lightgbm.min_lag >= cfg.backtest.horizon


def test_dev_subset_override(dev_cfg):
    assert dev_cfg.data.subset == "dev"
    assert list(dev_cfg.data.dev_stores) == ["CA_1"]


def test_override_does_not_leak():
    load_config(["data.subset=dev"])
    assert load_config().data.subset == "full"


def test_discount_levels_sorted_and_bounded(cfg):
    levels = list(cfg.optimization.discount_levels)
    assert levels == sorted(levels)
    assert levels[0] == 0.0
    assert all(0.0 <= d < 1.0 for d in levels)
