"""Milestone 1 tests. Run with `pytest -q` or `python tests/run_tests.py` (no pytest needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config                                   # noqa: E402
from src.context import build_context                                # noqa: E402
from src.data.loader import SOURCE_COLUMNS, clean                    # noqa: E402
from src.features.builders import feature_lists, used_source_columns  # noqa: E402
from src.preprocessing.pipelines import QuantileClipper, make_preprocessor  # noqa: E402

_CTX = {}


def ctx():
    if "c" not in _CTX:
        cfg = load_config()
        _CTX["c"] = (cfg, build_context(cfg))
    return _CTX["c"]


def test_schema_is_h2():
    cfg, c = ctx()
    assert list(c.raw.columns) == SOURCE_COLUMNS and len(c.raw) == 79330 and c.raw.shape[1] == 31


def test_cleaning_strips_padding_and_nulls():
    cfg, c = ctx()
    assert set(c.df.Meal.unique()) == {"BB", "FB", "HB", "SC"}          # raw values are space-padded
    assert c.df.Agent.isna().sum() == 8131 and c.df.Company.isna().sum() == 75641   # padded 'NULL' strings found
    assert c.df.ArrivalDate.min() == pd.Timestamp("2015-07-01") and c.df.ArrivalDate.max() == pd.Timestamp("2017-08-31")


def test_row_rules():
    cfg, c = ctx()
    assert len(c.d) == 53042 and not c.d.duplicated(subset=c.source_cols).any()
    assert (c.d.TotalGuests > 0).all() and (c.d.ADR <= 1000).all()
    assert (c.d.TotalNights > 0).all()                       # zero-night administrative records are removed


def test_splits_are_chronological_disjoint_and_locked():
    cfg, c = ctx()
    for task, sp in c.splits.items():
        assert sp.train.ArrivalDate.max() < sp.val.ArrivalDate.min() <= sp.val.ArrivalDate.max() < sp._test.ArrivalDate.min()
        assert not (set(sp.train.index) & set(sp.val.index)) and not (set(sp.val.index) & set(sp._test.index))
        try:
            sp.test
        except PermissionError:
            continue
        raise AssertionError("test set must be locked in Milestone 1")


def test_no_leaky_columns_in_any_feature_set():
    cfg, _ = ctx()
    leaky = {r["column"] for r in cfg["leakage_register"] if r["risk"] in ("direct", "indirect", "temporal")}
    for task in ("classification", "regression", "clustering"):
        num, cat = feature_lists(cfg, task)
        assert not leaky & set(num + cat), (task, leaky & set(num + cat))
    assert cfg["tasks"]["regression"]["target"] not in sum(feature_lists(cfg, "regression"), [])


def test_every_source_column_has_a_decision():
    cfg, c = ctx()
    covered = used_source_columns(cfg) | {r["column"] for r in cfg["leakage_register"]}
    assert set(SOURCE_COLUMNS) <= covered, sorted(set(SOURCE_COLUMNS) - covered)


def test_preprocessing_is_fitted_on_train_only_and_handles_unseen():
    cfg, c = ctx()
    sp = c.splits["classification"]
    num, cat = feature_lists(cfg, "classification")
    pre = make_preprocessor(num, cat, cfg, True).fit(sp.train[num + cat])
    skew = [f for f in num if f in cfg["preprocessing"]["skewed_for_log1p"]]
    clip = pre.named_transformers_["skew"].named_steps["clip"]
    assert np.allclose(clip.hi_, np.nanquantile(sp.train[skew].astype(float).values, cfg["preprocessing"]["winsor_upper"], axis=0))
    new = sp.val[num + cat].head(3).copy(); new["Country"] = "ZZZ"; new["Agent"] = "99999"     # unseen categories
    out = pre.transform(new)
    assert out.shape[1] == pre.transform(sp.val[num + cat].head(3)).shape[1] and not np.isnan(out).any()


def test_clipper_uses_only_fit_data():
    q = QuantileClipper(upper=0.9).fit(np.arange(101).reshape(-1, 1))
    assert q.transform(np.array([[1000.0]]))[0, 0] == 90.0


def test_regression_filter_only_removes_missing_prices():
    cfg, c = ctx()
    r = c.frames["regression"]
    assert ((r.ADR == 0) & (r.MarketSegment != "Complementary")).sum() == 0 and len(r) < len(c.d)


def test_previous_cancellations_repair_is_consistent():
    cfg, c = ctx()
    d = c.d
    assert ((d.PreviousCancellationsAdj > 0) & (d.IsRepeatedGuest == 0)).sum() == 0
    assert (d.PreviousCancellationsAdj[d.IsRepeatedGuest == 1] == d.PreviousCancellations[d.IsRepeatedGuest == 1]).all()
    for task in ("classification", "regression", "clustering"):
        num, cat = feature_lists(cfg, task)
        assert "PreviousCancellations" not in num and "PreviousCancellationsAdj" in num


# ------------------------------------------------------------------ added with the preprocessing upgrade
import copy                                                              # noqa: E402

from src.data.loader import _parse_status_date                           # noqa: E402
from src.eda.extended import cramers_v, psi_categorical, psi_numeric     # noqa: E402
from src.features.builders import assert_no_forbidden                    # noqa: E402


def test_guard_refuses_forbidden_columns_at_build_time():
    cfg, _ = ctx()
    for bad in ("AssignedRoomType", "BookingChanges", "RequiredCarParkingSpaces", "TotalOfSpecialRequests", "IsCanceled"):
        c = copy.deepcopy(cfg); c["tasks"]["classification"]["numeric"].append(bad)
        try:
            feature_lists(c, "classification")
        except ValueError:
            continue
        raise AssertionError(f"{bad} was not refused")
    c = copy.deepcopy(cfg); c["tasks"]["regression"]["numeric"].append("ADR")       # target as feature
    try:
        feature_lists(c, "regression")
    except ValueError:
        pass
    else:
        raise AssertionError("regression target accepted as a feature")


def test_feature_variants_guard_rules():
    cfg, _ = ctx()
    for task in ("classification", "regression"):
        strict, default = sum(feature_lists(cfg, task, "strict"), []), sum(feature_lists(cfg, task), [])
        assert set(strict) < set(default)                                        # strict only removes features
        assert "TotalOfSpecialRequests" in sum(feature_lists(cfg, task, "borderline"), [])
        assert "TotalOfSpecialRequests" not in default
        feature_lists(cfg, task, "extended")                                     # passes the guard
    c = copy.deepcopy(cfg); c["feature_variants"]["classification"]["borderline"]["add_numeric"].append("RequiredCarParkingSpaces")
    try:
        feature_lists(c, "classification", "borderline")                        # 'indirect' leakers stay forbidden even in borderline
    except ValueError:
        return
    raise AssertionError("borderline variant let an indirect leaker through")


def test_new_features_are_consistent():
    cfg, c = ctx()
    d = c.d
    assert ((d.HasAgent == 0) == (d.Agent == "NoAgent")).all()
    assert d.WeekendNightRatio.between(0, 1).all()
    assert np.allclose(d.MonthSin ** 2 + d.MonthCos ** 2, 1) and np.allclose(d.WeekSin ** 2 + d.WeekCos ** 2, 1)
    dec, jan = d[d.ArrivalDate.dt.month == 12].iloc[0], d[d.ArrivalDate.dt.month == 1].iloc[0]
    assert np.hypot(dec.MonthSin - jan.MonthSin, dec.MonthCos - jan.MonthCos) < 0.6        # December is next to January


def test_adr_is_winsorised_in_scaled_pipelines_only():
    cfg, c = ctx()
    sp = c.splits["classification"]; num, cat = feature_lists(cfg, "classification")
    scaled = make_preprocessor(num, cat, cfg, True).fit(sp.train[num + cat])
    assert np.isclose(scaled.named_transformers_["wins"].named_steps["clip"].hi_[0], sp.train.ADR.quantile(cfg["preprocessing"]["winsor_upper"]))
    trees = make_preprocessor(num, cat, cfg, False).fit(sp.train[num + cat])
    assert "wins" not in [t[0] for t in trees.transformers]


def test_target_encoder_is_train_only_cross_fitted_and_never_used_for_clustering():
    cfg, c = ctx()
    sp = c.splits["classification"]; num, cat = feature_lists(cfg, "classification")
    pre = make_preprocessor(num, cat, cfg, False, task="classification", te_cols=["Country", "Agent"]).fit(sp.train[num + cat], sp.train.IsCanceled)
    te = pre.named_transformers_["hc"]
    assert np.isclose(te.target_mean_, sp.train.IsCanceled.mean())
    new = sp.val[num + cat].head(3).copy(); new["Country"] = "ZZZ"; new["Agent"] = "99999"
    assert not np.isnan(pre.transform(new)).any()
    cn, cc = feature_lists(cfg, "clustering")
    clu = make_preprocessor(cn, cc, cfg, True, task="clustering", te_cols=["Country", "Agent"])
    assert "hc" not in [t[0] for t in clu.transformers]


def test_status_date_parser_accepts_iso_and_month_first():
    iso = _parse_status_date(pd.Series(["2015-07-03", "2016-12-31"]))
    mdy = _parse_status_date(pd.Series(["7/3/2015", "12/31/2016"]))
    assert list(iso) == list(mdy) == [pd.Timestamp("2015-07-03"), pd.Timestamp("2016-12-31")]


def test_drift_and_association_helpers():
    rng = np.random.RandomState(0)
    x = rng.normal(size=5000)
    assert psi_numeric(x, rng.normal(size=5000)) < 0.05 and psi_numeric(x, rng.normal(loc=1.5, size=5000)) > 0.25
    a = pd.Series(rng.choice(list("abc"), 4000))
    assert psi_categorical(a, pd.Series(rng.choice(list("abc"), 4000))) < 0.05
    assert psi_categorical(a, pd.Series(["a"] * 4000)) > 0.25
    u, v = pd.Series(rng.choice(list("xy"), 4000)), pd.Series(rng.choice(list("pq"), 4000))
    assert cramers_v(u, v) < 0.05 and cramers_v(u, u) > 0.95


def test_every_ablation_candidate_passes_the_guard():
    from src.preprocessing.ablation import candidates
    cfg, _ = ctx()
    for task in ("classification", "regression"):
        for label, num, cat, te in candidates(task):
            assert_no_forbidden(cfg, task, num + cat)
            assert set(te) <= set(cat)


def test_seasonal_baseline_uses_training_rows_only():
    from src.evaluation.seasonal import month_baseline
    cfg, c = ctx()
    sp = c.splits["regression"]
    base = month_baseline(sp.train, sp.val, "ADR")
    changed = sp.val.copy(); changed["ADR"] = changed["ADR"] * 10                 # validation labels must not matter
    assert np.allclose(base, month_baseline(sp.train, changed, "ADR"))
    m = sp.val.ArrivalDate.dt.month.iloc[0]
    assert np.isclose(base[0], sp.train[sp.train.ArrivalDate.dt.month == m].ADR.mean())
    assert len(base) == len(sp.val)
