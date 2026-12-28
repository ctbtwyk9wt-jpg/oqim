import numpy as np
import pandas as pd
import pytest

from oqim.evaluate import calibration_error, drift, profit_curve, recall_at, supplier_bootstrap
from oqim.features import FEATURES, build_features
from oqim.policy import Terms, expected_profit, make_offer
from oqim.risk import RiskModel, supplier_weights


@pytest.fixture(scope="module")
def fitted(deals):
    """Planted signal: newcomers with deep discounts fail more often."""
    x = build_features(deals)
    z = -3 + 4 * x["discount"] - 0.4 * np.log1p(x["prior_wins"])
    y = (np.random.default_rng(1).random(len(x)) < 1 / (1 + np.exp(-z))).astype(float)
    a, b = int(len(x) * 0.6), int(len(x) * 0.8)
    w = supplier_weights(deals.supplier[:a])
    return RiskModel.train(x[:a], y[:a], w, x[a:b], y[a:b], rounds=80), x[b:], y[b:]


def test_probabilities_are_calibrated_on_later_deals(fitted):
    model, x, y = fitted
    p = model.predict(x)
    assert abs(p.mean() - y.mean()) < 0.02
    assert calibration_error(y, p, bins=5) < 0.04


def test_risk_never_moves_against_a_monotone_feature(fitted):
    model, x, _ = fitted
    base = x.head(50)
    for f in FEATURES:
        if f.monotone:
            grid = np.nanquantile(x[f.name], np.linspace(0, 1, 12))
            p = np.array([model.predict(base.assign(**{f.name: v})) for v in grid])
            assert (np.diff(p, axis=0) * f.monotone >= -1e-12).all(), f.name


def test_saved_model_gives_the_same_answers(fitted, tmp_path):
    model, x, _ = fitted
    model.save(tmp_path)
    np.testing.assert_allclose(RiskModel.load(tmp_path).predict(x), model.predict(x), rtol=1e-9)


def test_a_model_for_other_features_is_refused(fitted, tmp_path):
    fitted[0].save(tmp_path)
    meta = tmp_path / "calibration.json"
    meta.write_text(meta.read_text().replace("prior_wins", "something_else"))
    with pytest.raises(ValueError, match="different feature list"):
        RiskModel.load(tmp_path)


def test_reasons_agree_with_the_direction_of_the_effect(fitted):
    model, x, _ = fitted
    text = {f.name: f for f in FEATURES}
    for reasons in model.explain(x[x.prior_wins > 0].head(20)):
        assert 1 <= len(reasons) <= 3
        for r in reasons:
            assert r.text == (text[r.feature].raises if r.effect > 0 else text[r.feature].lowers)


def test_a_newcomer_is_not_described_as_if_it_had_a_history(fitted):
    model, x, _ = fitted
    newcomers = x[x.prior_wins == 0]
    texts = {r.text for reasons in model.explain(newcomers, top=len(FEATURES)) for r in reasons}
    for name in ("days_since_last", "size_jump", "load_90d", "prior_discount"):
        f = next(f for f in FEATURES if f.name == name)
        assert f.missing and not {f.raises, f.lowers} & texts


def test_missing_history_is_scored_not_crashed(fitted):
    model, x, _ = fitted
    blank = pd.DataFrame([{c: np.nan for c in x.columns}])
    assert 0 < model.predict(blank)[0] < 1


def test_offer_shrinks_with_risk_and_stops_at_break_even():
    terms = Terms()
    be = terms.break_even
    offers = [make_offer(p, 1_000_000, terms) for p in (0, be * 0.5, be * 0.9, be, 1)]
    assert [o.grade for o in offers] == ["A", "B", "C", "D", "D"]
    assert [o.advance for o in offers] == [700_000, 500_000, 300_000, 0, 0]
    assert all(o.expected_profit > 0 for o in offers[:3])
    assert expected_profit(be, 1_000_000, terms) == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("p, amount", [(-0.1, 100), (1.1, 100), (float("nan"), 100), (0.1, 0)])
def test_offer_rejects_nonsense(p, amount):
    with pytest.raises(ValueError):
        make_offer(p, amount)


def test_metrics_on_cases_with_a_known_answer():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1.0])
    score = np.arange(10)[::-1].astype(float)
    assert recall_at(y, score, 0.1) == 0.5
    curve = profit_curve(y, score, np.full(10, 100.0), Terms(), points=10)
    assert curve.profit.iloc[0] == 0 and curve.profit.iloc[1] < 0 < curve.profit.iloc[9] - curve.profit.iloc[1]
    v = np.random.default_rng(0).normal(size=5_000)
    assert drift(v, v) == pytest.approx(0, abs=1e-9) and drift(v, v + 1) > 0.25


def test_bootstrap_resamples_whole_suppliers():
    rng = np.random.default_rng(0)
    supplier = np.repeat(np.arange(60), 20)
    y = np.repeat((np.arange(60) % 6 == 0).astype(float), 20)
    s = y + rng.normal(size=60).repeat(20)
    by_supplier = supplier_bootstrap(y, {"m": s}, supplier, rounds=60)["m"]["roc_auc"]
    by_deal = supplier_bootstrap(y, {"m": s}, np.arange(len(y)), rounds=60)["m"]["roc_auc"]
    assert by_supplier[1] - by_supplier[0] > 2 * (by_deal[1] - by_deal[0])
