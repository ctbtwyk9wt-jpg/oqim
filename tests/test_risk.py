import numpy as np
import pandas as pd
import pytest

from oqim.evaluate import auc_within, calibration_error, drift, profit_curve, recall_at, supplier_bootstrap
from oqim.features import FEATURES, build_features
from oqim.policy import Terms, expected_profit, make_offer
from oqim.risk import RiskModel


@pytest.fixture(scope="module")
def fitted(deals):
    """Planted signal: newcomers with deep discounts fail more often."""
    x = build_features(deals)
    z = -3 + 4 * x["discount"] - 0.4 * np.log1p(x["wins"])
    y = (np.random.default_rng(1).random(len(x)) < 1 / (1 + np.exp(-z))).astype(float)
    a, b = int(len(x) * 0.6), int(len(x) * 0.8)
    return RiskModel.train(x[:a], y[:a], x[a:b], y[a:b]), x[b:], y[b:]


def test_probabilities_are_calibrated_on_later_deals(fitted):
    model, x, y = fitted
    p = model.predict(x)
    assert abs(p.mean() - y.mean()) < 0.02
    assert calibration_error(y, p, bins=5) < 0.04


def test_recalibration_moves_the_level_and_keeps_the_order(fitted):
    model, x, y = fitted
    rare = y * (np.random.default_rng(0).random(len(y)) < 0.2)
    p, q = model.predict(x), model.recalibrate(x, rare).predict(x)
    assert q.mean() == pytest.approx(rare.mean(), abs=1e-6)
    np.testing.assert_array_equal(np.argsort(p, kind="stable"), np.argsort(q, kind="stable"))


def test_saved_model_gives_the_same_answers(fitted, tmp_path):
    model, x, _ = fitted
    model.save(tmp_path)
    np.testing.assert_allclose(RiskModel.load(tmp_path).predict(x), model.predict(x), rtol=1e-9)


def test_a_model_for_other_features_is_refused(fitted, tmp_path):
    fitted[0].save(tmp_path)
    meta = tmp_path / "calibration.json"
    meta.write_text(meta.read_text().replace("wins", "something_else"))
    with pytest.raises(ValueError, match="different feature list"):
        RiskModel.load(tmp_path)


def test_reasons_state_facts_and_admit_missing_history(fitted):
    model, x, _ = fitted
    newcomer = x[x.wins == 0].head(1)
    texts = {r.feature: r.text for r in model.explain(newcomer, top=len(FEATURES))[0]}
    for name in {"idle_days", "size_jump", "usual_discount", "category_share"} & set(texts):
        assert texts[name] == "No contract in the last year"
    described = {f.name: f for f in FEATURES}
    assert described["value_log"].describe(8.0) == "100M UZS of contracts in the last year"
    assert described["size_jump"].describe(1.0) == "10.0 times its largest contract of the year"
    assert [described["is_budget"].describe(v) for v in (0, 1)] == ["Corporate customer", "State-funded customer"]
    assert described["wins"].describe(3) == "3 contracts in the last year"
    assert len(model.explain(x.head(5), top=3)[0]) <= 3


def test_missing_history_is_scored_not_crashed(fitted):
    model, x, _ = fitted
    blank = pd.DataFrame([{c: np.nan for c in x.columns}])
    assert 0 < model.predict(blank)[0] < 1


def test_offer_shrinks_with_risk_and_stops_at_break_even():
    terms = Terms()
    be = terms.break_even
    offers = [make_offer(p, 1_000_000, 10**9, terms) for p in (0, be * 0.5, be * 0.9, be, 1)]
    assert [o.decision for o in offers] == ["approve"] * 3 + ["decline"] * 2
    assert [(o.grade, o.advance) for o in offers[:3]] == [("A", 700_000), ("B", 500_000), ("C", 300_000)]
    assert all(o.expected_profit > 0 and not o.limited_by_record for o in offers[:3])
    assert expected_profit(be, 1_000_000, terms) == pytest.approx(0, abs=1e-6)


def test_a_newcomer_never_gets_an_automatic_offer_however_low_the_score():
    offer = make_offer(0.0, 1_000_000, largest_past=0)
    assert (offer.decision, offer.advance, offer.approved) == ("review", 0, False)


def test_advance_never_exceeds_the_largest_past_contract():
    offer = make_offer(0.0, 1_000_000, largest_past=50_000)
    assert (offer.advance, offer.fee, offer.limited_by_record) == (50_000, 2_000, True)


@pytest.mark.parametrize(
    "p, amount, past", [(-0.1, 100, 1), (1.1, 100, 1), (float("nan"), 100, 1), (0.1, 0, 1), (0.1, 1, -1)]
)
def test_offer_rejects_nonsense(p, amount, past):
    with pytest.raises(ValueError):
        make_offer(p, amount, past)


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


def test_auc_within_groups_ignores_what_the_group_alone_explains():
    rng = np.random.default_rng(0)
    group = rng.integers(0, 5, 4_000)
    y = (rng.random(4_000) < group / 5).astype(float)
    assert auc_within(y, group.astype(float), group) == 0.5  # the score is only the group
    assert auc_within(y, y, group) == 1.0
