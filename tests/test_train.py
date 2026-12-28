import numpy as np
import pandas as pd
import pytest

from oqim.features import build_features
from oqim.labels import TEST_WAVE, TRAIN_WAVE
from oqim.train import draw, evaluate, registry_check


def planted_flags(deals: pd.DataFrame) -> pd.DataFrame:
    """Suppliers whose last deal before a wave had a deep price cut are usually flagged in it."""
    x, rng, parts = build_features(deals), np.random.default_rng(5), []
    for wave in (TRAIN_WAVE, TEST_WAVE):
        last = deals[deals.ts < wave.start].drop_duplicates("supplier", keep="last")
        hit = (x.discount[last.index] > 0.35) & (rng.random(len(last)) < 0.8)
        parts.append(pd.DataFrame({"supplier": last.supplier[hit], "flagged_on": wave.start}))
    return pd.concat(parts)


def test_end_to_end_finds_a_planted_signal(deals, tmp_path):
    model, report, tables = evaluate(deals, planted_flags(deals), rounds=30)
    auc = report["ranking"]["model"]["roc_auc"]
    assert auc["ci95"][0] > 0.55 and auc["ci95"][0] <= auc["value"] <= auc["ci95"][1]
    sets = report["sets"]
    assert sets["fit"]["to"] < str(TRAIN_WAVE.start.date()) <= sets["test"]["from"]
    assert sets["test"]["rows"] == sets["test"]["suppliers"]
    few = pd.DataFrame({"supplier": deals.supplier.tail(3), "flagged_on": pd.Timestamp("2026-07-01")})
    assert "roc_auc" not in registry_check(model, deals, few)  # three cases are not evidence
    draw(report, tables, tmp_path)
    assert {f.name for f in tmp_path.iterdir()} == {"calibration.png", "profit.png"}


def test_refuses_to_judge_a_model_on_too_few_flags(deals):
    with pytest.raises(ValueError, match="too few"):
        evaluate(deals, planted_flags(deals).head(3))
