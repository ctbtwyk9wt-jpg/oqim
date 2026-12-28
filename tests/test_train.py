import numpy as np
import pandas as pd
import pytest

from oqim.features import build_features
from oqim.train import draw, evaluate

SNAPSHOT, TEST_START = pd.Timestamp("2026-08-01"), pd.Timestamp("2025-01-01")


def test_end_to_end_beats_chance_on_a_planted_signal(deals, tmp_path):
    """Suppliers that bid very low get listed four months later. The pipeline must find that out."""
    x = build_features(deals)
    rng = np.random.default_rng(5)
    hit = (x["discount"] > 0.45) & (x["prior_wins"] < 12) & (rng.random(len(x)) < 0.6)
    listings = pd.DataFrame(
        {"supplier": deals["supplier"][hit], "listed_on": deals["ts"][hit] + pd.Timedelta(days=120)}
    ).drop_duplicates("supplier", keep="last")
    _, report, tables = evaluate(deals, listings, SNAPSHOT, TEST_START, rounds=30)
    auc = report["ranking"]["model"]["roc_auc"]
    assert auc["ci95"][0] > 0.5 and auc["ci95"][0] <= auc["value"] <= auc["ci95"][1]
    assert report["periods"]["fit"]["to"] < "2023-07-10" and report["periods"]["test"]["to"] <= "2025-08-01"
    draw(report, tables, tmp_path)
    assert {f.name for f in tmp_path.iterdir()} == {"calibration.png", "profit.png"}


def test_refuses_to_judge_a_model_on_too_few_failures(deals):
    listings = pd.DataFrame({"supplier": [deals.supplier[0]], "listed_on": [pd.Timestamp("2023-01-01")]})
    with pytest.raises(ValueError, match="too few"):
        evaluate(deals, listings, SNAPSHOT, TEST_START)
