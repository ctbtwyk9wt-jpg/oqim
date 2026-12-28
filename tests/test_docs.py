"""The numbers in the README must be the numbers in the report."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
REPORT = json.loads((ROOT / "reports" / "metrics.json").read_text())
README = (ROOT / "README.md").read_text()
CARD = (ROOT / "docs" / "model-card.md").read_text()


def test_ranking_table_matches_the_report():
    rows = [line for line in README.splitlines() if line.startswith("|") and "–" in line]
    assert len(rows) == len(REPORT["ranking"]) == 4
    for row, metrics in zip(rows, REPORT["ranking"].values(), strict=True):
        auc, pr, top = metrics["roc_auc"], metrics["pr_auc"]["value"], metrics["recall_top_10pct"]["value"]
        expected = [auc["value"], *auc["ci95"], pr]
        assert re.findall(r"\d\.\d{3}", row) == [f"{v:.3f}" for v in expected]
        assert row.rstrip("| ").endswith(f" {top:.0%}")


def test_the_uncomfortable_numbers_are_in_the_text():
    robust = REPORT["robustness"]
    assert f"{robust['roc_auc_among_companies_of_the_same_age']:.3f}" in README
    assert f"{robust['suppliers_never_seen_in_training']['roc_auc']:.3f}" in README
    best = REPORT["policy"]["best_profit_at_a_flat_advance_uzs"]
    assert f"{best['age'] / 1e9:.2f}" in README and f"{best['model'] / 1e9:.2f}" in README
    assert f"only {REPORT['dishonest_supplier_registry']['listed_later']} were later put" in CARD
