"""Train on real deals and write the report. ``python -m oqim.train``"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from oqim.data import load_deals
from oqim.evaluate import (
    calibration_error,
    calibration_table,
    drift,
    profit_curve,
    ranking_metrics,
    realised_profit,
    supplier_bootstrap,
)
from oqim.features import FEATURE_NAMES, build_features
from oqim.labels import HORIZON_DAYS, label_deals, time_split
from oqim.policy import Terms, make_offer
from oqim.risk import RiskModel, logistic_scores, rule_score, supplier_weights

INK, MUTED, GRID, BLUE, ORANGE, AQUA = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230", "#00b894"
NAMES = {"model": "Oqim model", "logistic": "Logistic regression", "rule": "Hand-written rule"}
COLORS = {"model": BLUE, "logistic": ORANGE, "rule": AQUA}


def evaluate(
    deals: pd.DataFrame, listings: pd.DataFrame, snapshot: pd.Timestamp, test_start: pd.Timestamp, rounds: int = 300
) -> tuple[RiskModel, dict, dict[str, pd.DataFrame]]:
    x = build_features(deals)
    y = label_deals(deals, listings, snapshot)
    split = time_split(deals, y, test_start)
    fit, cal, test = split.fit, split.calibrate, split.test
    for name, part in (("fit", fit), ("calibrate", cal), ("test", test)):
        if y[part].sum() < 10:
            raise ValueError(f"only {int(y[part].sum())} failures in the {name} period: too few to learn or judge")

    weight = supplier_weights(deals["supplier"][fit])
    model = RiskModel.train(x[fit], y[fit].to_numpy(), weight, x[cal], y[cal].to_numpy())
    p, yt = model.predict(x[test]), y[test].to_numpy()
    scores = {
        "model": p,
        "logistic": logistic_scores(x[fit], y[fit].to_numpy(), weight, x[test]),
        "rule": rule_score(x[test]),
    }
    intervals = supplier_bootstrap(yt, scores, deals["supplier"][test].to_numpy(), rounds)

    terms = Terms()
    amount = deals["price"][test].to_numpy()
    offers = [make_offer(pi, max(1, round(a * 100)), terms) for pi, a in zip(p, amount, strict=True)]
    advance = np.array([o.advance / 100 for o in offers])
    everyone = amount * terms.advance_rates[0]
    curves = {k: profit_curve(yt, s, amount, terms) for k, s in scores.items()}

    def part_summary(mask: np.ndarray) -> dict:
        d = deals[mask]
        bad = d["supplier"][y[mask] == 1]
        return {
            "from": str(d["ts"].min().date()),
            "to": str(d["ts"].max().date()),
            "deals": len(d),
            "suppliers": int(d["supplier"].nunique()),
            "failures": len(bad),
            "failed_suppliers": int(bad.nunique()),
        }

    report = {
        "snapshot": str(snapshot.date()),
        "horizon_days": HORIZON_DAYS,
        "deals_total": len(deals),
        "listed_suppliers_with_deals": int(
            deals["supplier"].isin(listings["supplier"]).groupby(deals["supplier"]).any().sum()
        ),
        "periods": {"fit": part_summary(fit), "calibrate": part_summary(cal), "test": part_summary(test)},
        "ranking": {
            k: {m: {"value": v, "ci95": intervals[k][m]} for m, v in ranking_metrics(yt, s).items()}
            for k, s in scores.items()
        },
        "calibration": {
            "predicted_rate": float(p.mean()),
            "observed_rate": float(yt.mean()),
            "expected_calibration_error": calibration_error(yt, p),
        },
        "policy": {
            "terms": terms.__dict__ | {"break_even": terms.break_even},
            "approved_share": float((advance > 0).mean()),
            "failures_among_approved": int(yt[advance > 0].sum()),
            "profit_uzs": float(realised_profit(yt, advance, terms).sum()),
            "profit_if_everyone_is_approved_uzs": float(realised_profit(yt, everyone, terms).sum()),
        },
        "drift_psi": dict(
            sorted(
                ((c, round(drift(x[c][fit].to_numpy(), x[c][test].to_numpy()), 3)) for c in FEATURE_NAMES),
                key=lambda kv: -kv[1],
            )
        ),
        "importance_gain": dict(
            sorted(
                zip(FEATURE_NAMES, map(float, model.booster.feature_importance("gain").round(1)), strict=True),
                key=lambda kv: -kv[1],
            )
        ),
    }
    return model, report, {"calibration": calibration_table(yt, p), **curves}


def _axes(title: str, xlabel: str, ylabel: str) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    fig.suptitle(title, x=0.015, ha="left", fontsize=12, fontweight="bold", color=INK)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    return fig, ax


def draw(report: dict, tables: dict[str, pd.DataFrame], folder: Path) -> None:
    t = tables["calibration"] * [100, 100, 1, 1]
    fig, ax = _axes(
        "Predicted and observed failures, ten equal groups of test deals", "Predicted failure rate, %", "Observed, %"
    )
    top = max(t.predicted.max(), t.observed.max()) * 1.1
    ax.plot([0, top], [0, top], color=MUTED, linewidth=1.5, dashes=(4, 3))
    ax.annotate(
        "perfect calibration", (top * 0.72, top * 0.72), xytext=(6, -12), textcoords="offset points", color=MUTED
    )
    ax.plot(t.predicted, t.observed, "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
    fig.tight_layout()
    fig.savefig(folder / "calibration.png")
    plt.close(fig)

    fig, ax = _axes(
        "Profit on the test period as more deals are approved, safest first",
        "Share of deals approved, %",
        "Billion UZS",
    )
    for name in ("rule", "logistic", "model"):
        c = tables[name]
        ax.plot(c.approved * 100, c.profit / 1e9, color=COLORS[name], linewidth=2, label=NAMES[name])
    ax.axhline(0, color="#c2c2c2", linewidth=1)
    ax.legend(frameon=False, labelcolor=INK, loc="best")
    fig.tight_layout()
    fig.savefig(folder / "profit.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deals", type=Path, default=Path("data/raw/deals_pages.jsonl"))
    ap.add_argument("--listings", type=Path, default=Path("data/raw/listings.csv"))
    ap.add_argument("--snapshot", type=pd.Timestamp, required=True, help="the day the registry was downloaded")
    ap.add_argument("--test-start", type=pd.Timestamp, default=pd.Timestamp("2025-01-01"))
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args()
    listings = pd.read_csv(args.listings, dtype={"supplier": str}, parse_dates=["listed_on"])
    model, report, tables = evaluate(load_deals(args.deals), listings, args.snapshot, args.test_start)
    model.save(args.out / "artifacts" / "model")
    reports = args.out / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    draw(report, tables, reports)
    print(json.dumps({k: report[k] for k in ("periods", "ranking", "calibration", "policy")}, indent=2))


if __name__ == "__main__":
    main()
