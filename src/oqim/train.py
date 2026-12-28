"""Train on real deals and write the report. ``python -m oqim.train``"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from oqim.data import load_deals
from oqim.evaluate import (
    auc_within,
    calibration_error,
    calibration_table,
    drift,
    profit_curve,
    ranking_metrics,
    realised_profit,
    supplier_bootstrap,
)
from oqim.features import FEATURE_NAMES, build_features, largest_past_contract
from oqim.labels import REGISTRY_WAVE, TEST_WAVE, TRAIN_WAVE, Wave, label_deals, latest_per_supplier, split_suppliers
from oqim.policy import Terms, make_offer
from oqim.risk import PARAMS, ROUNDS, RiskModel, logistic_scores, rule_score

INK, MUTED, GRID, BLUE, ORANGE, AQUA = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230", "#00b894"
NAMES = {"model": "Oqim model", "age": "Registration age alone", "rule": "Hand-written rule"}
COLORS = {"model": BLUE, "age": ORANGE, "rule": AQUA}


def evaluate(
    deals: pd.DataFrame,
    flags: pd.DataFrame,
    train_wave: Wave = TRAIN_WAVE,
    test_wave: Wave = TEST_WAVE,
    rounds: int = 500,
) -> tuple[RiskModel, dict, dict[str, pd.DataFrame]]:
    x = build_features(deals)
    y_train, y_test = (label_deals(deals, flags, w) for w in (train_wave, test_wave))
    held_out = split_suppliers(deals["supplier"])
    known = y_train.notna()
    fit = latest_per_supplier(deals, known & ~held_out)
    cal = latest_per_supplier(deals, known & held_out)
    test = latest_per_supplier(deals, y_test.notna())
    for name, y, part in (("fit", y_train, fit), ("calibration", y_train, cal), ("test", y_test, test)):
        if y[part].sum() < 10:
            raise ValueError(f"only {int(y[part].sum())} flagged rows in the {name} set: too few to learn or judge")

    y_fit, yt = y_train[fit].to_numpy(), y_test[test].to_numpy()
    model = RiskModel.train(x[fit], y_fit, x[cal], y_train[cal].to_numpy())
    p = model.predict(x[test])
    scores = {
        "model": p,
        "logistic": logistic_scores(x[fit], y_fit, x[test]),
        "age": x["tin_newness"][test].fillna(0).to_numpy(),
        "rule": rule_score(x[test]),
    }
    intervals = supplier_bootstrap(yt, scores, deals["supplier"][test].to_numpy(), rounds)

    # The share of flagged suppliers differs between the waves, so the level of the probabilities is
    # expected to be off even if the order is right. Move the level on one half of the test suppliers
    # and judge it on the other, both ways: no supplier is judged with a level it helped to set.
    half = split_suppliers(deals["supplier"][test], share=0.5, salt="level")
    updated = np.empty_like(p)
    for judge in (half, ~half):
        updated[judge] = model.recalibrate(x[test][~judge], yt[~judge]).predict(x[test][judge])

    terms = Terms()
    amount = deals["price"][test].to_numpy()

    curves = {k: profit_curve(yt, s, amount, terms) for k, s in scores.items()}

    def outcome(largest_past: np.ndarray) -> dict:
        offers = [
            make_offer(q, max(1, round(a * 100)), round(big * 100), terms)
            for q, a, big in zip(updated, amount, largest_past, strict=True)
        ]
        decision = np.array([o.decision for o in offers])
        advance = np.array([o.advance / 100 for o in offers])
        groups = {
            d: {"share": float((decision == d).mean()), "flagged": float(yt[decision == d].mean())}
            for d in ("approve", "review", "decline")
            if (decision == d).any()
        }
        return groups | {"profit_uzs": float(realised_profit(yt, advance, terms).sum())}

    def summary(y: pd.Series, part: np.ndarray) -> dict:
        d = deals[part]
        return {
            "from": str(d["ts"].min().date()),
            "to": str(d["ts"].max().date()),
            "rows": len(d),
            "suppliers": int(d["supplier"].nunique()),
            "flagged_suppliers": int(d["supplier"][y[part] == 1].nunique()),
        }

    report = {
        "deals_total": len(deals),
        "sets": {
            "fit": summary(y_train, fit),
            "calibration": summary(y_train, cal),
            "test": summary(y_test, test),
        },
        "ranking": {
            k: {m: {"value": v, "ci95": intervals[k][m]} for m, v in ranking_metrics(yt, s).items()}
            for k, s in scores.items()
        },
        "robustness": robustness(x, y_train, fit, deals["supplier"][known], deals["supplier"][test], test, yt, p),
        "calibration": {
            name: {
                "predicted_rate": float(q.mean()),
                "observed_rate": float(yt.mean()),
                "expected_calibration_error": calibration_error(yt, q),
            }
            for name, q in (("as_trained", p), ("after_base_rate_update", updated))
        },
        "policy": {
            "terms": terms.__dict__ | {"break_even": terms.break_even},
            "model_alone": outcome(np.full(len(yt), 1e15)),
            "model_and_track_record": outcome(largest_past_contract(x[test])),
            "advance_to_everyone_profit_uzs": float(realised_profit(yt, amount * terms.advance_rates[0], terms).sum()),
            "best_profit_at_a_flat_advance_uzs": {k: float(c["profit"].max()) for k, c in curves.items()},
        },
        "drift_psi": _ranked({c: drift(x[c][fit].to_numpy(), x[c][test].to_numpy()) for c in FEATURE_NAMES}),
        "importance_gain": _ranked(dict(zip(FEATURE_NAMES, model.booster.feature_importance("gain"), strict=True))),
    }
    # The model that is shipped keeps the trees and takes the level of the newest wave.
    return model.recalibrate(x[test], yt), report, {"calibration": calibration_table(yt, updated), **curves}


def robustness(
    x: pd.DataFrame,
    y_train: pd.Series,
    fit: np.ndarray,
    trained_on: pd.Series,
    supplier: pd.Series,
    test: np.ndarray,
    yt: np.ndarray,
    p: np.ndarray,
) -> dict:
    """Ways in which a good AUC could be misleading, each with its own number."""
    seen = supplier.isin(trained_on.unique()).to_numpy()
    age_block = x["tin_newness"][test].fillna(-1).floordiv(1).to_numpy()  # about one million TINs
    rng, chance = np.random.default_rng(0), []
    for _ in range(5):
        shuffled = lgb.train(PARAMS, lgb.Dataset(x[fit], rng.permutation(y_train[fit].to_numpy())), ROUNDS)
        chance.append(ranking_metrics(yt, np.asarray(shuffled.predict(x[test])))["roc_auc"])

    def part(mask: np.ndarray) -> dict:
        flagged = int(yt[mask].sum())
        auc = ranking_metrics(yt[mask], p[mask])["roc_auc"] if 0 < flagged < mask.sum() else None
        return {"suppliers": int(mask.sum()), "flagged": flagged, "roc_auc": auc}

    return {
        "suppliers_never_seen_in_training": part(~seen),
        "suppliers_seen_in_training": part(seen),
        "roc_auc_among_companies_of_the_same_age": auc_within(yt, p, age_block),
        "roc_auc_with_shuffled_training_labels": float(np.mean(chance)),
    }


def registry_check(model: RiskModel, deals: pd.DataFrame, registry: pd.DataFrame, wave: Wave = REGISTRY_WAVE) -> dict:
    """Does the score say anything about companies later put on the registry of dishonest suppliers?

    The registry is court-confirmed but tiny, and the model has never seen it. This is a question asked
    once, not a target to tune for.
    """
    y = label_deals(deals, registry, wave)
    last = latest_per_supplier(deals, y.notna())
    yt, score = y[last].to_numpy(), model.predict(build_features(deals)[last])
    result = {"suppliers": len(yt), "listed_later": int(yt.sum())}
    if yt.sum() >= 5:
        ci = supplier_bootstrap(yt, {"m": score}, deals["supplier"][last].to_numpy())["m"]["roc_auc"]
        result["roc_auc"] = {"value": ranking_metrics(yt, score)["roc_auc"], "ci95": ci}
    return result


def _ranked(values: dict[str, float]) -> dict[str, float]:
    return {k: round(float(v), 3) for k, v in sorted(values.items(), key=lambda kv: -kv[1])}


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
        "Predicted and observed flags, ten equal groups of test suppliers (level updated)",
        "Predicted share flagged, %",
        "Observed, %",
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
        "Profit on the test wave under illustrative terms, safest suppliers first",
        "Share of suppliers approved, %",
        "Billion UZS",
    )
    for name in ("rule", "age", "model"):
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
    ap.add_argument("--flags", type=Path, default=Path("data/raw/tax_risk.csv"))
    ap.add_argument("--registry", type=Path, default=Path("data/raw/registry.csv"))
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args()
    flags, registry = (
        pd.read_csv(path, dtype={"supplier": str}, parse_dates=["flagged_on"]) for path in (args.flags, args.registry)
    )
    deals = load_deals(args.deals)
    model, report, tables = evaluate(deals, flags)
    report["dishonest_supplier_registry"] = registry_check(model, deals, registry)
    model.save(args.out / "artifacts" / "model")
    reports = args.out / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    draw(report, tables, reports)
    print(json.dumps({k: report[k] for k in report if k not in ("drift_psi", "importance_gain")}, indent=2))


if __name__ == "__main__":
    main()
