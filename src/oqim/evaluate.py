"""Judge scores the way a lender would: ranking, calibration, and money."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from oqim.policy import Terms, expected_profit


def recall_at(y: np.ndarray, score: np.ndarray, share: float) -> float:
    """Share of all failures found among the riskiest ``share`` of deals."""
    k = max(1, round(len(y) * share))
    return float(y[np.argsort(-score, kind="stable")[:k]].sum() / y.sum())


def ranking_metrics(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
        "recall_top_5pct": recall_at(y, score, 0.05),
        "recall_top_10pct": recall_at(y, score, 0.10),
    }


def auc_within(y: np.ndarray, score: np.ndarray, group: np.ndarray) -> float:
    """ROC AUC that only compares pairs from the same group, so the group itself earns nothing."""
    won = pairs = 0.0
    for idx in pd.Series(np.arange(len(y))).groupby(group).indices.values():
        n = y[idx].sum() * (1 - y[idx]).sum()
        if n:
            won += roc_auc_score(y[idx], score[idx]) * n
            pairs += n
    return float(won / pairs) if pairs else float("nan")


def supplier_bootstrap(
    y: np.ndarray, scores: dict[str, np.ndarray], supplier: np.ndarray, rounds: int = 300, seed: int = 0
) -> dict[str, dict[str, tuple[float, float]]]:
    """95% intervals from resampling suppliers, not deals: deals of one supplier are not independent."""
    rng = np.random.default_rng(seed)
    groups = [np.asarray(i) for i in pd.Series(np.arange(len(y))).groupby(supplier).indices.values()]
    bad = [g for g in groups if y[g].any()]
    good = [g for g in groups if not y[g].any()]
    draws: dict[str, dict[str, list[float]]] = {name: {} for name in scores}
    for _ in range(rounds):
        idx = np.concatenate([part[i] for part in (bad, good) for i in rng.integers(0, len(part), len(part))])
        for name, score in scores.items():
            for metric, value in ranking_metrics(y[idx], score[idx]).items():
                draws[name].setdefault(metric, []).append(value)
    return {
        name: {m: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) for m, v in metrics.items()}
        for name, metrics in draws.items()
    }


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Predicted against observed failure rate in equally sized groups, riskiest last."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    group = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    table = pd.DataFrame({"group": group, "p": p, "y": y}).groupby("group")
    return table.agg(predicted=("p", "mean"), observed=("y", "mean"), deals=("y", "size"), failures=("y", "sum"))


def calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    t = calibration_table(y, p, bins)
    return float((abs(t.predicted - t.observed) * t.deals).sum() / t.deals.sum())


def realised_profit(y: np.ndarray, advance: np.ndarray, terms: Terms) -> np.ndarray:
    """What each advance earned once the outcome is known."""
    return np.array([expected_profit(float(yi), a, terms) for yi, a in zip(y, advance, strict=True)])


def profit_curve(y: np.ndarray, score: np.ndarray, amount: np.ndarray, terms: Terms, points: int = 50) -> pd.DataFrame:
    """Total profit if the safest ``approved`` share of deals each gets the same advance rate."""
    order = np.argsort(score, kind="stable")
    total = np.concatenate([[0.0], np.cumsum(realised_profit(y, amount * terms.advance_rates[0], terms)[order])])
    share = np.linspace(0, 1, points + 1)
    return pd.DataFrame({"approved": share, "profit": total[np.round(share * len(y)).astype(int)]})


def drift(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index. Above roughly 0.25 the feature has moved a lot. NaN is its own bin."""
    edges = np.unique(np.nanquantile(expected, np.linspace(0, 1, bins + 1)[1:-1]))

    def shares(v: np.ndarray) -> np.ndarray:
        code = np.where(np.isnan(v), len(edges) + 1, np.searchsorted(edges, v, "right"))
        return np.bincount(code, minlength=len(edges) + 2) / len(v) + 1e-4

    a, b = shares(np.asarray(expected, float)), shares(np.asarray(actual, float))
    return float(((b - a) * np.log(b / a)).sum())
