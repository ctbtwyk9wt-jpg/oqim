"""Point-in-time features: a deal only sees deals with a strictly earlier timestamp.

History is limited to the previous year. Without a limit "number of past wins" would mean one thing in
2023, when the feed is a year old, and another in 2026, and the model would learn the age of the feed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

YEAR, QUARTER = (np.timedelta64(d, "D").astype("timedelta64[ns]").astype("int64") for d in (365, 90))
DAY = YEAR / 365


@dataclass(frozen=True)
class Feature:
    """``text`` states the fact and leaves the judgement to the model: which direction is risky was
    learned from the data, and it was not the one we had expected (see docs/model-card.md)."""

    name: str
    text: str
    missing: str = "No contract in the last year"
    unit: float | None = None  # set when the value is stored as log10: shown as 10**value / unit

    def describe(self, value: float) -> str:
        if np.isnan(value):
            return self.missing
        if self.unit:
            value = 10**value / self.unit
        no, _, yes = self.text.partition("|")  # "no|yes" describes a flag
        return (yes if yes and value else no).format(value)


FEATURES = [
    Feature("discount", "Won at {:.0%} below the starting price"),
    Feature("discount_gap", "Price cut differs from the category average by {:+.0%}", "New category"),
    Feature("log_price", "Contract of {:,.1f}M UZS", unit=1e6),
    Feature("bids", "{:.0f} bids in the auction"),
    Feature("is_budget", "Corporate customer|State-funded customer"),
    Feature("wins", "{:.0f} contracts in the last year"),
    Feature("value_log", "{:,.0f}M UZS of contracts in the last year", unit=1e6),
    Feature("tenure_days", "First contract of the year was {:.0f} days ago"),
    Feature("idle_days", "Previous contract was {:.0f} days ago"),
    Feature("size_jump", "{:.1f} times its largest contract of the year", unit=1),
    Feature("wins_quarter", "{:.0f} contracts in the last 90 days"),
    Feature("customers", "{:.0f} different customers in the last year"),
    Feature("category_share", "{:.0%} of its contracts were in this category"),
    Feature("categories", "Worked in {:.0f} categories in the last year"),
    Feature("pair_wins", "{:.0f} earlier contracts with this customer"),
    Feature("usual_discount", "Usually wins at {:.0%} below the starting price"),
    Feature("tin_newness", "TIN is {:.1f}M numbers behind the newest (a rough age)", "Registration age unknown"),
]
FEATURE_NAMES = [f.name for f in FEATURES]


def _category_discount(deals: pd.DataFrame, ts: np.ndarray) -> np.ndarray:
    """Mean discount in the deal's category over the previous year."""
    out = np.full(len(deals), np.nan)
    discount = deals["discount"].to_numpy()
    for idx in deals.groupby("category", sort=False).indices.values():
        t = ts[idx]
        total = np.concatenate([[0.0], np.cumsum(discount[idx])])
        lo, hi = np.searchsorted(t, t - YEAR), np.searchsorted(t, t)
        n = hi - lo
        out[idx] = np.where(n > 0, (total[hi] - total[lo]) / np.maximum(n, 1), np.nan)
    return out


def build_features(deals: pd.DataFrame) -> pd.DataFrame:
    """``deals`` must come from ``clean_deals``, sorted by time. The index is preserved."""
    if not deals["ts"].is_monotonic_increasing:
        raise ValueError("deals must be sorted by ts")
    ts = deals["ts"].to_numpy("datetime64[ns]").astype("int64")
    price, log_price, discount = (deals[c].to_numpy(float) for c in ("price", "log_price", "discount"))
    customer, category = (pd.factorize(deals[c])[0] for c in ("customer", "category"))
    f = {name: np.full(len(deals), np.nan) for name in FEATURE_NAMES}

    for idx in deals.groupby("supplier", sort=False).indices.values():
        t = ts[idx]
        # Row i sees rows lo[i]:hi[i] of its supplier. "left" keeps deals of the same moment out.
        lo, hi, recent = (np.searchsorted(t, v, "left") for v in (t - YEAR, t, t - QUARTER))
        for i, row in enumerate(idx):
            past = idx[lo[i] : hi[i]]
            n = len(past)
            f["wins"][row] = n
            f["wins_quarter"][row] = hi[i] - recent[i]
            f["value_log"][row] = np.log10(1 + price[past].sum())
            f["customers"][row] = len(set(customer[past].tolist()))
            f["categories"][row] = len(set(category[past].tolist()))
            f["pair_wins"][row] = np.count_nonzero(customer[past] == customer[row])
            f["tenure_days"][row] = 0.0
            if n:
                f["tenure_days"][row] = (ts[row] - ts[past[0]]) / DAY
                f["idle_days"][row] = (ts[row] - ts[past[-1]]) / DAY
                f["size_jump"][row] = log_price[row] - log_price[past].max()
                f["usual_discount"][row] = discount[past].mean()
                f["category_share"][row] = np.count_nonzero(category[past] == category[row]) / n

    f["discount"], f["log_price"] = discount, log_price
    f["discount_gap"] = discount - _category_discount(deals, ts)
    f["bids"], f["is_budget"] = deals["bids"].to_numpy(float), deals["is_budget"].to_numpy(float)
    # Company TINs look sequential, so the distance to the newest TIN seen so far is a rough age.
    tin = pd.to_numeric(deals["supplier_tin"], errors="coerce").astype(float)
    company = tin.where(tin.between(200_000_000, 399_999_999))
    f["tin_newness"] = ((company.cummax().ffill() - company) / 1e6).to_numpy()
    return pd.DataFrame(f, index=deals.index)


def largest_past_contract(x: pd.DataFrame) -> np.ndarray:
    """The supplier's largest contract of the last year in UZS, 0 if there was none."""
    return np.nan_to_num(10 ** (x["log_price"] - x["size_jump"]).to_numpy(float), nan=0.0)
