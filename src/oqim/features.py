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
    name: str
    monotone: int  # +1: more of it can only raise the risk, -1: can only lower it, 0: free
    raises: str  # how a credit officer reads it when it raises the risk
    lowers: str
    missing: str = ""  # used instead of both when the value is unknown

    def text(self, value: float, effect: float) -> str:
        if self.missing and np.isnan(value):
            return self.missing
        return self.raises if effect > 0 else self.lowers


FEATURES = [
    Feature("discount", 0, "Price cut in this contract", "Price cut in this contract"),
    Feature("discount_gap", 0, "Price cut unlike others in this category", "Usual price cut for this category"),
    Feature("log_price", 0, "Contract size", "Contract size"),
    Feature("bids", 0, "How contested the auction was", "How contested the auction was"),
    Feature("is_budget", 0, "Type of customer", "Type of customer"),
    Feature("wins", 0, "Number of contracts in the last year", "Number of contracts in the last year"),
    Feature("value_log", 0, "Contract volume in the last year", "Contract volume in the last year"),
    Feature("tenure_days", 0, "Time since its first contract of the year", "Time since its first contract of the year"),
    Feature("idle_days", 0, "Pause since the last contract", "Works regularly", "First contract in a year"),
    Feature(
        "size_jump", 0, "Size against past contracts", "Size against past contracts", "No contract in a year"
    ),
    Feature("wins_quarter", 0, "Contracts taken in the last 90 days", "Contracts taken in the last 90 days"),
    Feature("customers", 0, "Number of different customers", "Number of different customers"),
    Feature("category_share", 0, "Experience in this category", "Experience in this category", "No contract in a year"),
    Feature("categories", 0, "Works in many unrelated categories", "Focused on few categories"),
    Feature("pair_wins", 0, "History with this customer", "History with this customer"),
    Feature("usual_discount", 0, "Its usual price cuts", "Its usual price cuts", "No contract in a year"),
    Feature("tin_newness", -1, "Recently registered company", "Registered long ago", "Registration age unknown"),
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
