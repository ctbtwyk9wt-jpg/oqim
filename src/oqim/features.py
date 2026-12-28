"""Point-in-time features: a deal only sees deals with a strictly earlier timestamp."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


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
    Feature("discount", 1, "Bid far below the starting price", "Price is close to the starting price"),
    Feature("discount_gap", 1, "Cut the price more than usual for this category", "Usual price cut for this category"),
    Feature("log_price", 0, "Contract size", "Contract size"),
    Feature("bids", 0, "Bidding was unusually intense", "Bidding was calm"),
    Feature("is_budget", 0, "Type of customer", "Type of customer"),
    Feature("is_person", 0, "Sole proprietor", "Registered company"),
    Feature("prior_wins", -1, "Few completed state contracts", "Long record of state contracts"),
    Feature("prior_value_log", -1, "Small total volume so far", "Large total volume so far"),
    Feature("days_since_first", -1, "New to state procurement", "Years of experience in procurement"),
    Feature("days_since_last", 0, "Long pause since the last contract", "Works regularly", "First state contract"),
    Feature(
        "size_jump",
        1,
        "Much larger than anything it has delivered",
        "Similar in size to past contracts",
        "No past contract to compare the size with",
    ),
    Feature("wins_90d", 0, "Many contracts taken at once", "Workload looks manageable"),
    Feature(
        "load_90d",
        1,
        "Recent workload is high for its record",
        "Recent workload fits its record",
        "No record to compare the workload with",
    ),
    Feature("prior_customers", -1, "Has served few customers", "Has served many customers"),
    Feature("new_category", 0, "First contract in this category", "Has worked in this category"),
    Feature("pair_wins", 0, "No history with this customer", "This customer has hired it before"),
    Feature(
        "prior_discount",
        1,
        "Habitually bids far below the start price",
        "Historically moderate price cuts",
        "No bidding history yet",
    ),
    Feature("tin_newness", -1, "Recently registered company", "Registered long ago", "Registration age unknown"),
]
FEATURE_NAMES = [f.name for f in FEATURES]


def _before(df: pd.DataFrame, by: list[str], value: pd.Series, how: str) -> pd.Series:
    """Cumulative ``how`` of ``value`` inside each group, over rows with a strictly earlier ``ts``."""
    keys = [df[k] for k in by]
    running = getattr(value.groupby(keys, sort=False), f"cum{how}")()
    earlier = running.groupby(keys, sort=False).shift(1)
    # Rows of a group that share a timestamp all take the value the first of them saw. Not
    # ``transform("first")``: it skips NaN and would leak a sibling's value into a first deal.
    position = pd.Series(np.arange(len(df)), index=df.index)
    first = position.groupby([*keys, df["ts"]], sort=False).transform("min")
    return pd.Series(earlier.to_numpy()[first.to_numpy()], index=df.index)


def _window_before(df: pd.DataFrame, value: pd.Series, days: int) -> np.ndarray:
    """Sum of ``value`` over the supplier's deals in ``[ts - days, ts)``."""
    out = np.zeros(len(df))
    ts = df["ts"].to_numpy("datetime64[ns]").astype("int64")
    val, width = value.to_numpy(float), days * 86_400 * 10**9
    for idx in df.groupby("supplier", sort=False).indices.values():
        t = ts[idx]
        total = np.concatenate([[0.0], np.cumsum(val[idx])])
        out[idx] = total[np.searchsorted(t, t, "left")] - total[np.searchsorted(t, t - width, "left")]
    return out


def build_features(deals: pd.DataFrame) -> pd.DataFrame:
    """``deals`` must come from ``clean_deals``, sorted by time. The index is preserved."""
    if not deals["ts"].is_monotonic_increasing:
        raise ValueError("deals must be sorted by ts")
    one = pd.Series(1.0, index=deals.index)
    sup = ["supplier"]
    x = pd.DataFrame(index=deals.index)
    for col in ("discount", "log_price", "bids", "is_budget"):
        x[col] = deals[col].astype(float)
    x["is_person"] = deals["is_person"].astype(float)

    cat_n = _before(deals, ["category"], one, "sum")
    x["discount_gap"] = deals["discount"] - _before(deals, ["category"], deals["discount"], "sum") / cat_n

    wins = _before(deals, sup, one, "sum").fillna(0)
    value = _before(deals, sup, deals["price"], "sum").fillna(0)
    x["prior_wins"] = wins
    x["prior_value_log"] = np.log10(1 + value)
    x["prior_discount"] = _before(deals, sup, deals["discount"], "sum") / wins.replace(0, np.nan)
    x["size_jump"] = deals["log_price"] - _before(deals, sup, deals["log_price"], "max")

    seconds = pd.Series(deals["ts"].to_numpy("datetime64[s]").astype("int64").astype(float), index=deals.index)
    x["days_since_first"] = ((seconds - _before(deals, sup, seconds, "min")) / 86_400).fillna(0)
    x["days_since_last"] = (seconds - _before(deals, sup, seconds, "max")) / 86_400

    x["wins_90d"] = _window_before(deals, one, 90)
    recent = _window_before(deals, deals["price"], 90)
    months = (x["days_since_first"] / 30).clip(lower=1)
    x["load_90d"] = np.log10(1 + recent + deals["price"]) - np.log10(1 + 3 * value / months)
    x.loc[wins == 0, "load_90d"] = np.nan

    for name, col in (("prior_customers", "customer"), ("new_category", "category")):
        first = (~deals.duplicated(["supplier", col])).astype(float)
        x[name] = _before(deals, sup, first, "sum").fillna(0)
    seen_category = _before(deals, ["supplier", "category"], one, "sum")
    x["new_category"] = seen_category.isna().astype(float)
    x["pair_wins"] = _before(deals, ["supplier", "customer"], one, "sum").fillna(0)

    # Company TINs are handed out in sequence, so the distance to the newest TIN seen so far is a
    # rough age. Personal TINs are not sequential in time and stay missing.
    tin = pd.to_numeric(deals["supplier_tin"], errors="coerce").astype(float)
    company = tin.where(tin.between(200_000_000, 399_999_999))
    x["tin_newness"] = (company.cummax().ffill() - company) / 1e6
    return x[FEATURE_NAMES]
