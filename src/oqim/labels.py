"""Outcome: did the tax-risk list flag the supplier in the wave that followed the deal?

The list grew in two waves. Each wave gives one honest experiment: take the companies that were
winning contracts and were not flagged yet, freeze what was known, and see whom the wave flagged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Wave:
    start: pd.Timestamp  # nothing from this moment on may be used as an input
    end: pd.Timestamp
    lookback_days: int = 365


TRAIN_WAVE = Wave(pd.Timestamp("2023-01-18"), pd.Timestamp("2023-04-12"))
TEST_WAVE = Wave(pd.Timestamp("2024-06-25"), pd.Timestamp("2024-06-26"))
REGISTRY_WAVE = Wave(pd.Timestamp("2025-09-23"), pd.Timestamp("2026-12-01"))  # dishonest-supplier registry


def label_deals(deals: pd.DataFrame, flags: pd.DataFrame, wave: Wave) -> pd.Series:
    """1.0 if the supplier was flagged in the wave, 0.0 if not, NaN if the deal is not part of it.

    ``flags`` has ``supplier`` and ``flagged_on``. NaN covers deals outside the year before the wave,
    suppliers flagged earlier, and sole proprietors: the list has only companies, so calling a sole
    proprietor "not flagged" would teach the model that they are safe.
    """
    first = deals["supplier"].map(flags.groupby("supplier")["flagged_on"].min())
    recent = (deals["ts"] < wave.start) & (deals["ts"] >= wave.start - pd.Timedelta(days=wave.lookback_days))
    eligible = recent & deals["is_company"] & ~(first < wave.start)
    y = pd.Series(((first >= wave.start) & (first < wave.end)).astype(float), deals.index)
    return y.where(eligible)


def latest_per_supplier(deals: pd.DataFrame, mask: pd.Series) -> np.ndarray:
    """Keep one row per supplier, its last deal, so that a company with 200 deals is judged once."""
    return (mask & ~deals["supplier"].where(mask).duplicated(keep="last")).to_numpy()


def split_suppliers(supplier: pd.Series, share: float = 0.25, seed: int = 0) -> np.ndarray:
    """True for the deals of a random ``share`` of suppliers. A supplier is never on both sides."""
    unique = np.sort(supplier.unique().astype(str))
    held_out = np.random.default_rng(seed).permutation(unique)[: round(len(unique) * share)]
    return supplier.isin(held_out).to_numpy()
