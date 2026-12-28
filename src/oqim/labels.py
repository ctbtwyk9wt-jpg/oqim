"""Outcome: did the tax-risk list flag the supplier in the wave that followed the deal?

The list grew in two waves. Each wave gives one honest experiment: take the companies that were
winning contracts and were not flagged yet, freeze what was known, and see whom the wave flagged.
"""

from __future__ import annotations

import hashlib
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


def split_suppliers(supplier: pd.Series, share: float = 0.25, salt: str = "split") -> np.ndarray:
    """True for the deals of a pseudo-random ``share`` of suppliers.

    The side depends only on the supplier's key, so a supplier is never on both sides and downloading
    more deals does not reshuffle the ones already there.
    """

    def position(key: str) -> float:
        return int.from_bytes(hashlib.sha256(f"{salt}|{key}".encode()).digest()[:8]) / 2**64

    sides = {key: position(key) < share for key in supplier.unique()}
    return supplier.map(sides).to_numpy(bool)
