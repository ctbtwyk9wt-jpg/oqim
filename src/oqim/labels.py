"""Outcome: was the supplier put on the public registry of dishonest suppliers soon after the deal?"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HORIZON_DAYS = 365


def label_deals(
    deals: pd.DataFrame, listings: pd.DataFrame, snapshot: pd.Timestamp, horizon_days: int = HORIZON_DAYS
) -> pd.Series:
    """1.0 / 0.0, or NaN when the outcome is unknown or the deal must not be used.

    ``listings`` has ``supplier`` and ``listed_on``. NaN covers deals whose window is still open at
    ``snapshot`` (calling them "good" would be wrong) and deals signed on or after the first listing.
    """
    horizon = pd.Timedelta(days=horizon_days)
    first = deals["supplier"].map(listings.groupby("supplier")["listed_on"].min())
    y = pd.Series(np.where((first > deals["ts"]) & (first <= deals["ts"] + horizon), 1.0, 0.0), deals.index)
    y[deals["ts"] + horizon > snapshot] = np.nan
    y[first <= deals["ts"]] = np.nan
    return y


@dataclass(frozen=True)
class Split:
    fit: np.ndarray
    calibrate: np.ndarray
    test: np.ndarray


def time_split(
    deals: pd.DataFrame,
    y: pd.Series,
    test_start: pd.Timestamp,
    calibration_days: int = 180,
    horizon_days: int = HORIZON_DAYS,
) -> Split:
    """Train only on what a lender would have known on ``test_start``.

    A deal enters training only if its whole outcome window closed before the test period begins, so
    there is a gap of ``horizon_days`` between the last training deal and the first test deal.
    """
    known = y.notna()
    last_train = test_start - pd.Timedelta(days=horizon_days)
    cal_start = last_train - pd.Timedelta(days=calibration_days)
    ts = deals["ts"]
    return Split(
        fit=(known & (ts < cal_start)).to_numpy(),
        calibrate=(known & (ts >= cal_start) & (ts < last_train)).to_numpy(),
        test=(known & (ts >= test_start)).to_numpy(),
    )
