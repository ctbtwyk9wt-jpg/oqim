import numpy as np
import pandas as pd
import pytest

from oqim.data import clean_deals


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    """A made-up feed with the same columns as the real one. Used only in tests."""
    rng = np.random.default_rng(7)
    n = 6_000
    supplier = rng.zipf(1.35, n) % 1_500
    start = 10 ** rng.uniform(5.5, 9, n)
    ts = pd.Timestamp("2022-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 1_700 * 24, n)), unit="h")
    return pd.DataFrame(
        {
            "deal_id": np.arange(n) + 1,
            "deal_date": ts.strftime("%Y-%m-%dT%H:%M:%S"),
            "provider_inn": [str(300_000_000 + 1_000 * s) for s in supplier],
            "provider_name": [f"SUPPLIER {s} MCHJ" for s in supplier],
            "customer_inn": rng.integers(200_000_000, 200_000_150, n).astype(str),
            "category_name": rng.choice(["food", "paper", "repair"], n),
            "start_cost": start,
            "deal_cost": start * (1 - rng.beta(2, 5, n)),
            "pcp_count": rng.integers(1, 40, n),
            "is_budget": rng.integers(0, 2, n),
        }
    )


@pytest.fixture(scope="session")
def deals(raw) -> pd.DataFrame:
    return clean_deals(raw)
