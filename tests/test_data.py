import numpy as np
import pandas as pd
import pytest

from oqim.data import clean_deals, is_person, normalize_name
from oqim.features import FEATURE_NAMES, build_features, largest_past_contract
from oqim.labels import TEST_WAVE, TRAIN_WAVE, label_deals, latest_per_supplier, split_suppliers


@pytest.mark.parametrize(
    "a, b",
    [
        ("YTT KARIMOV ALI VALI O‘G‘LI", "Karimov Ali Vali o'g'li"),
        ('"NAMUNA SAVDO" MCHJ', "Namuna  savdo mchj"),
        ("ЯТТ Каримов Али", "КАРИМОВ АЛИ"),
    ],
)
def test_spelling_variants_give_one_name(a, b):
    assert normalize_name(a) == normalize_name(b)


def test_person_is_recognised_without_a_prefix():
    assert is_person("Karimov Ali Valiyevich") and is_person("YATT KARIMOV ALI")
    assert not is_person("NAMUNA MCHJ") and not is_person("")


def test_missing_tin_is_resolved_only_when_unambiguous(raw):
    rows = raw.head(6).copy()
    rows["provider_name"] = ["A MCHJ", "A MCHJ", "B MCHJ", "B MCHJ", "B MCHJ", "C MCHJ"]
    rows["provider_inn"] = ["1", None, "2", "3", None, ""]
    assert clean_deals(rows)["supplier"].tolist() == ["1", "1", "2", "3", "name:B MCHJ", "name:C MCHJ"]


def test_overlapping_pages_do_not_duplicate_deals(raw):
    assert len(clean_deals(pd.concat([raw, raw.head(100)]))) == len(raw)


def test_features_do_not_see_the_future(deals):
    """Delete everything after a moment: the features of the deals before it must not move."""
    full = build_features(deals)
    for share in (0.2, 0.5, 0.8):
        past = deals.iloc[: int(len(deals) * share)]
        pd.testing.assert_frame_equal(build_features(past), full.loc[past.index])


def test_deals_signed_at_the_same_moment_do_not_see_each_other(raw):
    twins = raw.head(3).copy()
    twins["deal_date"], twins["provider_inn"] = "2024-01-01T10:00:00", "300000001"
    x = build_features(clean_deals(twins))
    assert x["wins"].tolist() == [0, 0, 0] and x["wins_quarter"].tolist() == [0, 0, 0]
    assert x["idle_days"].isna().all() and x["size_jump"].isna().all()


def test_history_matches_plain_filtering(deals):
    x = build_features(deals)
    largest = largest_past_contract(x)
    for i in np.random.default_rng(0).choice(len(deals), 80, replace=False):
        d = deals.iloc[i]
        year = deals[(deals.supplier == d.supplier) & (deals.ts < d.ts) & (deals.ts >= d.ts - pd.Timedelta(days=365))]
        assert x.wins[i] == len(year)
        assert x.wins_quarter[i] == (year.ts >= d.ts - pd.Timedelta(days=90)).sum()
        assert (x.customers[i], x.categories[i]) == (year.customer.nunique(), year.category.nunique())
        assert x.pair_wins[i] == (year.customer == d.customer).sum()
        peers = deals[(deals.category == d.category) & (deals.ts < d.ts) & (deals.ts >= d.ts - pd.Timedelta(days=365))]
        if len(peers):
            assert x.discount_gap[i] == pytest.approx(d.discount - peers.discount.mean())
        assert largest[i] == pytest.approx(year.price.max() if len(year) else 0)
        if len(year):
            assert x.idle_days[i] == pytest.approx((d.ts - year.ts.max()) / pd.Timedelta(days=1))
            assert x.tenure_days[i] == pytest.approx((d.ts - year.ts.min()) / pd.Timedelta(days=1))
            assert x.size_jump[i] == pytest.approx(d.log_price - year.log_price.max())
            assert x.usual_discount[i] == pytest.approx(year.discount.mean())
            assert x.category_share[i] == pytest.approx((year.category == d.category).mean())
        else:
            assert x.loc[i, ["idle_days", "size_jump", "usual_discount", "category_share"]].isna().all()


def test_labels_cover_only_unflagged_companies_in_the_year_before_the_wave():
    t = pd.Timestamp
    rows = [
        ("hit", "2023-01-01", True, 1),
        ("hit", "2021-12-01", True, np.nan),  # more than a year before the wave
        ("hit", "2023-02-01", True, np.nan),  # after the wave began
        ("later", "2023-01-01", True, 0),
        ("earlier", "2023-01-01", True, np.nan),
        ("never", "2023-01-17 23:59", True, 0),
        ("person", "2023-01-01", False, np.nan),
    ]
    deals = pd.DataFrame(rows, columns=["supplier", "ts", "is_company", "expected"]).assign(
        ts=lambda d: pd.to_datetime(d.ts, format="mixed")
    )
    flags = pd.DataFrame(
        {"supplier": ["hit", "later", "earlier"], "flagged_on": [t("2023-03-01"), t("2024-06-25"), t("2022-06-01")]}
    )
    np.testing.assert_array_equal(label_deals(deals, flags, TRAIN_WAVE), deals.expected)


def test_everything_used_for_training_is_older_than_the_test_deals():
    assert TRAIN_WAVE.end <= TEST_WAVE.start - pd.Timedelta(days=TEST_WAVE.lookback_days)


def test_one_row_per_supplier_and_no_supplier_on_both_sides(deals):
    mask = deals["ts"] < pd.Timestamp("2024-01-01")
    last = latest_per_supplier(deals, mask)
    assert last.sum() == deals.supplier[mask].nunique() == deals.supplier[last].nunique()
    expected = deals[mask].groupby("supplier").ts.max()
    assert (deals[last].set_index("supplier").ts.reindex(expected.index) == expected).all()
    held = split_suppliers(deals["supplier"])
    assert not set(deals.supplier[held]) & set(deals.supplier[~held])
    assert 0.1 < held.mean() < 0.5
    np.testing.assert_array_equal(split_suppliers(deals["supplier"][:500]), held[:500])


def test_feature_table_is_complete(deals):
    x = build_features(deals)
    assert list(x.columns) == FEATURE_NAMES
    assert not np.isinf(x.to_numpy()).any()
