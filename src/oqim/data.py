"""Load the raw UZEX feed into one clean table of deals."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

_PREFIX = re.compile(r"^\W*(YATT|YTT|ЯТТ|ИП|IP)\b\W*")
_PERSON = re.compile(r"\b(YATT|YTT|ЯТТ|ИП)\b|(OGLI|UGLI|QIZI|KIZI|OVICH|EVICH|OVNA|EVNA|ОВИЧ|ЕВИЧ|ОВНА|ЕВНА)$")
_APOSTROPHES = re.compile(r"[`'\"ʻʼ‘’´]")


def normalize_name(name: str) -> str:
    """Upper-case, no apostrophes or punctuation, no sole-proprietor prefix."""
    text = _APOSTROPHES.sub("", name.upper())
    return re.sub(r"\W+", " ", _PREFIX.sub("", text)).strip()


def is_person(name: str) -> bool:
    return bool(_PERSON.search(re.sub(r"\W+$", "", _APOSTROPHES.sub("", name.upper()))))


def supplier_keys(tin: pd.Series, name: pd.Series) -> pd.Series:
    """TIN when the feed has one. Otherwise the name, resolved to a TIN if exactly one TIN uses it.

    About a third of the deals are won by sole proprietors published without a TIN. Two namesakes
    without a TIN share one key; the feed has nothing that could tell them apart.
    """
    norm = name.fillna("").map(normalize_name)
    known = pd.DataFrame({"norm": norm, "tin": tin}).dropna().drop_duplicates()
    unique = known.groupby("norm")["tin"].agg(["nunique", "first"])
    resolved = norm.map(unique.loc[unique["nunique"] == 1, "first"])
    return tin.fillna(resolved).fillna("name:" + norm)


def clean_deals(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.drop_duplicates("deal_id")
    tin = raw["provider_inn"].astype("string").str.strip().replace("", pd.NA)
    name = raw["provider_name"].astype("string").fillna("")
    deals = pd.DataFrame(
        {
            "deal_id": raw["deal_id"].astype("int64"),
            "ts": pd.to_datetime(raw["deal_date"]),
            "supplier": supplier_keys(tin, name),
            "supplier_tin": tin,
            "is_company": (tin.str.fullmatch(r"[23]\d{8}").fillna(False) & ~name.map(is_person)).astype(bool),
            "customer": raw["customer_inn"].astype("string").fillna("unknown"),
            "category": raw["category_name"].astype("string").fillna("unknown"),
            "start_price": raw["start_cost"].astype(float),
            "price": raw["deal_cost"].astype(float),
            "bids": raw["pcp_count"].astype(float),
            "is_budget": raw["is_budget"].fillna(0).astype(int),
        }
    )
    ok = deals["ts"].notna() & (deals["price"] > 0) & (deals["start_price"] > 0)
    deals = deals[ok].sort_values(["ts", "deal_id"], kind="stable").reset_index(drop=True)
    deals["discount"] = (1 - deals["price"] / deals["start_price"]).clip(-1, 1)
    deals["log_price"] = np.log10(deals["price"])
    return deals


def load_deals(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8") as f:
        rows = [row for line in f for row in json.loads(line)["rows"]]
    return clean_deals(pd.DataFrame(rows))
