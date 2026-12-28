"""Download the two public supplier lists of the procurement portal.

* ``tax_risk.csv``: companies on the portal's tax-risk page, with the date each was added.
* ``registry.csv``: the registry of dishonest suppliers (court-confirmed, listed for two years).

    python scripts/fetch_flags.py
"""

from __future__ import annotations

import csv
import json
import urllib.request
from pathlib import Path

from fetch_deals import HEADERS

BASE = "https://xarid-api-trade.uzex.uz/Lib/"
OUT = Path("data/raw")


def rows(method: str, size: int = 1000) -> list[dict]:
    out: list[dict] = []
    while not out or len(out) < out[0]["total_count"]:
        body = json.dumps({"from": len(out) + 1, "to": len(out) + size}).encode()
        with urllib.request.urlopen(urllib.request.Request(BASE + method, body, HEADERS), timeout=60) as r:
            page = json.load(r)
        if not page:
            break
        out += page
    return out


def save(name: str, records: list[tuple[str, str]]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["supplier", "flagged_on"])
        writer.writerows(sorted(set(records)))
    print(f"{name}: {len(set(records))} rows")


if __name__ == "__main__":
    save("tax_risk.csv", [(r["inn"].strip(), r["becoming_date"][:19]) for r in rows("GetRiskyVendors")])
    registry = rows("GetDishonestSuppliers")
    save("registry.csv", [(r["resident_inn"].strip(), r["date_becoming_dishonest"][:19]) for r in registry])
