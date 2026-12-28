"""Download every completed auction deal from the public UZEX procurement API.

Resumable: each page of 16 rows is one JSON line in ``data/raw/deals_pages.jsonl``. New deals are
inserted at the top while we read, so pages can overlap; consumers must de-duplicate by ``deal_id``.

    python scripts/fetch_deals.py --workers 6
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

URL = "https://xarid-api-auction.uzex.uz/Common/GetCompletedDeals"
PAGE = 16
HEADERS = {
    # The API answers "Missing User-Agent header" to anything that does not look like a browser.
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Content-Type": "application/json",
    "Origin": "https://xarid.uzex.uz",
    "Referer": "https://xarid.uzex.uz/",
}


def fetch(page: int, retries: int = 5) -> list[dict]:
    body = json.dumps({"from": page * PAGE + 1, "to": (page + 1) * PAGE}).encode()
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, body, HEADERS), timeout=60) as r:
                rows = json.load(r)
            if isinstance(rows, list):
                return rows
            raise RuntimeError(str(rows)[:200])
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/raw/deals_pages.jsonl"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-pages", type=int, default=None)
    ap.add_argument("--oldest-first", action="store_true")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    done: set[int] = set()
    if args.out.exists():
        with args.out.open(encoding="utf-8") as f:
            done = {json.loads(line)["page"] for line in f}
    total = int(fetch(0)[0]["total_count"])
    pages = [p for p in range(-(-total // PAGE)) if p not in done]
    pages = (pages[::-1] if args.oldest_first else pages)[: args.max_pages]
    print(f"{total} deals, {len(done)} pages on disk, {len(pages)} to fetch", flush=True)

    lock, failed, start = threading.Lock(), [], time.monotonic()
    with args.out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch, p): p for p in pages}
        for n, fut in enumerate(as_completed(futures), 1):
            page = futures[fut]
            try:
                rows = fut.result()
            except Exception as exc:
                failed.append(page)
                print(f"page {page} failed: {exc}", file=sys.stderr, flush=True)
                continue
            with lock:
                f.write(json.dumps({"page": page, "rows": rows}, ensure_ascii=False) + "\n")
            if n % 250 == 0:
                rate = n / (time.monotonic() - start)
                f.flush()
                print(f"{n}/{len(pages)} pages, {rate:.1f}/s, eta {(len(pages) - n) / rate / 60:.0f} min", flush=True)
    if failed:
        print(f"{len(failed)} pages failed; run again to retry", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
