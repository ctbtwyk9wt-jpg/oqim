"""HTTP API and demo page. The contracts in the demo are made up; the bank is simulated."""

import json
import os
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from oqim_ledger import InsufficientFunds
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field

from oqim.features import FEATURE_NAMES, largest_past_contract
from oqim.policy import Offer, Terms, make_offer
from oqim.risk import RiskModel
from oqim.service.financing import BANK, FEES, AlreadyFinanced, Conflict, FinancingDesk, FinancingError

HERE = Path(__file__).parent
ROOT = Path(os.environ.get("OQIM_HOME", HERE.parents[2]))
DSN = os.environ.get("DATABASE_URL", "postgresql://oqim:oqim@localhost:5432/oqim")
BANK_CAPITAL = 100_000_000_000_00  # tiyin
ATTEMPTS = 1_000
TERMS = Terms()


class Contract(BaseModel):
    id: str
    title: str
    supplier: str
    lot_number: str
    customer_tin: str
    amount: int  # tiyin
    features: dict[str, float | None]


class FinanceRequest(BaseModel):
    contract_id: str
    request_id: str = Field(min_length=1, max_length=100)
    demo_run: str = Field("", max_length=40)  # every visit to the page gets its own copy of the contracts


class SettleRequest(BaseModel):
    paid: int = Field(ge=0, le=10**15)


def create_app(model: RiskModel, dsn: str = DSN) -> FastAPI:
    contracts = {c["id"]: Contract(**c) for c in json.loads((HERE / "demo_contracts.json").read_text("utf-8"))}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with ConnectionPool(dsn, min_size=2, max_size=16, kwargs={"autocommit": True}) as pool:
            app.state.pool = pool
            with pool.connection() as conn:
                FinancingDesk(conn).migrate(BANK_CAPITAL)
            yield

    app = FastAPI(title="Oqim", summary="Advances on state contracts, priced by supplier risk", lifespan=lifespan)

    def desk(request: Request) -> Iterator[FinancingDesk]:
        with request.app.state.pool.connection() as conn:
            yield FinancingDesk(conn)

    Desk = Annotated[FinancingDesk, Depends(desk)]

    @app.exception_handler(FinancingError)
    def refused(_: Request, exc: FinancingError) -> JSONResponse:
        status = 409 if isinstance(exc, AlreadyFinanced | Conflict) else 422
        return JSONResponse({"error": type(exc).__name__, "detail": str(exc)}, status)

    @app.exception_handler(InsufficientFunds)
    def no_cash(_: Request, exc: InsufficientFunds) -> JSONResponse:
        return JSONResponse({"error": "InsufficientFunds", "detail": "the bank has run out of cash"}, 503)

    def contract(contract_id: str) -> Contract:
        if contract_id not in contracts:
            raise HTTPException(404, "no such contract")
        return contracts[contract_id]

    def offer_for(c: Contract) -> tuple[Offer, list[dict]]:
        x = pd.DataFrame([c.features], columns=FEATURE_NAMES, dtype=float)
        reasons = [asdict(r) for r in model.explain(x, top=4)[0]]
        largest = round(largest_past_contract(x)[0] * 100)
        return make_offer(float(model.predict(x)[0]), c.amount, largest, TERMS), reasons

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(HERE / "static" / "index.html")

    @app.get("/health")
    def health(d: Desk) -> dict:
        d.conn.execute("SELECT 1")
        return {"status": "ok"}

    @app.get("/api/contracts")
    def list_contracts() -> list[dict]:
        return [c.model_dump(exclude={"features"}) for c in contracts.values()]

    @app.get("/api/contracts/{contract_id}/quote")
    def quote(contract_id: str) -> dict:
        offer, reasons = offer_for(contract(contract_id))
        return {"offer": asdict(offer), "break_even": TERMS.break_even, "reasons": reasons}

    @app.post("/api/financings", status_code=201)
    def finance(body: FinanceRequest, d: Desk) -> dict:
        c = contract(body.contract_id)
        return asdict(
            d.finance(f"{c.lot_number}-{body.demo_run}", c.customer_tin, c.amount, offer_for(c)[0], body.request_id)
        )

    @app.post("/api/financings/{financing_id}/settle")
    def settle(financing_id: int, body: SettleRequest, d: Desk) -> dict:
        return asdict(d.settle(financing_id, body.paid))

    @app.get("/api/books")
    def books(d: Desk) -> dict:
        return {"bank": d.ledger.balance(BANK), "fees": d.ledger.balance(FEES), "problems": d.ledger.audit()}

    @app.get("/api/model")
    def model_report() -> dict:
        path = ROOT / "reports" / "metrics.json"
        return json.loads(path.read_text()) if path.exists() else {}

    @app.post("/api/break-me")
    def break_me(request: Request, d: Desk) -> dict:
        """Sell one new contract a thousand times at once, spelled in different ways."""
        lot, amount = uuid.uuid4().hex.upper(), 100_000_000_00
        offer = make_offer(0.0, amount, amount, TERMS)
        spellings = [lot, lot.lower(), "-".join(lot[i : i + 8] for i in range(0, 32, 8)), f" 00{lot} "]
        before = d.ledger.balance(BANK)

        def attempt(i: int) -> bool:
            with request.app.state.pool.connection() as conn:
                try:
                    FinancingDesk(conn).finance(spellings[i % 4], "200000000", amount, offer, f"break-{lot}-{i}")
                    return True
                except AlreadyFinanced:
                    return False

        start = time.perf_counter()
        with ThreadPoolExecutor(14) as pool:
            won = sum(pool.map(attempt, range(ATTEMPTS)))
        return {
            "attempts": ATTEMPTS,
            "financed": won,
            "refused": ATTEMPTS - won,
            "seconds": round(time.perf_counter() - start, 2),
            "advance": offer.advance,
            "left_the_bank": before - d.ledger.balance(BANK),
            "problems": d.ledger.audit(),
        }

    return app


def app() -> FastAPI:
    """``uvicorn oqim.service.app:app --factory``"""
    return create_app(RiskModel.load(ROOT / "artifacts" / "model"))
