"""Finance a contract once, and account for every tiyin until the customer pays."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from importlib.resources import files

import psycopg
from oqim_ledger import Ledger
from psycopg.rows import class_row

from oqim.policy import Offer

BANK, FEES, STATE, WORLD = "bank:cash", "bank:fees", "state", "world"


class FinancingError(Exception):
    pass


class AlreadyFinanced(FinancingError):
    pass


class Conflict(FinancingError):
    pass


@dataclass(frozen=True)
class Financing:
    id: int
    fingerprint: str
    request_id: str
    lot_number: str
    amount: int
    advance: int
    fee: int
    probability: float
    grade: str
    paid: int | None
    loss: int | None


_COLUMNS = ", ".join(Financing.__dataclass_fields__)


def fingerprint(lot_number: str, customer_tin: str) -> str:
    """Identity of a contract: the lot and the customer, whatever the spelling.

    The amount is left out on purpose. If it were part of the identity, changing one tiyin would be
    enough to sell the same contract twice.
    """
    lot, tin = (re.sub(r"[\W_]+", "", v).upper().lstrip("0") for v in (lot_number, customer_tin))
    if not lot or not tin:
        raise ValueError("a contract needs a lot number and a customer TIN")
    return hashlib.sha256(f"{lot}|{tin}".encode()).hexdigest()


class FinancingDesk:
    def __init__(self, conn: psycopg.Connection):
        self.conn = conn
        self.ledger = Ledger(conn)

    def migrate(self, bank_capital: int) -> None:
        with self.conn.transaction():
            self.ledger.migrate()
            self.conn.execute(files(__package__).joinpath("schema.sql").read_text("utf-8"))
            for code in (WORLD, STATE):
                self.ledger.open_account(code, allow_negative=True)
            for code in (BANK, FEES):
                self.ledger.open_account(code)
            self.ledger.post("capital", {WORLD: -bank_capital, BANK: bank_capital}, "Opening capital")

    def _find(self, where: str, value: object, lock: bool = False) -> Financing | None:
        with self.conn.cursor(row_factory=class_row(Financing)) as cur:
            sql = f"SELECT {_COLUMNS} FROM financings WHERE {where} = %s" + (" FOR UPDATE" if lock else "")
            return cur.execute(sql, (value,)).fetchone()

    def finance(self, lot_number: str, customer_tin: str, amount: int, offer: Offer, request_id: str) -> Financing:
        """Claim the contract and pay the advance in one transaction.

        Repeating a request returns the first result. A second request for the same contract raises
        ``AlreadyFinanced``, even if a thousand of them arrive together.
        """
        if not offer.approved:
            raise FinancingError("only an approved offer can be financed")
        key = fingerprint(lot_number, customer_tin)
        with self.conn.transaction():
            # No check-then-insert: the unique index decides, and the losers wait for the winner.
            row = self.conn.execute(
                "INSERT INTO financings (fingerprint, request_id, lot_number, amount, advance, fee, probability, grade)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING id",
                (key, request_id, lot_number, amount, offer.advance, offer.fee, offer.probability, offer.grade),
            ).fetchone()
            if row is None:
                earlier = self._find("request_id", request_id)
                if earlier is None:
                    raise AlreadyFinanced("this contract has already been financed")
                if earlier.fingerprint != key:
                    raise Conflict("this request id was used for another contract")
                return earlier
            supplier = f"supplier:{row[0]}"
            self.ledger.open_account(supplier)
            self.ledger.post(f"advance:{row[0]}", {BANK: -offer.advance, supplier: offer.advance}, "Advance")
            financing = self._find("id", row[0])
            assert financing is not None
            return financing

    def settle(self, financing_id: int, paid: int) -> Financing:
        """The customer pays ``paid``: principal first, then the fee, and the rest goes to the supplier."""
        if paid < 0:
            raise ValueError("a payment cannot be negative")
        with self.conn.transaction():
            f = self._find("id", financing_id, lock=True)
            if f is None:
                raise FinancingError("no such financing")
            if f.paid is not None:
                if f.paid != paid:
                    raise Conflict("already settled with a different amount")
                return f
            principal = min(paid, f.advance)
            fee = min(paid - principal, f.fee)
            lines = {BANK: principal, FEES: fee, f"supplier:{f.id}": paid - principal - fee}
            if paid:
                lines = {k: v for k, v in lines.items() if v} | {STATE: -paid}
                self.ledger.post(f"settle:{f.id}", lines, "Customer payment")
            self.conn.execute(
                "UPDATE financings SET paid = %s, loss = %s WHERE id = %s", (paid, f.advance - principal, f.id)
            )
            settled = self._find("id", financing_id)
            assert settled is not None
            return settled
