"""Runs on a real PostgreSQL: the double-financing guard is a database constraint."""

import os
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest

from oqim.policy import make_offer
from oqim.service.financing import BANK, FEES, AlreadyFinanced, Conflict, FinancingDesk, FinancingError, fingerprint

DSN = os.environ.get("OQIM_TEST_DSN", "postgresql://oqim:oqim@localhost:5432/oqim_test")
AMOUNT = 100_000_000
OFFER = make_offer(0.0, AMOUNT, AMOUNT)  # advance 70%, fee 4% of the advance
LOT = ("99000000000001", "200000001")


def connect():
    return psycopg.connect(DSN, autocommit=True, options="-c search_path=oqim_test_desk")


@pytest.fixture
def desk():
    with connect() as conn:
        conn.execute("DROP SCHEMA IF EXISTS oqim_test_desk CASCADE; CREATE SCHEMA oqim_test_desk")
        d = FinancingDesk(conn)
        d.migrate(bank_capital=10 * AMOUNT)
        yield d
        assert d.ledger.audit() == []


def balances(desk, financing):
    return [desk.ledger.balance(a) for a in (BANK, FEES, f"supplier:{financing.id}")]


def test_full_cycle(desk):
    f = desk.finance(*LOT, AMOUNT, OFFER, "r1")
    assert balances(desk, f) == [930_000_000, 0, 70_000_000]
    f = desk.settle(f.id, AMOUNT)
    assert f.loss == 0
    assert balances(desk, f) == [1_000_000_000, 2_800_000, 97_200_000]


@pytest.mark.parametrize(
    "paid, bank, fees, supplier, loss",
    [
        (0, 930_000_000, 0, 70_000_000, 70_000_000),
        (50_000_000, 980_000_000, 0, 70_000_000, 20_000_000),
        (71_000_000, 1_000_000_000, 1_000_000, 70_000_000, 0),
    ],
)
def test_short_payment_goes_to_principal_first(desk, paid, bank, fees, supplier, loss):
    f = desk.settle(desk.finance(*LOT, AMOUNT, OFFER, "r1").id, paid)
    assert (balances(desk, f), f.loss) == ([bank, fees, supplier], loss)


def test_retries_have_no_effect(desk):
    a, b = (desk.finance(*LOT, AMOUNT, OFFER, "r1") for _ in range(2))
    assert a == b
    assert desk.settle(a.id, AMOUNT) == desk.settle(a.id, AMOUNT)
    with pytest.raises(Conflict):
        desk.settle(a.id, AMOUNT - 1)
    with pytest.raises(Conflict):
        desk.finance("another lot", "1", AMOUNT, OFFER, "r1")
    assert balances(desk, a) == [1_000_000_000, 2_800_000, 97_200_000]


@pytest.mark.parametrize("lot, tin", [("99-0000-0000-0001", "200 000 001"), (" 0099000000000001", "200000001")])
def test_respelling_a_contract_does_not_help(desk, lot, tin):
    desk.finance(*LOT, AMOUNT, OFFER, "r1")
    with pytest.raises(AlreadyFinanced):
        desk.finance(lot, tin, AMOUNT + 1, OFFER, "r2")


def test_blank_identity_is_refused():
    for lot, tin in [("", "1"), ("--", "1"), ("1", " ")]:
        with pytest.raises(ValueError):
            fingerprint(lot, tin)


def test_declined_offer_and_empty_bank_move_nothing(desk):
    with pytest.raises(FinancingError):
        desk.finance(*LOT, AMOUNT, make_offer(0.9, AMOUNT, AMOUNT), "r1")
    huge = 1_000 * AMOUNT
    with pytest.raises(Exception, match="overdraft"):
        desk.finance(*LOT, huge, make_offer(0.0, huge, huge), "r1")
    # The failed attempt must not leave the contract claimed.
    assert desk.finance(*LOT, AMOUNT, OFFER, "r1").advance == 70_000_000


def test_a_thousand_simultaneous_sales_of_one_contract(desk):
    def attempt(worker):
        won = 0
        with connect() as conn:
            for i in range(50):
                try:
                    FinancingDesk(conn).finance(*LOT, AMOUNT, OFFER, f"w{worker}-{i}")
                    won += 1
                except AlreadyFinanced:
                    pass
        return won

    with ThreadPoolExecutor(20) as pool:
        assert sum(pool.map(attempt, range(20))) == 1
    assert desk.ledger.balance(BANK) == 930_000_000
