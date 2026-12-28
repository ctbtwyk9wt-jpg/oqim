import json
import os
from pathlib import Path

import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient

import oqim.service.app as service
from oqim.features import FEATURE_NAMES, build_features
from oqim.risk import RiskModel

DSN = os.environ.get("OQIM_TEST_DSN", "postgresql://oqim:oqim@localhost:5432/oqim_test")


@pytest.fixture(scope="module")
def client(deals):
    x = build_features(deals)
    p = 0.002 + 0.4 * (x["discount"] > 0.4) * (x["wins"] < 5)
    y = (np.random.default_rng(3).random(len(x)) < p).astype(float)
    model = RiskModel.train(x[:4000], y[:4000], x[4000:], y[4000:])
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute("DROP SCHEMA IF EXISTS oqim_test_api CASCADE; CREATE SCHEMA oqim_test_api")
    with TestClient(service.create_app(model, f"{DSN}?options=-csearch_path%3Doqim_test_api")) as c:
        yield c


def test_demo_contracts_use_known_features():
    demo = json.loads((Path(service.HERE) / "demo_contracts.json").read_text())
    assert all(list(c["features"]) == FEATURE_NAMES for c in demo)


def test_quote_explains_itself(client):
    quotes = {c: client.get(f"/api/contracts/{c}/quote").json() for c in ("c1", "c5")}
    assert quotes["c1"]["offer"]["decision"] == "approve" and quotes["c1"]["reasons"][0]["text"]
    assert client.get("/api/contracts/nope/quote").status_code == 404


def test_a_newcomer_cannot_be_financed_automatically(client):
    assert client.get("/api/contracts/c5/quote").json()["offer"]["decision"] in ("review", "decline")
    refused = client.post("/api/financings", json={"contract_id": "c5", "request_id": "newcomer"})
    assert (refused.status_code, refused.json()["error"]) == (422, "FinancingError")


def test_finance_settle_and_refuse_a_second_sale(client):
    first = client.post("/api/financings", json={"contract_id": "c1", "request_id": "a"})
    assert first.status_code == 201
    assert client.post("/api/financings", json={"contract_id": "c1", "request_id": "a"}).json() == first.json()
    second = client.post("/api/financings", json={"contract_id": "c1", "request_id": "b"})
    assert (second.status_code, second.json()["error"]) == (409, "AlreadyFinanced")
    f = first.json()
    assert client.post(f"/api/financings/{f['id']}/settle", json={"paid": f["amount"]}).json()["loss"] == 0
    assert client.post(f"/api/financings/{f['id']}/settle", json={"paid": 1}).status_code == 409
    assert client.post(f"/api/financings/{f['id']}/settle", json={"paid": -1}).status_code == 422
    assert client.get("/api/books").json()["problems"] == []


def test_break_me_lets_exactly_one_through(client):
    for _ in range(2):  # and it can be pressed again
        r = client.post("/api/break-me").json()
        assert (r["financed"], r["refused"], r["problems"]) == (1, 999, [])
        assert r["left_the_bank"] == r["advance"]


def test_page_and_health(client):
    assert "Break me" in client.get("/").text
    assert client.get("/health").json() == {"status": "ok"}
