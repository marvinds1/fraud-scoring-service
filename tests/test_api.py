from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from fraud_scoring.api import create_app
from fraud_scoring.config import Settings


@pytest.fixture
def client(model_path):
    with TestClient(create_app(Settings(model_path=model_path))) as c:
        yield c


def payload(tx) -> dict:
    return tx.model_dump(mode="json")


def warm_up(client, make_tx, n=10):
    base = make_tx().timestamp - timedelta(days=5)
    for i in range(n):
        client.post("/v1/score", json=payload(make_tx(timestamp=base + timedelta(hours=10 * i))))


def test_regular_customer_payment_is_approved(client, make_tx):
    warm_up(client, make_tx)

    response = client.post("/v1/score", json=payload(make_tx()))

    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "APPROVE"
    assert body["score"] < 0.3
    assert body["model_version"].startswith("hgb-")


def test_account_takeover_pattern_is_declined(client, make_tx):
    warm_up(client, make_tx)

    response = client.post(
        "/v1/score",
        json=payload(
            make_tx(
                amount=3_000_000,
                device_id="attacker",
                country="NG",
                merchant_category="6051",
                timestamp=make_tx().timestamp.replace(hour=3),
            )
        ),
    )

    body = response.json()
    assert body["decision"] == "DECLINE"
    assert body["reasons"][0] == "NEW_DEVICE_FOREIGN_SPIKE"


def test_card_testing_burst_is_declined(client, make_tx):
    warm_up(client, make_tx)
    start = make_tx().timestamp
    for i in range(10):
        client.post(
            "/v1/score",
            json=payload(
                make_tx(
                    amount=2_000,
                    channel="WEB",
                    merchant_category="5999",
                    device_id="bot",
                    timestamp=start + timedelta(minutes=i),
                )
            ),
        )

    response = client.post(
        "/v1/score",
        json=payload(
            make_tx(
                amount=2_000,
                channel="WEB",
                device_id="bot",
                timestamp=start + timedelta(minutes=11),
            )
        ),
    )

    assert response.json()["decision"] == "DECLINE"
    assert "VELOCITY_BURST" in response.json()["reasons"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("amount", 0),
        ("amount", 10.5),
        ("currency", "idr"),
        ("merchant_category", "54"),
        ("timestamp", "2026-03-02T10:00:00"),
    ],
)
def test_rejects_invalid_transactions(client, make_tx, field, value):
    body = payload(make_tx())
    body[field] = value

    assert client.post("/v1/score", json=body).status_code == 422


def test_model_endpoint_exposes_version_and_metrics(client):
    body = client.get("/v1/model").json()

    assert body["metrics"]["roc_auc"] > 0.9
    assert "amount_vs_avg" in body["features"]


def test_health(client):
    assert client.get("/health").json() == {"status": "UP"}
