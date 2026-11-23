from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from fraud_scoring.schemas import Channel, Transaction
from fraud_scoring.training.train import train


@pytest.fixture(scope="session")
def model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    train(n_accounts=600, days=20, seed=7).save(path)
    return path


@pytest.fixture
def make_tx() -> Callable[..., Transaction]:
    counter = iter(range(1, 10**6))

    def factory(**overrides) -> Transaction:
        fields = {
            "transaction_id": f"t-{next(counter)}",
            "account_id": "acc-1",
            "amount": 150_000,
            "currency": "IDR",
            "channel": Channel.MOBILE,
            "merchant_category": "5411",
            "country": "ID",
            "home_country": "ID",
            "device_id": "phone-1",
            "timestamp": datetime(2026, 3, 2, 10, 0, tzinfo=UTC),
        }
        fields.update(overrides)
        return Transaction(**fields)

    return factory
