import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from fraud_scoring.api import create_app
from fraud_scoring.cache import BoundedCache
from fraud_scoring.config import Settings
from fraud_scoring.features import FeatureExtractor, InMemoryAccountStore
from fraud_scoring.model import checksum_path, load_bundle
from fraud_scoring.scoring import DuplicateTransactionError, Scorer

API_KEY = "test-key-0123456789abcdef"


@pytest.fixture
def scorer(model_path) -> Scorer:
    settings = Settings(model_path=model_path)
    return Scorer(load_bundle(model_path), FeatureExtractor(InMemoryAccountStore()), settings)


@pytest.fixture
def secured_client(model_path):
    with TestClient(create_app(Settings(model_path=model_path, api_keys=(API_KEY,)))) as c:
        yield c


def body(tx) -> dict:
    return tx.model_dump(mode="json")


class TestAuthentication:
    def test_rejects_missing_and_wrong_keys(self, secured_client, make_tx):
        assert secured_client.post("/v1/score", json=body(make_tx())).status_code == 401
        wrong = {"X-API-Key": "wrong-key-0123456789"}
        assert (
            secured_client.post("/v1/score", json=body(make_tx()), headers=wrong).status_code == 401
        )
        assert secured_client.get("/v1/model", headers=wrong).status_code == 401

    def test_accepts_valid_key_and_keeps_health_public(self, secured_client, make_tx):
        ok = secured_client.post("/v1/score", json=body(make_tx()), headers={"X-API-Key": API_KEY})

        assert ok.status_code == 200
        assert secured_client.get("/health").status_code == 200

    def test_short_keys_are_rejected_at_startup(self, model_path):
        with pytest.raises(ValueError, match="at least"):
            Settings(model_path=model_path, api_keys=("short",))


class TestRequestLimits:
    def test_oversized_body_is_rejected_before_parsing(self, model_path, make_tx):
        with TestClient(create_app(Settings(model_path=model_path, max_body_bytes=512))) as client:
            payload = body(make_tx()) | {"device_id": "x" * 600}
            response = client.post("/v1/score", json=payload)

        assert response.status_code == 413

    def test_streamed_body_is_counted(self, model_path):
        with TestClient(create_app(Settings(model_path=model_path, max_body_bytes=512))) as client:
            chunks = (b"x" * 256 for _ in range(4))
            response = client.post(
                "/v1/score", content=chunks, headers={"content-type": "application/json"}
            )

        assert response.status_code == 413


class TestIdempotency:
    def test_retry_returns_same_answer_without_counting_twice(self, model_path, make_tx):
        with TestClient(create_app(Settings(model_path=model_path))) as client:
            tx = make_tx()
            first = client.post("/v1/score", json=body(tx))
            retry = client.post("/v1/score", json=body(tx))

            assert retry.json() == first.json()
            assert retry.headers["Idempotent-Replayed"] == "true"
            assert "Idempotent-Replayed" not in first.headers

    def test_same_id_with_different_payload_is_a_conflict(self, model_path, make_tx):
        with TestClient(create_app(Settings(model_path=model_path))) as client:
            client.post("/v1/score", json=body(make_tx(transaction_id="dup")))
            response = client.post(
                "/v1/score", json=body(make_tx(transaction_id="dup", amount=999))
            )

        assert response.status_code == 409

    def test_retries_do_not_inflate_velocity(self, scorer, make_tx):
        tx = make_tx(transaction_id="once")
        for _ in range(15):
            scorer.score(tx)

        with scorer._extractor.account(tx.account_id) as state:
            assert state.tx_count == 1


class TestConcurrency:
    def test_concurrent_requests_for_one_account_lose_no_updates(self, scorer, make_tx):
        base = make_tx().timestamp
        txs = [
            make_tx(transaction_id=f"c-{i}", timestamp=base + timedelta(seconds=i))
            for i in range(200)
        ]

        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(scorer.score, txs))

        with scorer._extractor.account("acc-1") as state:
            assert state.tx_count == 200
            assert len(state.recent) == 200

    def test_concurrent_duplicates_are_scored_exactly_once(self, scorer, make_tx):
        tx = make_tx(transaction_id="race")

        with ThreadPoolExecutor(max_workers=16) as pool:
            outcomes = list(pool.map(lambda _: scorer.score(tx), range(50)))

        assert sum(not o.replayed for o in outcomes) == 1
        assert len({o.response.model_dump_json() for o in outcomes}) == 1

    def test_concurrent_conflicting_duplicates_raise(self, scorer, make_tx):
        scorer.score(make_tx(transaction_id="x"))
        with pytest.raises(DuplicateTransactionError):
            scorer.score(make_tx(transaction_id="x", amount=1))


class TestOutOfOrderEvents:
    def test_late_event_only_counts_transactions_before_it(self, make_tx):
        extractor = FeatureExtractor(InMemoryAccountStore())
        base = make_tx().timestamp
        extractor.process(make_tx(timestamp=base))
        extractor.process(make_tx(timestamp=base + timedelta(minutes=30)))

        late = extractor.process(make_tx(timestamp=base - timedelta(minutes=10)))

        assert late["tx_count_1h"] == 0
        with extractor.account("acc-1") as state:
            assert [ts for ts, _ in state.recent] == sorted(ts for ts, _ in state.recent)


class TestBoundedMemory:
    def test_lru_evicts_least_recently_used(self):
        cache: BoundedCache[str, int] = BoundedCache(max_entries=2)
        cache.put_if_absent("a", 1)
        cache.put_if_absent("b", 2)
        cache.get("a")
        cache.put_if_absent("c", 3)

        assert cache.get("b") is None
        assert cache.get("a") == 1
        assert len(cache) == 2

    def test_ttl_expires_entries(self):
        now = [0.0]
        cache: BoundedCache[str, int] = BoundedCache(10, ttl_seconds=5, clock=lambda: now[0])
        cache.put_if_absent("a", 1)
        now[0] = 6

        assert cache.get("a") is None

    def test_account_store_is_capped(self, make_tx):
        store = InMemoryAccountStore(max_accounts=100)
        extractor = FeatureExtractor(store)
        for i in range(1_000):
            extractor.process(make_tx(account_id=f"acc-{i}"))

        assert len(store) == 100


class TestModelIntegrity:
    def test_refuses_tampered_model(self, model_path, tmp_path):
        copy = tmp_path / "model.joblib"
        shutil.copy(model_path, copy)
        shutil.copy(checksum_path(model_path), checksum_path(copy))
        with copy.open("ab") as f:
            f.write(b"tampered")

        with pytest.raises(ValueError, match="checksum mismatch"):
            load_bundle(copy)

    def test_refuses_model_without_checksum(self, model_path, tmp_path):
        copy = tmp_path / "model.joblib"
        shutil.copy(model_path, copy)

        with pytest.raises(ValueError, match="missing"):
            load_bundle(copy)
