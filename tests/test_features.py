from datetime import timedelta

import pytest

from fraud_scoring.features import FEATURE_NAMES, FeatureExtractor, InMemoryAccountStore, to_vector


@pytest.fixture
def extractor() -> FeatureExtractor:
    return FeatureExtractor(InMemoryAccountStore())


def test_first_transaction_has_neutral_history_features(extractor, make_tx):
    f = extractor.process(make_tx())

    assert f["tx_count_1h"] == 0
    assert f["amount_vs_avg"] == 1.0
    assert f["is_new_device"] == 0
    assert f["minutes_since_last"] == 1440
    assert len(to_vector(f)) == len(FEATURE_NAMES)


def test_velocity_counts_only_last_hour_and_day(extractor, make_tx):
    base = make_tx().timestamp
    for minutes in (-23 * 60, -90, -30, -10):
        extractor.process(make_tx(timestamp=base + timedelta(minutes=minutes)))

    f = extractor.process(make_tx(timestamp=base))

    assert f["tx_count_1h"] == 2
    assert f["tx_count_24h"] == 4
    assert f["minutes_since_last"] == pytest.approx(10)


def test_window_evicts_transactions_older_than_24h(extractor, make_tx):
    base = make_tx().timestamp
    extractor.process(make_tx(timestamp=base - timedelta(hours=25)))

    assert extractor.process(make_tx(timestamp=base))["tx_count_24h"] == 0


def test_detects_new_device_and_amount_spike(extractor, make_tx):
    for _ in range(3):
        extractor.process(make_tx(amount=100_000))

    f = extractor.process(make_tx(amount=1_000_000, device_id="unknown"))

    assert f["is_new_device"] == 1
    assert f["amount_vs_avg"] == pytest.approx(10)


def test_accounts_are_isolated(extractor, make_tx):
    extractor.process(make_tx(account_id="a"))

    assert extractor.process(make_tx(account_id="b"))["history_len"] == 0
