"""Online feature extraction.

The same `FeatureExtractor` is used when replaying historical data for training and when
scoring live traffic, so the model never sees features computed two different ways
(no training/serving skew).
"""

import math
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Protocol

from fraud_scoring.schemas import Channel, Transaction

HIGH_RISK_MCC = frozenset({"4829", "6051", "6540", "7995", "5967"})
NIGHT_HOURS = range(0, 6)
WINDOW = timedelta(hours=24)
NO_PREVIOUS_TX_MINUTES = 1440.0

FEATURE_NAMES: tuple[str, ...] = (
    "log_amount",
    "amount_vs_avg",
    "tx_count_1h",
    "tx_count_24h",
    "log_amount_sum_1h",
    "minutes_since_last",
    "is_new_device",
    "is_foreign",
    "is_high_risk_mcc",
    "hour_of_day",
    "is_night",
    "history_len",
    *(f"channel_{c.value.lower()}" for c in Channel),
)


@dataclass
class AccountState:
    recent: deque[tuple[datetime, int]] = field(default_factory=deque)
    known_devices: set[str] = field(default_factory=set)
    tx_count: int = 0
    amount_total: int = 0
    last_seen: datetime | None = None


class AccountStateStore(Protocol):
    def get(self, account_id: str) -> AccountState: ...

    def lock(self, account_id: str) -> threading.Lock: ...


class InMemoryAccountStore:
    """Per-account state kept in process memory. Swap for Redis to run several replicas."""

    def __init__(self) -> None:
        self._states: dict[str, AccountState] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def get(self, account_id: str) -> AccountState:
        with self._guard:
            return self._states.setdefault(account_id, AccountState())

    def lock(self, account_id: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(account_id, threading.Lock())


class FeatureExtractor:
    def __init__(self, store: AccountStateStore) -> None:
        self._store = store

    def process(self, tx: Transaction) -> dict[str, float]:
        """Compute features from the account's history, then record the transaction."""
        with self._store.lock(tx.account_id):
            state = self._store.get(tx.account_id)
            self._evict(state, tx.timestamp)
            features = self._compute(state, tx)
            self._record(state, tx)
            return features

    @staticmethod
    def _evict(state: AccountState, now: datetime) -> None:
        while state.recent and now - state.recent[0][0] > WINDOW:
            state.recent.popleft()

    @staticmethod
    def _compute(state: AccountState, tx: Transaction) -> dict[str, float]:
        one_hour_ago = tx.timestamp - timedelta(hours=1)
        last_hour = [amount for ts, amount in state.recent if ts >= one_hour_ago]
        average = state.amount_total / state.tx_count if state.tx_count else None

        if state.last_seen is None:
            minutes_since_last = NO_PREVIOUS_TX_MINUTES
        else:
            delta = (tx.timestamp - state.last_seen).total_seconds() / 60
            minutes_since_last = min(max(delta, 0.0), NO_PREVIOUS_TX_MINUTES)

        hour = tx.timestamp.hour
        features = {
            "log_amount": math.log1p(tx.amount),
            "amount_vs_avg": tx.amount / average if average else 1.0,
            "tx_count_1h": float(len(last_hour)),
            "tx_count_24h": float(len(state.recent)),
            "log_amount_sum_1h": math.log1p(sum(last_hour)),
            "minutes_since_last": minutes_since_last,
            "is_new_device": float(state.tx_count > 0 and tx.device_id not in state.known_devices),
            "is_foreign": float(tx.country != tx.home_country),
            "is_high_risk_mcc": float(tx.merchant_category in HIGH_RISK_MCC),
            "hour_of_day": float(hour),
            "is_night": float(hour in NIGHT_HOURS),
            "history_len": float(min(state.tx_count, 50)),
        }
        for channel in Channel:
            features[f"channel_{channel.value.lower()}"] = float(tx.channel == channel)
        return features

    @staticmethod
    def _record(state: AccountState, tx: Transaction) -> None:
        state.recent.append((tx.timestamp, tx.amount))
        state.known_devices.add(tx.device_id)
        state.tx_count += 1
        state.amount_total += tx.amount
        if state.last_seen is None or tx.timestamp > state.last_seen:
            state.last_seen = tx.timestamp


def to_vector(features: dict[str, float]) -> list[float]:
    return [features[name] for name in FEATURE_NAMES]
