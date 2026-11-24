"""Online feature extraction.

The same `FeatureExtractor` is used when replaying historical data for training and when
scoring live traffic, so the model never sees features computed two different ways
(no training/serving skew).
"""

import bisect
import math
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Protocol

from fraud_scoring.cache import BoundedCache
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

MAX_KNOWN_DEVICES = 20


@dataclass
class AccountState:
    recent: list[tuple[datetime, int]] = field(default_factory=list)
    known_devices: dict[str, None] = field(default_factory=dict)
    tx_count: int = 0
    amount_total: int = 0
    last_seen: datetime | None = None


@dataclass
class AccountEntry:
    state: AccountState = field(default_factory=AccountState)
    lock: threading.Lock = field(default_factory=threading.Lock)


class AccountStateStore(Protocol):
    def entry(self, account_id: str) -> AccountEntry: ...


class InMemoryAccountStore:
    """Per-account state in process memory, bounded by an LRU with idle expiry.

    Single-process only: running several workers or replicas would split an account's
    history between them. Swap for a Redis-backed store to scale out.
    """

    def __init__(self, max_accounts: int = 100_000, idle_ttl_seconds: float = 2 * 24 * 3600):
        self._entries: BoundedCache[str, AccountEntry] = BoundedCache(
            max_accounts, idle_ttl_seconds, refresh_on_access=True
        )

    def entry(self, account_id: str) -> AccountEntry:
        return self._entries.get_or_create(account_id, AccountEntry)

    def __len__(self) -> int:
        return len(self._entries)


class FeatureExtractor:
    def __init__(self, store: AccountStateStore) -> None:
        self._store = store

    @contextmanager
    def account(self, account_id: str) -> Iterator[AccountState]:
        """Exclusive access to one account's state; other accounts are not blocked."""
        entry = self._store.entry(account_id)
        with entry.lock:
            yield entry.state

    def process(self, tx: Transaction) -> dict[str, float]:
        with self.account(tx.account_id) as state:
            return self.update(state, tx)

    def update(self, state: AccountState, tx: Transaction) -> dict[str, float]:
        """Compute features from history, then record the transaction. Caller holds the lock."""
        features = self._compute(state, tx)
        self._record(state, tx)
        return features

    @staticmethod
    def _window(state: AccountState, start: datetime, end: datetime) -> list[int]:
        lo = bisect.bisect_left(state.recent, (start,))
        hi = bisect.bisect_right(state.recent, (end, math.inf))
        return [amount for _, amount in state.recent[lo:hi]]

    @classmethod
    def _compute(cls, state: AccountState, tx: Transaction) -> dict[str, float]:
        ts = tx.timestamp
        last_hour = cls._window(state, ts - timedelta(hours=1), ts)
        last_day = cls._window(state, ts - WINDOW, ts)
        average = state.amount_total / state.tx_count if state.tx_count else None

        if state.last_seen is None:
            minutes_since_last = NO_PREVIOUS_TX_MINUTES
        else:
            delta = (ts - state.last_seen).total_seconds() / 60
            minutes_since_last = min(max(delta, 0.0), NO_PREVIOUS_TX_MINUTES)

        hour = ts.hour
        features = {
            "log_amount": math.log1p(tx.amount),
            "amount_vs_avg": tx.amount / average if average else 1.0,
            "tx_count_1h": float(len(last_hour)),
            "tx_count_24h": float(len(last_day)),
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
        # Kept sorted so late (out-of-order) events land in the right place in the window.
        bisect.insort(state.recent, (tx.timestamp, tx.amount))
        if state.last_seen is None or tx.timestamp > state.last_seen:
            state.last_seen = tx.timestamp
        cutoff = bisect.bisect_left(state.recent, (state.last_seen - WINDOW,))
        del state.recent[:cutoff]

        state.known_devices.pop(tx.device_id, None)
        state.known_devices[tx.device_id] = None
        while len(state.known_devices) > MAX_KNOWN_DEVICES:
            del state.known_devices[next(iter(state.known_devices))]

        state.tx_count += 1
        state.amount_total += tx.amount


def to_vector(features: dict[str, float]) -> list[float]:
    return [features[name] for name in FEATURE_NAMES]
