"""Synthetic transaction stream with labelled fraud patterns.

Real fraud data is not public, so the generator models behaviour instead:
legitimate customers with their own spending profile (including legitimate travel and
new phones, so the signals are noisy), plus three attack patterns:

* account takeover - new device, often abroad and at night, amounts far above normal;
* card testing     - a burst of tiny online/POS payments followed by a large one;
* subtle takeover  - new device but domestic and only moderately larger amounts.
"""

import math
import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from fraud_scoring.schemas import Channel, Transaction

HOME_COUNTRIES = ["ID", "ID", "ID", "SG", "MY"]
FOREIGN_COUNTRIES = ["SG", "MY", "TH", "AU", "JP", "US", "GB", "NG", "RU"]
COMMON_MCC = ["5411", "5812", "5814", "5541", "4121", "5999", "4900", "5311", "5732"]
HIGH_RISK_MCC = ["4829", "6051", "7995", "5967"]
CHANNEL_WEIGHTS = {Channel.MOBILE: 0.55, Channel.POS: 0.25, Channel.WEB: 0.12, Channel.ATM: 0.08}


@dataclass(frozen=True)
class LabelledTransaction:
    tx: Transaction
    is_fraud: bool


@dataclass(frozen=True)
class _Profile:
    account_id: str
    home: str
    devices: list[str]
    typical_amount: float
    daily_rate: float


def generate(
    n_accounts: int = 2000, days: int = 30, seed: int = 42, fraud_rate: float = 0.04
) -> list[LabelledTransaction]:
    rng = random.Random(seed)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    events: list[LabelledTransaction] = []
    counter = 0

    def make(profile: _Profile, ts: datetime, amount: int, **overrides) -> Transaction:
        nonlocal counter
        counter += 1
        fields = {
            "transaction_id": f"tx-{counter:08d}",
            "account_id": profile.account_id,
            "amount": max(amount, 100),
            "currency": "IDR" if profile.home == "ID" else "USD",
            "channel": _weighted(rng, CHANNEL_WEIGHTS),
            "merchant_category": rng.choice(COMMON_MCC),
            "country": profile.home,
            "home_country": profile.home,
            "device_id": rng.choice(profile.devices),
            "timestamp": ts,
        }
        fields.update(overrides)
        return Transaction(**fields)

    for i in range(n_accounts):
        profile = _Profile(
            account_id=f"acc-{i:05d}",
            home=rng.choice(HOME_COUNTRIES),
            devices=[f"dev-{i}-{d}" for d in range(rng.randint(1, 3))],
            typical_amount=rng.lognormvariate(11.5, 0.8),
            daily_rate=rng.uniform(0.3, 4.0),
        )

        for day in range(days):
            for _ in range(_poisson(rng, profile.daily_rate)):
                ts = start + timedelta(
                    days=day, hours=_daytime_hour(rng), minutes=rng.random() * 60
                )
                amount = int(rng.lognormvariate(0, 0.6) * profile.typical_amount)
                overrides = {}
                if rng.random() < 0.02:
                    overrides["country"] = rng.choice(FOREIGN_COUNTRIES)
                if rng.random() < 0.01:
                    overrides["device_id"] = f"dev-{i}-new-{day}"
                if rng.random() < 0.03:
                    overrides["merchant_category"] = rng.choice(HIGH_RISK_MCC)
                events.append(LabelledTransaction(make(profile, ts, amount, **overrides), False))

        if rng.random() < fraud_rate:
            attack_start = start + timedelta(
                days=rng.randint(days // 3, days - 1), hours=rng.random() * 24
            )
            pattern = rng.choices(
                ["takeover", "card_testing", "subtle"], weights=[0.45, 0.3, 0.25]
            )[0]
            events.extend(_attack(rng, pattern, profile, attack_start, make))

    events.sort(key=lambda e: e.tx.timestamp)
    return events


def _attack(rng, pattern, profile, at, make) -> list[LabelledTransaction]:
    device = f"dev-attacker-{rng.randrange(10**6)}"
    result = []
    if pattern == "takeover":
        country = rng.choice(FOREIGN_COUNTRIES) if rng.random() < 0.6 else profile.home
        if rng.random() < 0.6:
            at = at.replace(hour=rng.randint(0, 5))
        for n in range(rng.randint(1, 4)):
            result.append(
                make(
                    profile,
                    at + timedelta(minutes=n * rng.uniform(2, 15)),
                    int(profile.typical_amount * rng.uniform(5, 20)),
                    device_id=device,
                    country=country,
                    channel=rng.choice([Channel.MOBILE, Channel.WEB]),
                    merchant_category=rng.choice(HIGH_RISK_MCC + COMMON_MCC[:2]),
                )
            )
    elif pattern == "card_testing":
        burst = rng.randint(5, 15)
        for n in range(burst):
            result.append(
                make(
                    profile,
                    at + timedelta(minutes=n * rng.uniform(0.5, 3)),
                    rng.randint(1_000, 15_000),
                    device_id=device,
                    channel=rng.choice([Channel.WEB, Channel.POS]),
                    merchant_category="5999",
                )
            )
        result.append(
            make(
                profile,
                at + timedelta(minutes=burst * 3 + 1),
                int(profile.typical_amount * rng.uniform(3, 10)),
                device_id=device,
                channel=Channel.WEB,
                merchant_category=rng.choice(HIGH_RISK_MCC),
            )
        )
    else:
        for n in range(rng.randint(1, 3)):
            result.append(
                make(
                    profile,
                    at + timedelta(minutes=n * rng.uniform(5, 40)),
                    int(profile.typical_amount * rng.uniform(1.5, 4)),
                    device_id=device,
                )
            )
    return [LabelledTransaction(tx, True) for tx in result]


def _weighted(rng: random.Random, weights: dict):
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def _daytime_hour(rng: random.Random) -> int:
    return rng.randint(0, 23) if rng.random() < 0.05 else rng.randint(7, 22)


def _poisson(rng: random.Random, lam: float) -> int:
    count, threshold, product = 0, math.exp(-lam), rng.random()
    while product > threshold:
        count += 1
        product *= rng.random()
    return count
