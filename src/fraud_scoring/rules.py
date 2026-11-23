"""Deterministic rules that run next to the model.

Hard rules force a minimum decision regardless of the model score (policy, not statistics).
Soft signals never change the decision; they explain it as reason codes.
"""

from dataclasses import dataclass, field

from fraud_scoring.schemas import Decision

VELOCITY_BURST_1H = 10
HIGH_VELOCITY_1H = 5
AMOUNT_SPIKE_RATIO = 3.0
TAKEOVER_SPIKE_RATIO = 5.0
NEW_ACCOUNT_HISTORY = 3


@dataclass(frozen=True)
class RuleOutcome:
    minimum_decision: Decision = Decision.APPROVE
    reasons: list[str] = field(default_factory=list)


def evaluate(f: dict[str, float]) -> RuleOutcome:
    hard: list[tuple[str, Decision]] = []
    soft: list[str] = []

    if f["tx_count_1h"] >= VELOCITY_BURST_1H:
        hard.append(("VELOCITY_BURST", Decision.DECLINE))
    if f["is_new_device"] and f["is_foreign"] and f["amount_vs_avg"] >= TAKEOVER_SPIKE_RATIO:
        hard.append(("NEW_DEVICE_FOREIGN_SPIKE", Decision.DECLINE))

    if f["tx_count_1h"] >= HIGH_VELOCITY_1H:
        soft.append("HIGH_VELOCITY")
    if f["amount_vs_avg"] >= AMOUNT_SPIKE_RATIO:
        soft.append("AMOUNT_SPIKE")
    if f["is_new_device"]:
        soft.append("NEW_DEVICE")
    if f["is_foreign"]:
        soft.append("FOREIGN_COUNTRY")
    if f["is_high_risk_mcc"]:
        soft.append("HIGH_RISK_MERCHANT")
    if f["is_night"]:
        soft.append("NIGHT_TIME")
    if f["history_len"] < NEW_ACCOUNT_HISTORY:
        soft.append("LIMITED_HISTORY")

    minimum = max((d for _, d in hard), key=lambda d: d.severity, default=Decision.APPROVE)
    return RuleOutcome(minimum_decision=minimum, reasons=[code for code, _ in hard] + soft)
