from fraud_scoring.rules import evaluate
from fraud_scoring.schemas import Decision

BASELINE = {
    "tx_count_1h": 0.0,
    "amount_vs_avg": 1.0,
    "is_new_device": 0.0,
    "is_foreign": 0.0,
    "is_high_risk_mcc": 0.0,
    "is_night": 0.0,
    "history_len": 20.0,
}


def test_normal_activity_has_no_reasons():
    outcome = evaluate(BASELINE)

    assert outcome.minimum_decision is Decision.APPROVE
    assert outcome.reasons == []


def test_velocity_burst_forces_decline():
    outcome = evaluate({**BASELINE, "tx_count_1h": 12.0})

    assert outcome.minimum_decision is Decision.DECLINE
    assert outcome.reasons[0] == "VELOCITY_BURST"
    assert "HIGH_VELOCITY" in outcome.reasons


def test_new_device_abroad_with_spike_forces_decline():
    outcome = evaluate({**BASELINE, "is_new_device": 1.0, "is_foreign": 1.0, "amount_vs_avg": 8.0})

    assert outcome.minimum_decision is Decision.DECLINE
    assert outcome.reasons[0] == "NEW_DEVICE_FOREIGN_SPIKE"


def test_soft_signals_explain_without_forcing_a_decision():
    outcome = evaluate({**BASELINE, "is_new_device": 1.0, "is_night": 1.0, "history_len": 1.0})

    assert outcome.minimum_decision is Decision.APPROVE
    assert outcome.reasons == ["NEW_DEVICE", "NIGHT_TIME", "LIMITED_HISTORY"]
