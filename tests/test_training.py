from fraud_scoring.model import load_bundle
from fraud_scoring.training.synthetic import generate


def test_generator_is_deterministic_and_time_ordered():
    first = generate(n_accounts=50, days=5, seed=1)
    second = generate(n_accounts=50, days=5, seed=1)

    assert [e.tx for e in first] == [e.tx for e in second]
    timestamps = [e.tx.timestamp for e in first]
    assert timestamps == sorted(timestamps)


def test_trained_model_separates_fraud_from_normal(model_path):
    bundle = load_bundle(model_path)

    assert bundle.metrics["roc_auc"] > 0.9
    assert bundle.metrics["pr_auc"] > 0.5
    assert bundle.metrics["recall_at_review"] > 0.6
