import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

from fraud_scoring.config import Settings
from fraud_scoring.features import FEATURE_NAMES, FeatureExtractor, InMemoryAccountStore, to_vector
from fraud_scoring.model import ModelBundle
from fraud_scoring.training.synthetic import generate


def build_dataset(n_accounts: int, days: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    events = generate(n_accounts=n_accounts, days=days, seed=seed)
    extractor = FeatureExtractor(InMemoryAccountStore())
    x = np.asarray([to_vector(extractor.process(e.tx)) for e in events], dtype=float)
    y = np.asarray([int(e.is_fraud) for e in events])
    return x, y


def train(
    n_accounts: int = 2000, days: int = 30, seed: int = 42, settings: Settings | None = None
) -> ModelBundle:
    settings = settings or Settings()
    x, y = build_dataset(n_accounts, days, seed)

    split = int(len(x) * 0.8)
    x_train, y_train, x_test, y_test = x[:split], y[:split], x[split:], y[split:]

    estimator = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        class_weight="balanced",
        early_stopping=True,
        validation_fraction=0.15,
        random_state=seed,
    )
    estimator.fit(x_train, y_train)

    proba = estimator.predict_proba(x_test)[:, 1]
    metrics = {
        "rows_train": float(len(y_train)),
        "rows_test": float(len(y_test)),
        "fraud_rate_test": float(y_test.mean()),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
    }
    for name, threshold in (
        ("review", settings.review_threshold),
        ("decline", settings.decline_threshold),
    ):
        predicted = (proba >= threshold).astype(int)
        metrics[f"precision_at_{name}"] = float(precision_score(y_test, predicted, zero_division=0))
        metrics[f"recall_at_{name}"] = float(recall_score(y_test, predicted, zero_division=0))

    now = datetime.now(UTC)
    return ModelBundle(
        estimator=estimator,
        version=f"hgb-{now:%Y%m%d}-s{seed}",
        trained_at=now.isoformat(timespec="seconds"),
        feature_names=FEATURE_NAMES,
        metrics={k: round(v, 4) for k, v in metrics.items()},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the fraud model on synthetic data")
    parser.add_argument("--accounts", type=int, default=2000)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Settings.from_env().model_path)
    args = parser.parse_args()

    bundle = train(args.accounts, args.days, args.seed, Settings.from_env())
    bundle.save(args.out)
    args.out.with_suffix(".metrics.json").write_text(json.dumps(bundle.metrics, indent=2) + "\n")
    print(f"saved {bundle.version} to {args.out}")
    print(json.dumps(bundle.metrics, indent=2))


if __name__ == "__main__":
    main()
