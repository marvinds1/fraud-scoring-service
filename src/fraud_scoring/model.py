from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import ClassifierMixin

from fraud_scoring.features import FEATURE_NAMES


@dataclass
class ModelBundle:
    estimator: ClassifierMixin
    version: str
    trained_at: str
    feature_names: tuple[str, ...]
    metrics: dict[str, float]

    def predict_proba(self, vectors: list[list[float]]) -> np.ndarray:
        return self.estimator.predict_proba(np.asarray(vectors, dtype=float))[:, 1]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)


def load_bundle(path: Path) -> ModelBundle:
    if not path.exists():
        raise FileNotFoundError(f"model not found at {path}; run `uv run fraud-train` first")
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle):
        raise TypeError(f"{path} does not contain a ModelBundle")
    if tuple(bundle.feature_names) != FEATURE_NAMES:
        raise ValueError("model was trained on a different feature set; retrain it")
    return bundle
