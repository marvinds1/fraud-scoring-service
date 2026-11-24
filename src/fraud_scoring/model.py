import hashlib
import hmac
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
        checksum_path(path).write_text(_sha256(path) + "\n")


def checksum_path(path: Path) -> Path:
    return path.with_name(path.name + ".sha256")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_bundle(path: Path) -> ModelBundle:
    """Loads a bundle after verifying its SHA-256.

    joblib uses pickle, which executes code while loading; the checksum written at training
    time makes sure only the artifact we produced is ever unpickled.
    """
    if not path.exists():
        raise FileNotFoundError(f"model not found at {path}; run `uv run fraud-train` first")
    expected_file = checksum_path(path)
    if not expected_file.exists():
        raise ValueError(f"checksum file {expected_file} missing; refusing to load {path}")
    if not hmac.compare_digest(_sha256(path), expected_file.read_text().strip()):
        raise ValueError(f"checksum mismatch for {path}; refusing to load a modified model")

    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle):
        raise TypeError(f"{path} does not contain a ModelBundle")
    if tuple(bundle.feature_names) != FEATURE_NAMES:
        raise ValueError("model was trained on a different feature set; retrain it")
    return bundle
