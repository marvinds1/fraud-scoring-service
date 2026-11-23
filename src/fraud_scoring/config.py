import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    model_path: Path = Path("models/model.joblib")
    review_threshold: float = 0.30
    decline_threshold: float = 0.80

    def __post_init__(self) -> None:
        if not 0 < self.review_threshold < self.decline_threshold <= 1:
            raise ValueError("thresholds must satisfy 0 < review < decline <= 1")

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_path=Path(os.getenv("FRAUD_MODEL_PATH", str(cls.model_path))),
            review_threshold=float(os.getenv("FRAUD_REVIEW_THRESHOLD", cls.review_threshold)),
            decline_threshold=float(os.getenv("FRAUD_DECLINE_THRESHOLD", cls.decline_threshold)),
        )
