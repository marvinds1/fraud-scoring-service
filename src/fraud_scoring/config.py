import os
from dataclasses import dataclass, field
from pathlib import Path

MIN_API_KEY_LENGTH = 16


@dataclass(frozen=True)
class Settings:
    model_path: Path = Path("models/model.joblib")
    review_threshold: float = 0.30
    decline_threshold: float = 0.80
    api_keys: tuple[str, ...] = field(default=(), repr=False)
    max_body_bytes: int = 16 * 1024
    max_accounts: int = 100_000
    idempotency_max_entries: int = 200_000
    idempotency_ttl_seconds: float = 24 * 3600

    def __post_init__(self) -> None:
        if not 0 < self.review_threshold < self.decline_threshold <= 1:
            raise ValueError("thresholds must satisfy 0 < review < decline <= 1")
        if any(len(key) < MIN_API_KEY_LENGTH for key in self.api_keys):
            raise ValueError(f"API keys must be at least {MIN_API_KEY_LENGTH} characters")

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_keys)

    @classmethod
    def from_env(cls) -> "Settings":
        keys = tuple(k.strip() for k in os.getenv("FRAUD_API_KEYS", "").split(",") if k.strip())
        return cls(
            model_path=Path(os.getenv("FRAUD_MODEL_PATH", str(cls.model_path))),
            review_threshold=float(os.getenv("FRAUD_REVIEW_THRESHOLD", cls.review_threshold)),
            decline_threshold=float(os.getenv("FRAUD_DECLINE_THRESHOLD", cls.decline_threshold)),
            api_keys=keys,
            max_accounts=int(os.getenv("FRAUD_MAX_ACCOUNTS", cls.max_accounts)),
        )
