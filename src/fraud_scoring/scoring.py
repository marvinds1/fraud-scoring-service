import hashlib
from dataclasses import dataclass

from fraud_scoring import rules
from fraud_scoring.cache import BoundedCache
from fraud_scoring.config import Settings
from fraud_scoring.features import FeatureExtractor, to_vector
from fraud_scoring.model import ModelBundle
from fraud_scoring.schemas import Decision, ScoreResponse, Transaction


class DuplicateTransactionError(Exception):
    """The transaction id was already scored with a different payload."""


@dataclass(frozen=True)
class ScoreOutcome:
    response: ScoreResponse
    replayed: bool


@dataclass(frozen=True)
class _Scored:
    fingerprint: str
    response: ScoreResponse


class Scorer:
    """Scores transactions exactly once per transaction id.

    A retried request (same id, same payload) gets the original answer back and does not
    touch account state again, so retries never inflate velocity features. The check and the
    state update happen under the account lock, so concurrent duplicates cannot both win.
    """

    def __init__(self, bundle: ModelBundle, extractor: FeatureExtractor, settings: Settings):
        self._bundle = bundle
        self._extractor = extractor
        self._settings = settings
        self._results: BoundedCache[str, _Scored] = BoundedCache(
            settings.idempotency_max_entries, settings.idempotency_ttl_seconds
        )

    @property
    def bundle(self) -> ModelBundle:
        return self._bundle

    def score(self, tx: Transaction) -> ScoreOutcome:
        fingerprint = hashlib.sha256(tx.model_dump_json().encode()).hexdigest()
        with self._extractor.account(tx.account_id) as state:
            previous = self._results.get(tx.transaction_id)
            if previous is not None:
                return self._replay(previous, fingerprint)

            features = self._extractor.update(state, tx)
            probability = float(self._bundle.predict_proba([to_vector(features)])[0])
            outcome = rules.evaluate(features)
            decision = max(
                self._decision_for(probability),
                outcome.minimum_decision,
                key=lambda d: d.severity,
            )
            response = ScoreResponse(
                transaction_id=tx.transaction_id,
                score=round(probability, 4),
                decision=decision,
                reasons=outcome.reasons,
                model_version=self._bundle.version,
            )
            stored = self._results.put_if_absent(tx.transaction_id, _Scored(fingerprint, response))
            if stored.response is not response:
                return self._replay(stored, fingerprint)
            return ScoreOutcome(response, replayed=False)

    @staticmethod
    def _replay(previous: _Scored, fingerprint: str) -> ScoreOutcome:
        if previous.fingerprint != fingerprint:
            raise DuplicateTransactionError
        return ScoreOutcome(previous.response, replayed=True)

    def _decision_for(self, probability: float) -> Decision:
        if probability >= self._settings.decline_threshold:
            return Decision.DECLINE
        if probability >= self._settings.review_threshold:
            return Decision.REVIEW
        return Decision.APPROVE
