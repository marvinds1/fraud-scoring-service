from fraud_scoring import rules
from fraud_scoring.config import Settings
from fraud_scoring.features import FeatureExtractor, to_vector
from fraud_scoring.model import ModelBundle
from fraud_scoring.schemas import Decision, ScoreResponse, Transaction


class Scorer:
    def __init__(self, bundle: ModelBundle, extractor: FeatureExtractor, settings: Settings):
        self._bundle = bundle
        self._extractor = extractor
        self._settings = settings

    @property
    def bundle(self) -> ModelBundle:
        return self._bundle

    def score(self, tx: Transaction) -> ScoreResponse:
        features = self._extractor.process(tx)
        probability = float(self._bundle.predict_proba([to_vector(features)])[0])
        outcome = rules.evaluate(features)

        decision = max(
            self._decision_for(probability), outcome.minimum_decision, key=lambda d: d.severity
        )
        return ScoreResponse(
            transaction_id=tx.transaction_id,
            score=round(probability, 4),
            decision=decision,
            reasons=outcome.reasons,
            model_version=self._bundle.version,
        )

    def _decision_for(self, probability: float) -> Decision:
        if probability >= self._settings.decline_threshold:
            return Decision.DECLINE
        if probability >= self._settings.review_threshold:
            return Decision.REVIEW
        return Decision.APPROVE
