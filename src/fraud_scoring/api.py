from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from fraud_scoring import __version__
from fraud_scoring.config import Settings
from fraud_scoring.features import FeatureExtractor, InMemoryAccountStore
from fraud_scoring.model import load_bundle
from fraud_scoring.schemas import ModelInfo, ScoreResponse, Transaction
from fraud_scoring.scoring import Scorer


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        bundle = load_bundle(settings.model_path)
        app.state.scorer = Scorer(bundle, FeatureExtractor(InMemoryAccountStore()), settings)
        yield

    app = FastAPI(title="Fraud Scoring Service", version=__version__, lifespan=lifespan)

    def scorer(request: Request) -> Scorer:
        return request.app.state.scorer

    @app.post("/v1/score", response_model=ScoreResponse, tags=["scoring"])
    def score(tx: Transaction, request: Request) -> ScoreResponse:
        return scorer(request).score(tx)

    @app.get("/v1/model", response_model=ModelInfo, tags=["model"])
    def model_info(request: Request) -> ModelInfo:
        bundle = scorer(request).bundle
        return ModelInfo(
            version=bundle.version,
            trained_at=bundle.trained_at,
            features=list(bundle.feature_names),
            metrics=bundle.metrics,
            review_threshold=settings.review_threshold,
            decline_threshold=settings.decline_threshold,
        )

    @app.get("/health", tags=["ops"])
    def health() -> dict[str, str]:
        return {"status": "UP"}

    return app


app = create_app()
