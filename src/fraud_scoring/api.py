import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status

from fraud_scoring import __version__
from fraud_scoring.config import Settings
from fraud_scoring.features import FeatureExtractor, InMemoryAccountStore
from fraud_scoring.model import load_bundle
from fraud_scoring.schemas import ModelInfo, ScoreResponse, Transaction
from fraud_scoring.scoring import DuplicateTransactionError, Scorer
from fraud_scoring.security import BodySizeLimitMiddleware, api_key_valid

log = logging.getLogger("fraud_scoring")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if not settings.auth_enabled:
            log.warning("FRAUD_API_KEYS is not set: API authentication is DISABLED")
        bundle = load_bundle(settings.model_path)
        store = InMemoryAccountStore(max_accounts=settings.max_accounts)
        app.state.scorer = Scorer(bundle, FeatureExtractor(store), settings)
        yield

    app = FastAPI(title="Fraud Scoring Service", version=__version__, lifespan=lifespan)
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_body_bytes)

    def authenticate(x_api_key: Annotated[str | None, Header()] = None) -> None:
        if settings.auth_enabled and not api_key_valid(x_api_key, settings.api_keys):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="missing or invalid API key",
                headers={"WWW-Authenticate": "ApiKey"},
            )

    def scorer(request: Request) -> Scorer:
        return request.app.state.scorer

    @app.post(
        "/v1/score",
        response_model=ScoreResponse,
        tags=["scoring"],
        dependencies=[Depends(authenticate)],
        responses={409: {"description": "transaction_id already scored with a different payload"}},
    )
    def score(tx: Transaction, request: Request, response: Response) -> ScoreResponse:
        try:
            outcome = scorer(request).score(tx)
        except DuplicateTransactionError:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="transaction_id was already scored with a different payload",
            ) from None
        if outcome.replayed:
            response.headers["Idempotent-Replayed"] = "true"
        return outcome.response

    @app.get(
        "/v1/model", response_model=ModelInfo, tags=["model"], dependencies=[Depends(authenticate)]
    )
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
