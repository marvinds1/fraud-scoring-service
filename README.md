# fraud-scoring-service

Real-time transaction fraud scoring with Python, FastAPI and scikit-learn.
Each payment is turned into behavioural features (velocity, amount vs. the customer's
own average, new device, foreign country, …), scored by a gradient-boosted model, and
combined with deterministic policy rules into an explainable `APPROVE` / `REVIEW` / `DECLINE`.

![CI](https://github.com/marvinds1/fraud-scoring-service/actions/workflows/ci.yml/badge.svg)

It is designed as the risk component next to
[payment-ledger-service](https://github.com/marvinds1/payment-ledger-service): the ledger
moves money, this service decides whether a movement looks like fraud.

## Highlights

| Concern | How it is handled |
|---|---|
| No training/serving skew | One `FeatureExtractor` computes features both when replaying history for training and when scoring live requests. The model never sees features calculated two different ways. |
| Online features | Per-account state (rolling 24h window, known devices, running average) updated atomically under a per-account lock. Behind a `AccountStateStore` protocol so the in-memory store can be replaced by Redis. |
| Model + policy | Model probability maps to a decision via thresholds; hard rules (`VELOCITY_BURST`, `NEW_DEVICE_FOREIGN_SPIKE`) can only make a decision stricter, never looser. |
| Explainability | Every response carries reason codes, so an analyst or the customer-facing app can tell *why*. |
| Honest evaluation | Time-based split (train on the past, test on the future), reporting ROC-AUC, PR-AUC, and precision/recall at the actual operating thresholds — PR-AUC matters more than accuracy at <1% fraud rate. |
| Safe model loading | The saved bundle carries its version, training time, metrics and feature list; the service refuses to start with a model trained on a different feature set. |
| Money | Amounts are integer minor units, never floats (same convention as the ledger). |

## Architecture

```mermaid
flowchart LR
    client([Payment service]) -->|POST /v1/score| api[FastAPI]
    api --> fx[FeatureExtractor]
    fx <-->|read + update<br/>per-account lock| store[(Account state<br/>in-memory / Redis)]
    fx --> model[Gradient boosting<br/>model bundle]
    fx --> rules[Rule engine]
    model --> decide{Decision}
    rules --> decide
    decide -->|score, decision,<br/>reason codes| api
```

Training pipeline:

```mermaid
flowchart LR
    gen[Synthetic generator<br/>normal + 3 fraud patterns] --> replay[Replay through<br/>FeatureExtractor]
    replay --> split[Time-based split 80/20]
    split --> train[HistGradientBoosting<br/>class_weight=balanced]
    train --> eval[ROC-AUC, PR-AUC,<br/>precision/recall @ thresholds]
    eval --> bundle[(model.joblib<br/>+ metrics.json)]
```

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/score` | Score one transaction |
| `GET` | `/v1/model` | Model version, training time, features, offline metrics, thresholds |
| `GET` | `/health` | Liveness |

OpenAPI UI: `/docs`.

```bash
curl -s localhost:8000/v1/score -H 'content-type: application/json' -d '{
  "transaction_id": "tx-001",
  "account_id": "acc-42",
  "amount": 250000,
  "currency": "IDR",
  "channel": "MOBILE",
  "merchant_category": "5411",
  "country": "ID",
  "home_country": "ID",
  "device_id": "phone-1",
  "timestamp": "2026-03-02T10:00:00+07:00"
}'
```

```json
{"transaction_id":"tx-001","score":0.0017,"decision":"APPROVE","reasons":["LIMITED_HISTORY"],"model_version":"hgb-20261123-s42"}
```

### Features

| Feature | Meaning |
|---|---|
| `log_amount` | `log1p(amount)` |
| `amount_vs_avg` | Amount divided by the account's historical average |
| `tx_count_1h`, `tx_count_24h` | Velocity in rolling windows |
| `log_amount_sum_1h` | Money moved in the last hour |
| `minutes_since_last` | Time since the previous transaction (capped at 24h) |
| `is_new_device` | Device never seen for this account (only when it has history) |
| `is_foreign` | Transaction country differs from the home country |
| `is_high_risk_mcc` | Money transfer, quasi-cash/crypto, gambling, direct marketing |
| `hour_of_day`, `is_night` | Local hour of the transaction |
| `history_len` | Number of previous transactions (capped at 50) |
| `channel_*` | One-hot channel (mobile, web, ATM, POS) |

### Decision logic

1. Model probability → `APPROVE` (< 0.30), `REVIEW` (≥ 0.30), `DECLINE` (≥ 0.80). Thresholds are configurable.
2. Hard rules set a minimum decision: `VELOCITY_BURST` (≥ 10 tx in 1h) and
   `NEW_DEVICE_FOREIGN_SPIKE` (new device + abroad + ≥ 5× usual amount) always decline.
3. The stricter of the two wins. Soft signals (`AMOUNT_SPIKE`, `NEW_DEVICE`, `NIGHT_TIME`, …) are returned as reasons only.

## Model

Real fraud data is not public, so `training/synthetic.py` simulates customers with their own
spending profile — including legitimate travel, new phones and high-risk merchants so the
signals are noisy — and injects three attack patterns: account takeover, card testing and a
subtle domestic takeover.

Offline metrics on the held-out future 20% (seed 42, ~128k transactions, 0.6% fraud):

| ROC-AUC | PR-AUC | Precision @ review | Recall @ review | Precision @ decline | Recall @ decline |
|---|---|---|---|---|---|
| 0.9998 | 0.978 | 0.82 | 0.97 | 0.95 | 0.90 |

These numbers say the pipeline works end-to-end; they are high because the patterns are
synthetic and fairly separable. They are not a claim about real-world fraud performance.

## Running locally

Requirements: [uv](https://docs.astral.sh/uv/) (Python 3.12 is installed automatically).

```bash
uv sync
uv run fraud-train                                  # writes models/model.joblib (+ metrics)
uv run uvicorn fraud_scoring.api:app --reload       # http://localhost:8000/docs
uv run pytest                                       # unit + API tests (trains a small model)
```

Docker (the model is trained during the image build):

```bash
docker build -t fraud-scoring-service .
docker run -p 8000:8000 fraud-scoring-service
```

Configuration (environment variables): `FRAUD_MODEL_PATH`, `FRAUD_REVIEW_THRESHOLD`, `FRAUD_DECLINE_THRESHOLD`.

## Project layout

```
src/fraud_scoring/
  api.py            FastAPI app factory and endpoints
  schemas.py        Request/response models and validation
  features.py       Online feature extraction + account state store
  rules.py          Hard rules and reason codes
  scoring.py        Combines model score and rules into a decision
  model.py          Versioned model bundle (save/load/validate)
  training/
    synthetic.py    Labelled synthetic transaction stream
    train.py        Dataset replay, training, evaluation (`fraud-train`)
tests/              pytest suite
```

## Roadmap

- Kafka consumer for `ledger.transfer-events` from payment-ledger-service (score asynchronously, publish `fraud.decisions`).
- Redis-backed `AccountStateStore` so several replicas share account state.
- Prometheus metrics: decision distribution, score histogram, latency; drift monitoring of feature distributions.
- Per-decision explanations with SHAP instead of rule-based reasons only.
- Model registry (MLflow) and shadow deployment of a challenger model.

## License

MIT
