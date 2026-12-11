# sentinel-mlops — Closed-Loop Production MLOps Platform

An end-to-end, closed-loop MLOps platform covering **data quality gating → Optuna multi-model tuning → MLflow 3.x tracking & `@champion`/`@challenger` registry → high-availability FastAPI inference (canary/shadow routing, SHAP explainability, OOD guardrails, RBAC) → multi-dimensional drift monitoring (PSI, KS, Chi-Square/JS, Prediction Drift) → automated retraining → dark-mode Control Center UI**.

- **Stack:** Python 3.10–3.12 · Scikit-learn · XGBoost · Optuna · MLflow 3.x · SHAP · FastAPI · Prometheus · PyJWT · Docker Compose · GitHub Actions
- **License:** MIT

---

## Closed-Loop Architecture

```mermaid
flowchart LR
    subgraph Data["1. Data & Quality Gate"]
        D["generator.py<br/>4,000 rows + SHA-256"]
        V["validation.py<br/>Schema · Nulls · Range · Balance"]
        D --> V
    end

    subgraph Train["2. Tune, Track & Promote"]
        E["estimators.py<br/>Optuna + Nested MLflow Runs"]
        X["explainability.py<br/>SHAP · Confusion Matrix · ROC"]
        G["promotion.py<br/>Holdout + Latency/Size Gates"]
        R["registry.py<br/>MLflow @challenger / @champion<br/>+ SHA-256 Manifest"]
        V --> E --> X --> G --> R
    end

    subgraph Serve["3. Hardened Serving & UI"]
        OOD["security/ood.py<br/>Isolation Forest Guard"]
        AUTH["security/auth.py<br/>API Key / JWT RBAC + Rate Limit"]
        API["FastAPI /api/v1/*<br/>Canary/Shadow · SHAP Top-3<br/>Batch CSV/JSON · /dashboard"]
        STORE["SQLite Inference Store<br/>+ Prometheus /metrics"]
        R --> API
        AUTH --> API
        OOD --> API
        API --> STORE
    end

    subgraph Monitor["4. Drift & Self-Healing Loop"]
        M["monitoring/drift.py<br/>PSI · KS · Chi2/JS · Pred Drift"]
        RT["retrainer.py / scheduler.py<br/>Auto-Retrain + Alert JSONL"]
        STORE --> M
        M -->|severe drift| RT
        RT -.->|fresh + prod batch| V
    end
```

---

## Multi-Model Benchmark Results (Real Run)

Executed with `python -m mlpipe.cli train` (8 Optuna trials per candidate on `4,000` rows — `3,200` train / `800` stratified holdout, `seed=42`, Python 3.12.13, Scikit-learn 1.10.0, XGBoost 3.4.1, MLflow 3.18.1):

| Candidate | Estimator | CV ROC-AUC | Holdout ROC-AUC | Holdout PR-AUC | Holdout F1 | Accuracy | Model p95 Latency | Size (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`hist_gradient_boosting`** (Winner) | `sklearn.HistGradientBoostingClassifier` | `0.9848` | **`0.9853`** | **`0.9841`** | `0.9299` | `0.9450` | `12.55 ms` | `0.4631` |
| `xgboost` | `xgboost.XGBClassifier` | `0.9849` | `0.9845` | `0.9831` | `0.9348` | `0.9488` | `5.99 ms` | `0.3901` |
| `random_forest` | `sklearn.RandomForestClassifier` | `0.9794` | `0.9842` | `0.9794` | `0.9219` | `0.9388` | `26.02 ms` | `3.3013` |
| `logistic_regression` | `sklearn.LogisticRegression` | `0.8462` | `0.8645` | `0.8543` | `0.7488` | `0.8063` | `4.15 ms` | `0.0041` |

- **Registered `@champion`:** `v1` (`manifest_sha256: 59d19a5f625ac997...`, `sha256_verified: true`)
- **End-to-End FastAPI `/api/v1/predict` Latency** (50 sequential requests including Isolation Forest OOD check, SHAP top-3 driver computation, and SQLite WAL persistence): **`p50 = 98.60 ms`**, **`p95 = 126.20 ms`**, **`error_rate = 0.0%`**

---

## Drift Monitoring Thresholds & Verified Simulation Output

Configured in [`configs/config.yaml`](configs/config.yaml):

| Signal | Threshold | Action |
| --- | --- | --- |
| Numeric Feature PSI | `0.10` (moderate) / `>= 0.25` (significant) | Investigate / Retrain |
| Numeric KS Two-Sample Test | `alpha < 0.05` (with `PSI >= 0.10`) | Flag feature drift |
| Categorical (`segment`) JS / Chi-Square | `JS >= 0.10` or `chi2 p < 0.05` | Flag categorical drift |
| Prediction Score Drift (PSI) | `>= 0.20` | Trigger automated retrain |

Observed output from `python -m mlpipe.cli drift-check --simulate-drift` (`n_samples = 300`):
- **Overall decision:** `drift_detected: true`, `severe_drift: true`, `recommended_action: "retrain"`, `n_features_drifted: 7`
- **Numeric drift:** `max_psi = 10.2956` (`num_0`), `min_ks_pvalue = 0.0` (all 6 numeric features flagged `significant`)
- **Categorical (`segment`) drift:** `chi2_statistic = 292.0306` (`p = 0.0`), `js_divergence = 0.1577`
- **Prediction drift:** `psi = 2.7809`, `ks_statistic = 0.3204` (`p = 0.0`), mean score shifted `0.3891` → `0.2024`
- **Closed-loop outcome:** `retrain_triggered: true` → trained and registered `@challenger` `v2` (`roc_auc = 0.9834`, `f1 = 0.9408`); promotion gate safely retained `@champion` `v1` (`roc_auc = 0.9853`) because `v2` did not exceed `v1` on holdout `roc_auc`.

> Candidate selection logs nested MLflow child runs, input/output model signatures, confusion matrix, ROC curve, and SHAP global importance plots. `@challenger` is promoted to `@champion` only after clearing `min_roc_auc` (`0.75`), `min_f1` (`0.65`), `max_inference_latency_ms` (`50.0`), `max_model_size_mb` (`100.0`), and beating the incumbent `@champion`.

---

## Security & Governance Highlights

- **SHA-256 Artifact & Dataset Integrity (`src/security/artifacts.py`)**: Every registered model version writes a `manifest.sha256.json` covering `model.joblib`, `ood_detector.joblib`, `baseline.json`, `feature_schema.json`, `metrics.json`, and `model_card.md` alongside the training dataset digest. Model loading fails closed (`ArtifactIntegrityError`) if any byte is modified.
- **Out-of-Distribution (OOD) Guardrail (`src/security/ood.py`)**: An `IsolationForest` + z-score envelope fitted on clean preprocessed training features flags adversarial or extreme inputs with `is_ood: true` and applies a configurable confidence penalty pulling probability toward `0.5`.
- **RBAC Authentication & Rate Limiting (`src/security/auth.py`, `rate_limit.py`)**: Administrative endpoints (`/api/v1/models/reload`, `/api/v1/models/rollback`, `/api/v1/drift/retrain`, `/api/v1/monitor/report`, `/api/v1/security/audit`) enforce `X-API-Key` or HS256 JWT Bearer RBAC (`viewer` / `operator` / `admin`) plus per-client sliding-window rate limiting (`429 Too Many Requests`).
- **Hash-Chained Audit Trail (`src/security/audit.py`)**: Writes append-only JSONL records (`artifacts/security_audit.jsonl`) linking `prev_hash` → `entry_hash` for promotions, rollbacks, reloads, auth failures, rate limits, tamper blocks, and drift retrains.

---

## Repository Layout

```text
mlops-pipeline/
├── configs/
│   └── config.yaml                 # YAML defaults validated by Pydantic Settings
├── src/
│   ├── data/                       # Synthetic generator, strict schemas, Data Quality Gate
│   ├── training/                   # ColumnTransformer, Optuna benchmark, SHAP, MLflow Registry & gates
│   ├── serving/                    # FastAPI microservice, canary/shadow loader, SQLite store, Control Center UI
│   ├── monitoring/                 # PSI + KS + Chi2/JS + Prediction Drift, Prometheus metrics, auto-retrainer
│   ├── security/                   # SHA-256 manifests, IsolationForest OOD guard, RBAC, rate limit, audit log
│   └── mlpipe/                     # Pydantic config loader & unified CLI
├── tests/                          # 26 unit & integration tests
├── Dockerfile                      # Multi-stage build (non-root runtime)
├── docker-compose.yml              # Full stack: MLflow Server + FastAPI/Dashboard + Drift Monitor Scheduler
├── Makefile                        # install | lint | fmt | test | train | serve | drift-check | docker
└── .github/workflows/ci.yml        # Ruff + Pytest (3.10–3.12) + E2E train + Docker build
```

---

## Quickstart

### Local Environment

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,boosting]"

# 1. Run data validation, Optuna benchmarking, MLflow registration & @champion promotion
python -m mlpipe.cli train

# 2. Launch FastAPI serving & Control Center Dashboard (http://localhost:8000/dashboard)
python -m mlpipe.cli serve

# 3. Simulate severe drift & trigger closed-loop retraining
python -m mlpipe.cli drift-check --simulate-drift

# 4. Run lint & tests
ruff check .
pytest -v
```

### Full Docker Compose Stack (MLflow + FastAPI + Drift Scheduler)

```bash
docker compose up --build
```

- **MLOps Control Center UI:** `http://localhost:8000/dashboard`
- **API Docs (Swagger):** `http://localhost:8000/docs`
- **MLflow Tracking & Model Registry UI:** `http://localhost:5000`
- **Prometheus Metrics:** `http://localhost:8000/metrics`

---

## Key API Endpoints

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `GET` | `/health/live`, `/health/ready` | Public | Liveness & SHA-256-verified `@champion` readiness probes |
| `GET` | `/dashboard` | Public | Dark-mode MLOps Control Center UI |
| `GET` | `/metrics` | Public | Prometheus exposition (`mlpipe_requests_total`, latency, `mlpipe_max_psi_score`) |
| `GET` | `/api/v1/model/info` | Public | Active `@champion` vs `@challenger` metadata, metrics, SHA-256 status |
| `POST` | `/api/v1/predict` | Rate-limited | Single prediction with top-3 SHAP drivers, OOD guard, canary/shadow routing |
| `POST` | `/api/v1/predict/batch` | Rate-limited | Async JSON or CSV upload batch scoring |
| `GET` | `/api/v1/monitor/report` | `viewer+` | Live PSI, KS-test, Chi-Square/JS divergence, Prediction Drift & latency |
| `POST` | `/api/v1/drift/retrain` | `operator+` | Evaluate live/simulated drift and trigger closed-loop retraining |
| `POST` | `/api/v1/models/reload` | `admin` | Zero-downtime hot-reload of `@champion`/`@challenger` |
| `POST` | `/api/v1/models/rollback` | `admin` | Atomic rollback of `@champion` to `@previous` |
