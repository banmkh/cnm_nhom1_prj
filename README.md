# Customer Churn MLOps System

An end-to-end MLOps project for customer churn prediction with data versioning, a Feast feature store, MLflow experiment tracking and registry, model serving via FastAPI, and drift monitoring.

## Overview

This repository contains three main pipelines plus infrastructure:

- Data pipeline with DVC and Feast (file-based offline store, Redis online store).
- Model pipeline with MLflow tracking/registry and scikit-learn classifiers.
- Serving pipeline with FastAPI + Gradio, plus drift monitoring using Evidently.
- Infrastructure stacks for MLflow, Kafka, Airflow, and monitoring (Prometheus/Grafana/Loki).

## Project Architecture

```mermaid
flowchart LR
  subgraph DataPipeline[Data Pipeline]
    DVC[DVC Versioned Data] --> FEAST_PREP[Prepare Feast Data]
    FEAST_PREP --> FEAST[Feast Feature Store]
    FEAST --> REDIS[(Redis Online Store)]
  end

  subgraph ModelPipeline[Model Pipeline]
    TRAIN[Train Classifier] --> MLFLOW[MLflow Tracking/Registry]
  end

  subgraph Serving[Serving Pipeline]
    API[FastAPI API] --> DRIFT[Drift Monitoring]
    UI[Gradio UI] --> API
  end

  DVC --> TRAIN
  FEAST --> TRAIN
  MLFLOW --> API

  subgraph Infra[Infrastructure]
    MLFLOW_SVC[MLflow + MySQL + MinIO]
    AIRFLOW[Airflow]
    KAFKA[Kafka]
    MONITOR[Prometheus + Grafana + Loki]
  end

  MLFLOW_SVC --> MLFLOW
  MONITOR --> DRIFT
```

## Repository Structure

```
aio2025-mlops-project01/
├── data-pipeline/                      # DVC + Feast feature store
│   ├── data/                           # Raw/processed data (DVC-tracked)
│   ├── churn_feature_store/
│   │   └── churn_features/feature_repo # Feast repo and configs
│   ├── scripts/                        # Data processing utilities
│   └── requirements.txt                # DVC + Feast dependencies
│
├── model_pipeline/                     # Training + evaluation
│   └── src/
│       ├── config/                     # Model configs (YAML)
│       ├── data/                       # Notebooks
│       ├── mlflow_utils/               # MLflow helpers
│       ├── model/                      # Generic trainer + evaluator
│       ├── run_sh/                     # Training/eval/register scripts
│       ├── scripts/                    # Python entrypoints
│       └── tests/                      # Unit/integration tests
│
├── serving_pipeline/                   # API + UI
│   ├── api/                            # FastAPI app + routers
│   ├── monitoring.py                   # Drift report utilities
│   ├── docker-compose.yml              # API + UI containers
│   └── requirements.txt                # Serving dependencies
│
├── infra/
│   ├── docker/                         # Docker Compose stacks
│   └── k8s/                            # Kubernetes manifests
│
├── cloudflare_tunnel/                  # Cloudflare tunnel config
└── README.md
```

## MLOps Components

- Feature Store: Feast repo under `data-pipeline/churn_feature_store/churn_features/feature_repo` with Redis online store.
- Experiment Tracking: MLflow server in `infra/docker/mlflow` (MySQL backend + MinIO artifacts).
- Model Registry: MLflow registry via `model_pipeline/src/scripts/register_model.py`.
- Serving: FastAPI app in `serving_pipeline/api` with Gradio UI.
- Drift Monitoring: `/monitor/drift` endpoint uses Evidently and stores HTML reports in `serving_pipeline/api/reports/drift` when requested.

## Step-by-step Setup

### 1. Prerequisites

- Python 3.10+
- Docker 20.10+ and Docker Compose v2
- Git

### 2. Create the shared Docker network

```bash
docker network create aio-network
```

### 3. Start infrastructure (Docker)

Create the MLflow env file used by `infra/docker/mlflow/docker-compose.yaml`:

```bash
cat <<'ENV' > infra/docker/mlflow/.env
MYSQL_DATABASE=mlflow
MYSQL_USER=mlflow
MYSQL_PASSWORD=mlflow
MYSQL_ROOT_PASSWORD=root
AWS_ACCESS_KEY_ID=minio
AWS_SECRET_ACCESS_KEY=minio123
ENV
```

Optional: set Airflow UID (Linux) if needed:

```bash
cp infra/docker/airflow/.env.example infra/docker/airflow/.env
```

Start all infrastructure stacks:

```bash
cd infra/docker
chmod +x run.sh
./run.sh up
```

Access:

- MLflow: `http://localhost:5000`
- Airflow: `http://localhost:8080`
- Grafana: `http://localhost:3000`
- Prometheus: `http://localhost:9090`

### 4. Data pipeline (DVC + Feast)

```bash
cd data-pipeline
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Pull DVC-tracked data
dvc pull
```

Prepare Feast data from the processed CSV, then apply Feast:

```bash
cd churn_feature_store/churn_features/feature_repo
python prepare_feast_data.py
feast apply
```

Start Redis for the Feast online store:

```bash
docker run -d --name redis-feast -p 6379:6379 redis:7.2-bookworm
```

Materialize features to Redis:

```bash
feast materialize-incremental $(date +%Y-%m-%d)
```

### 5. Model pipeline (train, evaluate, register)

The model pipeline does not include its own `requirements.txt`. Install the needed Python packages (mlflow, pandas, scikit-learn, pyyaml, loguru) or reuse `serving_pipeline/requirements.txt` if you want a pinned environment.

Training uses the configs in `model_pipeline/src/config/` and expects a training file path. The scripts in `model_pipeline/src/run_sh/` include default paths that may not exist on your machine, so pass explicit data paths.

```bash
cd model_pipeline/src
export PYTHONPATH="$(pwd)/.."

# Train (example: logistic regression)
../run_sh/train.sh \
  --config ../config/logistic_regression.yaml \
  --training-data-path ../../data-pipeline/churn_feature_store/churn_features/feature_repo/data/processed_churn_data.parquet
```

Evaluate and register using the run ID printed by training:

```bash
# Evaluate
../run_sh/eval.sh \
  --run-id <RUN_ID> \
  --config ../config/logistic_regression.yaml \
  --eval-data-path ../../data-pipeline/churn_feature_store/churn_features/feature_repo/data/processed_churn_data.parquet

# Register
../run_sh/register.sh \
  --run-id <RUN_ID> \
  --model-name logistic_regression_churn
```

### 6. Serving pipeline (API + UI)

Create `.env` for the serving pipeline and set the model URI:

```bash
cp serving_pipeline/.env.example serving_pipeline/.env
```

Edit `serving_pipeline/.env` and set `MODEL_URI` to a valid MLflow URI, for example:

- `runs:/<RUN_ID>/model` (directly from a run)
- `models:/logistic_regression_churn/1` (from the registry)

Start the API and UI:

```bash
cd serving_pipeline
docker compose up -d
```

Access:

- API docs: `http://localhost:8000/docs`
- UI: `http://localhost:7860`

## Monitoring and Drift

- Metrics are exposed by the API.
- Drift reports are generated at `GET /monitor/drift` and stored under `serving_pipeline/api/reports/drift` when `save_html=true` or `format=html`.
- The drift endpoint expects reference/current CSVs. The default paths in code point to `/home/mlops/Repository/...` and should be overridden via query parameters.

Example request:

```bash
curl "http://localhost:8000/monitor/drift?format=json&reference_path=/path/to/reference.csv&current_path=/path/to/current.csv&days=30"
```

## Infrastructure (Kubernetes)

K8s manifests are in `infra/k8s/` and include Airflow, Kafka, MinIO, MLflow, Postgres, and the Kubernetes dashboard.

```bash
cd infra/k8s
./deploy.sh
```

## Notes and Known Defaults

- MLflow Docker stack uses **MySQL**, not PostgreSQL.
- Feast online store expects Redis at `localhost:6379` (set in `feature_store.yaml`).
- Serving pipeline uses prebuilt images in `serving_pipeline/docker-compose.yml`.
- Some scripts contain hardcoded paths under `/home/mlops/Repository/...`; override them with CLI flags as shown above.

## License

See `LICENSE`.
