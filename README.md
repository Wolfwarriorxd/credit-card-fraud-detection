# 💳 Credit Card Fraud Detection

Author: Anish Deshmukh Roll No: ED23B005, IIT Madras

An end-to-end, production-grade machine-learning system that detects fraudulent
credit-card transactions. It trains and compares **Logistic Regression**,
**Random Forest** and **XGBoost**, handles severe class imbalance with
**SMOTE** and cost-sensitive learning, explains predictions with **SHAP**, and
serves results through a **FastAPI** REST API and an interactive **Streamlit**
dashboard. The whole project is containerised with **Docker** and tested in
**CI** with **pytest** + **GitHub Actions**.

[![CI](https://github.com/<your-username>/credit-card-fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/credit-card-fraud-detection/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Architecture](#-architecture)
- [Project Workflow](#-project-workflow)
- [Dataset Information](#-dataset-information)
- [Installation](#-installation)
- [Usage](#-usage)
- [Screenshots](#-screenshots)
- [API Documentation](#-api-documentation)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [Testing](#-testing)
- [Future Improvements](#-future-improvements)

---

## 🎯 Project Overview

Fraud detection is a textbook **highly imbalanced classification** problem:
genuine transactions vastly outnumber fraudulent ones (~0.17% fraud in the
public dataset). This project demonstrates the full lifecycle of solving it
responsibly:

- **Data engineering** — cleaning, deterministic feature engineering and
  leakage-free scaling.
- **Imbalance handling** — SMOTE oversampling applied to the *training split
  only*, plus class weighting / `scale_pos_weight` as an alternative strategy.
- **Model comparison** — three models trained and automatically ranked by
  **PR-AUC** (the right metric for rare-event detection).
- **Explainability** — SHAP analysis and feature-importance plots.
- **Serving** — a REST API (FastAPI + Swagger) and a multi-page dashboard
  (Streamlit).
- **MLOps** — logging, model versioning/registry, environment-based config,
  Docker, docker-compose and a GitHub Actions CI pipeline.

---

## 🏗 Architecture

```mermaid
flowchart LR
    subgraph Data["Data Layer"]
        A[creditcard.csv / synthetic sample] --> B[Data Loader]
        B --> C[Cleaner]
        C --> D[Feature Engineering]
    end

    subgraph Training["Training Layer"]
        D --> E[Preprocessor: split + scale + SMOTE]
        E --> F[Logistic Regression]
        E --> G[Random Forest]
        E --> H[XGBoost]
        F --> I[Evaluate + Select Best]
        G --> I
        H --> I
        I --> J[(Model Registry / best_model.joblib)]
        I --> K[SHAP + Metric Figures]
    end

    subgraph Serving["Serving Layer"]
        J --> L[FraudPredictor]
        L --> M[FastAPI /predict]
        L --> N[Streamlit Dashboard]
    end

    subgraph Ops["MLOps"]
        O[Docker / docker-compose]
        P[GitHub Actions CI]
        Q[Logging + Config]
    end

    M --> O
    N --> O
```

---

## 🔄 Project Workflow

```mermaid
sequenceDiagram
    participant U as User
    participant CLI as main.py
    participant T as Training Pipeline
    participant R as Model Registry
    participant API as FastAPI
    participant P as FraudPredictor

    U->>CLI: python main.py generate-data
    CLI->>T: create synthetic dataset
    U->>CLI: python main.py train
    CLI->>T: clean → split → scale → SMOTE
    T->>T: train LR / RF / XGBoost
    T->>T: evaluate + select best (PR-AUC)
    T->>R: persist bundle + metadata + figures
    U->>CLI: python main.py serve-api
    CLI->>API: start uvicorn server
    API->>P: load best_model.joblib
    U->>API: POST /predict {transaction}
    API->>P: preprocess + predict_proba
    P-->>API: fraud_probability, is_fraud
    API-->>U: JSON response
```

---

## 📊 Dataset Information

This project targets the public
[**Credit Card Fraud Detection** dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
released by the Machine Learning Group at ULB (Université Libre de Bruxelles).

| Property | Value |
|---|---|
| Rows | 284,807 transactions |
| Fraud cases | 492 (~0.172%) |
| Features | `Time`, `V1`–`V28` (PCA components), `Amount` |
| Target | `Class` (0 = genuine, 1 = fraud) |

The dataset is **not redistributed** in this repository for licensing reasons.
Download `creditcard.csv` from Kaggle and place it in `data/`. Until then, a
schema-compatible **synthetic generator** lets you run the entire pipeline:

```bash
python main.py generate-data --rows 30000
```

---

## ⚙️ Installation

```bash
# 1. Clone
git clone https://github.com/<your-username>/credit-card-fraud-detection.git
cd credit-card-fraud-detection

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (optional) configure environment
cp .env.example .env
```

---

## 🚀 Usage

The project ships with a single CLI entrypoint (`main.py`):

```bash
# Generate a synthetic dataset (skip if you have the real creditcard.csv)
python main.py generate-data --rows 30000

# Train all models and select the best one
python main.py train

# Score a transaction from the command line
python main.py predict --example

# Launch the REST API (Swagger UI at http://localhost:8000/docs)
python main.py serve-api --port 8000

# Launch the dashboard (http://localhost:8501)
python main.py dashboard
```

---

## 🖼 Screenshots

Add screenshots of the running app to the `screenshots/` folder and reference
them here:

| Dashboard Overview | Live Prediction |
|---|---|
| `screenshots/overview.png` | `screenshots/prediction.png` |

| Model Performance | Swagger API |
|---|---|
| `screenshots/performance.png` | `screenshots/swagger.png` |

Training also writes evaluation figures to `models/figures/` (confusion matrix,
ROC curve, PR curve, feature importance, SHAP summary, model comparison).

---

## 📡 API Documentation

Interactive Swagger docs are available at `/docs` and ReDoc at `/redoc`.

### `GET /health`

Returns service status and whether a model is loaded.

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "xgboost",
  "model_version": "20260101_120000"
}
```

### `POST /predict`

**Request body** (all fields required: `Time`, `V1`–`V28`, `Amount`):

```json
{
  "Time": 40000.0,
  "Amount": 149.62,
  "V1": -1.359807,
  "V2": -0.072781,
  "...": "...",
  "V28": -0.021053
}
```

**Response**:

```json
{
  "fraud_probability": 0.0123,
  "is_fraud": false,
  "threshold": 0.5,
  "model_name": "xgboost",
  "model_version": "20260101_120000"
}
```

**cURL example**:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @sample_transaction.json
```

---

## 📈 Results

On the **real ULB dataset**, the selected model (typically XGBoost) achieves
roughly:

| Metric | Approx. value |
|---|---|
| ROC-AUC | ~0.97 |
| PR-AUC | ~0.85 |
| Recall (fraud) | ~0.85 |
| Precision (fraud) | ~0.85 |

> Exact numbers depend on the train/test split and threshold. The pipeline
> selects the best model by **PR-AUC**, which is far more informative than
> accuracy on a 0.17%-positive problem (a model predicting "never fraud" scores
> 99.8% accuracy yet is useless). The included synthetic dataset is deliberately
> separable, so it produces near-perfect scores — replace it with the real data
> for realistic metrics.

---

## 📁 Project Structure

```
credit-card-fraud-detection/
├── data/                  # datasets (gitignored; .gitkeep tracked)
├── notebooks/             # exploratory analysis
├── models/                # trained artifacts, registry, figures
├── screenshots/           # app screenshots for the README
├── src/
│   ├── preprocessing/     # data_loader, cleaner, feature_engineering, preprocessor
│   ├── training/          # models, evaluate, train
│   ├── inference/         # predictor
│   ├── api/               # FastAPI app + schemas
│   ├── dashboard/         # Streamlit app
│   └── utils/             # config, logger
├── tests/                 # pytest suite (data, preprocessing, model, api)
├── .github/workflows/     # CI pipeline
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── create_project.py      # self-contained project generator
├── main.py                # CLI entrypoint
└── README.md
```

---

## 🧪 Testing

```bash
pytest -q
```

The suite covers data loading & schema validation, cleaning, feature
engineering, leakage-free preprocessing, model construction & metrics, the
inference predictor, and all API endpoints.

---

## 🔮 Future Improvements

- Hyperparameter tuning with Optuna / `RandomizedSearchCV`.
- Threshold optimisation for a target precision/recall operating point.
- Probability calibration (`CalibratedClassifierCV`).
- Drift monitoring and scheduled retraining.
- Experiment tracking with MLflow or Weights & Biases.
- Online feature store and streaming inference (Kafka).
- Kubernetes deployment with autoscaling.

---

## 📄 License

Released under the MIT License.
