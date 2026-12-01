<div align="center">
  <h1>Customer Churn MLOps</h1>
  <p><strong>An end-to-end, reproducible machine learning workflow for predicting Telco customer churn.</strong></p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/scikit--learn-Preprocessing%20%26%20models-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
    <img src="https://img.shields.io/badge/MLflow-Tracking%20%26%20Registry-0194E2?logo=mlflow&logoColor=white" alt="MLflow">
    <img src="https://img.shields.io/badge/Pandera-Data%20validation-6C43E0" alt="Pandera">
    <img src="https://img.shields.io/badge/XGBoost-Modeling-EC6B23?logo=xgboost&logoColor=white" alt="XGBoost">
  </p>
</div>

## Overview

This project builds and tracks churn classifiers on the IBM Telco Customer Churn dataset. The repository currently includes schema validation, reproducible stratified data splits, leakage-safe preprocessing, three model training runs, evaluation artifacts, and an MLflow Model Registry workflow that evaluates candidate models before assigning the champion alias.

The current dataset contains **7,043 customer records** and **21 columns**. The validation report records a successful schema check; 11 blank `TotalCharges` values are retained as missing values for later imputation inside the training pipeline.

## Tech Stack

<p>
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/python/python-original.svg" alt="Python" width="44" height="44" title="Python">
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/pandas/pandas-original.svg" alt="Pandas" width="44" height="44" title="Pandas">
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/numpy/numpy-original.svg" alt="NumPy" width="44" height="44" title="NumPy">
  <img src="https://upload.wikimedia.org/wikipedia/commons/0/05/Scikit_learn_logo_small.svg" alt="scikit-learn" height="44" title="scikit-learn">
  <!-- <img src="https://mlflow.org/docs/latest/images/MLflow-logo.svg" alt="MLflow" height="44" title="MLflow"> -->
  <img src="https://raw.githubusercontent.com/dmlc/dmlc.github.io/master/img/logo-m/xgboost.png" alt="XGBoost" height="44" title="XGBoost">
  <img src="https://pandera.readthedocs.io/en/stable/_static/pandera-logo.png" alt="Pandera" height="44" title="Pandera">
</p>

| Area | Tools |
|---|---|
| Language and data | Python, pandas, NumPy |
| Data contracts | Pandera |
| Features and models | scikit-learn pipelines, Logistic Regression, Random Forest, XGBoost |
| Experiment tracking and model registry | MLflow with a local SQLite tracking store |
| Metrics and plots | scikit-learn metrics, Matplotlib |
| Configuration | YAML |

## Pipeline

```mermaid
flowchart LR
    A[Raw Telco CSV] --> B[Schema and data validation]
    B --> C[Stratified train / test / benchmark split]
    C --> D[Feature engineering and preprocessing]
    D --> E[Train Logistic Regression, Random Forest, XGBoost]
    E --> F[Evaluate on test set]
    F --> G[Track parameters, metrics, model and artifacts in MLflow]
    G --> H[Register best run as candidate]
    H --> I[Compare candidate and champion on fixed benchmark]
    I --> J{Promotion gates pass?}
    J -->|Yes| K[Set champion alias]
    J -->|No| L[Keep existing champion]
```

### 1. Validate the raw data

`src/data/validate_data.py` reads the configured CSV and checks it against a strict Pandera schema: expected columns and types, allowed category values, nonnegative numeric fields, and unique customer IDs. It normalizes blank `TotalCharges` strings to missing numeric values, computes a SHA-256 fingerprint for lineage, and writes a JSON report to `data/validation/validation_report.json`. Invalid data stops the pipeline with details in the report.

### 2. Create reproducible data splits

`src/data/split_data.py` converts the `Churn` target to 0/1, then creates stratified training, test, and benchmark sets with the configured seed (`42`). The current configuration reserves 15% each for test and benchmark; the remaining 70% is used for training. The benchmark is held aside for model promotion comparisons.

### 3. Engineer and preprocess features

`src/features/preprocess.py` packages transformations into a scikit-learn pipeline so the same operations are fit on training data and applied to evaluation data. It removes `customerID`, creates average monthly spend, counts active add-on services, and flags customers with six or fewer months of tenure. Numeric fields are median-imputed and standardized; categorical fields are mode-imputed and one-hot encoded, with unseen categories safely ignored.

### 4. Train and evaluate candidate algorithms

`src/models/train.py` reads `configs/model_config.yaml` and trains enabled models: Logistic Regression, Random Forest, and XGBoost. Each estimator is combined with the preprocessing pipeline. The script evaluates predictions on the test split using accuracy, precision, recall, F1, ROC-AUC, and PR-AUC.

For each run, MLflow records model parameters, metrics, dataset hash, Python version, training time, the fitted pipeline, and evaluation artifacts. Confusion matrices and classification reports are also saved under `reports/`.

### 5. Register the best run as a candidate

`src/registry/model_registry.py` selects the highest-F1 MLflow run, registers its model as `Telco_Churn_Classifier`, adds model and dataset lineage tags, and points the `@candidate` alias to the new version. It then reloads the model by alias and runs a small inference check.

### 6. Compare and promote

`src/models/promote.py` compares `@candidate` with the current `@champion` on the fixed benchmark set. A candidate must meet the configured absolute F1 and recall floors, improve F1 by at least 0.005 over the champion, and limit any recall regression to 0.02. The script writes its reasoning and metrics to `reports/evaluation/promotion_decision.json`. On success it moves the champion alias; on rejection the existing champion remains in place.

### 7. Inspect experiment history

`src/models/query_runs.py` ranks runs by F1, prints their key metrics, loads the best model artifact from MLflow, and reproduces sample predictions from the test data.

## Current Results

The checked-in test-set summary is:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7531 | 0.5244 | **0.7651** | **0.6223** | 0.8357 | 0.6419 |
| Random Forest | 0.7588 | 0.5333 | 0.7402 | 0.6200 | 0.8349 | 0.6375 |
| XGBoost | **0.7597** | **0.5347** | 0.7402 | 0.6209 | **0.8375** | **0.6472** |

The latest saved promotion report evaluated candidate version 1 on **1,057 benchmark samples**. Its F1 was 0.6241 and recall was 0.8036. It was **rejected** because it did not improve F1 over the existing champion by the required 0.005; the champion was preserved. See [`promotion_decision.json`](reports/evaluation/promotion_decision.json) and [`mlflow_run_summary.json`](reports/evaluation/mlflow_run_summary.json).

## Evaluation Visuals

### Logistic Regression — Confusion Matrix

<img src="reports/figures/logistic_regression_confusion_matrix.png" alt="Logistic Regression confusion matrix" width="520">

### Random Forest — Confusion Matrix

<img src="reports/figures/random_forest_confusion_matrix.png" alt="Random Forest confusion matrix" width="520">

### XGBoost — Confusion Matrix

<img src="reports/figures/xgboost_confusion_matrix.png" alt="XGBoost confusion matrix" width="520">

## Model Registry Screenshots

### Registered Model

<img src="docs/screenshots/model-registry/07_registered_model_page.png" alt="Registered model page" width="640">

### Model Version History

<img src="docs/screenshots/model-registry/08_model_version_history.png" alt="Model version history" width="640">

### Candidate Alias

<img src="docs/screenshots/model-registry/09_candidate_alias.png" alt="Candidate model alias" width="640">

### Champion Alias

<img src="docs/screenshots/model-registry/10_champion_alias.png" alt="Champion model alias" width="640">

### Candidate Promotion

<img src="docs/screenshots/model-registry/13_candidate_promotion.png" alt="Candidate promotion" width="640">

### Candidate Rejection

<img src="docs/screenshots/model-registry/14_candidate_rejection.png" alt="Candidate rejection" width="640">
## Run Locally

### Requirements

- Python 3.12 or newer
- The Telco churn CSV at `data/raw/telco_churn.csv`

Install the pinned and declared dependencies in a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Execute the pipeline stages

Run each stage from the repository root:

```bash
python -m src.data.validate_data
python -m src.data.split_data
python -m src.models.train
python -m src.registry.model_registry
python -m src.models.promote
python -m src.models.query_runs
```

The tracking URI defaults to the local SQLite database configured in `configs/config.yaml`. Set `MLFLOW_TRACKING_URI` to use another MLflow tracking server. To inspect the local run history in the MLflow UI:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open `http://127.0.0.1:5000` in a browser.

## Repository Map

```text
configs/                  Data, tracking, promotion, and model configuration
 data/raw/                 Raw source CSV
 data/processed/           Train, test, and fixed benchmark splits
 data/validation/          Data validation report
 src/data/                 Schema validation and stratified splitting
 src/features/             Feature engineering and preprocessing
 src/models/               Training, evaluation, run queries, promotion gates
 src/registry/             MLflow model registration and aliases
 reports/figures/          Confusion matrix images
 reports/evaluation/       Metrics, reports, and promotion decision
 docs/screenshots/         Model registry screenshots
```

## Project Status

Implemented: data validation, splitting, preprocessing, model training and evaluation, MLflow run tracking, candidate registration, alias-based champion promotion, and run inspection.

The `src/monitoring/` and `src/pipelines/` packages are currently scaffolding. The GitHub Actions workflow files are present but do not yet define CI or continuous-training jobs. The pipeline is run locally through the individual Python modules above.

## Configuration

- `configs/config.yaml` controls dataset paths, split sizes, target and ID columns, MLflow names, and promotion thresholds.
- `configs/model_config.yaml` controls which models run and their estimator parameters.

Evaluation artifacts and data outputs are generated locally. The repository's `.gitignore` excludes the local MLflow tracking database and run artifacts.
