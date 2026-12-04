<div align="center">
  <h1>Customer Churn MLOps</h1>
  <p><strong>A reproducible machine learning lifecycle for Telco customer-churn prediction.</strong></p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/scikit--learn-Pipelines-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
    <img src="https://img.shields.io/badge/MLflow-Tracking%20%26%20Registry-0194E2?logo=mlflow&logoColor=white" alt="MLflow">
    <img src="https://img.shields.io/badge/Pandera-Data%20Validation-6C43E0" alt="Pandera">
    <img src="https://img.shields.io/badge/XGBoost-Modeling-EC6B23?logo=xgboost&logoColor=white" alt="XGBoost">
    <img src="https://img.shields.io/badge/GitHub_Actions-CI%20%26%20CT-2088FF?logo=githubactions&logoColor=white" alt="GitHub Actions">
  </p>
</div>

## Executive summary

This repository demonstrates the complete lifecycle of a churn-classification model, from raw Telco data to a governed model version in the MLflow Model Registry. The workflow validates data before it is used, creates deterministic and stratified data partitions, trains multiple leakage-safe pipelines, records each experiment, registers the best training candidate, and promotes a candidate only after an independent benchmark comparison.

The project uses the IBM Telco Customer Churn dataset, containing **7,043 customer records and 21 columns**. It treats churn as the positive class and is designed to identify customers who may leave a telecommunications service. The checked-in reports, figures, registry screenshots, and GitHub Actions screenshots provide evidence of the completed workflow.

This is an MLOps training project focused on the model lifecycle. It does not include a prediction API or a live data-ingestion service; the `@champion` alias identifies the approved registry model that a serving application would load.

## Contents

- [Business problem and scope](#business-problem-and-scope)
- [Solution architecture](#solution-architecture)
- [Pipeline in detail](#pipeline-in-detail)
- [Model governance and release rules](#model-governance-and-release-rules)
- [Machine learning algorithms used for this dataset](#machine-learning-algorithms-used-for-this-dataset)
- [Results](#results)
- [Automation](#automation)
- [Run locally](#run-locally)
- [Configuration, artifacts, and repository layout](#configuration-artifacts-and-repository-layout)

## Business problem and scope

Customer churn affects recurring revenue and retention costs. The model estimates the likelihood that a customer will churn from the attributes available in the Telco dataset, including tenure, contract type, payment method, services, and charges. Teams can use such a score to prioritize retention outreach, then combine it with business rules, customer consent requirements, and the cost of interventions.

The repository evaluates binary classifiers. A positive prediction means **Churn**. Model selection considers multiple measures, with F1 as the primary ranking metric for training candidates and recall protected by release gates. This favors a balanced model while reducing the chance that a new model misses substantially more customers who actually churn.

| In scope | Implementation |
|---|---|
| Data quality controls | Pandera schema validation, semantic checks, and source-file hashing |
| Reproducible experimentation | Fixed seed, versioned YAML configuration, deterministic split process, MLflow runs |
| Training and evaluation | Three classifiers, reusable preprocessing, metrics and evaluation artifacts |
| Model governance | MLflow model versions, lineage tags, candidate and champion aliases, benchmark gates |
| Operational checks | Labeled-batch performance monitoring and retraining trigger |
| Automation | GitHub Actions continuous integration and continuous training workflow |

## Solution architecture

```mermaid
flowchart LR
    A[Raw Telco CSV] --> B[Schema validation]
    B --> C[Stratified data split]
    C --> D[Train partition]
    C --> E[Test partition]
    C --> F[Fixed benchmark]
    D --> G[Feature engineering and preprocessing]
    G --> H[Logistic Regression]
    G --> I[Random Forest]
    G --> J[XGBoost]
    H --> K[MLflow experiment tracking]
    I --> K
    J --> K
    E --> K
    K --> L[Best F1 training run]
    L --> M[MLflow Registry: @candidate]
    M --> N[Benchmark comparison]
    F --> N
    O[MLflow Registry: @champion] --> N
    N --> P{Release gates pass?}
    P -->|Yes| Q[Assign @champion]
    P -->|No| R[Keep current champion]
    S[Labeled incoming batch] --> T[Champion monitoring]
    O --> T
    T -->|Metrics below thresholds| B
```

### Components

| Component | Responsibility | Primary implementation |
|---|---|---|
| Data validation | Reject malformed or semantically invalid source data before splitting or training | `src/data/validate_data.py` |
| Data preparation | Create reproducible train, test, and benchmark partitions | `src/data/split_data.py` |
| Feature pipeline | Apply identical feature logic during fitting, evaluation, and later inference | `src/features/preprocess.py` |
| Model training | Fit enabled models, evaluate them, generate artifacts, and log MLflow runs | `src/models/train.py` |
| Registry management | Register a model version, attach lineage, and manage aliases | `src/registry/model_registry.py` |
| Release evaluation | Compare candidate and champion on the protected benchmark partition | `src/models/promote.py` |
| Monitoring | Score the champion against a labeled incoming batch and determine if retraining is required | `src/monitoring/monitor.py` |
| Orchestration | Run the validate-to-promote sequence as one continuous-training job | `src/pipelines/continuous_training.py` |

## Pipeline in detail

### 1. Validate the source data

`src/data/validate_data.py` applies a Pandera data contract to `data/raw/telco_churn.csv`. It verifies expected columns and types, allowed categorical values, nonnegative numeric fields, and unique `customerID` values. The job converts blank `TotalCharges` strings to missing numeric values before validation. Those values are valid missing observations and are imputed later by the fitted preprocessing pipeline.

Validation also calculates a SHA-256 hash of the raw source file. Training records this hash in MLflow and registry-version tags, allowing an experiment and a registered model to be traced back to the exact input file. Each run writes a machine-readable report to `data/validation/validation_report.json`. A schema failure stops the pipeline before any split, training, or registration operation occurs.

### 2. Produce deterministic, stratified partitions

`src/data/split_data.py` maps `Churn` from `Yes`/`No` to `1`/`0` and uses the configured seed (`42`) to create three stratified CSV files:

| Partition | Share | Purpose |
|---|---:|---|
| Training | 70% | Fit preprocessing statistics and classifier parameters |
| Test | 15% | Compare the models trained in the current run |
| Benchmark | 15% | Compare the registered candidate with the current champion |

Stratification preserves the target distribution in all partitions. The benchmark remains outside model fitting and test-set model selection. It provides a stable, independent basis for the release decision after registration.

### 3. Build a leakage-safe feature pipeline

Every classifier is wrapped with the same scikit-learn pipeline. The pipeline is fit on training data only, then reused unchanged for test, benchmark, and incoming records. This prevents statistics from evaluation data from influencing model fitting.

| Transformation | Details |
|---|---|
| Identifier handling | Drops `customerID`, which identifies a customer but should not be a predictive feature |
| Charge normalization | Converts `TotalCharges` to numeric values and coercively handles blanks as missing |
| Domain feature: spend | `avg_monthly_spend = TotalCharges / (tenure + 1)` |
| Domain feature: services | `num_services` counts active phone and add-on services marked `Yes` |
| Domain feature: tenure | `is_new_customer` is `1` for tenure of six months or fewer |
| Numeric processing | Median imputation followed by standard scaling |
| Categorical processing | Most-frequent imputation and one-hot encoding |
| New category behavior | Ignores unseen categories safely at transform time |

The result is a single serialized artifact containing both preprocessing and the classifier. A registry model can therefore accept the original feature columns without requiring a separate feature-transformation service.

## Machine learning algorithms used for this dataset

This project trains three **supervised binary classification** algorithms on the IBM Telco Customer Churn dataset: Logistic Regression, Random Forest, and XGBoost. The label is `Churn`: `Yes` is encoded as `1` (the positive class, a customer who left) and `No` as `0`. The source data has 7,043 customer rows and 21 columns, including the customer identifier and target; `customerID` is deliberately excluded from learning. The remaining customer attributes describe demographics, tenure, subscribed services, contract and payment arrangements, and charges. The source label distribution is 26.54% churn and 73.46% non-churn, so a model that always predicts retention would look accurate while failing the task.

### What each model learns from a customer row

All three estimators use the same training-only preprocessing pipeline described above. For each customer, `ChurnFeatureEngineer` derives historical average monthly spend (`TotalCharges / (tenure + 1)`), counts active phone/add-on services, and marks customers with tenure of six months or less. The pipeline imputes missing numeric values with training medians, scales numeric columns, imputes categorical values with the training mode, and one-hot encodes categories. Thus a value such as `Contract = Month-to-month` becomes a binary indicator, while numeric values such as tenure and charges become standardized inputs. The identifier is dropped. The estimator learns a mapping from this transformed feature vector to the observed churn label; it does not receive `Churn` as an input. It learns only from the 70% training partition. The held-out test partition is for model comparison, and the separate benchmark partition is reserved for promotion decisions.

The feature pipeline is part of each serialized model. At prediction time a raw customer row undergoes the same transformations before the estimator returns a churn score and, at the default 0.5 decision threshold, a class prediction. This common input representation makes the comparison meaningful: differences in behavior come from the classifier rather than different feature preparation.

### Logistic Regression: interpretable linear baseline

Despite its name, Logistic Regression is a classification model. It forms a weighted sum of the encoded customer features and passes that sum through the logistic (sigmoid) function to estimate `P(Churn = 1 | features)`. Training chooses feature weights that minimize regularized logistic loss. With one-hot indicators, the model can learn distinct additive effects for categories such as contract type and payment method, alongside numeric effects for tenure and charges. Its linear decision boundary is a useful baseline: it is relatively simple to inspect, trains efficiently, and shows how much churn signal is explainable by additive feature effects without complex interactions.

The configured `C=1.0` is the inverse regularization strength in scikit-learn: regularization discourages extreme coefficients, while a larger `C` would weaken that constraint. `solver="lbfgs"` optimizes the logistic objective, and `max_iter=1000` gives it room to converge on the expanded one-hot feature matrix. `class_weight="balanced"` gives the less frequent churn class more influence, using inverse class-frequency weights computed from the training labels. This is appropriate when missing churners (false negatives) matters, while still measuring the resulting precision/recall trade-off rather than assuming weighting is always beneficial.

### Random Forest: bagged trees for nonlinear effects

Random Forest builds many decision trees from bootstrap-resampled training rows. At each split, a tree selects feature conditions that separate churn outcomes; predictions across trees are aggregated (averaged probabilities/votes). A tree can represent threshold effects and interactions, such as a short-tenure customer on a month-to-month contract behaving differently from a long-tenure customer on a yearly contract. Randomly varying rows and candidate features makes the trees less correlated, and averaging reduces the variance of a single deep tree. The forest is therefore a useful nonlinear counterpart to the linear Logistic Regression baseline and can capture combinations without manually specifying interaction terms.

This run uses `n_estimators=200` to average across a substantial ensemble, `max_depth=10` to constrain tree complexity, `min_samples_split=5` and `min_samples_leaf=2` to discourage splits and leaves supported by very few customers, and `class_weight="balanced"` to account for the imbalanced target. `n_jobs=-1` uses available CPU cores for parallel tree fitting. The depth and leaf limits are practical regularizers: they trade some fit to the training sample for generalization to unseen customers.

### XGBoost: regularized gradient-boosted trees

XGBoost (Extreme Gradient Boosting) builds trees sequentially rather than independently. Each new tree is fit to reduce the loss left by the current ensemble, using gradient information from the logistic classification objective. The final score combines contributions from many trees. This sequential correction can model nonlinear thresholds and feature interactions, and can focus later trees on customers the current ensemble handles poorly. It is often a strong tabular-data model, though it is more complex to tune and explain than the linear baseline.

The configured `n_estimators=200` sets the boosting rounds, `max_depth=5` limits each tree's interaction complexity, and `learning_rate=0.05` shrinks each tree's contribution so the ensemble learns in smaller steps. `subsample=0.8` and `colsample_bytree=0.8` introduce row and feature sampling per tree, which can reduce overfitting and improve robustness. The classifier uses `eval_metric="logloss"`, a probability-sensitive measure that penalizes confident incorrect predictions. `scale_pos_weight="auto"` is resolved in code to `number of non-churn training rows / number of churn training rows`; this increases the loss contribution from the minority churn class without changing the held-out data. The resolved numeric value is logged with the run.

### Why compare these three

The algorithms provide complementary inductive biases for the same business question. Logistic Regression tests whether a regularized additive relationship is sufficient and provides a comparatively transparent reference. Random Forest captures nonlinear rules and interactions through bagged trees. XGBoost captures them through sequential loss reduction and regularization. Comparing the three on identical splits, features, and evaluation metrics helps distinguish a simple, stable relationship from gains that require tree-based complexity. The project does not assume one family is inherently best: it ranks training candidates by F1, protects recall through release gates, and records ROC-AUC and PR-AUC as complementary ranking measures. Since churners are the minority class, PR-AUC and recall are especially informative alongside accuracy; precision indicates how many outreach targets are truly churn risks. The preferred operating point ultimately depends on the retention team's contact capacity and the relative cost of missed churners and unnecessary interventions.

### 4. Train, evaluate, and record experiments

`src/models/train.py` loads enabled models and their parameters from `configs/model_config.yaml`. It trains Logistic Regression, Random Forest, and XGBoost. XGBoost resolves `scale_pos_weight: auto` from the class balance in the training partition.

Evaluation occurs on the held-out test partition. For every model, the workflow records accuracy, precision, recall, F1, ROC-AUC, and PR-AUC. It also generates a confusion matrix and a full classification report.

Each model gets its own MLflow run with:

- Resolved model parameters and the random seed.
- Training and test sample counts.
- Test metrics.
- Dataset SHA-256, model name, Python version, and UTC training timestamp.
- An MLflow-inferred model input/output signature.
- The fitted scikit-learn pipeline, an input example, a confusion matrix, and a classification report.

The local summary is written to `reports/evaluation/mlflow_run_summary.json`. This gives the repository a concise, inspectable record in addition to the MLflow user interface.

### 5. Register the selected candidate

The continuous-training orchestrator selects the highest-F1 model from the current training batch and registers its MLflow model artifact under the configured model name, `Telco_Churn_Classifier` by default. The registry module attaches version-level metadata:

- Model family.
- Source dataset SHA-256.
- Registration timestamp in UTC.
- Test F1, recall, and PR-AUC.

It assigns the `@candidate` alias to this newly registered version, reloads the model through that alias, and runs a small inference check using test rows. Candidate registration establishes a model version for review. It does not approve the model for use as the champion.

### 6. Evaluate release gates and manage the champion

`src/models/promote.py` evaluates the `@candidate` and the current `@champion` on the same benchmark partition. It writes a durable decision record to `reports/evaluation/promotion_decision.json`, including model versions, metrics, thresholds, the decision, and the human-readable reason.

If the candidate qualifies, the registry moves the `@champion` alias to that exact version and adds a promotion timestamp and reason as version tags. If it does not qualify, the candidate remains registered but the existing champion alias stays in place. A first candidate can bootstrap a champion when it passes the absolute quality floors.

### 7. Monitor the registered champion

`src/monitoring/monitor.py` evaluates the current `@champion` on a labeled incoming batch. It writes `reports/evaluation/monitoring_report.json` with the batch path and size, champion version, metrics, thresholds, status, and a `retraining_required` flag.

For a controlled demonstration, the module can create a 500-row sample batch from the source data. Its drift simulation raises monthly and total charges and changes a portion of non-churn labels to churn. In practice, this simulation stands in for a newly labeled production batch. The monitor expects the same model input columns and a `Churn` target column.

With `python -m src.pipelines.continuous_training --check-degradation`, the orchestrator first evaluates the champion. It skips retraining when the champion is healthy and executes the full validate-to-promote flow only when a threshold is breached.

## Model governance and release rules

The model registry uses aliases rather than hard-coded version numbers. Consumers can request `models:/Telco_Churn_Classifier@champion`, while a newly registered version is first exposed as `@candidate`. This makes the approved version explicit and allows the consumer reference to remain stable when a later candidate wins promotion.

| Gate | Configured rule | Purpose |
|---|---:|---|
| Absolute F1 | Candidate F1 >= 0.58 | Sets a minimum balance between precision and recall |
| Absolute recall | Candidate recall >= 0.70 | Ensures the candidate identifies enough actual churners |
| Relative F1 improvement | Candidate F1 - champion F1 >= 0.005 | Avoids replacing a champion without measurable improvement |
| Recall regression | Champion recall - candidate recall <= 0.02 | Limits loss of churn detection when a new model is stronger on F1 |

The first model does not have a champion benchmark for comparison. It is promoted when it clears the absolute F1 and recall floors. Subsequent candidates must clear every applicable gate.

## Results

### Test-set experiment comparison

The following values are from the checked-in MLflow run summary.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7531 | 0.5244 | **0.7651** | **0.6223** | 0.8357 | 0.6419 |
| Random Forest | 0.7588 | 0.5333 | 0.7402 | 0.6200 | 0.8349 | 0.6375 |
| XGBoost | **0.7597** | **0.5347** | 0.7402 | 0.6209 | **0.8375** | **0.6472** |

Logistic Regression has the strongest F1 and recall in this run, so it is the training-batch selection under the configured F1 rule. XGBoost achieves the highest accuracy, ROC-AUC, and PR-AUC. The project retains all metrics because the appropriate operating choice depends on the intervention budget and the relative costs of false positives and false negatives.

### Checked-in release and monitoring evidence

The saved promotion report evaluates candidate version 2 on **1,057 benchmark records**. Candidate F1 is **0.6241** and recall is **0.8036**, equal to the incumbent champion's values. The candidate passes the absolute quality floors but is rejected because its F1 improvement is `+0.0000`, below the required `+0.0050`; the champion remains unchanged.

The saved monitoring report evaluates champion version 1 on a 500-record simulated drift batch. Its F1 is **0.5567** and recall is **0.5183**, both below the monitoring thresholds. The report therefore marks `retraining_required: true`. These metrics document the checked-in run and can change when data, configuration, or dependencies change.

See [`mlflow_run_summary.json`](reports/evaluation/mlflow_run_summary.json), [`promotion_decision.json`](reports/evaluation/promotion_decision.json), and [`monitoring_report.json`](reports/evaluation/monitoring_report.json).

### Metric interpretation

| Metric | Meaning in this project |
|---|---|
| Accuracy | Share of all customer records classified correctly |
| Precision | Share of predicted churners who actually churned |
| Recall | Share of actual churners that the model identified |
| F1 | Harmonic mean of precision and recall; used to rank training candidates |
| ROC-AUC | Ranking quality across classification thresholds |
| PR-AUC | Precision-recall ranking quality, useful when the positive class is less common |

### Assumptions and limitations

The dataset is a static labeled snapshot, so the project uses a seeded random stratified split instead of a time-based validation design. A production use case with time-ordered customer events should validate on a later period before release. The configured 0.5 prediction threshold is inherited from the classifiers; selecting a threshold from retention capacity and intervention cost would be a useful business-specific extension.

Monitoring is performance based and requires labeled incoming data. The included drift generator is a repeatable demonstration, not a replacement for real production telemetry or feature-distribution monitoring. A serving layer, authentication, feature freshness checks, calibration analysis, and fairness assessment are outside this repository's current scope.

### Confusion matrices

#### Logistic Regression

<img src="reports/figures/logistic_regression_confusion_matrix.png" alt="Logistic Regression confusion matrix" width="520">

#### Random Forest

<img src="reports/figures/random_forest_confusion_matrix.png" alt="Random Forest confusion matrix" width="520">

#### XGBoost

<img src="reports/figures/xgboost_confusion_matrix.png" alt="XGBoost confusion matrix" width="520">

## Registry evidence

### Registered model

<img src="docs/screenshots/model-registry/07_registered_model_page.png" alt="MLflow registered model page" width="700">

### Version history

<img src="docs/screenshots/model-registry/08_model_version_history.png" alt="MLflow model version history" width="700">

### Candidate alias

<img src="docs/screenshots/model-registry/09_candidate_alias.png" alt="MLflow candidate model alias" width="700">

### Champion alias

<img src="docs/screenshots/model-registry/10_champion_alias.png" alt="MLflow champion model alias" width="700">

### Accepted candidate example

<img src="docs/screenshots/model-registry/13_candidate_promotion.png" alt="Candidate model promotion in MLflow" width="700">

### Rejected candidate example

<img src="docs/screenshots/model-registry/14_candidate_rejection.png" alt="Candidate model rejection in MLflow" width="700">

## Automation

Two GitHub Actions workflows make the project repeatable outside a local workstation.

| Workflow | Trigger | Actions |
|---|---|---|
| CI - Code Quality & Tests | Push and pull request to `main` | Installs dependencies, runs Ruff checks, compiles source modules, validates the raw dataset, and runs pytest |
| Continuous Training Pipeline | Push to `main` affecting `data/raw/**`; every Monday at 00:00 UTC; manual dispatch | Runs the orchestration module and uploads validation, evaluation, and figure artifacts |

The continuous-training workflow configures MLflow for Databricks with repository secrets `DATABRICKS_HOST` and `DATABRICKS_TOKEN`. It also sets the Databricks tracking URI, Unity Catalog registry URI, experiment name, and registered-model name as environment variables. These workflow settings override the local defaults in `configs/config.yaml` without changing source code.

### CI run

<img src="docs/screenshots/github-actions/11_github_actions_ci_run.png" alt="Successful GitHub Actions CI workflow run" width="760">

### Continuous-training run

<img src="docs/screenshots/github-actions/12_github_actions_continuous_training_success.png" alt="Successful GitHub Actions continuous training workflow run" width="760">

## Run locally

### Prerequisites

- Python 3.12 or newer.
- The source CSV at `data/raw/telco_churn.csv` (included in this repository).
- An MLflow-compatible tracking and model-registry store. The default local configuration uses `sqlite:///mlflow.db`.

Create and activate a virtual environment, then install the declared dependencies:

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Execute the full lifecycle

Run this command from the repository root to validate data, create splits, train models, register the best candidate, evaluate release gates, and either promote or retain the champion:

```bash
python -m src.pipelines.continuous_training
```

On a fresh local tracking store, the first candidate that meets the minimum F1 and recall gates becomes the initial champion. Later runs compare their candidate with that champion on the benchmark partition.

### Execute stages individually

Use these commands to inspect intermediate artifacts or troubleshoot a stage. Run them in sequence from the repository root:

```bash
python -m src.data.validate_data
python -m src.data.split_data
python -m src.models.train
python -m src.registry.model_registry
python -m src.models.promote
python -m src.models.query_runs
```

`query_runs` ranks tracked runs by F1, loads the best model artifact, and prints sample predictions. The model registration command selects the highest-F1 run in the configured MLflow experiment.

### Monitor an incoming batch

Create a deterministic, simulated drift batch and assess the champion:

```bash
python -m src.monitoring.monitor --simulate-drift
python -m src.monitoring.monitor --check-performance
```

For a sample with no injected drift, use `--simulate-clean`. To retrain only when the champion fails monitoring, run:

```bash
python -m src.pipelines.continuous_training --check-degradation
```

Monitoring requires an existing registered `@champion` and a labeled batch matching the training input schema. The `--check-degradation` path exits successfully without retraining if both configured monitoring thresholds are met.

### Open the MLflow UI

After local runs have been logged, start the MLflow UI:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open `http://127.0.0.1:5000` to inspect experiments, artifacts, model versions, aliases, and tags.

## Configuration, artifacts, and repository layout

### Configuration reference

| File | Controls |
|---|---|
| `configs/config.yaml` | Input/output paths, target and ID columns, split sizes, random seed, MLflow defaults, promotion gates, and monitoring thresholds |
| `configs/model_config.yaml` | Enabled estimators and their hyperparameters |

Environment variables take precedence over MLflow YAML defaults:

| Variable | Purpose |
|---|---|
| `MLFLOW_TRACKING_URI` | Tracking store for experiments and artifacts |
| `MLFLOW_REGISTRY_URI` | Model Registry store; defaults to the selected tracking URI when absent |
| `MLFLOW_EXPERIMENT_NAME` | MLflow experiment to use for training runs |
| `MLFLOW_REGISTERED_MODEL_NAME` | Registered model name used by registration and promotion |

### Artifact contract

| Location | Contents |
|---|---|
| `data/validation/validation_report.json` | Data-contract result, dataset metadata, and validation details |
| `data/processed/` | Generated `train.csv`, `test.csv`, and `benchmark.csv` partitions |
| `reports/figures/` | Confusion matrices for each trained model |
| `reports/evaluation/` | Classification reports, MLflow run summary, monitoring report, and promotion decision |
| MLflow store | Experiment metrics, parameters, pipeline artifacts, model signatures, model versions, aliases, and tags |

`mlflow.db`, MLflow run artifacts, virtual environments, and secret files are excluded by `.gitignore`. A fresh clone includes source code and checked-in reports, but its local MLflow history and aliases must be recreated by running the pipeline.

### Repository layout

```text
.github/workflows/       CI and continuous-training workflow definitions
configs/                 Pipeline, governance, monitoring, and model settings
data/raw/                Source Telco data and simulated incoming batch
data/processed/          Generated train, test, and benchmark partitions
data/validation/         Generated data-validation report
docs/screenshots/        MLflow registry and GitHub Actions evidence
notebooks/               Exploratory data analysis
reports/evaluation/      Metrics, reports, and release decisions
reports/figures/         Confusion-matrix images
src/data/                Validation and data-splitting modules
src/features/            Feature-engineering and preprocessing pipeline
src/models/              Training, evaluation, querying, and promotion modules
src/monitoring/          Incoming-batch simulation and champion monitoring
src/pipelines/           End-to-end continuous-training orchestration
src/registry/            MLflow registration, tags, versions, and aliases
tests/                   Automated tests
```

## Troubleshooting

| Symptom | Action |
|---|---|
| Data validation fails | Check the source path and inspect `data/validation/validation_report.json` for failed columns or constraints. |
| Training cannot find split data | Run validation and splitting first, from the repository root. YAML paths are relative to that directory. |
| Registry or monitoring cannot find `@champion` | Run a full lifecycle once. The first candidate must pass the absolute F1 and recall gates to bootstrap the champion. |
| MLflow cannot connect or register a model | Confirm the local store is writable or verify Databricks host/token secrets, workspace access, registry permissions, and model name. |
| Candidate is rejected | Read `reports/evaluation/promotion_decision.json`; it records the candidate and champion scores, configured gates, and the exact rejection reason. |
