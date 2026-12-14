# AI-NIDS System Architecture

## 3.1 Project Overview

### Problem Statement
Modern enterprise and campus networks generate high-volume, heterogeneous traffic where traditional signature-based Intrusion Detection Systems (IDS) struggle to detect novel or mutated attacks, while standalone black-box machine learning models often lack interpretability for Security Operations Center (SOC) analysts.

### Motivation & Objectives
The AI-Powered Network Intrusion Detection System (AI-NIDS) was built to provide:
1. **Accurate flow-level intrusion detection** trained and evaluated on the CICIDS2017 benchmark dataset without data leakage.
2. **Multi-perspective detection** combining supervised binary classification, supervised 15-class attack categorization, and unsupervised benign-only anomaly detection.
3. **Explainable predictions** via SHAP (`TreeExplainer`) feature attributions so analysts can inspect which flow features contributed most to an alert.
4. **Production-oriented web & API integration** with a Flask application factory, load-once model lifecycle (`ModelManager`), SQLAlchemy persistence, and a live SOC dashboard free of fabricated metrics.

### Scope
- **In-Scope (Implemented & Evaluated):** Offline CICIDS2017 preprocessing (`scripts/run_preprocessing.py`), model training and validation tuning (`scripts/train.py`, `ml/training/trainer.py`), held-out test evaluation and SHAP reporting (`scripts/evaluate.py`), Flask REST API (`/api/v1/*`), SQLAlchemy persistence (`User`, `Alert`, `NetworkFlow`, `APIKey`), and SOC dashboard views.
- **Out-of-Scope / Experimental (Not Wired into Runtime):** Graph Neural Network (`ml/models/gnn_detector.py`), LSTM sequence detector (`ml/models/lstm_detector.py`), temporal windows (`ml/models/temporal_windows.py`), adaptive ensemble (`ml/models/adaptive_ensemble.py`), federated learning (`federated/`), threat intelligence feeds (`intelligence/`), behavior profiling (`behavior/`), automated firewall/quarantine response (`response/`), and live packet capture (`collectors/`).

### Proposed Solution & Technology Stack
- **Language & Runtime:** Python 3.12 (`.venv`)
- **Machine Learning & Data:** `numpy`, `pandas`, `scikit-learn`, `xgboost`, `torch` (PyTorch), `shap`, `matplotlib`
- **Web Framework & Security:** `Flask`, `Flask-SQLAlchemy`, `Flask-Login`, `Flask-WTF` (CSRF), `Flask-CORS`, `gunicorn` (WSGI)
- **Database:** SQLite (`data/nids.db` in dev/default, `sqlite:///:memory:` in `TestingConfig`, configurable `DATABASE_URL` in `ProductionConfig`)
- **Testing:** `pytest` (76 tests across unit, security, concurrency, and end-to-end integration suites)

---

## 3.2 High-Level Architecture

### 15-Step End-to-End Pipeline
1. **Raw Dataset Ingestion (`MachineLearningCVE/*.csv`):** 8 CICIDS2017 CSV files (2,830,743 raw rows, 79 raw columns) verified by `scripts/download_or_prepare_data.py` and profiled by `scripts/analyze_dataset.py`.
2. **Data Cleaning & Deduplication (`ml/preprocessing/preprocessor.py`, `scripts/run_preprocessing.py`):** Strips header whitespace, drops duplicate `Fwd Header Length` column, normalizes Web Attack label encoding artifacts, replaces `±inf` with `NaN`, drops 331,200 exact duplicate rows before splitting, and drops 8 all-zero constant columns.
3. **Train-Only Feature Selection & Splitting (`scripts/run_preprocessing.py`):** Stratified 70/15/15 split (`train`: 1,749,680; `validation`: 374,915; `test`: 374,910 after removing 38 post-projection cross-split collisions). Selects 48 features using training-only variance, correlation, mutual information, XGBoost importance, and permutation importance, and fits `SimpleImputer(strategy='median')` + `StandardScaler` on `train` only.
4. **Offline Model Training & Validation Tuning (`scripts/train.py`, `ml/training/trainer.py`):** Trains Binary XGBoost, Multiclass XGBoost (class-weighted), Benign-only Autoencoder, and Hybrid Ensemble (`EnsembleDetector`) using `train.csv` and `validation.csv` only.
5. **Held-Out Test Evaluation (`scripts/evaluate.py`):** Evaluates all 4 models on untouched `data/processed/test.csv` (374,910 rows) and generates `reports/evaluation_report.json`, `reports/evaluation_report.md`, confusion matrices, and SHAP summary plots.
6. **Serialized Artifacts (`models/`):** Persists `preprocessor.pkl`, `feature_config.json`, `xgboost_binary_model.pkl`, `xgboost_model.pkl`, `autoencoder_model.pt`, `autoencoder_config.json`, `autoencoder_threshold.json`, and `ensemble_config.json`.
7. **Startup Model Loading (`ml/inference/model_manager.py`):** `ModelManager.init_app(app)` loads all artifacts once during `create_app()` and attaches the manager to `app.extensions['model_manager']`.
8. **HTTP Request & Payload Validation (`app/routes/api.py`):** Validates JSON structure, `MAX_CONTENT_LENGTH` (2 MiB), `MAX_DETECT_BATCH_SIZE` (500), and `ModelManager.is_ready()` (returns `503` if unavailable).
9. **48-Feature Schema Validation (`detection/detector.py`):** `DetectionEngine._dict_to_array()` aligns incoming flow dicts to the exact 48 ordered `feature_names`, rejecting missing features, nested objects, `NaN`/`Inf`, and invalid `Destination Port` values (`422`), then scales via `preprocessor.transform()`.
10. **Hybrid ML Inference (`ml/models/ensemble.py`):** `EnsembleDetector.predict_details()` runs Binary XGBoost, Multiclass XGBoost, and Autoencoder, combining them via the `hybrid_ids` decision rule.
11. **SHAP Attribution (`ml/explainability/shap_explainer.py`):** `SHAPExplainer.explain_single()` computes thread-safe (`threading.Lock`) local feature attributions for the predicted class.
12. **Structured Detection Result (`detection/detector.py`):** `DetectionEngine.analyze_flow()` assembles `prediction`, `anomaly`, `explanation`, and `model_status` while updating thread-safe in-memory counters (`self._stats_lock`).
13. **Database Persistence (`app/routes/api.py`, `app/models/database.py`):** Persists a `NetworkFlow` row for every analyzed flow and an `Alert` row when `is_threat` is `True` (with batch deduplication and rollback on failure).
14. **REST API Response (`app/routes/api.py`):** Returns sanitized JSON (`200`) with prediction, anomaly score, SHAP explanation, and readiness metadata.
15. **SOC Dashboard & Reporting (`app/routes/dashboard.py`, `ai_models.py`, `analytics.py`):** Displays live database counts (`Alert`, `NetworkFlow`) alongside offline test metrics from `reports/evaluation_report.json`.

### Architecture Flowchart

```mermaid
flowchart TD
    A["CICIDS2017 CSVs (MachineLearningCVE)"] --> B["Cleaning & Deduplication (preprocessor.py)"]
    B --> C["Train-Only Feature Selection: 78 -> 48 Features"]
    C --> D["Stratified 70/15/15 Split (train / validation / test)"]
    D --> E["Training & Validation Tuning (trainer.py)"]
    D --> F["Held-Out Test Evaluation (evaluate.py)"]
    E --> G["Model Artifacts (models/*.pkl, *.pt, *.json)"]
    F --> H["Offline Reports (reports/evaluation_report.json)"]
    G --> I["ModelManager.init_app (Load Once at Startup)"]
    J["HTTP Client POST /api/v1/detect"] --> K["Flask API Validation (400 / 422 / 503)"]
    I --> L["DetectionEngine (48-Feature Alignment + Scaling)"]
    K --> L
    L --> M["Hybrid Ensemble Inference (Binary + Multiclass + AE)"]
    M --> N["SHAP TreeExplainer (Local Attributions)"]
    N --> O["DetectionResult + DB Persistence (NetworkFlow & Alert)"]
    O --> P["REST JSON Response"]
    O --> Q["SOC Dashboard (Live DB Counts)"]
    H --> Q
```

---

## 3.3 Machine Learning Architecture

All active models operate on the same **48 ordered features** defined in `models/feature_config.json` and preprocessed by the train-fitted `DataPreprocessor` (`models/preprocessor.pkl`).

### 1. Binary XGBoost (`ml/models/xgboost_classifier.py`, `models/xgboost_binary_model.pkl`)
- **Input / Output:** Scaled 48-feature vector `(N, 48)` -> binary prediction (`0`: `BENIGN`, `1`: `ATTACK`) and probability `(N, 2)`.
- **Purpose:** High-precision primary attack vs. benign detector.
- **Training:** Trained on `train.csv` (1,749,680 rows) with `objective='binary:logistic'`, `eval_metric='logloss'`, `early_stopping_rounds=15`, and `scale_pos_weight` tuning on `validation.csv`.
- **Inference & Limitations:** Fast tree inference; relies on CICIDS2017 flow features including `Destination Port` (audited for potential port-memorization risk on non-standard services).

### 2. Multiclass XGBoost (`ml/models/xgboost_classifier.py`, `models/xgboost_model.pkl`)
- **Input / Output:** Scaled 48-feature vector `(N, 48)` -> 15-class label index `(N,)` and class probabilities `(N, 15)` mapped to `class_names` (`BENIGN` + 14 attack categories).
- **Purpose:** Categorizes detected traffic into specific attack families (`DoS Hulk`, `PortScan`, `DDoS`, `Bot`, `Web Attack - Brute Force`, etc.).
- **Training:** Trained with `objective='multi:softprob'`, `eval_metric='mlogloss'`, balanced `sample_weight`, and `early_stopping_rounds=15` on `validation.csv`.
- **Inference & Limitations:** Strong weighted performance (`0.9986` weighted F1 on test), but lower F1 on ultra-rare classes with minimal support in CICIDS2017 (e.g., `Web Attack - Sql Injection` with 3 test samples, `Web Attack - XSS`).

### 3. Benign-Only Autoencoder (`ml/models/autoencoder.py`, `models/autoencoder_model.pt`)
- **Input / Output:** Scaled 48-feature vector `(N, 48)` -> MSE reconstruction error `(N,)`, threshold comparison (`is_anomaly` against `threshold=1.040058`), and a monotonic heuristic `anomaly_score` in `[0, 1]`.
- **Purpose:** Unsupervised binary anomaly detector trained solely on normal traffic to flag deviations from the learned benign manifold.
- **Training:** Trained exclusively on `BENIGN` rows from `train.csv` (1,451,576 rows) with architecture `48 -> 32 -> 16 -> 8 -> 16 -> 32 -> 48` (`BatchNorm1d`, `ReLU`, `Dropout`), early stopping on `BENIGN` `validation.csv` loss, and threshold tuned on `validation.csv` (~5% benign FPR target).
- **Inference & Limitations:** Binary anomaly detector only (cannot classify attack types); `anomaly_score` is explicitly **not** a calibrated probability; standalone test F1 (`0.5714`) is substantially lower than supervised XGBoost.

### 4. Hybrid Ensemble (`ml/models/ensemble.py`, `models/ensemble_config.json`)
- **Input / Output:** Combines Binary XGBoost `P(attack)`, Multiclass XGBoost `1 - P(BENIGN)`, and Autoencoder `anomaly_score` using strategy `hybrid_ids`.
- **Purpose:** Unified decision layer returning `is_attack`, `attack_probability`, `predicted_class`, `predicted_label`, and per-model component scores (`predict_details()`).
- **Training & Tuning:** Tuned on `validation.csv` only (`tune_hybrid_ids`), yielding `hybrid_weights={'xgboost_binary': 0.6, 'xgboost': 0.4, 'autoencoder': 0.0}` and `threshold=0.7`.
- **Limitations:** Validation tuning assigned `0.0` weight to the Autoencoder because supervised XGBoost achieved higher precision/recall on known CICIDS2017 classes; the ensemble matches rather than outperforms standalone Binary XGBoost on the test set (`0.9974` F1).

### 5. SHAP Explainability (`ml/explainability/shap_explainer.py`)
- **Input / Output:** Scaled 48-feature sample `(1, 48)` and target `class_idx` -> `shap_values`, `base_value`, `prediction_contribution`, `top_positive_contributors`, and `top_negative_contributors`.
- **Purpose:** Local and global interpretability using `shap.TreeExplainer` wrapped around `xgboost_model`.
- **Training / Setup & Inference:** Initialized once in `ModelManager` with a deterministic 10-row zero-centered background. At inference, `DetectionEngine` passes `class_idx` for the predicted class and guards `shap_values()` with `threading.Lock()`.
- **Limitations:** Provides statistical feature attributions (not causal proof); if SHAP fails or is disabled, detection still succeeds with `explanation.available = False`.

---

## 3.4 Application Architecture

- **Flask Application Factory (`app/__init__.py:create_app`):**
  - Records `APP_START_TIME` and `APP_START_MONOTONIC` for real uptime reporting.
  - Initializes SQLAlchemy (`db`), `LoginManager`, `CSRFProtect` (exempting `api_bp`), and `CORS` restricted to `app.config['CORS_ORIGINS']`.
  - Attaches `@app.after_request` security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, `Referrer-Policy`, `Content-Security-Policy`).
  - Calls `ModelManager.init_app(app)` once per process (unless `SKIP_MODEL_INIT=True`).
  - Registers blueprints: `dashboard_bp`, `auth_bp` (`/auth`), `api_bp` (`/api/v1`), `alerts_bp` (`/alerts`), `analytics_bp` (`/analytics`), `ai_models_bp`.
- **Model Lifecycle (`ml/inference/model_manager.py:ModelManager`):**
  - Thread-safe (`threading.RLock`) load-once manager stored on `app.extensions['model_manager']`.
  - Non-raising initialization: marks missing or corrupted artifacts as `unavailable` and exposes `is_ready()`, `get_status()`, and `get_models_info()` without leaking paths or secrets.
- **Detection Engine (`detection/detector.py:DetectionEngine`):**
  - Instantiated once per app via `DetectionEngine.from_model_manager(manager)` and cached on `app.extensions['detection_engine']`.
  - Enforces strict 48-feature validation, runs `EnsembleDetector.predict_details()` + `SHAPExplainer.explain_single()`, and updates `self.stats` under `self._stats_lock`. Raises `RuntimeError` if models are unloaded.
- **REST API (`app/routes/api.py`):**
  - Public operational endpoints: `GET /api/v1/health`, `GET /api/v1/status`, `POST /api/v1/detect` (single or batch up to `MAX_DETECT_BATCH_SIZE=500`).
  - Authenticated endpoints: `POST /api/v1/detect/batch`, `POST /api/v1/flows/ingest`, `POST /api/v1/models/predict` (`@api_key_required`, validating `APIKey.is_valid()`), and `@login_required` endpoints including `GET /api/v1/models/info`, `/alerts/<id>`, `/keys`, and `/analytics/*`.
  - Returns sanitized JSON errors (`400`, `401`, `422`, `500`, `503`) with DB rollback on commit errors.
- **Database Models (`app/models/database.py`):**
  - `User`, `Alert`, `NetworkFlow`, `APIKey`, `SystemMetrics`, and `ThreatIntelligence` with indexed timestamp/IP/severity columns and `to_dict()` serializers.
- **Dashboard & Analytics (`app/routes/dashboard.py`, `app/routes/ai_models.py`, `app/routes/analytics.py`):**
  - Query live operational counts from `Alert` and `NetworkFlow` (`0` / empty lists when DB is empty) and read offline evaluation metrics from `reports/evaluation_report.json`.
- **Authentication & Error Handling (`app/routes/auth.py`, `app/routes/forms.py`, `app/__init__.py:register_error_handlers`):**
  - Session-based login (`Flask-Login`), `RegistrationForm` (`password2` aligned with `app/templates/register.html`), API key generation/revocation, and JSON/HTML handlers for `400`, `401`, `403`, `404`, and `500`.
- **Phase 8 Live Flow Collection & Ingestion (`collectors/`, `detection/live_ingestion.py`):**
  - **Passive Collector (`collectors/nfstream_collector.py`):** Isolated `NFStreamCollector` + `CICIDS2017NFPlugin` + `BoundedFlowBuffer` (`drop_oldest`/`block`) producing normalized `InternalFlowRecord`s without importing Flask or ML modules.
  - **Feature Adapter (`collectors/feature_extractor.py`):** `CICIDS2017FeatureExtractor` transforms `InternalFlowRecord` telemetry into the exact 48 CICIDS2017 features for `DataPreprocessor.transform()`.
  - **Ingestion Orchestrator (`detection/live_ingestion.py`):** `LiveFlowIngestionService` connects `POST /api/v1/live/ingest` (or an attached collector) via a bounded `queue.Queue`, bounded dedup cache, and background worker thread to `ModelManager` + `DetectionEngine`, persisting `NetworkFlow` / `Alert` rows (and `processing_status='failed'` on errors) and feeding `/live` (`/dashboard/live/data`).
  - **Schema Migrations & Retention (`app/models/migrations.py`, `app/models/retention.py`):** Idempotent column/index upgrades (`run_schema_migrations`) and `RETENTION_DAYS` cleanup.
