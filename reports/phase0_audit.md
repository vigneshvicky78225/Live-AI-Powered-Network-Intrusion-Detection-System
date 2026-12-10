# Phase 0 Audit Report: AI-Powered Network Intrusion Detection System (AI-NIDS)

**Workspace:** `/home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main`  
**Audit Mode:** Read-only code inspection, dependency/runtime probing, and static verification (no project source files modified).

---

## 1. Repository Architecture

### Core Application & Web Layer
- **Flask Entry Points:**
  - `run.py` (101 lines): CLI entry point (`parse_arguments`, `main`), calls `create_app()`.
  - `application.py` (18 lines): `app = create_app()`.
  - `wsgi.py` (23 lines): Production WSGI entry point (`application = create_app()`).
- **Application Factory:**
  - `app/__init__.py` (249 lines): `create_app()`, `setup_logging()`, `register_blueprints()`, `register_error_handlers()`, `register_cli_commands()`, `register_template_filters()`.
- **API & Web Routes (`app/routes/`):**
  - `app/routes/api.py` (793 lines): `api_bp` registered at `/api/v1` (health, status, detect, batch detect, alerts, stats, flows, analytics, threat-intel, models, keys, search).
  - `app/routes/ai_models.py` (277 lines): `ai_models_bp` (`/ai-models`, `/api/ai-models/*`) with hardcoded `AI_MODELS_CONFIG`.
  - `app/routes/dashboard.py` (468 lines): `dashboard_bp` (`/`, `/dashboard`, `/showcase`, `/api/showcase/stats`, stats/traffic/alerts endpoints).
  - `app/routes/alerts.py` (400 lines): `alerts_bp` registered at `/alerts`.
  - `app/routes/analytics.py` (848 lines): `analytics_bp` registered at `/analytics`.
  - `app/routes/auth.py` (294 lines): `auth_bp` registered at `/auth`.
  - `app/routes/forms.py` (94 lines): WTForms definitions.
- **Templates & Static Assets:**
  - `app/templates/`: 21 HTML templates (including `errors/400.html`, `401.html`, `403.html`, `404.html`, `500.html`, `error.html`).
  - `app/static/`: `css/style.css`, `js/dashboard.js`, `js/fuse-search.js`, `manifest.json`, `sw.js`.
- **Database Models:**
  - `app/models/database.py` (358 lines): SQLAlchemy ORM models `User`, `Alert`, `NetworkFlow`, `APIKey`, `SystemMetrics`, `ThreatIntelligence`.
- **Configuration:**
  - `config.py` (222 lines): `Config`, `DevelopmentConfig`, `TestingConfig`, `ProductionConfig`, `get_config()`. Note: `Config.MODELS_DIR` points to `data/saved_models/` (absent on disk), whereas `trainer.py`, `predictor.py`, and `detector.py` default to `models/`.

### Detection & Machine Learning Core
- **Detection Engine:**
  - `detection/detector.py` (632 lines): `ThreatSeverity`, `DetectionResult`, `DetectionEngine`, `create_detection_engine`.
  - `detection/alert_manager.py` (426 lines): Alert management utilities.
- **ML Models (`ml/models/`):**
  - `ml/models/xgboost_classifier.py` (366 lines): `XGBoostClassifier`, `create_xgboost_classifier`.
  - `ml/models/autoencoder.py` (418 lines): `AutoencoderNetwork`, `AnomalyAutoencoder`, `create_autoencoder`.
  - `ml/models/lstm_detector.py` (484 lines): `LSTMNetwork`, `LSTMDetector`, `create_lstm_detector`.
  - `ml/models/ensemble.py` (506 lines): `EnsembleDetector`, `create_ensemble`.
- **Training, Preprocessing, Inference, Explainability:**
  - `ml/training/trainer.py` (530 lines): `ModelTrainer`, `train_all_models`.
  - `ml/training.py` (497 lines): Legacy/duplicate `ModelTrainer`, `load_cicids2017`, `load_unsw_nb15`.
  - `ml/preprocessing/preprocessor.py` (454 lines): `DataPreprocessor`, `FeatureEngineer`, `create_preprocessor`.
  - `ml/inference/predictor.py` (339 lines): `ModelPredictor`.
  - `ml/explainability/shap_explainer.py` (447 lines): `SHAPExplainer`, `create_explainer`.

### Tests, Documentation, Notebooks, Data
- **Tests (`tests/`):** `conftest.py` (136L), `test_app.py` (141L), `test_detection.py` (140L), `test_ml_models.py` (192L), `test_utils.py` (166L) — 51 `def test_*` methods across 14 `Test*` classes.
- **Documentation:** 20 root `*.md` files (`README.md`, `Plan.md`, `STATUS_REPORT.md`, `COMPLETION_REPORT.md`, `ALL_COMPLETE.md`, etc.).
- **Notebooks:** `notebooks/` (`01_data_exploration.ipynb`, `02_feature_engineering.ipynb`, `04_model_evaluation.ipynb`, `05_explainability.ipynb`, `model_training.ipynb`).
- **Utilities & Tasks:** `utils/` (`helpers.py`, `logger.py`, `notifications.py`, `pdf_report.py`, `seed_data.py`), `tasks/log_processor.py`.

### Experimental / Unintegrated Modules (Not Part of Evaluated System)
Verified via `grep` across `app/`, `detection/`, `ml/training/`, `ml/inference/`, and `run.py` — none of these modules are imported or wired into the active runtime:
- **GNN:** `ml/models/gnn_detector.py` (1272 lines).
- **Temporal / Adaptive Ensemble:** `ml/models/temporal_windows.py` (1187 lines), `ml/models/adaptive_ensemble.py` (940 lines).
- **LLM / Cloud AI Selector:** `ml/ai_model_selector.py` (662 lines) — unreferenced; `app/routes/ai_models.py` uses hardcoded `AI_MODELS_CONFIG` dicts instead.
- **Federated Learning:** `federated/` (3068 lines total: `federated_server.py`, `federated_client.py`, `secure_aggregator.py`, `adversarial_trainer.py`, `__init__.py`).
- **Threat Intelligence:** `intelligence/` (2646 lines total: `aggregator.py`, `ioc_feeds.py`, `threat_intel_manager.py`, `updater.py`, `__init__.py`).
- **Other Auxiliary Packages:** `behavior/` (1686 lines), `response/` (2508 lines), `collectors/` (2281 lines).

---

## 2. Functional Components
*(Verified statically; runtime execution is currently blocked by missing Python dependencies in the host environment.)*

- **Database ORM Schema (`app/models/database.py`):** Well-defined SQLAlchemy models (`User`, `Alert`, `NetworkFlow`, `APIKey`, `SystemMetrics`, `ThreatIntelligence`) with indexes, password hashing, and serialization helpers.
- **Flask App Factory & Blueprints (`app/__init__.py`, `config.py`):** Cleanly structured factory with environment configs (`development`, `testing`, `production`), error handlers, CLI commands, and Jinja filters.
- **XGBoost Classifier (`ml/models/xgboost_classifier.py`):** Core `build_model()`, `train()`, `predict()`, `predict_proba()`, `evaluate()`, `save()`, and `load()` (pickle) are implemented (with minor `early_stopping_rounds` omission noted below).
- **Autoencoder (`ml/models/autoencoder.py`):** `AutoencoderNetwork` and `AnomalyAutoencoder` implement PyTorch training, reconstruction error scoring, threshold percentile calculation, `save()`, and `load()` (with caveats noted below).
- **LSTM Detector (`ml/models/lstm_detector.py`):** `LSTMNetwork` (BiLSTM + attention) and `LSTMDetector` implement sequence creation, training with gradient clipping/early stopping, `predict()`, `predict_proba()`, `save()`, and `load()` (with caveats noted below).
- **Data Preprocessor (`ml/preprocessing/preprocessor.py`):** `DataPreprocessor` and `FeatureEngineer` implement CSV loading, cleaning, imputation, scaling, train/val/test splitting, and sequence preparation (with edge-case caveats noted below).
- **SHAP Explainer (`ml/explainability/shap_explainer.py`):** `TreeExplainer` and `KernelExplainer` paths, `explain()`, `explain_single()`, `global_importance()`, and plotting methods are implemented.

---

## 3. Broken Components

1. **Training Pipeline (`ml/training/trainer.py`):**
   - `train_xgboost` (L140): Calls `XGBoostClassifier(params=params)`, which fails because `XGBoostClassifier.__init__` accepts individual keyword arguments, not `params`. Saves pickle output to `xgboost_model.json` (L148), whereas `create_detection_engine` (`detection/detector.py:615`) looks for `xgboost_model.pkl`.
   - `train_autoencoder` (L169–174): Passes `epochs=epochs, batch_size=batch_size` to `model.train()`, which does not accept them (they are `__init__` args). Saves to `autoencoder.pt` (L177) vs `autoencoder_model.pt` expected by `detection/detector.py:616`.
   - `train_lstm` (L198–207): Passes `input_size=n_features` (should be `input_dim=`) to `LSTMDetector()`, and `epochs=epochs` to `model.train()` (not accepted). Saves to `lstm_detector.pt` (L210) vs `lstm_model.pt` expected by `detection/detector.py:617`.
   - `train_ensemble` (L216–233): No-op stub (`# This is a placeholder for the actual training`); never adds models, trains a meta-learner, or saves `ensemble_config.json`.
   - `train_all` (L404–409, L464–495): Never saves `preprocessor.pkl` (required by `create_detection_engine`), and on `FileNotFoundError` falls back to `_train_demo_models()`, generating `np.random.randn(1000, 41)` and writing only `models/feature_config.json` with `'model_type': 'demo_ensemble'`.
2. **Inference Predictor (`ml/inference/predictor.py` & `app/routes/api.py`):**
   - `ModelPredictor` has no `is_loaded()` method: `app/routes/api.py:85` swallows `AttributeError` (`models_loaded = False`), while `app/routes/api.py:636` (`/api/v1/models/info`) crashes on `predictor.is_loaded()`.
   - `ModelPredictor._load_models()` (L85–100): Even when `models/` exists (with `.gitkeep`) and `ensemble_model.pkl` is absent, it still sets `self.metadata['status'] = 'loaded'` and returns `True`.
   - `ModelPredictor.predict()` / `predict_batch()` (L140–145, L207–265): Silently fall back to `_simulate_prediction(X)` when `self.ensemble is None`.
3. **Ensemble Heterogeneity & Loading (`ml/models/ensemble.py`):**
   - `_voting_predict` (L154), `_weighted_average_predict` (L180), and `_get_meta_features` (L217) fail with inhomogeneous shape errors if `LSTMDetector` (outputs `N - sequence_length + 1` rows) is combined with `XGBoostClassifier`/`AnomalyAutoencoder` (output `N` rows) on 2D input.
   - `EnsembleDetector.load()` (L439–464) only reads JSON config and does not reload base models from disk.
4. **Per-Request Detector Instantiation (`app/routes/api.py`):**
   - `/api/v1/detect` (`app/routes/api.py:147`) and `/api/v1/detect/batch` (`app/routes/api.py:195`) instantiate a fresh `IntrusionDetector()` on every HTTP request.
5. **Detection Engine Mismatches (`detection/detector.py`):**
   - `_detect_single()` (L315–318) checks `hasattr(self.xgboost_model, 'label_encoder')`, which `XGBoostClassifier` does not define.
   - When no ML models are loaded (`has_models` is False at L420–425), `analyze_flow()` (L444–504) falls back to hardcoded heuristic port/byte/duration rules (`high_risk_ports = [4444, 5555, 6666, 31337]`, `suspicious_ports = [22, 23, 3389, 445, 1433, 3306, 5432]`, `bytes_sent > 10000000`).
6. **SHAP DeepExplainer (`ml/explainability/shap_explainer.py`):**
   - `fit()` (L87–90) passes a NumPy `background_data` array instead of `torch.Tensor` to `shap.DeepExplainer`, causing PyTorch models to fail and fall back to `KernelExplainer`. `_create_kernel_explainer()` (L108) evaluates `predict_proba(x)` twice per call.
7. **XGBoost Early Stopping (`ml/models/xgboost_classifier.py`):**
   - `train()` accepts `early_stopping_rounds` (L128) but never passes it to `xgb.XGBClassifier` or `self.model.fit()` (L164–168).

---

## 4. Fake Statistics

| File & Line(s) | Purpose / Context | Severity |
|---|---|---|
| `detection/detector.py:498` | `random.random() > 0.7` in `analyze_flow` heuristic fallback | **Critical** |
| `ml/inference/predictor.py:108-111, 144-145, 222, 261, 278` | Silent demo fallback, `_simulate_prediction` with `np.random.uniform(-0.1, 0.1)`, placeholder feature importances | **Critical** |
| `ml/training/trainer.py:231, 408-409, 464-495` | Placeholder `train_ensemble` & `_train_demo_models` with `np.random.randn` | **High** |
| `app/routes/dashboard.py:187, 208, 234, 431-438, 453-462` | Hardcoded `15420` alerts, `47` attack types, `98.5` accuracy, `96.8` detection rate, `12.0`/`-5.0` trends, `45`ms latency | **High** |
| `app/routes/ai_models.py:31, 46, 61, 76, 91, 106, 121, 136, 166-168` | Hardcoded accuracies (`0.985` XGBoost, `0.962` LSTM, `0.978` GNN, `0.954` Autoencoder, `0.991` Ensemble, `0.88`/`0.87`/`0.89` LLMs) & `threats_blocked: 1247`, `avg_response: '12ms'`, `accuracy: '99.7%'` | **High** |
| `app/routes/analytics.py:716-721, 811` | `random.uniform(10, 100)` / `random.uniform(5, 80)` traffic timeline & hardcoded attack labels on empty DB | **High** |
| `app/routes/api.py:104` | Hardcoded `'uptime': '99.9%'` in `/api/v1/status` (note: `/api/v1/health` at L69-76 has no `uptime` field) | **Medium** |
| `app/templates/showcase.html:672, 709, 713, 753, 757` | Hardcoded `98.5%` and `99.1%` accuracy displays | **Medium** |
| `app/templates/ai_models.html:62` | Fallback `'99.7%'` accuracy rate | **Medium** |
| `app/templates/api_index.html:239` | Hardcoded `99.9%` uptime | **Medium** |
| `app/templates/dashboard.html:273` | Hardcoded `100%` system uptime | **Medium** |
| `app/templates/settings.html:1407` | `Math.random().toString(36)` client-side fake API key preview | **Medium** |
| Root `*.md` docs (`README.md`, `ALL_COMPLETE.md`, `PLAN_SUCCESS.md`, `STATUS_REPORT.md`, etc.) | Unverified marketing claims (`98.5%`, `99.1%`, `99.97%` uptime, `15420` alerts) unsupported by any trained model | **Medium** |
| `utils/seed_data.py:77-163, 178-194, 235, 274, 287` | `random.*` & `demo`/`demo123` user in explicit DB seeder | **Benign/Low** |
| `tests/test_ml_models.py:73-187`, `notebooks/*.ipynb`, `federated/*.py` `__main__` blocks | Synthetic `np.random.*` fixtures and demo blocks | **Benign/Low** |
| `app/templates/*`, `app/static/css/style.css` | HTML/CSS `placeholder` attributes | **Benign** |

---

## 5. Random Detection Logic

- **`detection/detector.py:498` (`DetectionEngine.analyze_flow`):**  
  `is_threat = random.random() > 0.7  # 30% chance to flag external access to sensitive ports`  
  Non-deterministic threat classification used whenever no ML models are loaded and an external IP accesses a `suspicious_ports` entry.
- **`ml/inference/predictor.py:261` (`ModelPredictor._simulate_prediction`):**  
  `noise = np.random.uniform(-0.1, 0.1)` added to heuristic anomaly score when `self.ensemble is None`.

---

## 6. Missing Datasets and Model Artifacts

- **Trained Models (`models/`):** `models/` contains **only `.gitkeep`**. Zero serialized model files (`.pkl`, `.joblib`, `.pt`, `.pth`, `.h5`, `.onnx`, `.model`) exist anywhere in the repository. Additionally, `config.py:46` configures `MODELS_DIR` as `data/saved_models/`, which does not exist on disk.
- **Training Datasets:**
  - `data/raw/` is empty (`.gitkeep` only).
  - `data/datasets/sample_traffic.csv` is 30 lines (2,146 bytes; 20 data rows + 10 comment/blank lines) of manually written sample flows.
  - `MachineLearningCVE/` exists at the repository root with **8 CICIDS2017 CSV files (~844 MB / ~864 MB)**, **but** zero code references to `MachineLearningCVE/` or `sample_traffic.csv` exist anywhere in `app/`, `ml/`, `detection/`, or `utils/`.
  - `ml/training/trainer.py:440-458` only searches `data/processed/training_data.csv`, `data/training_data.csv`, `data/cicids2017.csv`, `data/unsw_nb15.csv`, or `data/raw/*.csv`, all of which are absent, causing `train_all()` to fail over to `_train_demo_models()`.

---

## 7. Test Results

- **Test Suite Inventory:** 4 test files in `tests/` (`test_app.py`, `test_detection.py`, `test_ml_models.py`, `test_utils.py`) containing 51 `def test_*` methods across 14 `Test*` classes.
- **Execution Status:** Blocked on missing Python dependencies (no virtualenv present; system Python 3.15.2 and uv Python 3.13.18 lack project packages).
- **Missing Dependencies:** `pytest`, `flask`, `flask_sqlalchemy`, `flask_login`, `sqlalchemy`, `numpy`, `pandas`, `sklearn`, `xgboost`, `torch`, `shap`, `joblib`, `dotenv` (`yaml` and `requests` are present).
- **`which pytest` / `python3 -m pytest`:** `No module named 'pytest'`.
- **Actual `unittest` Output (`python3 -m unittest discover -s tests -v`):**
  - `Ran 4 tests in 0.000s` / `FAILED (errors=4)`
  - Passed: `0`, Failed: `0`, Skipped: `0`, Errors: `4`
  - All 4 test modules (`test_app`, `test_detection`, `test_ml_models`, `test_utils`) fail at import time with:
    `ModuleNotFoundError: No module named 'pytest'`

---

## 8. Flask Startup Results

- **Execution Status:** Failed immediately on startup across `python3 run.py`, `python3.13 run.py`, `python3 application.py`, and `python3 wsgi.py`.
- **Exact Error:** Fails at `app/__init__.py:9` (`from flask import Flask`) with:
  `ModuleNotFoundError: No module named 'flask'`
- **HTTP Verification:** Because the Flask application cannot start without its dependencies, HTTP checks for dashboard routes, API availability, `/api/v1/health`, `/api/v1/detect`, database connectivity, and runtime model loading could not be executed (no server started).

---

## 9. ML Component Verification

- **Runtime / Synthetic Execution:** **Could not run.** Importing `ml.preprocessing.preprocessor`, `ml.models.xgboost_classifier`, `ml.models.autoencoder`, `ml.explainability.shap_explainer`, `ml.models.lstm_detector`, and `ml.models.ensemble` in `/usr/bin/python3` (3.15.2) and `/home/vicky/.local/bin/python3.13` (3.13.18) fails immediately with `ModuleNotFoundError: No module named 'numpy'` (`pandas`, `sklearn`, `xgboost`, `torch`, `tensorflow`, `shap`, `joblib`, `scipy` are all missing).
- **Static Shape, Interface & Serialization Findings:**
  - `ml/preprocessing/preprocessor.py`: `extract_features()` (L149–160) silently drops missing `default_features` (can yield `(N, 0)`); `create_binary_labels()` (L215) assumes string labels (`.str.lower()`); `save()` (L363) fails on relative paths without a directory (`os.makedirs('')`).
  - `ml/models/xgboost_classifier.py`: `train()` accepts `early_stopping_rounds` (L128) without passing it to `XGBClassifier` or `.fit()` (L164–168). `predict()` -> `(N,)`, `predict_proba()` -> `(N, n_classes)`. Uses `pickle` (L317–345).
  - `ml/models/autoencoder.py`: `nn.BatchNorm1d` (L54, L68) errors on batch size 1 during training; `predict_proba()` (L305) returns 1D `(N,)`, lacks `self.threshold is None` check, and divides by `self.threshold / 4` (`ZeroDivisionError` if `threshold == 0`); `load()` (L393) uses `torch.load(path, map_location='cpu')` without `weights_only=False` (incompatible with PyTorch >= 2.6 when loading numpy scalar `threshold`).
  - `ml/models/lstm_detector.py`: `_create_sequences()` (L186–203) reduces `(N, F)` to `(N - sequence_length + 1, sequence_length, F)`, returning empty `np.array([])` when `N < sequence_length` (default 10). `load()` (L457) omits `weights_only=False`.
  - `ml/models/ensemble.py`: `_voting_predict()` (L154), `_weighted_average_predict()` (L180), and `_get_meta_features()` (L217) fail with inhomogeneous shape errors when combining `LSTMDetector` (`(N - seq_len + 1, 2)`) with XGBoost/Autoencoder (`(N, 2)`) on 2D input. `load()` (L439–464) only loads JSON config and does not reload base models.
  - `ml/explainability/shap_explainer.py`: `fit()` passes NumPy `background_data` to `shap.DeepExplainer` (L87–90) instead of `torch.Tensor`, forcing fallback to `KernelExplainer`; `_create_kernel_explainer()` (L108) calls `predict_proba(x)` twice per evaluation.

---

## 10. Technical Risks & Recommended Corrections

1. **Provision Reproducible Python Environment:** Create a virtual environment and install `requirements.txt` (plus `pytest`) so tests, Flask server, and ML verification can execute.
2. **Eliminate Random & Demo Fallbacks in Production Paths:** Remove `random.random()` from `detection/detector.py:498`, remove `_simulate_prediction()` fallback from `ml/inference/predictor.py`, and fail explicitly (or return clear unavailable status) when trained models are missing.
3. **Fix `ml/training/trainer.py` & Unify Model Paths:**
   - Fix `XGBoostClassifier`, `AnomalyAutoencoder`, and `LSTMDetector` constructor/train signatures in `trainer.py`.
   - Remove duplicate `ml/training.py` or consolidate into `ml/training/trainer.py`.
   - Align model artifact filenames and directories across `config.py`, `trainer.py`, `predictor.py`, and `detector.py`, and persist `preprocessor.pkl` during training.
   - Implement real `train_ensemble` (or remove stub) and wire `MachineLearningCVE/` into the data loader.
4. **Fix `EnsembleDetector` & `ModelPredictor` API Mismatches:**
   - Align sequence/row lengths before stacking LSTM with tabular models in `EnsembleDetector`.
   - Implement `ModelPredictor.is_loaded()` or update `app/routes/api.py:85, 636`.
   - Instantiate the detector once at app startup/extension level instead of per-request in `/api/v1/detect` and `/api/v1/detect/batch`.
5. **Replace Fabricated UI/API Metrics:** Remove hardcoded accuracies (`98.5%`, `99.1%`, `99.7%`), fake alert counts (`15420`), fake uptimes (`99.9%`, `100%`), and `random.uniform` analytics fallbacks; compute metrics from actual DB queries and real model evaluations.
6. **Segregate Experimental Modules:** Clearly mark or move unintegrated packages (`gnn_detector.py`, `temporal_windows.py`, `adaptive_ensemble.py`, `ai_model_selector.py`, `federated/`, `intelligence/`, `behavior/`, `response/`, `collectors/`) out of the core evaluation scope until wired and tested.
