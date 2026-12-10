# AI-Powered Network Intrusion Detection System (AI-NIDS)
## Final Year B.Tech (Information Technology) Project Report

---

## 1. Title

**AI-Powered Network Intrusion Detection System (AI-NIDS): Supervised, Unsupervised, and Explainable Flow-Based Intrusion Detection with Production-Hardened Flask Inference**

---

## 2. Abstract

Modern computer networks face high-volume, multi-vector cyberattacks—including Denial-of-Service (DoS/DDoS), automated port scanning, credential brute-forcing, botnet command-and-control, and web-application exploits—that frequently evade static signature-based intrusion detection systems. This project presents **AI-NIDS**, an end-to-end, flow-based Network Intrusion Detection System built with Python, Flask, SQLAlchemy, XGBoost, PyTorch, and SHAP, trained and evaluated on the **CICIDS2017** benchmark dataset (2,830,743 raw flows across 8 CSV files and 15 traffic classes).

To eliminate data leakage and ensure scientific rigor, the preprocessing pipeline performs header normalization, duplicate-column removal, infinity/missing-value handling, exact-row deduplication (`2,499,543` unique flows), and a stratified 70/15/15 split (`1,749,680` train / `374,915` validation / `374,910` held-out test) before fitting `SimpleImputer(strategy='median')`, `StandardScaler`, and a 48-feature selection pipeline strictly on the training split. Three complementary models are trained and tuned exclusively on training and validation splits: a **Binary XGBoost** classifier (`BENIGN` vs. `ATTACK`), a class-weighted **15-class Multiclass XGBoost** classifier, and a **Benign-Only PyTorch Autoencoder** anomaly detector, unified via a validation-tuned **Hybrid Ensemble (`hybrid_ids`)** with weights `0.6 / 0.4 / 0.0` (`threshold = 0.7`).

On the untouched `374,910`-row held-out test set, Binary XGBoost and the Hybrid Ensemble achieve `0.9991` accuracy, `0.9974` F1-score, `1.0000` ROC-AUC, and `0.0007` false positive rate; Multiclass XGBoost achieves `0.9986` accuracy, `0.9986` weighted F1, and `0.8760` macro F1; and the unsupervised Autoencoder achieves `0.8730` accuracy, `0.5714` F1, and `0.8227` ROC-AUC. Local and global feature attributions are generated via `shap.TreeExplainer`. The trained artifacts are served through a load-once, thread-safe `ModelManager` integrated into a Flask REST API and SQLAlchemy dashboard with strict input validation, security headers, CORS restrictions, and 76 passing automated tests (`pytest`: 76 passed, 0 failed).

---

## 3. Introduction

Network Intrusion Detection Systems (NIDS) monitor network traffic to identify unauthorized access, misuse, and malicious activity. Traditional signature-based NIDS (such as rule-only Snort or Suricata deployments) match known byte patterns or fixed port/IP rules. While effective for known signatures with low false-positive rates, signature engines struggle against polymorphic attacks, zero-day anomalies, and encrypted or high-rate flow variations.

Machine learning (ML) and deep learning (DL) models offer statistical generalization over flow-level behavioral features—such as packet length distributions, inter-arrival times (IAT), TCP flag counts, and window sizes—without requiring manual signature authoring for every variant. However, academic ML-based NIDS prototypes often suffer from three practical gaps: (1) **data leakage** during preprocessing and feature selection, (2) **lack of explainability** for Security Operations Center (SOC) analysts, and (3) **disconnected web prototypes** that rely on hardcoded or simulated predictions instead of real serialized models. AI-NIDS addresses all three gaps by coupling a leakage-free CICIDS2017 ML pipeline with SHAP explainability and a real, fail-closed Flask inference service.

---

## 4. Problem Statement

Given high-dimensional, severely imbalanced network flow records (CICIDS2017, 15 classes with `BENIGN` at 80.30% and rare attacks such as `Heartbleed` and `Web Attack - Sql Injection` below 0.001%), design and implement a network intrusion detection system that:

1. Eliminates duplicate-row leakage, infinity/NaN corruption, and training-validation contamination.
2. Accurately detects both binary (`BENIGN` vs. `ATTACK`) and 15-class attack categories while exposing unsupervised anomaly reconstruction scores.
3. Provides human-interpretable feature attributions (SHAP) for individual alerts without claiming causal proof.
4. Serves real-time and batch flow predictions over a hardened, thread-safe Flask REST API backed by persistent SQLAlchemy storage and zero simulated/fallback predictions.

---

## 5. Objectives

1. **Dataset Auditing & Leakage-Free Preprocessing**: Analyze all 8 CICIDS2017 CSVs, remove exact duplicates before splitting, normalize corrupted labels, and fit all imputers, scalers, and feature selectors strictly on training data.
2. **Multi-Paradigm Model Training**: Train and validation-tune Binary XGBoost, class-weighted Multiclass XGBoost, a Benign-only Autoencoder, and a Hybrid Ensemble (`hybrid_ids`).
3. **Rigorous Held-Out Evaluation**: Evaluate all models once on an untouched 15% test split (`374,910` rows), reporting per-class metrics, false positive rates, confusion matrices, and honest failure modes on rare classes.
4. **Explainable Predictions**: Integrate `shap.TreeExplainer` to surface top positive and negative feature contributors per prediction.
5. **Production-Hardened Web Integration**: Implement a load-once `ModelManager`, strict API schema validation (`400`/`422`/`503`), SQLAlchemy persistence with rollback safety, security headers, and Gunicorn concurrency verification.

---

## 6. Existing System

Conventional NIDS deployments and early academic prototypes exhibit the following limitations:

- **Signature-Based Engines**: Require continuous manual rule updates; blind to novel attack patterns or slight traffic obfuscation.
- **Heuristic/Threshold Scripts**: Rely on static port lists or byte-volume cutoffs, generating excessive false positives on legitimate high-throughput services.
- **Unintegrated ML Notebooks**: Many academic projects report offline Jupyter metrics without model serialization, API validation, database persistence, or concurrency controls, and sometimes evaluate on un-deduplicated datasets.

---

## 7. Proposed System

AI-NIDS implements a unified, modular architecture separating offline training from online serving:

- **Offline Pipeline (`scripts/`)**: Automated dataset verification (`download_or_prepare_data.py`), stdlib profiling (`analyze_dataset.py`), leakage-free preprocessing (`run_preprocessing.py`), validation-tuned training (`train.py`), and held-out test evaluation + SHAP reporting (`evaluate.py`).
- **Online Serving (`app/`, `ml/inference/`, `detection/`)**: A Flask application factory (`create_app`) initializes `ModelManager` once per worker process, validates incoming 48-feature flow payloads, executes `EnsembleDetector` (`xgboost_binary`, `xgboost`, `autoencoder`) + `SHAPExplainer`, persists `NetworkFlow` and `Alert` records in SQLAlchemy, and surfaces real-time operational statistics alongside offline evaluation metrics on the dashboard.

---

## 8. Literature Review

1. **CICIDS2017 Benchmark Dataset**: Sharafaldin, Lashkari, and Ghorbani (2018), *"Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization"* (ICISSP), introduced CICIDS2017 with 80+ CICFlowMeter network flow features covering benign traffic and modern attack families (DoS, DDoS, Brute Force, Web Attack, Infiltration, Botnet, PortScan).
2. **Gradient Boosted Decision Trees (XGBoost)**: Chen and Guestrin (2016), *"XGBoost: A Scalable Tree Boosting System"* (KDD), established regularized histogram-based gradient boosting (`tree_method='hist'`) with high accuracy and efficiency on tabular security data.
3. **SHAP Explainability**: Lundberg and Lee (2017), *"A Unified Approach to Interpreting Model Predictions"* (NeurIPS), introduced SHapley Additive exPlanations (SHAP) and `TreeExplainer` for exact, locally consistent additive feature attributions on tree ensembles.
4. **Scikit-learn Preprocessing & Evaluation**: Pedregosa et al. (2011), *"Scikit-learn: Machine Learning in Python"* (JMLR), provides standardized imputation (`SimpleImputer`), scaling (`StandardScaler`), stratified splitting, and classification metrics.
5. **PyTorch Deep Learning Framework**: Paszke et al. (2019), *"PyTorch: An Imperative Style, High-Performance Deep Learning Library"* (NeurIPS), underpins the `AnomalyAutoencoder` neural network and `weights_only=True` checkpoint serialization.

---

## 9. System Requirements

- **Operating System**: Linux (tested on Fedora/Linux kernel; compatible with WSL2/macOS).
- **Runtime**: Python `3.12.16` (`.venv` virtual environment).
- **WSGI Server**: Gunicorn `21.2.0` (`gthread` worker) for multi-threaded HTTP serving.
- **Database**: SQLite (`data/nids.db`) for single-node/academic deployment; PostgreSQL recommended for multi-worker concurrent writes.

---

## 10. Software and Hardware Requirements

### Software Stack (Verified in `.venv`)
- **Web & DB**: `Flask==3.0.0`, `Flask-SQLAlchemy==3.1.1`, `SQLAlchemy==2.1.10`, `Flask-Login==0.6.3`, `Flask-WTF==1.2.1`, `Flask-Cors==4.0.0`, `gunicorn==21.2.0`
- **ML & Explainability**: `numpy==1.26.4`, `pandas==2.3.3`, `scikit-learn==1.9.1`, `xgboost==2.1.4`, `torch==2.15.0`, `shap==0.49.1`, `matplotlib==3.11.2`
- **Testing**: `pytest==9.2.0`

### Hardware Requirements (Measured)
- **RAM**: Minimum 4 GB for inference (`~1.02 GB` RSS measured for 1 Gunicorn worker); 16 GB recommended for full-dataset preprocessing (`2.83M` rows).
- **Disk**: ~2.0 GB free space (`843.66 MB` raw CICIDS2017 CSVs + `673 MB` processed splits + `~6 MB` model artifacts).
- **CPU**: Multi-core x86_64 processor (12 logical cores used during training/preprocessing).

---

## 11. System Architecture

The end-to-end architecture follows a 15-stage pipeline:

1. Raw CICIDS2017 CSVs (`MachineLearningCVE/`)
2. Dataset Profiling (`scripts/analyze_dataset.py` -> `reports/dataset_analysis.json`)
3. Leakage-Free Preprocessing & Deduplication (`scripts/run_preprocessing.py`)
4. Train-Only 48-Feature Selection (`models/feature_config.json`)
5. Stratified 70/15/15 Splits (`data/processed/{train,validation,test}.csv`)
6. Model Training & Validation Tuning (`scripts/train.py` -> `models/*`)
7. Held-Out Test Evaluation & SHAP (`scripts/evaluate.py` -> `reports/evaluation_report.json`)
8. Flask App Factory (`app/__init__.py:create_app`)
9. Load-Once `ModelManager` (`ml/inference/model_manager.py`, `threading.RLock`)
10. API Payload & Schema Validation (`app/routes/api.py`)
11. `DetectionEngine` (`detection/detector.py`) & `DataPreprocessor.transform()`
12. `EnsembleDetector` (`hybrid_ids`: Binary XGBoost + Multiclass XGBoost + Autoencoder)
13. `SHAPExplainer` (`shap.TreeExplainer` guarded by `threading.Lock`)
14. SQLAlchemy Persistence (`NetworkFlow` + `Alert` with rollback isolation)
15. REST API Responses & SOC Dashboard (`dashboard.py`, `ai_models.py`, `analytics.py`)

---

## 12. Dataset Description

All 8 CICIDS2017 CSV files in `MachineLearningCVE/` were profiled (`reports/dataset_analysis.json`):
- **Total raw rows**: `2,830,743` across `79` columns (`78` numerical features + `1` `Label` column).
- **Class distribution (raw)**: `BENIGN` (`2,273,097`, 80.300%), `DoS Hulk` (`231,073`), `PortScan` (`158,930`), `DDoS` (`128,027`), `DoS GoldenEye` (`10,293`), `FTP-Patator` (`7,938`), `SSH-Patator` (`5,897`), `DoS slowloris` (`5,796`), `DoS Slowhttptest` (`5,499`), `Bot` (`1,966`), `Web Attack - Brute Force` (`1,507`), `Web Attack - XSS` (`652`), `Infiltration` (`36`), `Web Attack - Sql Injection` (`21`), `Heartbleed` (`11`).
- **Identified anomalies**: `65/79` headers with leading/trailing whitespace, duplicate `Fwd Header Length` column, `\ufffd` replacement characters in the 3 Web Attack labels, `1,358` missing cells, `4,376` infinity cells, and `256,479` within-file duplicate rows.

---

## 13. Data Preprocessing

Implemented in `ml/preprocessing/preprocessor.py` (`DataPreprocessor`) and executed via `scripts/run_preprocessing.py`:
- Stripped header whitespace, verified and dropped duplicate `Fwd Header Length`, and normalized `\ufffd` in Web Attack labels to `-`.
- Replaced `±inf` with `NaN` and coerced all feature columns to `float32`.
- Removed `331,200` exact duplicate rows (`256,684` within-file + `74,516` cross-file) **before splitting**, plus `38` post-projection cross-split collisions (`16` val, `22` test), leaving `2,499,505` clean unique flows.
- Performed stratified 70/15/15 split (`random_state=42`): `1,749,680` train, `374,915` validation, `374,910` test.
- Fitted `SimpleImputer(strategy='median')` and `StandardScaler` **exclusively on `train`** (`models/preprocessor.pkl`). `StandardScaler` was selected over `RobustScaler` because zero-inflated features with `IQR = 0` caused `6.83%` of `RobustScaler` values to exceed `|z| > 10` (vs. `0.066%` for `StandardScaler`).

---

## 14. Feature Selection

- Removed `8` all-zero constant columns (`Bwd PSH Flags`, `Bwd URG Flags`, `Fwd Avg Bytes/Bulk`, `Fwd Avg Packets/Bulk`, `Fwd Avg Bulk Rate`, `Bwd Avg Bytes/Bulk`, `Bwd Avg Packets/Bulk`, `Bwd Avg Bulk Rate`), leaving `70` features.
- Evaluated variance, Pearson correlation (`|r| > 0.98`), mutual information (`40k` stratified train subsample), XGBoost importance, and permutation importance (80/20 held-out fold of `train` only).
- Pruned `22` redundant/low-signal features, retaining **48 ordered features** in `models/feature_config.json`.
- `Destination Port` was retained for its strong discriminative signal while documenting port-memorization risk on non-standard ports.

---

## 15. Model Design

1. **Binary XGBoost (`XGBoostClassifier`)**: `n_estimators` tuned with `early_stopping_rounds`, `eval_metric='logloss'`, `scale_pos_weight` balancing. Outputs 2-class probabilities `[P(BENIGN), P(ATTACK)]`.
2. **Multiclass XGBoost (`XGBoostClassifier`)**: `objective='multi:softprob'`, `num_class=15`, `eval_metric='mlogloss'`, balanced `sample_weight`. Outputs 15-class probability vector.
3. **Benign-Only Autoencoder (`AnomalyAutoencoder`)**: PyTorch MLP `[48 -> 32 -> 16 -> 8 -> 16 -> 32 -> 48]` with `BatchNorm1d`, `ReLU`, `Dropout(0.2)`, `MSELoss`, and `Adam(lr=0.001)`. Flags anomalies when reconstruction error exceeds `threshold = 1.040058` (95th percentile on validation benign flows). `predict_proba()` returns a monotonic heuristic `anomaly_score`, **not** a calibrated probability.
4. **Hybrid Ensemble (`EnsembleDetector`, `strategy='hybrid_ids'`)**: Combines `xgboost_binary` (`0.6`), `xgboost` (`0.4`), and `autoencoder` (`0.0`) against `threshold = 0.7`.

---

## 16. Training Methodology

Executed via `scripts/train.py` (`ml/training/trainer.py`) using only `train.csv` and `validation.csv`:
- **XGBoost Binary & Multiclass**: Tuned hyperparameters and early stopping on `validation.csv`; saved `models/xgboost_binary_model.pkl` and `models/xgboost_model.pkl` with `class_names` and `label_mapping`.
- **Autoencoder**: Trained solely on `1,451,576` `BENIGN` training rows (`epochs=20`, `batch_size=2048`), early-stopped on `311,037` `BENIGN` validation rows (`best_val_loss=0.3844`), and tuned the anomaly threshold on `validation.csv` (`max_val_f1_subject_to_benign_fpr_le_5pct`). Saved `models/autoencoder_model.pt` (`weights_only=True` compatible), `autoencoder_config.json`, and `autoencoder_threshold.json`.
- **Ensemble**: Tuned `hybrid_ids` weights and threshold on `validation.csv` (`val_f1_binary = 0.99745`), saving `models/ensemble_config.json`.

---

## 17. Experimental Setup

- **Evaluation Script**: `scripts/evaluate.py` run once against untouched `data/processed/test.csv` (`374,910` rows: `311,036` `BENIGN`, `63,874` `ATTACK`), `seed=42`.
- **No Test Leakage**: `test.csv` was never used for imputation, scaling, feature selection, hyperparameter tuning, or threshold selection.

---

## 18. Evaluation Metrics

- **Binary Metrics**: Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC, and False Positive Rate (`FP / (FP + TN)`).
- **Multiclass Metrics**: Overall Accuracy, Macro F1 (unweighted mean across all 15 classes, sensitive to rare attacks), Weighted F1, One-vs-Rest FPR, and 15×15 Confusion Matrix.

---

## 19. Results and Discussion

### Binary Detection Results (`test.csv`, 374,910 rows)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Binary XGBoost | 0.9991 | 0.9967 | 0.9981 | 0.9974 | 1.0000 | 0.0007 |
| Multiclass XGB (Benign vs Attack) | 0.9989 | 0.9937 | 0.9999 | 0.9968 | 1.0000 | 0.0013 |
| Autoencoder (Anomaly) | 0.8730 | 0.6720 | 0.4969 | 0.5714 | 0.8227 | 0.0498 |
| Hybrid Ensemble (`0.6/0.4/0.0`, `t=0.7`) | 0.9991 | 0.9968 | 0.9979 | 0.9974 | 1.0000 | 0.0007 |

### Multiclass XGBoost Results (`test.csv`, 15 classes)
- **Overall**: Accuracy `0.9986`, Weighted F1 `0.9986`, Macro F1 `0.8760`.
- **Strong Classes**: `BENIGN` (`0.9993` F1), `DDoS` (`0.9997`), `DoS Hulk` (`0.9990`), `DoS GoldenEye` (`0.9948`), `DoS slowloris` (`0.9950`), `FTP-Patator` (`0.9994`), `SSH-Patator` (`0.9990`), `PortScan` (`0.9939`).
- **Weak / Rare Classes (Honest Analysis)**:
  - `Web Attack - XSS` (`F1 = 0.3834`, support `97`) and `Web Attack - Brute Force` (`F1 = 0.7500`, support `221`): Flow-level packet statistics lack HTTP payload visibility, causing 58 `XSS` flows to be misclassified as `Brute Force` and 48 `Brute Force` flows as `XSS`.
  - `Web Attack - Sql Injection` (`F1 = 0.3333`, support `3`) and `Heartbleed` (`F1 = 1.0000`, support `1`): Extreme rarity yields high evaluation variance.
  - `Bot` (`F1 = 0.7978`, recall `0.9966`, precision `0.6651`, support `293`): High recall, but 147 `BENIGN` flows were falsely flagged as `Bot`.
- **Ensemble & Autoencoder Discussion**: Validation tuning set the Autoencoder ensemble weight to `0.0` because supervised XGBoost achieved substantially higher F1 (`0.9974` vs. `0.5714`). Consequently, the Hybrid Ensemble matches Binary XGBoost (`0.9974` F1) rather than outperforming it, while preserving Autoencoder anomaly scores as auxiliary telemetry.

---

## 20. Flask Application Implementation

- `app/__init__.py` (`create_app`) records `APP_START_TIME` / `APP_START_MONOTONIC` and initializes `ModelManager.init_app(app)` once per process (stored in `app.extensions['model_manager']`).
- `app/routes/dashboard.py`, `ai_models.py`, and `analytics.py` strictly separate **offline evaluation metrics** (`reports/evaluation_report.json`) from **live operational counts** (`NetworkFlow` and `Alert` database queries), with all previously hardcoded/random metrics removed.

---

## 21. API and Database Integration

- **Endpoints (`app/routes/api.py`)**: `GET /api/v1/health` (real uptime), `GET /api/v1/status` (per-component readiness), `POST /api/v1/detect` (single or batch flows), `POST /api/v1/detect/batch` (`@api_key_required`), and `GET /api/v1/models/info` (`@login_required`).
- **Validation**: Enforces `MAX_CONTENT_LENGTH` (2 MiB), `MAX_DETECT_BATCH_SIZE` (500), 48-feature schema checks, `NaN`/`Inf`/nested-object rejection (`422`), `Destination Port` bounds (`0–65535`), and fail-closed `503` when models are unavailable.
- **Database (`app/models/database.py`)**: Persists `NetworkFlow` for analyzed flows and `Alert` when `is_threat=True`, with batch duplicate-alert suppression and `db.session.rollback()` on commit errors.

---

## 22. Explainability

- `SHAPExplainer` (`ml/explainability/shap_explainer.py`) wraps `shap.TreeExplainer` on the multiclass XGBoost model.
- Across 1,000 stratified test samples (`reports/shap_explanations.json`), the top global contributors by mean `|SHAP|` are `Init_Win_bytes_forward` (`1.50288`), `Destination Port` (`1.29342`), and `Init_Win_bytes_backward` (`0.71638`).
- SHAP explanations are explicitly documented as **statistical feature attributions**, not causal proof, and detection succeeds gracefully (`explanation.available = false`) if SHAP is disabled or fails.

---

## 23. Security Considerations

- Configured `SESSION_COOKIE_HTTPONLY = True`, `SESSION_COOKIE_SAMESITE = 'Lax'`, and `ProductionConfig.SESSION_COOKIE_SECURE = True`.
- Replaced wildcard `*` CORS with `CORS_ORIGINS` (`localhost:5000` / `127.0.0.1:5000` by default, env-overridable).
- Added `@app.after_request` security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, `Referrer-Policy: strict-origin-when-cross-origin`, `Content-Security-Policy`).
- Enforced `APIKey.is_valid()` expiration/active checks, sanitized 500 error responses (no stack traces/secrets), and skipped default `admin`/`admin123` seeding in `production` unless `SEED_DEFAULT_ADMIN=1`.

---

## 24. Testing and Validation

- **Automated Suite**: `.venv/bin/python -m pytest -v --tb=short` across `tests/test_app.py`, `tests/test_detection.py`, `tests/test_ml_models.py`, `tests/test_utils.py`, `tests/test_phase4_integration.py`, and `tests/test_phase5_security_concurrency.py` achieved **`76 passed, 0 failed, 0 skipped`** (`14.19s`).
- **Concurrency & Gunicorn Benchmark**: Verified `.venv/bin/gunicorn --workers 1 --threads 4 --bind 127.0.0.1:5098 wsgi:application` (`~1.02 GB` RSS, `40.01–44.65 req/s` across concurrency `1–20`), with `threading.RLock` in `ModelManager` and `threading.Lock` in `SHAPExplainer` and `DetectionEngine`.

---

## 25. Limitations

1. **Dataset & Generalization**: Trained solely on CICIDS2017; `Destination Port` retention introduces port-memorization risk, and flow-only features underperform on HTTP-layer `Web Attack - XSS` (`0.3834` F1) and `Sql Injection` (`0.3333` F1).
2. **Autoencoder Role**: Unsupervised F1 (`0.5714`) is much lower than supervised XGBoost, resulting in a `0.0` ensemble weight; its `anomaly_score` is uncalibrated.
3. **Experimental Modules**: LSTM, GNN, Federated Learning, LLM, PCAP/Suricata collectors, and cloud-deployment scripts exist in the repository as experimental/unintegrated modules.
4. **Deployment Constraints**: Single-worker Gunicorn uses `~1.02 GB` RSS (duplicated per worker process); SQLite under `FLASK_ENV=testing` exhibited `1/20` request errors at concurrency 5–20 due to concurrent write locking; no external penetration test or live network tap deployment was performed.

---

## 26. Future Enhancements

1. Migrate from SQLite to PostgreSQL with connection pooling for multi-worker concurrency.
2. Add packet-payload / HTTP-header inspection features to improve `Web Attack` (`XSS`, `SQLi`) discrimination.
3. Implement probability calibration (e.g., Platt scaling / isotonic regression) and periodic drift monitoring on live traffic.
4. Integrate asynchronous task queues (e.g., Celery/Redis) for non-blocking SHAP explanation generation on high-throughput streams.

---

## 27. Conclusion

AI-NIDS demonstrates a complete, scientifically grounded, and production-hardened network intrusion detection pipeline. By eliminating preprocessing leakage, evaluating honestly on `374,910` held-out CICIDS2017 flows, integrating `shap.TreeExplainer`, and removing all simulated/hardcoded web metrics in favor of a validated Flask + SQLAlchemy + Gunicorn architecture (`76/76` tests passing), the project bridges the gap between academic ML intrusion detection and reliable operational deployment.

---

## 28. References

1. Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*. Proceedings of the 4th International Conference on Information Systems Security and Privacy (ICISSP), pp. 108–116. https://www.unb.ca/cic/datasets/ids-2017.html
2. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 785–794.
3. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. Advances in Neural Information Processing Systems (NeurIPS), 30, pp. 4765–4774.
4. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research (JMLR), 12, pp. 2825–2830.
5. Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library*. Advances in Neural Information Processing Systems (NeurIPS), 32, pp. 8024–8035.
