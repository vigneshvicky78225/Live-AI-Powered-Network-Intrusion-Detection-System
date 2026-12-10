# AI-NIDS Viva Questions and Answers

This guide provides **64 core viva questions and answers** organized across eight technical domains (Sections A–H), followed by **5 evaluation-panel weakness questions** addressing known limitations of the system.

---

## A. Project Fundamentals (1–8)

### 1. What is the AI-Powered Network Intrusion Detection System (AI-NIDS)?
AI-NIDS is a machine-learning-based network intrusion detection web application built with Python, Flask, XGBoost, PyTorch, and SHAP. It classifies pre-extracted network flow records into benign or specific attack categories, computes unsupervised anomaly scores, provides per-prediction feature attributions, and persists flows and alerts to a relational database.

### 2. Why use machine learning instead of traditional signature-based IDS alone?
Signature-based IDS tools (such as Suricata or Snort) rely on known byte patterns or rules, which are fast and precise for documented threats but struggle with minor attack variations or novel patterns. Supervised ML models (XGBoost) learn statistical flow boundaries across 48 traffic features, while unsupervised models (Autoencoder) flag traffic that deviates from normal baselines.

### 3. What is the difference between offline evaluation, real-time API inference, and live packet capture in this project?
- **Offline evaluation:** Training, tuning, and testing models on the static CICIDS2017 CSV splits (`data/processed/train.csv`, `validation.csv`, `test.csv`).
- **Real-time API inference:** Running the loaded `ModelManager` and `DetectionEngine` inside Flask to classify 48-feature flow JSON payloads submitted to `POST /api/v1/detect` or `/api/v1/detect/batch`.
- **Live packet capture:** Sniffing raw packets from a network interface (`collectors/live_capture.py`), which is **experimental** and not wired into the Flask runtime.

### 4. What are the core components of the active evaluated system?
The active system consists of `ml/preprocessing/preprocessor.py` (data cleaning/scaling), `ml/models/xgboost_classifier.py` (binary & 15-class classifiers), `ml/models/autoencoder.py` (unsupervised anomaly detector), `ml/models/ensemble.py` (`hybrid_ids` combiner), `ml/explainability/shap_explainer.py` (SHAP `TreeExplainer`), `ml/inference/model_manager.py` (load-once lifecycle), `detection/detector.py` (`DetectionEngine`), and the Flask app in `app/`.

### 5. Which modules in the repository are experimental and excluded from the core evaluation?
`ml/models/gnn_detector.py`, `ml/models/lstm_detector.py`, `ml/models/temporal_windows.py`, `ml/models/adaptive_ensemble.py`, `ml/ai_model_selector.py`, `federated/`, `intelligence/` (feed updaters), `behavior/`, `response/`, and `collectors/` are experimental or unintegrated modules not wired into the active Flask inference path.

### 6. Why did you remove all demo/random fallbacks from the detection pipeline?
Earlier versions of `DetectionEngine` and `ModelPredictor` fell back to `random.random() > 0.7` and simulated scores when trained models were absent. In a security system, fabricated predictions are misleading and dangerous. The refactored system fails closed with HTTP `503` (`Models unavailable`) if artifacts are missing.

### 7. What is the end-to-end data flow when a client calls `POST /api/v1/detect`?
Flask parses and validates the JSON payload (`400` on malformed/empty JSON, `422` on invalid types/`NaN`/`Inf`/missing features/invalid ports), checks `ModelManager.is_ready()` (`503` if not ready), aligns the 48 ordered features, applies the train-fitted `DataPreprocessor`, runs `EnsembleDetector.predict_details()` (Binary XGBoost + Multiclass XGBoost + Autoencoder), computes SHAP attributions via `SHAPExplainer`, persists `NetworkFlow` and (if threat) `Alert` rows, and returns structured JSON.

### 8. How does the system handle missing or corrupted model artifacts at startup?
`ModelManager.initialize()` catches per-component loading errors, logs them, marks only the affected component `unavailable`, and sets `is_ready()` to `False` if required components are missing—so the Flask app still boots and `/api/v1/health` and `/api/v1/status` remain diagnostic.

---

## B. Dataset & Preprocessing (9–18)

### 9. Which dataset was used to train and evaluate AI-NIDS?
The **CICIDS2017** dataset (`MachineLearningCVE/`, 8 CSV files totaling 843.66 MB), containing 2,830,743 raw network flow records, 79 raw columns (78 features + `Label`), and 15 traffic classes (1 `BENIGN` class and 14 attack classes).

### 10. What data quality issues were discovered in CICIDS2017 during Phase 1?
1. 65 of 79 column headers had leading/trailing whitespace (including `' Label'`).
2. `Fwd Header Length` appeared twice as a duplicate column.
3. Three Web Attack labels contained the UTF-8 replacement character `\ufffd` (`Web Attack  Brute Force`, `XSS`, `Sql Injection`).
4. 1,358 missing cells and 4,376 infinity strings (`Infinity`/`inf`).
5. 8 all-zero constant columns and 256,479 within-file exact duplicate rows (plus cross-file duplicates).

### 11. How were duplicate rows and cross-split leakage prevented?
`scripts/run_preprocessing.py` removed 331,200 exact duplicate rows (256,684 within-file and 74,516 cross-file) **before** splitting, and also removed 38 post-projection duplicate rows that collided after dropping 30 features. Validation check #9 confirmed zero duplicate overlap across `train`, `validation`, and `test`.

### 12. Why did you use a 70/15/15 stratified split?
With `stratify=y` and `random_state=42`, the 70/15/15 split (`1,749,680` train, `374,915` validation, `374,910` test) preserves rare attack classes across every split—for example, `Heartbleed` (8 train / 2 val / 1 test), `Web Attack - Sql Injection` (15 / 3 / 3), and `Infiltration` (25 / 6 / 5).

### 13. Why is `SimpleImputer` and `StandardScaler` fitted on `train.csv` only?
Fitting imputation medians or scaling means/standard deviations on `validation` or `test` data leaks test-set distribution statistics into training and inflates evaluation metrics. Fitting only on `train.csv` ensures `validation.csv` and `test.csv` simulate unseen traffic.

### 14. Why was `StandardScaler` chosen over `RobustScaler`?
During training-only comparison in `scripts/run_preprocessing.py`, `StandardScaler` produced only `0.0659%` extreme scaled values (`|z| > 10`), whereas `RobustScaler` (which divides by IQR, often near zero on sparse network counters) produced `6.8254%` extreme values.

### 15. How was feature selection reduced from 78 features to 48 features?
First, 8 constant all-zero columns were dropped (`78 -> 70`). Then, using **training data only**, features were evaluated via variance, pairwise correlation (`|r| > 0.95`), mutual information (`mutual_info_classif`), XGBoost importance, and permutation importance, removing 22 redundant/low-signal features (`70 -> 48`).

### 16. Did removing 22 features hurt model performance?
No. On the validation set check (`reports/preprocessing_report.json`), reducing from 70 to 48 features kept accuracy virtually identical (`0.99852` -> `0.99850`) and weighted F1 (`0.99845` -> `0.99842`) while lowering memory and inference latency.

### 17. Why was `Destination Port` audited and retained?
`Destination Port` is a categorical port number that carries strong discriminative signal (e.g., port 22 for SSH-Patator, port 80 for Web/DoS attacks), so it was retained for benchmark accuracy—but explicitly documented as a **port-memorization risk** if attackers use non-standard ports.

### 18. How does `DataPreprocessor` handle incoming API dictionaries at inference time?
`DataPreprocessor` stores the exact ordered 48 `feature_columns` in `models/preprocessor.pkl` and `models/feature_config.json`. `DetectionEngine._dict_to_array()` validates that all 48 features are present, numeric, and finite, extracts them in exact order, and passes the `(N, 48)` array to `preprocessor.transform()`.

---

## C. Machine Learning (19–30)

### 19. Why does AI-NIDS train both a Binary XGBoost and a Multiclass XGBoost model?
Binary XGBoost (`BENIGN=0` vs `ATTACK=1`) optimizes high-recall, low-FPR intrusion triage (`FPR = 0.0007`), while Multiclass XGBoost classifies across all 15 specific traffic categories so analysts know *what* attack occurred (e.g., `DDoS` vs `PortScan` vs `Bot`).

### 20. How does XGBoost handle class imbalance in the 15-class dataset?
In `ModelTrainer.train_xgboost()`, `compute_sample_weight('balanced', y_train)` assigns higher weights to underrepresented classes (like `Bot`, `Infiltration`, `Heartbleed`, and `Web Attack` subclasses) during gradient boosting so the model does not ignore minority classes in favor of `BENIGN` (80.3% of rows).

### 21. How was `early_stopping_rounds` fixed for XGBoost 2.1.4?
In XGBoost 2.1.4, `early_stopping_rounds` must be passed to the `xgb.XGBClassifier(...)` constructor (not `.fit()`), and only when `X_val` and `y_val` are provided. `eval_metric` is set to `'logloss'` for binary and `'mlogloss'` for multiclass.

### 22. What is an Autoencoder and how is it used for intrusion detection?
An Autoencoder is a neural network trained to compress input features into a low-dimensional latent bottleneck (`[32, 16, 8]`) and reconstruct them. Because it is trained **only on `BENIGN` traffic** (`1,451,576` rows), it learns normal traffic patterns and produces higher Mean Squared Error (MSE) reconstruction error on anomalous flows.

### 23. Why is the Autoencoder trained only on `BENIGN` rows?
Unsupervised anomaly detection models normal behavior without needing attack labels. If attack rows were included in Autoencoder training, the network would learn to reconstruct attacks accurately, reducing its ability to flag them as anomalies.

### 24. How is the Autoencoder anomaly threshold chosen?
During `train_autoencoder()`, the reconstruction error threshold (`1.040058`) is tuned on `validation.csv` (maximizing binary F1 subject to a benign false positive rate constraint of `<= ~5%`). `test.csv` is never used for threshold selection.

### 25. Is `AnomalyAutoencoder.predict_proba()` a calibrated probability?
No. It applies a monotonic sigmoid transformation centered on `self.threshold` (`1 / (1 + exp(-(err - threshold) / (threshold / 4)))`) to produce a bounded `[0, 1]` `anomaly_score`. It is explicitly documented as a heuristic score, not a calibrated probability.

### 26. How was the `BatchNorm1d` crash in `AnomalyAutoencoder` fixed?
PyTorch `BatchNorm1d` raises an error if a training batch has size `1`. `_create_dataloader()` sets `drop_last=True` whenever `shuffle=True`, `len(X) > batch_size`, and `len(X) % batch_size == 1`, and `train()` switches `BatchNorm1d` layers to `.eval()` if `len(X_train) < 2`.

### 27. Why is `autoencoder_model.pt` saved with `weights_only=True` compatibility?
PyTorch >= 2.6 defaults `torch.load(..., weights_only=True)` for security against arbitrary pickle code execution. `AnomalyAutoencoder.save()` stores only tensor `state_dict` weights in `autoencoder_model.pt` and writes metadata/threshold to companion JSON files (`autoencoder_config.json`, `autoencoder_threshold.json`).

### 28. How does the `hybrid_ids` strategy in `EnsembleDetector` work?
`EnsembleDetector` combines three signals: Binary XGBoost `P(attack)`, Multiclass XGBoost `1 - P(BENIGN)`, and Autoencoder `anomaly_score`. Their weights (`0.6`, `0.4`, `0.0`) and decision threshold (`0.7`) were tuned on `validation.csv` and persisted in `models/ensemble_config.json`.

### 29. Why is `LSTMDetector` not part of the active `EnsembleDetector`?
`LSTMDetector` reduces `N` input rows into `N - sequence_length + 1` overlapping sequences, causing shape mismatches when stacked with tabular models on single-flow 2D inputs, and was not trained on CICIDS2017. It remains an experimental module.

### 30. How does `EnsembleDetector.load()` work at runtime?
Given `models/ensemble_config.json`, `EnsembleDetector.load()` reads the strategy, weights, threshold, and class names, and automatically reloads `xgboost_model.pkl`, `xgboost_binary_model.pkl`, and `autoencoder_model.pt` from the same directory if they were not pre-passed.

---

## D. Model Evaluation (31–38)

### 31. What is the difference between Accuracy, Precision, Recall, and F1-Score?
- **Accuracy:** `(TP + TN) / Total` — overall fraction correct (can be misleading on imbalanced datasets like 80.3% benign CICIDS2017).
- **Precision:** `TP / (TP + FP)` — of flows flagged as attacks, how many were truly attacks.
- **Recall:** `TP / (TP + FN)` — of all actual attacks, how many were caught.
- **F1-Score:** Harmonic mean of Precision and Recall (`2 * P * R / (P + R)`).

### 32. Why do we report both Macro F1 and Weighted F1 for multiclass evaluation?
Weighted F1 weights each class by its support (so `BENIGN` and `DoS Hulk` dominate: `0.9986`), whereas Macro F1 averages F1 equally across all 15 classes (`0.8760`), exposing weaker performance on rare classes like `Web Attack - XSS` and `Sql Injection`.

### 33. What is ROC-AUC and False Positive Rate (FPR)?
- **ROC-AUC** measures the probability that a randomly chosen attack scores higher than a randomly chosen benign flow across all thresholds.
- **FPR (`FP / (FP + TN)`)** measures the fraction of benign flows falsely flagged as attacks—critical in SOC operations to prevent alert fatigue.

### 34. What were the Binary XGBoost results on the held-out `test.csv` (374,910 rows)?
Accuracy `0.9991`, Precision `0.9967`, Recall `0.9981`, F1 `0.9974`, ROC-AUC `1.0000` (`0.99997`), and Binary FPR `0.0007` (0.07%).

### 35. What were the Multiclass XGBoost results on `test.csv`?
Across 15 classes: Accuracy `0.9986`, Weighted F1 `0.9986`, and Macro F1 `0.8760`. Major classes (`BENIGN`, `DoS Hulk`, `DDoS`, `PortScan`, `FTP-Patator`, `SSH-Patator`, `DoS GoldenEye`) achieved >0.99 F1, while rare classes were lower (`Web Attack - XSS` `0.3834`, `Web Attack - Sql Injection` `0.3333`, `Bot` `0.7978`).

### 36. What were the Autoencoder results on `test.csv`?
As an unsupervised binary anomaly detector: Accuracy `0.8730`, Precision `0.6720`, Recall `0.4969`, F1 `0.5714`, ROC-AUC `0.8227`, and FPR `0.0498` (4.98%).

### 37. What were the Hybrid Ensemble results on `test.csv`?
Accuracy `0.9991`, Precision `0.9968`, Recall `0.9979`, F1 `0.9974`, ROC-AUC `1.0000`, and FPR `0.0007`.

### 38. How does a Confusion Matrix help diagnose model errors?
A confusion matrix cross-tabulates true labels vs. predicted labels, revealing specific class confusions—for instance, whether `Web Attack - XSS` rows are misclassified as `Web Attack - Brute Force` or `BENIGN` rather than being lumped into an aggregate accuracy number.

---

## E. Explainable AI / SHAP (39–44)

### 39. What is SHAP and why is it used in AI-NIDS?
SHAP (SHapley Additive exPlanations) is a game-theoretic framework that attributes each feature's additive contribution to pushing a prediction above or below the model's baseline expected value, helping SOC analysts understand *why* a flow was flagged.

### 40. Which SHAP explainer is used for XGBoost and why?
`shap.TreeExplainer` is used because it computes exact Shapley values in polynomial time by exploiting tree structure, making it orders of magnitude faster than model-agnostic `KernelExplainer`.

### 41. How does `SHAPExplainer` handle modern SHAP (>= 0.44) multiclass outputs?
SHAP >= 0.44 returns a 3D `np.ndarray` of shape `(n_samples, n_features, n_classes)` for multiclass XGBoost, whereas older SHAP returned a `list` of arrays. `SHAPExplainer.explain()` handles both formats, selects `class_idx` (e.g., the predicted attack class), and pairs it with the matching `expected_value[idx]`.

### 42. What were the top global features identified by SHAP on `test.csv`?
Across 1,000 stratified test samples (`reports/shap_explanations.json`), the top three features by mean `|SHAP|` were `Init_Win_bytes_forward` (`1.50288`), `Destination Port` (`1.29342`), and `Init_Win_bytes_backward` (`0.71638`).

### 43. Does a high SHAP value prove that a feature *caused* the attack?
No. SHAP measures **associative feature contribution** to the trained model's output, not causal root cause in the network. High `Destination Port` SHAP values reflect statistical correlation in CICIDS2017, not that the port itself caused malicious behavior.

### 44. What happens if SHAP fails or is disabled during a real-time `/api/v1/detect` call?
`DetectionEngine._detect_single()` wraps SHAP computation so detection still succeeds and returns `explanation: {'available': False, 'reason': ...}` rather than crashing the request.

---

## F. Flask & Backend (45–52)

### 45. Why was `ModelManager` introduced instead of instantiating `DetectionEngine()` per request?
Previously, `/api/v1/detect` created a new `IntrusionDetector()` on every HTTP request, which would reload multi-megabyte models repeatedly or fail over to heuristics. `ModelManager.init_app(app)` loads all artifacts once per process into `app.extensions['model_manager']`.

### 46. What is the difference between `GET /api/v1/health` and `GET /api/v1/status`?
- `/api/v1/health` is a lightweight liveness check returning `status`, real `uptime_seconds` (from `APP_START_TIME`), `started_at`, `timestamp`, and `version`.
- `/api/v1/status` reports operational readiness: `model_manager_initialized`, `ready`, per-component availability (`preprocessor`, `xgboost_binary`, `xgboost_multiclass`, `autoencoder`, `ensemble`, `shap`), and live database counts.

### 47. What HTTP status codes does `POST /api/v1/detect` return and why?
- `200`: Valid flow(s) analyzed and persisted.
- `400`: Malformed JSON, empty body, empty `flows: []`, or batch exceeding `MAX_DETECT_BATCH_SIZE` (`500`).
- `422`: Missing required features, non-numeric/nested values, `NaN`/`Infinity`, or out-of-range `Destination Port` (`< 0` or `> 65535`).
- `503`: `ModelManager.is_ready()` is `False` (fail-closed, no demo fallback).

### 48. How are database transactions and duplicate alerts handled in `/api/v1/detect`?
Every analyzed flow persists a `NetworkFlow` row, and threats persist an `Alert` row (deduplicated within the same batch by `(source_ip, destination_ip, destination_port, attack_type)`). Commits are wrapped in `try ... except` with `db.session.rollback()` so failures never leave a dirty session.

### 49. How were fabricated metrics removed from the dashboard and showcase?
`app/routes/dashboard.py`, `app/routes/ai_models.py`, `app/routes/analytics.py`, and their templates were updated to remove hardcoded `15420` alerts, `98.5%`/`99.1%`/`99.7%` accuracies, `99.9%`/`100%` uptimes, and `random.uniform` chart fallbacks. Live counts now query SQLAlchemy (`0` when empty), and offline model metrics load from `reports/evaluation_report.json`.

### 50. Why is `register.html` mentioned in Phase 5 bug fixes?
`app/templates/register.html` previously rendered `form.confirm_password`, while `RegistrationForm` in `app/routes/forms.py` defined `password2`, causing a `500 UndefinedError` on `GET /auth/register`. Aligning the template to `form.password2` fixed registration.

### 51. What caused the `test_format_duration` failure in `tests/test_utils.py`?
`utils/helpers.py:format_duration(0)` hit `if seconds < 1: return f"{seconds * 1000:.0f}ms"` and returned `'0ms'` instead of `'0s'`. Changing `if seconds < 0:` to `if seconds <= 0:` resolved the edge case.

### 52. How are `tests/test_app.py` and `tests/test_phase5_security_concurrency.py` isolated from production data?
They use `create_app('testing')` (`TestingConfig`), which configures an in-memory SQLite database (`sqlite:///:memory:`), isolated per test fixture, so `data/nids.db` is never polluted.

---

## G. Security & Deployment (53–58)

### 53. How is API authentication enforced across endpoints?
- Management and batch endpoints (`/api/v1/detect/batch`, `/api/v1/keys`) use `@api_key_required` (which checks `X-API-Key` and calls `key.is_valid()` to verify both `is_active` and `expires_at`) or `@login_required` (`/api/v1/models/info`, `/dashboard`, `/ai-models`).
- `POST /api/v1/detect` and `GET /api/v1/alerts` are currently public for demo/testing convenience, which is documented as a deployment consideration.

### 54. What HTTP security headers and CORS controls are configured?
`app/__init__.py` registers an `@app.after_request` hook adding `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, `Referrer-Policy: strict-origin-when-cross-origin`, and a baseline `Content-Security-Policy`. CORS is restricted to `app.config['CORS_ORIGINS']` instead of wildcard `*`.

### 55. How are session cookies and payload sizes hardened in `ProductionConfig`?
`config.py` sets `SESSION_COOKIE_HTTPONLY = True`, `SESSION_COOKIE_SAMESITE = 'Lax'`, `MAX_CONTENT_LENGTH = 2 * 1024 * 1024` (2 MiB), `MAX_DETECT_BATCH_SIZE = 500`, and in `ProductionConfig` enables `SESSION_COOKIE_SECURE = True` (requiring HTTPS), warns if `SECRET_KEY` is unset, and skips default `admin`/`admin123` seeding unless `SEED_DEFAULT_ADMIN=1`.

### 56. How is thread safety ensured under multi-threaded WSGI (Gunicorn `gthread`)?
- `ModelManager` uses `threading.RLock()` for initialization and status reads.
- `SHAPExplainer` uses `threading.Lock()` around `self.explainer.shap_values(...)` and `self.metadata['last_explanation']`.
- `DetectionEngine` uses `threading.Lock()` (`_stats_lock`) around `_update_stats()` and `get_stats()` (returning a deep copy).

### 57. What did the Gunicorn concurrency benchmark show about memory and throughput?
Running `.venv/bin/gunicorn --workers 1 --threads 4 wsgi:application` (`FLASK_ENV=testing`) used **~1,049.5 MB (~1.02 GB) RSS** for 1 worker process and sustained **~40–45 req/s** across concurrency levels 1–20 (median latency 23.55 ms at concurrency 1, 240.99 ms at concurrency 20 due to SHAP lock serialization).

### 58. Why should you start Gunicorn with `--workers 1 --threads 4` on memory-constrained hosts?
Each Gunicorn OS worker process initializes its own `ModelManager` instance (~1.02 GB RSS with PyTorch, XGBoost, and SHAP). Spawning multiple workers multiplies RAM usage linearly, whereas `--threads 4` shares the single in-process `ModelManager`.

---

## H. Limitations & Future Work (59–64)

### 59. What are the main limitations of SQLite in this architecture?
In the Gunicorn benchmark (`FLASK_ENV=testing` in-memory SQLite), 1 out of 20 concurrent requests failed at concurrency levels 5, 10, and 20 due to SQLite's limited concurrent write locking. Production deployments should use PostgreSQL via `DATABASE_URL`.

### 60. Why are API keys stored in plaintext in `APIKey.key`?
`app/models/database.py` currently stores `APIKey.key` directly for lookup (`filter_by(key=api_key)`). A recommended future hardening step is storing SHA-256 hashes of API keys and comparing hashes on lookup.

### 61. What is the difference between "application readiness" and "production readiness"?
- **Application readiness** (achieved): All 76 automated tests pass, ML/SHAP inference is verified, fabricated stats are removed, and security headers/validation/rollback are implemented.
- **Production readiness** (requires deployment infra): HTTPS reverse proxy (Nginx), PostgreSQL database, managed `SECRET_KEY` and `CORS_ORIGINS`, per-IP rate limiting, and container/monitoring setup.

### 62. How could SHAP throughput be improved in future versions?
Options include making SHAP explanations optional per request (`?explain=false`), computing SHAP asynchronously in a background queue for flagged threats only, or running multiple Gunicorn workers behind a load balancer on hosts with sufficient RAM.

### 63. How could rare attack classes (`Web Attack - XSS`, `Sql Injection`, `Heartbleed`) be improved?
Collecting additional labeled samples for minority classes, tuning class-specific decision thresholds or focal loss, and evaluating temporal/session-level features rather than single-flow snapshots.

### 64. How could live network capture (`collectors/`) be safely integrated in the future?
By running packet capture (Suricata/Zeek/CICFlowMeter) as an out-of-band collector service that extracts the exact 48 flow features and posts batches to `POST /api/v1/detect/batch` with a valid `X-API-Key`, keeping packet capture isolated from the WSGI web process.

---

## Questions the Evaluation Panel May Ask About Weaknesses

### 1. Why does the Autoencoder have a lower F1-score (`0.5714`) compared to Binary XGBoost (`0.9974`)?
The Autoencoder is **unsupervised**: it is trained solely on `BENIGN` traffic without seeing a single attack label during training. Supervised XGBoost directly optimizes decision boundaries between `BENIGN` and `ATTACK` using 1.75 million labeled flows, so it achieves much higher precision (`0.9967` vs `0.6720`) and recall (`0.9981` vs `0.4969`). The Autoencoder's value is as a complementary zero-day/out-of-distribution signal, not a replacement for supervised classification.

### 2. Why did validation tuning assign `0.0` weight to the Autoencoder in `ensemble_config.json`?
Because `train_ensemble()` tunes weights on `validation.csv` to maximize binary F1. Since Binary XGBoost (`F1 = 0.9974`) and Multiclass XGBoost (`1 - P(BENIGN)`) already outperform the Autoencoder (`F1 = 0.5714`), adding non-zero Autoencoder weight (`FPR = 4.98%`) slightly increased false positives on validation. The Autoencoder remains active and its `reconstruction_error`, `anomaly_score`, and `is_anomaly` flag are still returned in every `/api/v1/detect` response.

### 3. Why are `Web Attack - XSS` (F1 `0.3834`) and `Web Attack - Sql Injection` (F1 `0.3333`) so much weaker than `DDoS` or `PortScan`?
Two reasons:
1. **Extreme sample scarcity:** After deduplication, `Web Attack - Sql Injection` has only **21 total rows** in the entire dataset (**3 rows** in `test.csv`), and `Web Attack - XSS` has very few distinct flow signatures.
2. **Feature granularity:** CICIDS2017 provides **network-flow statistics** (packet counts, IAT, window bytes, flags), not HTTP application payloads. SQL injection and XSS differ primarily at the L7 payload level, which flow-level metadata cannot reliably separate from `Web Attack - Brute Force` or normal HTTP traffic.

### 4. Does `Destination Port` cause dataset-specific overfitting?
Partially, yes. SHAP ranked `Destination Port` as the #2 most influential feature (`1.29342`). In CICIDS2017, specific attacks were generated against fixed target ports (e.g., FTP/SSH/HTTP), so the model can rely on port numbers as strong shortcuts. If deployed on a network where services run on non-standard ports, recall on those attacks could drop—which is why this port-memorization risk is explicitly documented.

### 5. Can you claim 99.9% universal real-world detection accuracy?
**No.** The `99.91%` binary accuracy and `99.86%` multiclass accuracy are measured **strictly on the held-out CICIDS2017 test split (`374,910` rows)**. CICIDS2017 was collected in a simulated 2017 lab environment with specific attack tools and traffic distributions. Real-world enterprise networks have different protocols, encryption mixes, and zero-day behaviors, so models must be re-evaluated and calibrated on target-environment traffic before claiming production accuracy.
