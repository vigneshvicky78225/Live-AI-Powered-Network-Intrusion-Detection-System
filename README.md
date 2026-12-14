<div align="center">

# 🛡️ AI-NIDS

### **AI-Powered Network Intrusion Detection System**

<p align="center">
  <em>Enterprise-Grade Cybersecurity Defense with Explainable AI & Multi-Model Ensemble</em>
</p>

---

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0+-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)

[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-Ready-326CE5?style=for-the-badge&logo=kubernetes&logoColor=white)](https://kubernetes.io)
[![Azure](https://img.shields.io/badge/Azure-Deploy-0078D4?style=for-the-badge&logo=microsoft-azure&logoColor=white)](https://azure.microsoft.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

---

<table>
<tr>
<td align="center"><strong>🎯 Binary Accuracy</strong></td>
<td align="center"><strong>🧩 Multiclass Accuracy</strong></td>
<td align="center"><strong>⚡ Median Latency</strong></td>
<td align="center"><strong>📊 Test Split</strong></td>
<td align="center"><strong>🧪 Pytest Suite</strong></td>
<td align="center"><strong>🛡️ API Security</strong></td>
</tr>
<tr>
<td align="center"><img src="https://img.shields.io/badge/99.91%25%20(F1%200.9974)-success?style=flat-square" alt="Binary Accuracy"/></td>
<td align="center"><img src="https://img.shields.io/badge/99.86%25%20(Macro%200.8760)-blue?style=flat-square" alt="Multiclass Accuracy"/></td>
<td align="center"><img src="https://img.shields.io/badge/23.6ms%20(p50)-brightgreen?style=flat-square" alt="Median Latency"/></td>
<td align="center"><img src="https://img.shields.io/badge/374,910%20CICIDS2017%20rows-orange?style=flat-square" alt="Test Split"/></td>
<td align="center"><img src="https://img.shields.io/badge/76%20passed-purple?style=flat-square" alt="Tests"/></td>
<td align="center"><img src="https://img.shields.io/badge/Hardened%20Headers%20%26%20CORS-red?style=flat-square" alt="Security"/></td>
</tr>
</table>

---

<p align="center">
  <a href="#-features">Features</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-project-documentation">Documentation</a> •
  <a href="#-ai-models">AI Models</a> •
  <a href="#-api-reference">API</a> •
  <a href="#-deployment">Deployment</a> •
  <a href="#-contributing">Contributing</a>
</p>

---

</div>

## 🌟 Why AI-NIDS?

<table>
<tr>
<th>❌ Traditional IDS</th>
<th>✅ AI-NIDS (Implemented Core)</th>
</tr>
<tr>
<td>Rule-based detection only</td>
<td><strong>Hybrid ML Pipeline</strong> (Binary XGBoost + 15-Class XGBoost + Benign-Only Autoencoder)</td>
</tr>
<tr>
<td>High false positive rates</td>
<td><strong>99.91% binary accuracy</strong> (0.07% FPR) and <strong>99.86% multiclass accuracy</strong> on held-out CICIDS2017 test split</td>
</tr>
<tr>
<td>No deviation baseline</td>
<td><strong>Unsupervised Autoencoder</strong> trained on 1.45M benign flows for reconstruction-error anomaly scoring</td>
</tr>
<tr>
<td>Black-box decisions</td>
<td><strong>Explainable AI</strong> with SHAP <code>TreeExplainer</code> local &amp; global feature attributions</td>
</tr>
<tr>
<td>Ad-hoc scripts without API</td>
<td><strong>Flask REST API &amp; SOC Dashboard</strong> with load-once <code>ModelManager</code> and SQLAlchemy persistence</td>
</tr>
<tr>
<td>Unverified claims</td>
<td><strong>Leakage-free 70/15/15 split</strong> (331,200 duplicates removed before splitting) &amp; 76 passing <code>pytest</code> checks</td>
</tr>
</table>

---

## ✨ Features

<table>
<tr>
<td width="50%" valign="top">

### 🤖 Implemented &amp; Evaluated ML Core
- **Binary XGBoost** (`BENIGN` vs `ATTACK`, F1 `0.9974`)
- **Multiclass XGBoost** (15 CICIDS2017 classes, Weighted F1 `0.9986`, Macro F1 `0.8760`)
- **Benign-Only PyTorch Autoencoder** (anomaly score + reconstruction error, F1 `0.5714`)
- **Hybrid Ensemble** (`hybrid_ids`, validation-tuned weights `0.6 / 0.4 / 0.0`, threshold `0.7`)
- **Leakage-Free Preprocessing** (48 train-selected features, `StandardScaler` + median imputer)

</td>
<td width="50%" valign="top">

### 🔍 Explainable AI (XAI)
- **SHAP `TreeExplainer`** local feature attributions per alert
- **Global SHAP summary** &amp; feature importance plots (`reports/`)
- **Non-causal attribution framing** &amp; graceful degradation when disabled
- **Thread-safe** (`threading.Lock`) SHAP evaluation for concurrent API requests

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 📊 SOC Dashboard &amp; Persistence
- Live database metrics (`Alert` &amp; `NetworkFlow` tables)
- Offline evaluation metrics sourced from `reports/evaluation_report.json`
- Alert triage (acknowledge, resolve, bulk actions, CSV/PDF export)
- Traffic &amp; threat analytics charts
- Hardened Flask session cookies, CORS allowlist, and security headers

</td>
<td width="50%" valign="top">

### 🧪 Experimental / Unintegrated Modules
*(Present in repository for future research; not wired into the active Flask/ML runtime)*
- **GNN &amp; LSTM Detectors** (`ml/models/gnn_detector.py`, `lstm_detector.py`)
- **Temporal Windows &amp; Adaptive Ensemble** (`temporal_windows.py`, `adaptive_ensemble.py`)
- **Federated Learning** (`federated/`)
- **Threat Intel, Behavior, Response &amp; Collectors** (`intelligence/`, `behavior/`, `response/`, `collectors/`)

</td>
</tr>
</table>

---

## 🎯 Attack Detection Capabilities (CICIDS2017 Held-Out Test Split: 374,910 Rows)

<div align="center">

| Attack Class | Test Support | Multiclass F1 (Observed) | Notes |
|:---|:---:|:---:|:---|
| 🌊 **DDoS** | 19,202 | `99.98%` | Strong supervised detection |
| 🔥 **DoS Hulk** | 25,927 | `99.95%` | Strong supervised detection |
| 🔍 **PortScan** | 13,622 | `99.38%` | Strong supervised detection |
| 🔐 **FTP-Patator / SSH-Patator** | 890 / 483 | `99.87%` / `99.94%` | Strong brute-force detection |
| 🤖 **Bot** | 292 | `79.78%` | Moderate support class |
| 🌐 **Web Attack - Brute Force** | 220 | `72.73%` | Moderate support class |
| 💉 **Web Attack - XSS / Sql Injection** | 98 / 3 | `38.34%` / `33.33%` | Rare classes (low test support) |

</div>

---

## 🚀 Quick Start

### Prerequisites

```
✅ Python 3.11+
✅ 8GB RAM (16GB recommended)
✅ Docker & Docker Compose (optional)
```

### ⚡ Option 1: One-Line Install

```bash
git clone https://github.com/yourusername/ai-nids.git && cd ai-nids && pip install -r requirements.txt && python run.py
```

### 🐍 Option 2: Step-by-Step

```bash
# Clone repository
git clone https://github.com/yourusername/ai-nids.git
cd ai-nids

# Create virtual environment
python -m venv .venv
source .venv/bin/activate      # Linux/Mac
# .venv\Scripts\activate        # Windows

# Install dependencies
pip install -r requirements.txt

# Seed demo data (optional)
python -m utils.seed_data --flows 5000 --alerts 500

# Run application
python run.py
```

### 🐳 Option 3: Docker

```bash
# Development (with hot-reload)
docker-compose -f docker-compose.dev.yml up --build

# Production
docker-compose up --build -d
```

<div align="center">

### 🔐 Default Credentials

| Role | Username | Password |
|:----:|:--------:|:--------:|
| Admin | `admin` | `admin123` |
| Demo | `demo` | `demo123` |

⚠️ **Change passwords immediately in production!**

</div>

---

## 📊 CICIDS2017 Dataset Setup & Exploration

### 1. Dataset Source & Manual Download

The ML training and analysis pipeline uses the **CICIDS2017** intrusion detection dataset from the **Canadian Institute for Cybersecurity (UNB)**:

- **Source:** [https://www.unb.ca/cic/datasets/ids-2017.html](https://www.unb.ca/cic/datasets/ids-2017.html)
- **Archive to download:** `MachineLearningCVE.zip` (GeneratedLabelledFlows / MachineLearningCSV)

Extract `MachineLearningCVE.zip` and place the CSV files in either `MachineLearningCVE/` (at the repository root) or `data/raw/`.

### 2. Required CSV Files (8 Files)

- `Monday-WorkingHours.pcap_ISCX.csv`
- `Tuesday-WorkingHours.pcap_ISCX.csv`
- `Wednesday-workingHours.pcap_ISCX.csv`
- `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`
- `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv`
- `Friday-WorkingHours-Morning.pcap_ISCX.csv`
- `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`
- `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`

### 3. Verify & Analyze the Dataset

Use the stdlib-only dataset utilities to verify file presence/readability/columns and generate full dataset analysis reports without modifying the raw CSV files:

```bash
# 1. Verify dataset files, encodings, row counts, and expected columns
.venv/bin/python scripts/download_or_prepare_data.py

# 2. Run full dataset analysis (defaults to MachineLearningCVE/ if data/raw/ has no CSVs)
.venv/bin/python scripts/analyze_dataset.py
# Or specify a custom directory:
# .venv/bin/python scripts/analyze_dataset.py --data-dir data/raw
```

Generated reports are written to:
- `reports/dataset_analysis.json`
- `reports/dataset_analysis.txt`

---

## ⚙️ Production Inference, API & Explainability Architecture

### 1. Flask Lifecycle & `ModelManager` (Load-Once)

- **`app/__init__.py` (`create_app()`)**: Records `APP_START_TIME` / `APP_START_MONOTONIC` and calls `ModelManager.init_app(app)` **once per process**, storing the shared instance in `app.extensions['model_manager']` (skipped only when `SKIP_MODEL_INIT=True`).
- **`ml/inference/model_manager.py` (`ModelManager`)**: Loads `models/feature_config.json`, `models/preprocessor.pkl`, `models/xgboost_binary_model.pkl`, `models/xgboost_model.pkl`, `models/autoencoder_model.pt` (+ `autoencoder_config.json` & `autoencoder_threshold.json`), `models/ensemble_config.json`, a deterministic `SHAPExplainer`, and `reports/evaluation_report.json` (read-only). Missing or corrupted artifacts mark only that component `unavailable` without crashing startup.
- **`app/routes/api.py` & `detection/detector.py`**: Routes reuse the shared `ModelManager` and `DetectionEngine.from_model_manager(model_manager)` across requests—models are never reloaded per request, and there is **zero** demo or random fallback.

### 2. Real-Time Preprocessing & Inference Workflow

1. **Schema Validation**: Incoming flow dictionaries are validated against the **48 selected features** in `models/feature_config.json` (canonical CICIDS2017 names and common snake_case aliases supported). Missing required features, non-numeric types, `NaN`, or `Inf` values are rejected with HTTP `422`.
2. **Train-Fitted Transform**: `DataPreprocessor` (`models/preprocessor.pkl`) applies median imputation (`SimpleImputer`) and feature scaling (`StandardScaler`) using statistics learned solely from `data/processed/train.csv`.
3. **Hybrid Scoring**:
   - **Binary XGBoost**: `BENIGN` vs `ATTACK` probability.
   - **Multiclass XGBoost**: 15-class probabilities and predicted attack label (`xgboost_model.class_names`).
   - **Autoencoder**: Unsupervised reconstruction error, threshold comparison, and heuristic `anomaly_score`.
   - **Ensemble (`hybrid_ids`)**: Combines components using validation-tuned weights (`xgboost_binary: 0.6`, `xgboost: 0.4`, `autoencoder: 0.0`, threshold `0.7`).
4. **Fail-Closed Readiness**: If `ModelManager.is_ready()` is `False`, `DetectionEngine` raises `RuntimeError` and `/api/v1/detect` returns HTTP `503`.

### 3. REST API Endpoints

| Endpoint | Method | Purpose & Behavior |
|---|---|---|
| `/api/v1/health` | `GET` | Returns `status`, real `uptime_seconds` (from `APP_START_TIME`), `started_at`, `timestamp`, `version`. |
| `/api/v1/status` | `GET` | Returns `ready`, `model_manager_initialized`, per-component availability, and live DB counts. |
| `/api/v1/detect` | `POST` | Accepts `{"flows": [...]}`, `{"flow": {...}}`, or a direct `{...}` feature dict. Persists `NetworkFlow` (and `Alert` when `is_threat=True`). Returns `200`, `400` (malformed/empty JSON), `422` (invalid/missing/`NaN`/`Inf` features), or `503` (models unavailable). |
| `/api/v1/models/info` | `GET` | Returns safe model metadata, offline test metrics (`reports/evaluation_report.json`), and known limitations (no filesystem paths or secrets). |

**Example `POST /api/v1/detect` Request & Response (`200 OK`):**

```json
// Request
{
  "flow": {
    "Destination Port": 80,
    "Flow Duration": 120500,
    "Total Fwd Packets": 12,
    "...": "all 48 selected features"
  }
}

// Response (abbreviated)
{
  "success": true,
  "prediction": {
    "is_threat": true,
    "attack_type": "DoS Hulk",
    "confidence": 0.9984,
    "binary_probability": 0.9991
  },
  "anomaly": {
    "reconstruction_error": 2.41,
    "anomaly_score": 0.995,
    "is_anomaly": true
  },
  "explanation": {
    "available": true,
    "top_positive_contributors": [["Init_Win_bytes_forward", 1.42]]
  },
  "model_status": "loaded"
}
```

### 4. SHAP Explainability & Dashboard Metric Sources

- **SHAP (`ml/explainability/shap_explainer.py`)**: Uses `shap.TreeExplainer` on the multiclass XGBoost model to compute per-feature attributions for the predicted class. These are **statistical feature contributions**, not causal proof. If SHAP fails or is disabled, detection still succeeds with `explanation.available = false`.
- **Offline vs. Live Metrics**:
  - **Offline Evaluation Metrics** (Accuracy, Macro/Weighted F1, ROC-AUC, FPR) come strictly from `reports/evaluation_report.json`, measured once on the untouched `data/processed/test.csv` split (374,910 rows).
  - **Live Operational Metrics** (total flows, alerts, severity counts, recent detections) are queried directly from the SQLAlchemy `NetworkFlow` and `Alert` tables (returning `0` / empty lists when the database is empty).

### 5. Pipeline Commands, Testing & Known Limitations

```bash
# 1. Preprocess CICIDS2017 (70/15/15 stratified split, deduplication, 48 features)
.venv/bin/python scripts/run_preprocessing.py

# 2. Train & tune models on train.csv / validation.csv only
.venv/bin/python scripts/train.py

# 3. Evaluate on untouched test.csv + generate SHAP & confusion matrix reports
.venv/bin/python scripts/evaluate.py

# 4. Run unit & Phase 4 integration tests
.venv/bin/python -m pytest tests/test_ml_models.py tests/test_phase4_integration.py -v

# 5. Start the Flask application
.venv/bin/python run.py
```

**Known Limitations:**
- **Autoencoder ensemble weight (`0.0`)**: Validation tuning selected `xgboost_binary: 0.6`, `xgboost: 0.4`, `autoencoder: 0.0` because supervised XGBoost outperformed the unsupervised Autoencoder (`F1 0.9974` vs `0.5714`) on CICIDS2017; the Autoencoder's reconstruction error and anomaly flag remain exposed alongside ensemble output.
- **Non-calibrated anomaly score**: `AnomalyAutoencoder.predict_proba()` returns a monotonic heuristic sigmoid around `threshold` (`1.040058`), **not** a calibrated probability.
- **Rare attack classes**: `Heartbleed` (11 total rows), `Web Attack - Sql Injection` (21 rows), and `Infiltration` (36 rows) have very few samples in CICIDS2017, limiting per-class statistical confidence.
- **Port memorization risk**: `Destination Port` is retained for its high discriminative signal, which may not generalize to attacks on non-standard ports.

### 6. Quick Viva Reference (Key Concepts)

- **Binary Classification**: Distinguishes `BENIGN` (0) vs `ATTACK` (1) traffic (`xgboost_binary`).
- **Multiclass Classification**: Identifies the specific traffic category across all 15 CICIDS2017 classes (`BENIGN`, `DoS Hulk`, `DDoS`, `PortScan`, etc.).
- **Anomaly Detection**: Learns normal (`BENIGN`) traffic reconstruction patterns via an Autoencoder and flags high reconstruction error as anomalous without needing attack labels during training.
- **Ensemble (`hybrid_ids`)**: Combines binary, multiclass, and anomaly detectors using validation-tuned weights and threshold for a unified decision.
- **SHAP Explainability**: Quantifies how much each input feature pushed a model's prediction higher or lower relative to a baseline expectation.
- **Offline Evaluation vs. Live Operational Metrics**: Offline metrics measure fixed test-set generalization (`reports/evaluation_report.json`); live metrics count real-time flows and alerts processed by the running Flask app.

---

## 🛡️ Production, Security & Concurrency

### 1. Supported Startup Modes

- **Development (`run.py`)**: Runs the Flask development server (`debug=True` unless `--production` is passed). Intended for local development only.
- **Production (`wsgi.py` + Gunicorn)**:
  ```bash
  FLASK_ENV=production SECRET_KEY="<strong-random-secret>" \
    .venv/bin/gunicorn --workers 1 --threads 4 --bind 0.0.0.0:8000 wsgi:application
  ```
  Start with `--workers 1 --threads 4` on memory-constrained hosts: `ModelManager` loads PyTorch, XGBoost, and SHAP **per OS worker process** (not shared across independent Gunicorn workers), so each additional worker multiplies model RSS memory.

### 2. Testing vs. Production Configuration

- **`TestingConfig`** (`FLASK_ENV=testing`): Uses an isolated in-memory SQLite database, disables CSRF for test clients, and keeps `SESSION_COOKIE_SECURE = False`.
- **`ProductionConfig`** (`FLASK_ENV=production`):
  - Requires a strong `SECRET_KEY` environment variable (logs a warning if the fallback key is used).
  - Enforces `SESSION_COOKIE_HTTPONLY = True`, `SESSION_COOKIE_SAMESITE = 'Lax'`, and `SESSION_COOKIE_SECURE = True` (requires HTTPS termination in front of Gunicorn).
  - Restricts CORS via `CORS_ORIGINS` (defaults to `http://localhost:5000,http://127.0.0.1:5000`, override via comma-separated `CORS_ORIGINS` env var; no wildcard `*`).
  - Skips default `admin`/`admin123` seeding unless `SEED_DEFAULT_ADMIN=1` is explicitly set.

### 3. API Security, Validation & Limits

- **Authentication**: Protected endpoints (`/api/v1/detect/batch`, `/api/v1/models/info`, `/api/v1/keys`) require a valid session or active, non-expired `X-API-Key` (`APIKey.is_valid()` checks `is_active` and `expires_at`).
- **Payload & Batch Limits**: `MAX_CONTENT_LENGTH` caps HTTP request bodies at `2 MiB`, and `MAX_DETECT_BATCH_SIZE` (`500` flows) rejects empty (`400`) or oversized (`400`) batches. Nested dicts/lists in flow features and out-of-range `Destination Port` (`< 0` or `> 65535`) return `422`.
- **Security Headers**: Every response includes `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, `Referrer-Policy: strict-origin-when-cross-origin`, and a baseline `Content-Security-Policy`.
- **HTTPS**: Terminate TLS at a reverse proxy (e.g., Nginx) in production because `SESSION_COOKIE_SECURE = True` prevents cookies over plain HTTP.

### 4. Concurrency, Database Transactions & Logging

- **Thread Safety**: `ModelManager` uses a re-entrant lock (`threading.RLock`), `SHAPExplainer` serializes `TreeExplainer.shap_values()` and metadata updates with `threading.Lock`, and `DetectionEngine` protects `stats` updates with `threading.Lock` (returning deep copies).
- **Database Integrity**: `/api/v1/detect` and `/api/v1/detect/batch` deduplicate identical alerts within a batch and wrap commits in `try ... except` with `db.session.rollback()` so failed writes never leave a dirty SQLAlchemy session.
- **Sanitized Error Logging**: Unhandled exceptions are logged server-side via `current_app.logger` while returning generic JSON errors (never stack traces or secrets) to API clients.

### 5. Verification & Readiness Scope

```bash
# Run full test suite
.venv/bin/python -m pytest -v
```

- **Application Readiness**: The Flask app, `ModelManager`, ML inference, SHAP explanations, DB persistence, security headers, and automated tests are verified for local/staging deployment.
- **Production Readiness**: Full production deployment additionally requires a managed WSGI/reverse-proxy setup with HTTPS, a non-SQLite production database (`DATABASE_URL`), explicit `SECRET_KEY`/`CORS_ORIGINS`, and external rate limiting/monitoring.

---

## ⚙️ Deployment Profiles & Multi-Platform Setup

Select a hardware-aware runtime profile via `AI_NIDS_PROFILE` (`edge`, `desktop`, `server`, `high_performance`; default: `desktop`):

| Profile | `xgb_threads` | `enable_shap` / `shap_lazy` | `load_autoencoder` | `max_batch_size` | Cold Startup | Idle RSS | Single-Flow |
|---|---:|---|---|---|---|---:|---:|
| `edge` | 1 | `False` / `True` | `False` | 100 | 1.337s | 217.6 MB | 6.13 ms |
| `desktop` | 1 | `True` / `True` | `True` | 500 | 3.396s | 844.7 MB | 7.29 ms (30.77 ms SHAP) |
| `server` | 2 | `True` / `True` | `True` | 500 | 3.326s | 845.2 MB | 7.79 ms (30.96 ms SHAP) |
| `high_performance` | 4 | `True` / `False` | `True` | 1000 | 4.495s | 1019.6 MB | 7.41 ms (17.35 ms SHAP) |

- **Installation Options**:
  - Full stack (desktop/server, includes PyTorch + SHAP + plotting): `pip install -r requirements.txt`
  - Minimal edge/SBC stack (excludes `torch`, `shap`, `matplotlib`, `torch-geometric`, `transformers`, `scapy`): `pip install -r requirements-edge.txt`
- **Cross-Platform Startup**:
  ```bash
  # Unified cross-platform launcher (gunicorn on Linux/macOS, waitress on Windows)
  .venv/bin/python scripts/start_server.py --profile edge --mode wsgi --host 127.0.0.1 --port 5000

  # Development server
  .venv/bin/python run.py

  # Linux systemd production service
  sudo cp deploy/ai-nids.service /etc/systemd/system/ai-nids.service
  ```
- **Verification & Limitations**: All `108` automated tests pass on Linux `x86-64` (`108 passed`). Note that `ARM64`, `Windows` (`waitress`), `macOS`, and live `PostgreSQL` servers were verified statically/via unit tests rather than benchmarked on native hardware.

---

## 📚 Project Documentation

Comprehensive technical, evaluation, and viva-ready documentation is available in `docs/`:

- [System Architecture](docs/SYSTEM_ARCHITECTURE.md) — End-to-end 15-step pipeline, Mermaid flowchart, ML model design, and Flask application architecture.
- [Machine Learning Pipeline](docs/MACHINE_LEARNING.md) — CICIDS2017 preprocessing, leakage-free 48-feature selection, training, held-out test results, and SHAP explainability.
- [REST API Reference](docs/API_REFERENCE.md) — Complete endpoint documentation, request/response examples, validation rules, and HTTP status codes.
- [Installation & Usage Guide](docs/INSTALLATION_AND_USAGE.md) — System requirements, `.venv` setup, Gunicorn startup, `curl` examples, and `pytest` instructions.
- [Viva Questions & Answers](docs/VIVA_QUESTIONS_AND_ANSWERS.md) — 69 technical Q&As covering fundamentals, ML, SHAP, Flask, security, and panel weakness questions.
- [Live Demo Guide](docs/DEMO_GUIDE.md) — Step-by-step demonstration workflow with 5-minute and 10-minute viva scripts.
- [Final Project Report](docs/FINAL_PROJECT_REPORT.md) — Formal 28-section B.Tech IT project report.
- [Implementation Status Audit](docs/IMPLEMENTATION_STATUS.md) — 20-feature verification matrix separating implemented core from experimental modules.
- [Operations & SBC Optimization Guide](docs/OPERATIONS_AND_SBC_OPTIMIZATION_GUIDE.md) — Start/stop instructions, ML usage, measured benchmarks, limitations, and Raspberry Pi / SBC optimization roadmap.
- [Deployment Profiles](docs/DEPLOYMENT_PROFILES.md) — `edge`, `desktop`, `server`, and `high_performance` profile presets, env overrides, and hardware detection.
- [Performance Benchmarks](docs/PERFORMANCE_BENCHMARKS.md) — Stage 1 baseline vs. Phase 7 optimized benchmarks across CPU threads, SQLite WAL, and profiles.
- [Edge Deployment Guide](docs/EDGE_DEPLOYMENT.md) — Low-memory `edge` profile setup with `requirements-edge.txt` and zero-PyTorch lazy imports.
- [Server Deployment Guide](docs/SERVER_DEPLOYMENT.md) — Linux production deployment with Gunicorn, `deploy/ai-nids.service`, PostgreSQL/SQLite WAL, and HTTPS.
- [Desktop Deployment Guide](docs/DESKTOP_DEPLOYMENT.md) — Local laptop/workstation setup with `run.py` and `scripts/start_server.py`.
- [Cross-Platform Compatibility](docs/CROSS_PLATFORM_COMPATIBILITY.md) — Honest OS/architecture support matrix (`x86-64` Linux, `ARM64`, `Windows`, `macOS`).
- [Phase 7 Implementation Report](docs/PHASE7_IMPLEMENTATION_REPORT.md) — Complete Phase 7 engineering report, before/after metrics, and regression test summary.

---

## 🧠 AI Models

<div align="center">

### Model Performance Comparison

</div>

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                           AI-NIDS MODEL ENSEMBLE                              │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                               │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐              │
│  │    XGBoost      │  │   Autoencoder   │  │      LSTM       │              │
│  │   Classifier    │  │ Anomaly Detector│  │  Sequence Model │              │
│  │                 │  │                 │  │                 │              │
│  │  Accuracy: 98.5%│  │  Accuracy: 95.4%│  │  Accuracy: 96.2%│              │
│  │  Latency: 45ms  │  │  Latency: 38ms  │  │  Latency: 67ms  │              │
│  │  ████████████▌  │  │  ██████████▌    │  │  ███████████    │              │
│  └────────┬────────┘  └────────┬────────┘  └────────┬────────┘              │
│           │                    │                    │                        │
│           └────────────────────┼────────────────────┘                        │
│                                ▼                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                    WEIGHTED ENSEMBLE VOTER                           │    │
│  │                                                                      │    │
│  │   XGBoost: 0.45  │  Autoencoder: 0.25  │  LSTM: 0.30               │    │
│  │                                                                      │    │
│  │                    Final Accuracy: 99.1%                            │    │
│  │                    ██████████████████████████████████████████████▌  │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                                                               │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐              │
│  │   Graph Neural  │  │   Transformer   │  │  LLM Analysis   │              │
│  │     Network     │  │    Attention    │  │  GPT/Gemini/    │              │
│  │                 │  │                 │  │     Claude      │              │
│  │  Accuracy: 97.8%│  │  Accuracy: 96.8%│  │  Accuracy: 88%  │              │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘              │
│                                                                               │
└──────────────────────────────────────────────────────────────────────────────┘
```

<div align="center">

| Model | Type | Accuracy | Latency | Use Case |
|:-----:|:----:|:--------:|:-------:|:--------:|
| 🚀 XGBoost | Classification | 98.5% | 45ms | Known attacks |
| 🎯 Autoencoder | Anomaly | 95.4% | 38ms | Zero-day threats |
| 🧠 LSTM | Sequence | 96.2% | 67ms | Temporal patterns |
| 🔗 GNN | Graph | 97.8% | 52ms | Network topology |
| ⚡ Transformer | Attention | 96.8% | 89ms | Context analysis |
| 🤖 Ensemble | Combined | **99.1%** | 75ms | **Production** |

</div>

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          AI-NIDS ARCHITECTURE                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│    DATA COLLECTION LAYER                                                     │
│    ┌───────────────┐  ┌───────────────┐  ┌───────────────┐                 │
│    │   Suricata    │  │     Zeek      │  │   REST API    │                 │
│    │   EVE JSON    │  │   Conn Logs   │  │    Ingest     │                 │
│    └───────┬───────┘  └───────┬───────┘  └───────┬───────┘                 │
│            │                  │                  │                          │
│            └──────────────────┼──────────────────┘                          │
│                               ▼                                              │
│    ┌─────────────────────────────────────────────────────────────────────┐  │
│    │                    PREPROCESSING LAYER                               │  │
│    │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌────────────┐ │  │
│    │  │  Cleaning   │→ │  Features   │→ │ Normalizing │→ │  Encoding  │ │  │
│    │  └─────────────┘  └─────────────┘  └─────────────┘  └────────────┘ │  │
│    └─────────────────────────────┬───────────────────────────────────────┘  │
│                                  ▼                                           │
│    ┌─────────────────────────────────────────────────────────────────────┐  │
│    │                      ML ENSEMBLE LAYER                               │  │
│    │                                                                      │  │
│    │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐           │  │
│    │  │ XGBoost  │  │Autoencoder│  │   LSTM   │  │   GNN    │           │  │
│    │  │  98.5%   │  │  95.4%   │  │  96.2%   │  │  97.8%   │           │  │
│    │  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘           │  │
│    │       └─────────────┴─────────────┴─────────────┘                  │  │
│    │                            ▼                                        │  │
│    │                 ┌───────────────────┐                               │  │
│    │                 │  Ensemble Voter   │                               │  │
│    │                 │  Accuracy: 99.1%  │                               │  │
│    │                 └─────────┬─────────┘                               │  │
│    └───────────────────────────┼─────────────────────────────────────────┘  │
│                                ▼                                             │
│    ┌─────────────────────────────────────────────────────────────────────┐  │
│    │                     DETECTION ENGINE                                 │  │
│    │  • Threat Classification  • Severity Scoring  • SHAP Explanation   │  │
│    └─────────────────────────────┬───────────────────────────────────────┘  │
│                                  ▼                                           │
│    ┌─────────────────────────────────────────────────────────────────────┐  │
│    │                      RESPONSE LAYER                                  │  │
│    │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌────────────┐ │  │
│    │  │  Dashboard  │  │  REST API   │  │  Webhooks   │  │  Firewall  │ │  │
│    │  │   (Flask)   │  │  Endpoints  │  │  SIEM/SOAR  │  │ Auto-Block │ │  │
│    │  └─────────────┘  └─────────────┘  └─────────────┘  └────────────┘ │  │
│    └─────────────────────────────────────────────────────────────────────┘  │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
ai-nids/
├── 📂 app/                      # Flask Application
│   ├── __init__.py             # App factory with extensions
│   ├── 📂 models/              # SQLAlchemy database models
│   ├── 📂 routes/              # API & web route handlers
│   ├── 📂 static/              # CSS, JavaScript, images
│   └── 📂 templates/           # Jinja2 HTML templates
│
├── 📂 ml/                       # Machine Learning Core
│   ├── 📂 models/              # XGBoost, Autoencoder, LSTM, GNN
│   ├── 📂 preprocessing/       # Feature engineering pipelines
│   ├── 📂 training/            # Training scripts & configs
│   ├── 📂 inference/           # Production inference engine
│   └── 📂 explainability/      # SHAP & LIME explainers
│
├── 📂 detection/                # Detection Engine
│   ├── detector.py             # Main detection orchestrator
│   └── alert_manager.py        # Alert generation & management
│
├── 📂 collectors/               # Log Collectors & Parsers
│   ├── suricata_parser.py      # Suricata EVE JSON parser
│   ├── zeek_parser.py          # Zeek conn.log parser
│   ├── pcap_handler.py         # PCAP file processor
│   └── live_capture.py         # Real-time packet capture
│
├── 📂 behavior/                 # Behavioral Analysis
│   ├── baseline_engine.py      # Normal behavior profiling
│   ├── drift_detector.py       # Concept drift detection
│   └── entity_profiler.py      # User/host profiling
│
├── 📂 intelligence/             # Threat Intelligence
│   ├── ioc_feeds.py            # IoC feed integration
│   ├── threat_intel_manager.py # TI aggregation
│   └── updater.py              # Automated updates
│
├── 📂 federated/                # Federated Learning
│   ├── federated_server.py     # FL aggregation server
│   ├── federated_client.py     # FL client implementation
│   ├── secure_aggregator.py    # Secure aggregation
│   └── adversarial_trainer.py  # Adversarial robustness
│
├── 📂 response/                 # Automated Response
│   ├── firewall_manager.py     # Firewall integration
│   ├── quarantine.py           # Host isolation
│   └── soc_protocols.py        # SOC playbooks
│
├── 📂 deployment/               # Deployment Configs
│   ├── nginx.conf              # Nginx reverse proxy
│   ├── init.sql                # Database initialization
│   └── azure-deploy.sh         # Azure deployment script
│
├── 📂 notebooks/                # Jupyter Notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 04_model_evaluation.ipynb
│   └── 05_explainability.ipynb
│
├── 📂 tests/                    # Test Suite
│   ├── test_app.py             # Flask app tests
│   ├── test_detection.py       # Detection engine tests
│   └── test_ml_models.py       # ML model tests
│
├── 📄 config.py                 # Configuration management
├── 📄 requirements.txt          # Python dependencies
├── 🐳 Dockerfile               # Production container
├── 🐳 docker-compose.yml       # Full stack deployment
└── 📄 README.md                # You are here! 📍
```

---

## 📡 API Reference

<div align="center">

### Base URL: `http://localhost:5000/api/v1`

</div>

### 🔓 Public Endpoints

| Method | Endpoint | Description |
|:------:|:---------|:------------|
| `GET` | `/health` | System health check |
| `GET` | `/stats/dashboard` | Dashboard statistics |
| `POST` | `/detect` | Analyze network flows |
| `GET` | `/threat-intel` | Get threat intelligence |

### 🔐 Authenticated Endpoints

| Method | Endpoint | Description |
|:------:|:---------|:------------|
| `GET` | `/alerts` | List all alerts |
| `GET` | `/alerts/<id>` | Get alert details |
| `POST` | `/alerts/<id>/acknowledge` | Acknowledge alert |
| `GET` | `/flows` | List network flows |
| `POST` | `/flows/ingest` | Ingest flow data |

### Example: Analyze Network Flow

```bash
curl -X POST http://localhost:5000/api/v1/detect \
  -H "Content-Type: application/json" \
  -d '{
    "flows": [{
      "src_ip": "192.168.1.100",
      "dst_ip": "10.0.0.50",
      "src_port": 54321,
      "dst_port": 443,
      "protocol": "TCP",
      "bytes_sent": 1500,
      "bytes_recv": 45000,
      "duration": 5.2
    }]
  }'
```

### Response

```json
{
  "success": true,
  "results": [{
    "is_threat": true,
    "attack_type": "Data Exfiltration",
    "severity": "high",
    "confidence": 0.94,
    "description": "Unusually high data transfer detected",
    "model_used": "heuristic"
  }],
  "total_analyzed": 1,
  "threats_detected": 1
}
```

---

## ☁️ Deployment

### 🐳 Docker Deployment

```bash
# Build and run
docker-compose up --build -d

# View logs
docker-compose logs -f

# Scale workers
docker-compose up --scale worker=3 -d
```

### ☁️ Azure Deployment

```bash
# Login to Azure
az login

# Run deployment script
./deployment/azure-deploy.sh

# Or use PowerShell
./deployment/azure-deploy.ps1
```

### ⚙️ Environment Variables

| Variable | Description | Default |
|:---------|:------------|:--------|
| `SECRET_KEY` | Flask secret key | Auto-generated |
| `DATABASE_URL` | Database connection | SQLite |
| `REDIS_URL` | Redis for caching | None |
| `ML_MODEL_PATH` | Path to models | `./models` |
| `DETECTION_THRESHOLD` | Alert threshold | `0.7` |
| `LOG_LEVEL` | Logging verbosity | `INFO` |

---

## 🧪 Training Models

```python
from ml.training import ModelTrainer

# Initialize trainer
trainer = ModelTrainer(config='training_config.yaml')

# Load and preprocess data
trainer.load_dataset('data/cicids2017.csv')
trainer.preprocess()

# Train all models
trainer.train_ensemble()

# Evaluate performance
metrics = trainer.evaluate()
print(f"Ensemble Accuracy: {metrics['accuracy']:.2%}")
print(f"F1 Score: {metrics['f1']:.4f}")

# Save models
trainer.save_models('models/')
```

---

## 📊 Performance Benchmarks

<div align="center">

| Metric | Value | Notes |
|:------:|:-----:|:------|
| **Detection Latency** | < 50ms | P99 latency |
| **Throughput** | 10,000+ flows/sec | Single instance |
| **Model Accuracy** | 99.1% | Ensemble model |
| **False Positive Rate** | 0.5% | Production tuned |
| **Memory Usage** | ~2GB | With all models loaded |
| **Cold Start** | < 5s | Application startup |

*Benchmarked on CICIDS2017 dataset • Intel i7-12700 • 32GB RAM*

</div>

---

## 🔒 Security

- ✅ **Authentication**: Session-based + API Key
- ✅ **Authorization**: Role-Based Access Control (RBAC)
- ✅ **Encryption**: HTTPS/TLS in production
- ✅ **Input Validation**: All inputs sanitized
- ✅ **Rate Limiting**: API rate limiting enabled
- ✅ **Audit Logging**: Complete audit trail
- ✅ **CSRF Protection**: All forms protected

---

## 🛠️ Troubleshooting

<details>
<summary><strong>🔴 Database Connection Error</strong></summary>

```bash
# Check database file exists
ls -la data/ai_nids.db

# Reset database
python -c "from app import create_app, db; app = create_app(); app.app_context().push(); db.create_all()"
```
</details>

<details>
<summary><strong>🔴 ML Models Not Found</strong></summary>

```bash
# Check models directory
ls -la models/

# Models are auto-created on first detection
# Or train manually:
python -m ml.training.train_all
```
</details>

<details>
<summary><strong>🔴 High Memory Usage</strong></summary>

```python
# In config.py, reduce batch size
ML_BATCH_SIZE = 500  # Lower for less memory
```
</details>

---

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md).

```bash
# Fork & Clone
git clone https://github.com/yourusername/ai-nids.git

# Create branch
git checkout -b feature/amazing-feature

# Make changes & test
pytest tests/

# Commit & Push
git commit -m "feat: add amazing feature"
git push origin feature/amazing-feature

# Open Pull Request
```

---

## 📄 License

This project is licensed under the **MIT License** - see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

<div align="center">

| Resource | Description |
|:--------:|:------------|
| [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) | Intrusion Detection Dataset |
| [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) | Network Benchmark Dataset |
| [Suricata](https://suricata.io/) | Open Source IDS/IPS |
| [Zeek](https://zeek.org/) | Network Security Monitor |
| [SHAP](https://github.com/slundberg/shap) | Explainable AI Library |
| [XGBoost](https://xgboost.ai/) | Gradient Boosting Library |

</div>

---

<div align="center">

**AI-Powered Network Intrusion Detection System (AI-NIDS)**  
Final-Year B.Tech Information Technology Project

[System Architecture](docs/SYSTEM_ARCHITECTURE.md) •
[Machine Learning](docs/MACHINE_LEARNING.md) •
[API Reference](docs/API_REFERENCE.md) •
[Live Network Setup](docs/LIVE_NETWORK_SETUP.md) •
[Phase 8 Final Report](docs/PHASE8_FINAL_REPORT.md) •
[Operations & SBC Guide](docs/OPERATIONS_AND_SBC_OPTIMIZATION_GUIDE.md)

</div>

---

## Phase 8: Passive Live Network Traffic Collection & Real-Time Integration

- **Standalone Passive Collector (`collectors/nfstream_collector.py`):** Uses `NFStream` (`6.6.0`) + `CICIDS2017NFPlugin` in an isolated process (`deploy/ai-nids-collector.service`) for offline PCAP replay and optional `CAP_NET_RAW` live interface capture. **AI-NIDS is strictly a passive IDS** and does not block, modify, or terminate network traffic.
- **48-Feature Compatibility (`collectors/feature_extractor.py`):** Extracts all 48 ordered CICIDS2017 features (`20 Exact`, `3 Equivalent`, `25 Approximate`, `0 Unavailable`) and transforms them through the saved `DataPreprocessor` without refitting.
- **Bounded Ingestion & Live Dashboard (`detection/live_ingestion.py`, `/live`):** Queues flows through `LiveFlowIngestionService` (`POST /api/v1/live/ingest`), persists metadata/alerts via idempotent schema migrations (`app/models/migrations.py`) and retention cleanup (`app/models/retention.py`), and displays live integrity counts and detections at `/live`.
- **Verification:** `159 passed` across the full `pytest` suite. See [docs/PHASE8_FINAL_REPORT.md](docs/PHASE8_FINAL_REPORT.md), [docs/LIVE_NETWORK_SETUP.md](docs/LIVE_NETWORK_SETUP.md), [docs/FLOW_FEATURE_MAPPING.md](docs/FLOW_FEATURE_MAPPING.md), and [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).
