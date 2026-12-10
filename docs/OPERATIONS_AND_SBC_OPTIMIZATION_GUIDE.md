# AI-NIDS Operations, Benchmarks & Raspberry Pi / SBC Optimization Guide

This guide explains how to use the ML pipeline, start and stop the Flask/Gunicorn application, what features and limitations exist today, the **measured performance benchmarks**, and the exact architectural optimizations required to run the system efficiently on a Single-Board Computer (SBC) such as a **Raspberry Pi 4 / Pi 5**.

---

## 1. How to Start and Stop (End) the Application

All commands assume you are in the repository root and using the configured virtual environment (`.venv/`).

### A. Development Mode (`run.py`)
- **Start:**
  ```bash
  .venv/bin/python run.py
  ```
  *(Runs Flask's development server on `http://127.0.0.1:5000` with `DevelopmentConfig`.)*
- **Stop (End):**
  Press **`Ctrl + C`** in the terminal where `run.py` is running.

### B. Production WSGI Mode (`gunicorn` + `wsgi:application`)
- **Start (foreground):**
  ```bash
  FLASK_ENV=production SECRET_KEY="replace-with-strong-random-key" \
    .venv/bin/gunicorn --workers 1 --threads 4 --bind 0.0.0.0:5000 wsgi:application
  ```
- **Start (background with PID file):**
  ```bash
  FLASK_ENV=production SECRET_KEY="replace-with-strong-random-key" \
    .venv/bin/gunicorn --workers 1 --threads 4 --bind 0.0.0.0:5000 \
    --pid /tmp/ainids_gunicorn.pid --daemon wsgi:application
  ```
- **Stop (End) cleanly:**
  - Foreground: press **`Ctrl + C`** (sends `SIGINT`/`SIGTERM` for graceful worker shutdown).
  - Background:
    ```bash
    kill -TERM $(cat /tmp/ainids_gunicorn.pid)
    ```

### C. Verify Application & Model Readiness
```bash
# 1. Process health & real uptime
curl -s http://127.0.0.1:5000/api/v1/health

# 2. ML ModelManager readiness (expects "ready": true)
curl -s http://127.0.0.1:5000/api/v1/status
```

---

## 2. How to Use the ML System

### A. Offline ML Pipeline (Data → Features → Training → Evaluation)
All trained artifacts are already saved in `models/`. To reproduce the full pipeline from `MachineLearningCVE/`:
```bash
# 1. Validate raw CICIDS2017 CSVs
.venv/bin/python scripts/download_or_prepare_data.py

# 2. Analyze dataset quality & class distributions
.venv/bin/python scripts/analyze_dataset.py

# 3. Clean, deduplicate, split (70/15/15), and select 48 features (train-only)
.venv/bin/python scripts/run_preprocessing.py

# 4. Train & validation-tune Binary XGBoost, Multiclass XGBoost, Autoencoder, Ensemble
.venv/bin/python scripts/train.py

# 5. Evaluate on untouched test.csv & generate confusion matrices + SHAP plots
.venv/bin/python scripts/evaluate.py
```

### B. Real-Time Inference via REST API
Incoming flows must provide the **48 selected numerical features** defined in `models/feature_config.json` (ordered automatically by `DetectionEngine` / `DataPreprocessor`, with `NaN`/`Inf` and nested objects rejected with HTTP `422`).

1. **Extract a real flow from `data/processed/test.csv` and send to `POST /api/v1/detect`:**
   ```bash
   .venv/bin/python -c "
   import pandas as pd, requests
   df = pd.read_csv('data/processed/test.csv')
   flow = df[df['Label'] == 'DDoS'].iloc[0].drop('Label').to_dict()
   resp = requests.post('http://127.0.0.1:5000/api/v1/detect', json={'flow': flow}, timeout=10)
   print(resp.status_code, resp.json())
   "
   ```
2. **Batch detection (`POST /api/v1/detect/batch`, max 500 flows, requires `X-API-Key` header):**
   ```bash
   curl -X POST http://127.0.0.1:5000/api/v1/detect/batch \
     -H "Content-Type: application/json" \
     -H "X-API-Key: <your-active-api-key>" \
     -d '{"flows": [ ... ]}'
   ```

### C. Using the ML Pipeline Directly in Python
```python
from ml.inference.model_manager import ModelManager
from detection.detector import DetectionEngine

manager = ModelManager.get_instance(model_dir="models")
engine = DetectionEngine.from_model_manager(manager)

result = engine.analyze_flow(flow_dict)  # Returns prediction, anomaly, explanation, severity
```

---

## 3. All Present Features

### A. Implemented & Tested Core Features
- **CICIDS2017 Preprocessing Pipeline (`ml/preprocessing/preprocessor.py`, `scripts/run_preprocessing.py`):**
  - Cleans whitespace headers, drops duplicate `Fwd Header Length`, normalizes 15 attack labels, replaces `±inf`, removes `331,200` exact duplicates + `38` post-projection collisions, and performs train-only `78 → 70 → 48` feature selection + `StandardScaler` & median imputation.
- **ML & Anomaly Detection Models (`ml/models/`):**
  - **Binary XGBoost (`xgboost_binary_model.pkl`):** `BENIGN` vs `ATTACK` classifier.
  - **Multiclass XGBoost (`xgboost_model.pkl`):** 15-class classifier (`BENIGN` + 14 CICIDS2017 attack types).
  - **Benign-Only Autoencoder (`autoencoder_model.pt`):** Unsupervised PyTorch reconstruction-error anomaly detector (`threshold=1.040058`).
  - **Hybrid Ensemble (`ensemble_config.json`):** Validation-tuned `hybrid_ids` decision logic (`weights: xgboost_binary=0.6, xgboost=0.4, autoencoder=0.0`, `threshold=0.7`).
- **Explainable AI (`ml/explainability/shap_explainer.py`):**
  - Thread-safe (`threading.Lock`) SHAP `TreeExplainer` providing per-prediction top positive/negative feature contributions (`class_idx`-aware for multiclass) and global test-set plots.
- **Flask Web App, API & Database (`app/`):**
  - Load-once `ModelManager` (`app/__init__.py`), `DetectionEngine` (`detection/detector.py`), and `ModelPredictor` (`ml/inference/predictor.py`) with fail-closed `503` when models are unavailable.
  - REST endpoints: `/api/v1/health` (real uptime), `/api/v1/status` (component readiness), `/api/v1/detect`, `/api/v1/detect/batch`, `/api/v1/models/info` (authenticated).
  - SQLAlchemy ORM persistence (`NetworkFlow`, `Alert`, `User`, `APIKey`) with transaction rollback and within-batch alert deduplication.
  - Dashboard (`/dashboard`, `/showcase`, `/ai-models`, `/alerts/`, `/analytics/`) separating offline `reports/evaluation_report.json` metrics from live DB counts.
- **Security & Validation:** Restricted `CORS_ORIGINS`, security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `CSP`), `HttpOnly`/`SameSite` cookies, `APIKey.is_valid()` expiry enforcement, `2 MiB` payload limit, `500`-flow batch cap, `422` validation on `NaN`/`Inf`/nested objects/port bounds.
- **Automated Testing:** **76 passing tests** (`pytest -q --tb=short`: `76 passed, 0 failed, 0 skipped`).

### B. Experimental / Unintegrated Modules (Not Part of Evaluated Pipeline)
- `ml/models/lstm_detector.py`, `ml/models/gnn_detector.py`, `ml/models/temporal_windows.py`, `ml/models/adaptive_ensemble.py`, `ml/ai_model_selector.py`, `federated/`, `intelligence/`, `behavior/`, `response/`, `collectors/`, and cloud LLM placeholders (`chatgpt`, `gemini`, `claude`) in `app/routes/ai_models.py`.

---

## 4. Current Performance Benchmarks (Measured)

### A. Offline ML Evaluation (`data/processed/test.csv`: 374,910 rows, 48 features, 15 classes)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|
| **Binary XGBoost** | 0.9991 | 0.9967 | 0.9981 | 0.9974 | 1.0000 | 0.0007 |
| **Multiclass XGBoost (15 classes)** | 0.9986 | 0.8591 (macro) | 0.8984 (macro) | 0.8760 (macro) / 0.9986 (weighted) | — | Per-class OvR |
| **Autoencoder (Unsupervised)** | 0.8730 | 0.6720 | 0.4969 | 0.5714 | 0.8227 | 0.0498 |
| **Hybrid Ensemble (`hybrid_ids`)** | 0.9991 | 0.9968 | 0.9979 | 0.9974 | 1.0000 | 0.0007 |

- **Weakest Multiclass Categories:** `Web Attack - Sql Injection` (`F1=0.3333`, support=`3`), `Web Attack - XSS` (`F1=0.3834`, support=`97`), `Web Attack - Brute Force` (`F1=0.7500`, support=`221`), `Bot` (`F1=0.7978`, support=`293`).

### B. Live Gunicorn HTTP & Memory Benchmark (`gunicorn 21.2.0 --workers 1 --threads 4`, `POST /api/v1/detect` with SHAP enabled)
- **Measured Process Memory (RSS):** Master `25.1 MB` + Worker `1,024.4 MB` ≈ **`1.02 GB` total**.
- **Latency & Throughput (`N=20` requests per concurrency level, real `Bot` row, `FLASK_ENV=testing`):**

| Concurrency | OK | Fail | Avg Latency (ms) | Median p50 (ms) | p95 (ms) | Throughput (req/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20 | 0 | 24.90 | 23.55 | 28.91 | 40.01 |
| 5 | 19 | 1* | 101.17 | 94.46 | 141.12 | 43.49 |
| 10 | 19 | 1* | 176.62 | 176.12 | 256.28 | 44.65 |
| 20 | 19 | 1* | 252.99 | 240.99 | 420.87 | 42.70 |

*\*`1/20` failures at concurrency ≥ 5 occurred because `FLASK_ENV=testing` uses `sqlite:///:memory:` across 4 threads.*

---

## 5. Current Limitations
1. **High Memory Footprint (~1.02 GB per Worker):** Importing full `torch`, `shap`, and `matplotlib` alongside loaded models consumes ~1 GB RAM per Gunicorn worker, which limits multi-worker scaling on 2–4 GB SBCs.
2. **SHAP Lock Serialization:** `SHAPExplainer` uses a `threading.Lock` on every `/detect` request, capping single-worker throughput at **~40–45 req/s**.
3. **Autoencoder Contribution:** Validation tuning assigned `autoencoder` weight `0.0`, so the ensemble matches Binary XGBoost rather than outperforming it; reconstruction error is an uncalibrated anomaly score, not a probability.
4. **Rare Attack Classes & Dataset Generalization:** Low-support CICIDS2017 classes (`Web Attack - XSS`, `Sql Injection`) have weaker F1, and `Destination Port` carries port-memorization risk on non-standard ports.
5. **No Live Packet Capture or Inline Blocking:** The evaluated system performs API/flow-level detection only; `collectors/` and `response/` are experimental and unintegrated.
6. **SQLite Multi-Thread Contention:** Production deployments with concurrent writes must use file-backed SQLite (with WAL mode) or PostgreSQL instead of `:memory:` SQLite.

---

## 6. How to Optimize This System for an SBC (e.g., Raspberry Pi 4 / Pi 5)

*(Note: The items below are **recommended architectural enhancements** for edge/SBC deployment, not currently implemented.)*

1. **Replace PyTorch + Full Runtime with ONNX Runtime / Treelite (`-75%` to `-85%` RAM):**
   - Export `autoencoder_model.pt` to **ONNX** (`onnxruntime`, ~30 MB) or omit loading it when `ensemble` weight is `0.0`.
   - Convert `xgboost_model.pkl` and `xgboost_binary_model.pkl` to **Treelite** or **ONNX** (`onnxmltools`) so inference runs in pure C++/ARM64 NEON without loading `torch`, `scipy`, or `matplotlib` (~1.02 GB → **~150–250 MB RSS**).
2. **Make SHAP On-Demand (`?explain=false` by default) or Asynchronous:**
   - Skip `SHAPExplainer` on `BENIGN` / routine traffic and compute SHAP **only when `explain=true` is requested** or asynchronously for `critical`/`high` alerts. This removes the `threading.Lock` bottleneck on the hot path and can multiply throughput several-fold on Raspberry Pi CPUs.
3. **Use Batching (`/api/v1/detect/batch`) Instead of Single-Flow HTTP Calls:**
   - Have a lightweight edge flow-exporter (e.g., C `libpcap` / `nfstream` / eBPF) buffer 50–200 flows and call `/api/v1/detect/batch` once, amortizing HTTP parsing, feature validation, and SQLite transaction overhead.
4. **Strip Training & Plotting Dependencies (`requirements-edge.txt`):**
   - On the Raspberry Pi, install only `flask`, `gunicorn`, `numpy`, `scikit-learn` (or `onnxruntime`), `xgboost` (or `treelite`), and `sqlalchemy`—excluding `torch`, `matplotlib`, `seaborn`, `plotly`, `pandas` (use pure `numpy` arrays in `DetectionEngine`), and `pytest`.
5. **SQLite WAL Mode & Bounded Retention:**
   - Enable `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;` for concurrent reads/writes on SD/NVMe storage, and run periodic pruning of old `NetworkFlow` rows to prevent SD card wear and disk exhaustion.
6. **Model Compression for ARM64 CPU:**
   - Tune a compact XGBoost configuration (`max_depth=6`, fewer trees) or quantized ONNX models, and pin `--workers 1 --threads 4` (matching the 4 Cortex-A72/A76 cores on Raspberry Pi 4/5) with `OMP_NUM_THREADS=1` per thread to avoid CPU thrashing.
