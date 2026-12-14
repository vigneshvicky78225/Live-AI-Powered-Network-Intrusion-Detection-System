# AI-NIDS Installation and Usage Guide

This guide covers environment setup, model verification, running the Flask application and Gunicorn WSGI server, testing the REST API, running `pytest`, and reproducing the CICIDS2017 preprocessing, training, and evaluation pipeline.

---

## 1. System Requirements

- **Operating System:** Linux (verified on Fedora/Linux), macOS, or Windows via WSL2.
- **Memory (RAM):**
  - **Application / Inference:** ~1.02 GB RSS per Gunicorn worker process (`ModelManager` loads XGBoost binary/multiclass models, PyTorch Autoencoder, `DataPreprocessor`, and SHAP `TreeExplainer` into memory). Minimum 2 GB RAM recommended for running the server; 4+ GB recommended when using multiple threads or running tests.
  - **Preprocessing & Training:** 8+ GB RAM recommended for loading and deduplicating the full 2.83M-row CICIDS2017 dataset.
- **Disk Space:**
  - **Raw CICIDS2017 CSVs (`MachineLearningCVE/`):** ~844 MB (884,645,759 bytes across 8 CSV files).
  - **Processed Splits (`data/processed/`):** ~673 MB (`train.csv` 471 MB, `validation.csv` 101 MB, `test.csv` 101 MB).
  - **Trained Model Artifacts (`models/`):** ~5.3 MB.
  - **Python Virtual Environment (`.venv/`):** ~3–4 GB (including PyTorch, XGBoost, SHAP, Scikit-learn, Pandas).

---

## 2. Supported Python Version

- **Verified Runtime:** Python **3.12.16** (inside `.venv`).
- **Project Requirement:** Python **3.11+** (as specified in `requirements.txt`).
- Verify your Python binary:
  ```bash
  python3.12 --version
  ```

---

## 3. Repository Setup

Clone or navigate into the project root directory:

```bash
cd /path/to/AI-Powered-Network-Intrusion-Detection-System-main
```

All commands in this guide assume your working directory is the repository root.

---

## 4. Virtual Environment Creation

Create and activate an isolated virtual environment at `.venv`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

All subsequent commands can also be invoked directly via `.venv/bin/python` without activating the shell.

---

## 5. Dependency Installation

Upgrade `pip` and install project dependencies:

```bash
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install pytest gunicorn
```

Key verified package versions in `.venv`:
- **Web & WSGI:** `Flask==3.0.0`, `Flask-SQLAlchemy==3.1.1`, `Flask-Login==0.6.3`, `Flask-WTF==1.2.1`, `Flask-Cors==4.0.0`, `SQLAlchemy==2.1.10`, `gunicorn==21.2.0`
- **ML & Explainability:** `numpy==1.26.4`, `pandas==2.3.3`, `scikit-learn==1.9.1`, `scipy==1.17.1`, `xgboost==2.1.4`, `torch==2.15.0`, `shap==0.49.1`, `matplotlib==3.11.2`, `joblib==1.6.0`
- **Testing:** `pytest==9.2.0`

---

## 6. Environment Variable Configuration

Configure runtime settings via environment variables (do **not** commit real secrets to source control):

| Variable | Purpose | Default / Example |
|---|---|---|
| `FLASK_ENV` | Active config profile (`development`, `testing`, `production`) | `development` |
| `SECRET_KEY` | Flask session/CSRF signing key (required in production) | Set a strong random hex string in production |
| `DATABASE_URL` | SQLAlchemy database URI | `sqlite:///data/nids.db` |
| `CORS_ORIGINS` | Comma-separated allowed origins for `/api/*` | `http://localhost:5000,http://127.0.0.1:5000` |
| `SEED_DEFAULT_ADMIN` | Set to `1` to seed default admin in `production` (auto-seeded only in non-production by default) | `0` |

Example `.env` / shell export for local production testing:

```bash
export FLASK_ENV=production
export SECRET_KEY="<your-strong-random-secret>"
export CORS_ORIGINS="http://localhost:5000,http://127.0.0.1:5000"
```

---

## 7. Database Setup

By default, `DevelopmentConfig` and `ProductionConfig` use SQLite at `data/nids.db` (created automatically on `create_app()`), while `TestingConfig` uses `sqlite:///:memory:`.

To initialize tables explicitly via Flask CLI:

```bash
.venv/bin/flask --app run init-db
```

> **Multi-Worker Concurrency Note:** SQLite is suitable for single-process development and single-worker threaded evaluation (`--workers 1 --threads 4`). For multi-worker production deployments, configure `DATABASE_URL` to use **PostgreSQL** so concurrent writes to `network_flows` and `alerts` do not contend on SQLite file locks.

---

## 8. Model Artifact Requirements

The runtime inference engine (`ModelManager` in `ml/inference/model_manager.py`) expects the following 9 files in `models/`:

1. `models/feature_config.json` (48 ordered features + 15 `label_classes`)
2. `models/preprocessor.pkl` (train-fitted `DataPreprocessor`)
3. `models/xgboost_model.pkl` (15-class XGBoost classifier)
4. `models/xgboost_binary_model.pkl` (binary `BENIGN` vs `ATTACK` XGBoost classifier)
5. `models/autoencoder_model.pt` (PyTorch Autoencoder weights)
6. `models/autoencoder_config.json` (Autoencoder architecture & metadata)
7. `models/autoencoder_threshold.json` (validation-tuned anomaly threshold)
8. `models/ensemble_config.json` (`hybrid_ids` weights & threshold)
9. `models/training_report.json` (training metadata & validation metrics)

Verify all models load cleanly without starting the web server:

```bash
.venv/bin/python -c "from ml.inference.model_manager import ModelManager; m = ModelManager(); m.initialize(); print(m.get_status())"
```

Confirm `"ready": true` and all core components show `"status": "available"`.

---

## 9. Application Startup (Development)

Start the Flask development server via `run.py`:

```bash
.venv/bin/python run.py
```

Options:
- `--host 127.0.0.1` (default)
- `--port 5000` (default)
- `--debug` (enabled by default unless `--production` is passed)

---

## 10. Gunicorn Startup (Production / WSGI)

Start the WSGI application via `wsgi:application` using **1 worker and 4 threads** (recommended to keep memory at ~1.02 GB RSS, since each Gunicorn worker loads its own `ModelManager` copy):

```bash
.venv/bin/gunicorn --workers 1 --threads 4 --bind 0.0.0.0:5000 wsgi:application
```

Note: In `ProductionConfig`, `SESSION_COOKIE_SECURE = True` is enabled, so serve behind an HTTPS reverse proxy (e.g., Nginx) in real deployments.

---

## 11. Dashboard Access

Once the server is running on `http://127.0.0.1:5000`:

- `/` — Landing page
- `/auth/login` and `/auth/register` — Authentication pages (in non-production, default dev user `admin` / `admin123` is created on first run)
- `/dashboard` — Main SOC dashboard (requires login)
- `/showcase` — System overview & offline evaluation metrics
- `/ai-models` — Model inventory, live readiness, and offline evaluation metrics
- `/alerts/` — Alert management & triage (requires login)
- `/analytics/` — Traffic & threat analytics charts (requires login)

---

## 12. API Testing with `curl`

### Health Check
```bash
curl -s http://127.0.0.1:5000/api/v1/health | python3 -m json.tool
```

### System & Model Readiness Status
```bash
curl -s http://127.0.0.1:5000/api/v1/status | python3 -m json.tool
```

### Real-Time Flow Detection (`POST /api/v1/detect`)
Submit a flow object containing the 48 required CICIDS2017 features (example extracts one row from `data/processed/test.csv` without modifying it):

```bash
PAYLOAD=$(.venv/bin/python -c "
import json, pandas as pd
row = pd.read_csv('data/processed/test.csv', nrows=1).drop(columns=['Label']).iloc[0].to_dict()
print(json.dumps({'flow': row}))
")

curl -s -X POST http://127.0.0.1:5000/api/v1/detect \
  -H "Content-Type: application/json" \
  -d "$PAYLOAD" | python3 -m json.tool
```

For batch detection with API key authentication, use `POST /api/v1/detect/batch` with header `X-API-Key: <your-api-key>` and `{"flows": [...]}` (up to `MAX_DETECT_BATCH_SIZE=500` flows per request, `MAX_CONTENT_LENGTH=2 MiB`).

---

## 13. Running Tests

Run the full `pytest` suite (unit, integration, security, and concurrency tests):

```bash
.venv/bin/python -m pytest -v
```

Run individual suites:
```bash
.venv/bin/python -m pytest tests/test_app.py -v
.venv/bin/python -m pytest tests/test_ml_models.py -v
.venv/bin/python -m pytest tests/test_phase4_integration.py -v
.venv/bin/python -m pytest tests/test_phase5_security_concurrency.py -v
```

---

## 14. Troubleshooting & CICIDS2017 Pipeline Reproduction

### Manual CICIDS2017 Download
If `MachineLearningCVE/` is not present:
1. Download `MachineLearningCVE.zip` from the Canadian Institute for Cybersecurity (UNB):  
   `https://www.unb.ca/cic/datasets/ids-2017.html`
2. Extract all 8 `*.pcap_ISCX.csv` files into `MachineLearningCVE/` (or `data/raw/`).

### Reproducing Preprocessing, Training, and Evaluation
```bash
# 1. Verify raw CSVs and schemas
.venv/bin/python scripts/download_or_prepare_data.py

# 2. Generate dataset profile reports (reports/dataset_analysis.json, .txt)
.venv/bin/python scripts/analyze_dataset.py

# 3. Clean, deduplicate, split (70/15/15), and select 48 features (train-only)
.venv/bin/python scripts/run_preprocessing.py

# 4. Train and tune all models on train.csv + validation.csv
.venv/bin/python scripts/train.py

# 5. Evaluate on held-out test.csv and generate SHAP & confusion matrix plots
.venv/bin/python scripts/evaluate.py
```

### Common Issues
- **`503 Service Unavailable` on `/api/v1/detect`:** One or more required artifacts in `models/` are missing. Check `/api/v1/status` to see which component is `unavailable` and run `scripts/train.py` (after `scripts/run_preprocessing.py`).
- **`422 Unprocessable Entity` on `/api/v1/detect`:** Incoming flow is missing one or more of the 48 required features, or contains `NaN`, `Infinity`, nested dicts/lists, or an out-of-range `Destination Port` (`< 0` or `> 65535`).
- **`400 Bad Request` on `/api/v1/detect/batch`:** Payload is empty or exceeds `MAX_DETECT_BATCH_SIZE` (500 flows).
- **Matplotlib `/home/.../.config/matplotlib` read-only warning:** Harmless; Matplotlib falls back to a temporary directory. Set `MPLCONFIGDIR=/tmp/matplotlib` to silence it.

---

## Live Network Collection & Maintenance Commands (Phase 8)

- **PCAP Replay to Live Ingestion API:**
  ```bash
  .venv/bin/python scripts/run_live_collector.py --mode pcap --pcap capture.pcap --api-url http://127.0.0.1:5000/api/v1/live/ingest --api-key "<KEY>"
  ```
- **Live Interface Capture (requires `CAP_NET_RAW`):** See [docs/LIVE_NETWORK_SETUP.md](LIVE_NETWORK_SETUP.md) and `deploy/ai-nids-collector.service`.
- **Apply Idempotent Schema Migrations:** `.venv/bin/flask --app wsgi:application db-migrate`
- **Run Retention Cleanup:** `.venv/bin/flask --app wsgi:application cleanup-retention --days 30 --alert-days 30`
- **Troubleshooting:** See [docs/TROUBLESHOOTING.md](TROUBLESHOOTING.md).
