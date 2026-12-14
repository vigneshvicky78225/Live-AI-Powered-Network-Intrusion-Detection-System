# AI-NIDS Desktop & Laptop Deployment Guide

This guide covers running AI-NIDS on developer workstations, laptops, and local demonstration machines using the default **`desktop`** profile.

---

## 1. `desktop` Profile Defaults

When `AI_NIDS_PROFILE` is unset (or set to `desktop`), `ml/inference/profiles.py` applies:

| Parameter | Value | Purpose |
|---|---|---|
| `xgb_threads` | `1` | Bounds XGBoost OpenMP threads to avoid single-flow CPU thrashing |
| `torch_threads` | `2` | Bounds PyTorch Autoencoder CPU threads |
| `enable_shap` | `True` | Enables SHAP `TreeExplainer` feature attributions |
| `shap_lazy` | `True` | Defers SHAP fitting until the first explanation request (`lazy_pending` -> `available`) |
| `load_autoencoder` | `True` | Loads PyTorch Autoencoder (`models/autoencoder_model.pt`) |
| `max_batch_size` | `500` | Maximum flows accepted per `/api/v1/detect` or `/api/v1/detect/batch` request |
| `workers` / `threads` | `1` / `4` | Single-worker, 4-thread WSGI server configuration |
| `sqlite_wal` | `True` | Enables SQLite WAL mode + `busy_timeout=5000` ms for file-backed `data/nids.db` |
| `log_level` | `INFO` | Standard operational logging |

---

## 2. Virtual Environment & Dependency Setup

1. Create and activate a Python 3.12 virtual environment (Python 3.11+ supported):
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```
2. Install full dependencies (includes PyTorch, SHAP, Matplotlib, Flask, XGBoost, and Waitress/Gunicorn):
   ```bash
   .venv/bin/pip install --upgrade pip
   .venv/bin/pip install -r requirements.txt
   .venv/bin/pip install gunicorn pytest
   ```
   *(On Windows, install `waitress>=3.0.0` instead of `gunicorn`.)*

---

## 3. Verifying Model Artifacts

Confirm all required artifacts exist in `models/` and load cleanly under the `desktop` profile:

```bash
.venv/bin/python -c "from ml.inference.model_manager import ModelManager; m = ModelManager(profile='desktop'); print(m.initialize())"
```

Expected status:
- `"ready": true`
- `"profile": "desktop"`
- `feature_config`, `preprocessor`, `xgboost_binary`, `xgboost_multiclass`, `autoencoder`, `ensemble`: `"available"`
- `shap_explainer`: `"lazy_pending"` (transitions to `"available"` on the first flow requiring SHAP).

---

## 4. Starting the Application

### Development Server (`run.py`)
```bash
.venv/bin/python run.py
```
Starts Flask's threaded development server on `http://127.0.0.1:5000` with `desktop` profile defaults.

### Cross-Platform WSGI Launcher (`scripts/start_server.py`)
```bash
.venv/bin/python scripts/start_server.py --profile desktop --mode wsgi
```
- **Linux / macOS:** Launches `gunicorn --workers 1 --threads 4 --bind 127.0.0.1:5000 wsgi:application`.
- **Windows:** Launches `waitress --host 127.0.0.1 --port 5000 --threads 4 wsgi:application`.

*(Pass `--dry-run` to inspect the generated command without starting the server.)*

---

## 5. Measured `desktop` Performance (`x86-64` Linux)

From `reports/optimized_benchmark.json` (12th Gen Intel Core i7-1255U, 15.31 GiB RAM, Python 3.12.16):

| Metric | Measured Value |
|---|---:|
| Cold startup (`create_app('testing')`) | `3.396 s` |
| Idle RSS (`VmRSS`) | `844.7 MB` |
| Single-flow latency (`explain=False`, N=100) | `7.29 ms` |
| Single-flow latency (`explain=True`, N=50) | `30.77 ms` |
| Vectorized 500-flow batch (`explain=False`) | `10,325.9 flows/s` |
| Concurrent HTTP `/api/v1/detect` (`conc=20`, WAL SQLite) | `34.29 req/s` |

---

## 6. Dashboard & API Usage

- **Web Dashboard:** Open `http://127.0.0.1:5000` in a browser. In non-production mode (`FLASK_ENV=development`), a default user (`admin` / `admin123`) is seeded on first startup for local login.
- **Health & Readiness:**
  ```bash
  curl -s http://127.0.0.1:5000/api/v1/health | python3 -m json.tool
  curl -s http://127.0.0.1:5000/api/v1/status | python3 -m json.tool
  ```
- **Flow Detection:** `POST /api/v1/detect` accepts `{"flow": {...}}`, `{"flows": [...]}`, or a direct 48-feature dict. Pass `?explain=false` to skip SHAP on routine checks or `?explain=true` (default in `desktop`) to include SHAP feature contributions.

---

## 7. Troubleshooting

- **First SHAP request takes ~2.8s:** Expected when `shap_lazy=True`; `SHAPExplainer` is fitted once on the first explanation request and cached for all subsequent requests (~30.8 ms). Set `AI_NIDS_SHAP_LAZY=false` (or use `high_performance`) if you prefer eager initialization at startup.
- **SQLite `database is locked` under heavy local load:** `desktop` enables WAL mode (`SQLITE_WAL_MODE=True`) and `busy_timeout=5000` ms. Increase `AI_NIDS_SQLITE_BUSY_TIMEOUT_MS` if needed, or run `flask --app run prune-records --days 30 --execute` to prune old `NetworkFlow` records.
- **`503 Service Unavailable` on `/api/v1/detect`:** Check `/api/v1/status` for `unavailable` components and ensure `models/` contains all trained artifacts from `scripts/train.py`.
