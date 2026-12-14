# Edge & Low-Memory Deployment Guide (`AI_NIDS_PROFILE=edge`)

This guide covers deploying AI-NIDS on resource-constrained devices (such as Raspberry Pi / ARM64 single-board computers, small VMs, or edge gateways) using the **`edge`** deployment profile and **`requirements-edge.txt`**.

> **Hardware Verification Note:** All automated tests and benchmarks in this repository were executed on **x86-64 Linux** (`12th Gen Intel Core i7-1255U`, 12 logical cores, 15.31 GiB RAM). **ARM64 / Raspberry Pi hardware was not locally tested**; treat the Raspberry Pi / ARM64 guidance below as architecture-compatible configuration rather than hardware-verified on-device results.

---

## 1. Edge Dependency Profile (`requirements-edge.txt`)

Standard `requirements.txt` includes heavy deep-learning and plotting packages (`torch`, `shap`, `matplotlib`, `seaborn`, `plotly`, `torch-geometric`, `transformers`, `scapy`). For low-memory edge hosts, install **`requirements-edge.txt`** instead:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-edge.txt
```

`requirements-edge.txt` includes only:
- **Web & DB:** `Flask==3.0.0`, `Flask-SQLAlchemy==3.1.1`, `Flask-Login==0.6.3`, `Flask-WTF==1.2.1`, `Flask-CORS==4.0.0`, `Werkzeug==3.0.1`, `Jinja2==3.1.2`, `WTForms>=3.1.0`, `SQLAlchemy>=2.0.23`
- **Tabular ML:** `numpy>=1.26.0,<2.0`, `pandas>=2.1.0,<3.0`, `scikit-learn>=1.3.0,<2.0`, `xgboost>=2.0.0,<3.0`, `joblib>=1.3.0,<2.0`, `scipy>=1.11.4`
- **Utilities & WSGI:** `python-dotenv==1.0.0`, `requests>=2.31.0`, `bcrypt>=4.1.1`, `gunicorn==21.2.0` (non-Windows), `waitress>=3.0.0` (Windows)

---

## 2. `edge` Profile Settings & PEP 562 Lazy Imports

Setting `AI_NIDS_PROFILE=edge` activates the following defaults (`ml/inference/profiles.py`):

| Setting | `edge` Value | Purpose |
|---|---|---|
| `load_autoencoder` | `False` | Skips loading `autoencoder_model.pt` and avoids importing `torch` |
| `enable_shap` | `False` | Disables SHAP explanations by default (`shap_explainer` status: `disabled`) |
| `xgb_threads` | `1` | Avoids single-flow OpenMP thread contention |
| `torch_threads` | `1` | Bounds PyTorch intra-op threads if ever invoked |
| `max_batch_size` | `100` | Caps `/api/v1/detect` and `/api/v1/detect/batch` at 100 flows per request |
| `workers` / `threads` | `1` / `2` | Single WSGI worker with 2 threads to keep RSS low |
| `sqlite_wal` | `True` | Enables SQLite WAL mode + `busy_timeout=5000` ms |
| `log_level` | `WARNING` | Reduces disk I/O from verbose logging |

### Zero Heavy-Dependency Import Isolation
`ml/__init__.py` and `ml/models/__init__.py` use **PEP 562 lazy imports** (`__getattr__`). When running with `AI_NIDS_PROFILE=edge`, `ModelManager` loads only `preprocessor.pkl`, `xgboost_binary_model.pkl`, `xgboost_model.pkl`, and `ensemble_config.json`:
- `'torch' in sys.modules` → `False`
- `'shap' in sys.modules` → `False`
- `'matplotlib' in sys.modules` → `False`

On the x86-64 benchmark (`reports/optimized_benchmark.json`), `edge` achieved:
- **Cold startup:** `1.337s`
- **Idle RSS:** `217.6 MB`
- **Single-flow latency (no SHAP):** `6.13 ms`
- **Concurrent throughput (concurrency=20):** `44.16 req/s`

---

## 3. Starting the Edge Server

Use the cross-platform launcher `scripts/start_server.py`:

```bash
# Preview the resolved command without starting
.venv/bin/python scripts/start_server.py --profile edge --mode wsgi --dry-run

# Start Gunicorn (Linux/macOS) or Waitress (Windows) in edge mode
FLASK_ENV=production SECRET_KEY="<strong-random-secret>" \
  .venv/bin/python scripts/start_server.py --profile edge --mode wsgi --host 0.0.0.0 --port 5000
```

On Linux/macOS, this resolves to:
```text
python -m gunicorn --workers 1 --threads 2 --bind 0.0.0.0:5000 wsgi:application
```

---

## 4. Health & Readiness Verification

```bash
curl -s http://127.0.0.1:5000/api/v1/health
curl -s http://127.0.0.1:5000/api/v1/status
```

In `edge` mode, `/api/v1/status` reports:
- `ready: true`
- `components.xgboost_binary.status: "available"`
- `components.xgboost_multiclass.status: "available"`
- `components.autoencoder.status: "skipped"` (`"Disabled by deployment profile"`)
- `components.shap_explainer.status: "disabled"` (`"Disabled by deployment profile"`)

---

## 5. On-Demand SHAP (`?explain=true`) Caveat

By default in `edge` mode, `POST /api/v1/detect` returns `explanation: {"available": false, "reason": "Disabled by deployment profile or request"}`.

Passing `?explain=true` (or `"explain": true` in JSON) requests on-demand SHAP:
- **If `shap` is installed** (full environment): `ModelManager.get_shap_explainer(allow_on_demand=True)` fits `SHAPExplainer` on demand and returns feature attributions.
- **If `shap` is NOT installed** (`requirements-edge.txt` environment): `SHAPExplainer` import fails gracefully; detection **still succeeds** (`200 OK`) with `explanation.available = false` and the reason logged.

---

## 6. Database Retention (`prune-records`)

Edge devices often have limited SD card / eMMC storage. Use the `prune-records` Flask CLI command (`utils/retention.py`) to inspect and remove old `NetworkFlow` (and optionally resolved `Alert`) rows:

```bash
# Dry-run (default: counts matching rows without deleting)
.venv/bin/flask --app run prune-records --days 30

# Execute deletion of flows older than 30 days
.venv/bin/flask --app run prune-records --days 30 --execute
```

You can also configure the default retention window via `AI_NIDS_RETENTION_DAYS=30` (and `AI_NIDS_SQLITE_BUSY_TIMEOUT_MS=5000` for SQLite WAL lock waiting).
