# AI-NIDS Linux Server Production Deployment Guide

This guide covers deploying AI-NIDS on a Linux server using `AI_NIDS_PROFILE=server`, Gunicorn (`wsgi:application`), `systemd`, and a reverse proxy with HTTPS termination.

---

## 1. Server Profile (`AI_NIDS_PROFILE=server`)

Set `AI_NIDS_PROFILE=server` (defined in `ml/inference/profiles.py`) for standard multi-threaded server deployments:

| Setting | Value | Purpose |
|---|---|---|
| `workers` | `1` | Keeps a single `ModelManager` copy in RAM (~845 MB–1.13 GB RSS per worker) |
| `threads` | `4` | Handles concurrent HTTP requests via Gunicorn `gthread` worker |
| `xgb_threads` | `2` | Avoids single-row OpenMP thread contention while accelerating inference |
| `torch_threads` | `2` | Bounds PyTorch Autoencoder CPU thread usage |
| `enable_shap` | `True` | Enables SHAP `TreeExplainer` feature attribution |
| `shap_lazy` | `True` | Defers SHAP initialization until first explanation request (fast startup) |
| `load_autoencoder` | `True` | Loads `autoencoder_model.pt` alongside XGBoost models |
| `max_batch_size` | `500` | Enforces `MAX_DETECT_BATCH_SIZE=500` on `/api/v1/detect` and `/api/v1/detect/batch` |
| `sqlite_wal` | `True` | Enables SQLite WAL mode when using file-backed SQLite |
| `log_level` | `INFO` | Standard operational logging |

**Observed Benchmark (`server` profile, `reports/optimized_benchmark.json`):**
- Cold startup: `3.326s`
- Idle RSS: `845.2 MB` (and `~1.02–1.13 GB` under active SHAP/Gunicorn load)
- Single-flow latency: `7.79 ms` (no SHAP) / `30.96 ms` (with SHAP)

> **Memory Sizing Note:** Each Gunicorn worker process initializes its own `ModelManager` instance in memory (~845 MB–1.13 GB RSS per worker). Do not spawn multiple workers unless your server has at least `1.2 GB` RAM per worker plus headroom for the OS and database.

---

## 2. Environment Configuration (`deploy/.env.example`)

Copy `deploy/.env.example` to `/etc/ai-nids/ai-nids.env` (owned by `root:ainids` with `chmod 640`) and replace all placeholder values:

```ini
FLASK_ENV=production
AI_NIDS_PROFILE=server
SECRET_KEY=<generate-with-python-secrets-token-hex-32>
DATABASE_URL=sqlite:///data/nids.db
CORS_ORIGINS=https://your-domain.example
AI_NIDS_RETENTION_DAYS=30
SEED_DEFAULT_ADMIN=0
```

- **Never** leave `SECRET_KEY` unset in production (`ProductionConfig.init_app()` logs a warning if the fallback key is used).
- Set `SEED_DEFAULT_ADMIN=0` in production so default dev credentials are not created.
- Set `CORS_ORIGINS` to your exact frontend origin(s) (comma-separated); wildcard `*` is disabled.

---

## 3. Database Configuration & Retention

### Option A: PostgreSQL (Recommended for Multi-Worker Production)
Set `DATABASE_URL=postgresql://user:password@localhost:5432/nids`.  
In `config.py` (`apply_profile_to_config()`), PostgreSQL URIs automatically configure `SQLALCHEMY_ENGINE_OPTIONS`:
- `pool_pre_ping`: `True`
- `pool_size`: `5`
- `max_overflow`: `10`

### Option B: File-Backed SQLite with WAL Mode
For single-worker deployments (`--workers 1 --threads 4`), file-backed SQLite (`sqlite:///data/nids.db`) automatically configures:
- `PRAGMA journal_mode=WAL;`
- `PRAGMA synchronous=NORMAL;`
- `PRAGMA busy_timeout=5000;` (configurable via `AI_NIDS_SQLITE_BUSY_TIMEOUT_MS`)
- `PRAGMA foreign_keys=ON;`

### Automated Retention Pruning (`prune-records`)
Prevent unbounded database growth using the Flask CLI command registered in `app/__init__.py` (backed by `utils/retention.py`):

```bash
# Dry-run (reports matched rows without deleting)
/opt/ai-nids/.venv/bin/flask --app run prune-records --days 30

# Execute deletion
/opt/ai-nids/.venv/bin/flask --app run prune-records --days 30 --execute
```

---

## 4. Gunicorn & `systemd` Service (`deploy/ai-nids.service`)

1. Create a dedicated non-root system user and directory:
   ```bash
   sudo useradd --system --no-create-home --shell /usr/sbin/nologin ainids
   sudo mkdir -p /opt/ai-nids /etc/ai-nids
   sudo chown -R ainids:ainids /opt/ai-nids
   ```
2. Install the unit file from `deploy/ai-nids.service`:
   ```bash
   sudo cp deploy/ai-nids.service /etc/systemd/system/ai-nids.service
   sudo systemctl daemon-reload
   sudo systemctl enable --now ai-nids
   sudo systemctl status ai-nids
   ```
3. Key `deploy/ai-nids.service` settings:
   - Runs as non-root `User=ainids`, `Group=ainids`
   - `ExecStart=/opt/ai-nids/.venv/bin/gunicorn --workers 1 --threads 4 --bind 127.0.0.1:5000 wsgi:application`
   - `Restart=on-failure`, `RestartSec=5`, `KillSignal=SIGTERM`, `TimeoutStopSec=30`
   - Logs to `journal` (`sudo journalctl -u ai-nids -f`)

Alternatively, launch interactively using the cross-platform launcher:
```bash
.venv/bin/python scripts/start_server.py --profile server --mode wsgi --host 127.0.0.1 --port 5000
```

---

## 5. Reverse Proxy & HTTPS Requirement

Gunicorn binds to loopback (`127.0.0.1:5000`) and should sit behind Nginx or Caddy with TLS termination:

- `ProductionConfig` sets `SESSION_COOKIE_SECURE = True`, `SESSION_COOKIE_HTTPONLY = True`, and `SESSION_COOKIE_SAMESITE = 'Lax'`. Session cookies will only be sent over HTTPS.
- Security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Content-Security-Policy`) are applied on every response by `app/__init__.py`.
- Enforce client body limit (`client_max_body_size 2m;` in Nginx) to match `MAX_CONTENT_LENGTH = 2 * 1024 * 1024`.
- Verify readiness after startup:
  ```bash
  curl -s http://127.0.0.1:5000/api/v1/health
  curl -s http://127.0.0.1:5000/api/v1/status
  ```
