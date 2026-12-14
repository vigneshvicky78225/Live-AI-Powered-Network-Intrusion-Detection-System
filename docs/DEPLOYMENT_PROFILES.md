# AI-NIDS Deployment Profiles

AI-NIDS provides four resource-bounded deployment profiles defined in `ml/inference/profiles.py` (`DeploymentProfile` and `PROFILES`) and wired into Flask configuration via `config.py:apply_profile_to_config()` and `ml/inference/model_manager.py:ModelManager`.

---

## 1. Profile Comparison Table

| Setting | `edge` | `desktop` *(default)* | `server` | `high_performance` |
|---|---:|---:|---:|---:|
| `xgb_threads` | `1` | `1` | `2` | `4` |
| `torch_threads` | `1` | `2` | `2` | `4` |
| `enable_shap` | `False` | `True` | `True` | `True` |
| `shap_lazy` | `True` | `True` | `True` | `False` |
| `load_autoencoder` | `False` | `True` | `True` | `True` |
| `max_batch_size` | `100` | `500` | `500` | `1000` |
| `workers` | `1` | `1` | `1` | `2` |
| `threads` | `2` | `4` | `4` | `8` |
| `sqlite_wal` | `True` | `True` | `True` | `True` |
| `log_level` | `WARNING` | `INFO` | `INFO` | `INFO` |
| `inference_runtime` | `xgboost` | `xgboost` | `xgboost` | `xgboost` |

### Intended Use Cases
- **`edge`**: Low-memory / single-board computer deployments (`requirements-edge.txt`). Skips PyTorch/Autoencoder and SHAP (`torch`, `shap`, `matplotlib` are not imported at startup via PEP 562 lazy imports in `ml/__init__.py` and `ml/models/__init__.py`), keeping cold startup at ~1.34s and idle RSS at ~218 MB.
- **`desktop`** *(default)*: Local workstation development and demonstrations. Loads all models including Autoencoder, enables SHAP lazily (`shap_lazy=True`, fitting `SHAPExplainer` on the first explanation request), and bounds XGBoost to 1 OpenMP thread.
- **`server`**: Single-worker, multi-threaded Linux production WSGI server (`workers=1, threads=4, xgb_threads=2`) with lazy SHAP and SQLite WAL / PostgreSQL pooling.
- **`high_performance`**: Multi-worker/high-core servers (`workers=2, threads=8, xgb_threads=4, torch_threads=4, max_batch_size=1000`) with eager SHAP initialization (`shap_lazy=False`) for minimal first-request SHAP latency.

### Phase 8 Live-Flow Pipeline Benchmarks (`scripts/validate_stage8_7.py`)
Measured across 30 controlled flows (8 traffic categories) on Linux `7.3.8-300.fc45.x86_64`, Intel Core i7-1255U:

| Profile | Collector Buffer / Ingestion Queue | Throughput (flows/s) | Avg Latency (ms) | P95 Latency (ms) | RSS Memory (MB) |
|---|---|---:|---:|---:|---:|
| `edge` | `500` / `250` | 229.12 | 4.364 | 12.651 | 248.05 |
| `desktop` | `2000` / `1000` | 17.91 | 55.849 | 25.771 | 1033.51 |
| `server` | `10000` / `5000` | 17.54 | 57.011 | 24.198 | 1036.65 |
| `high_performance` | `20000` / `10000` | 95.91 | 10.427 | 23.813 | 1096.02 |

---

## 2. Profile Selection & Environment Overrides

### Selecting a Profile
Set `AI_NIDS_PROFILE` before starting the application (defaults to `desktop` if unset or empty; raises `ValueError` on unknown profile names):

```bash
export AI_NIDS_PROFILE=server
```

Programmatic resolution:
```python
from ml.inference.profiles import get_profile

profile = get_profile()          # reads AI_NIDS_PROFILE (default 'desktop')
edge_profile = get_profile('edge')
```

### Explicit Environment Variable Overrides
Individual profile fields can be overridden via environment variables without changing the profile name:

| Environment Variable | Type | Overrides / Purpose |
|---|---|---|
| `AI_NIDS_PROFILE` | `str` | Base profile (`edge`, `desktop`, `server`, `high_performance`; default `desktop`) |
| `AI_NIDS_ENABLE_SHAP` | `bool` (`true`/`false`/`1`/`0`) | Overrides `profile.enable_shap` |
| `AI_NIDS_SHAP_LAZY` | `bool` (`true`/`false`/`1`/`0`) | Overrides `profile.shap_lazy` |
| `AI_NIDS_XGB_THREADS` | `int` (`>= 1`) | Overrides `profile.xgb_threads` (`n_jobs` on XGBoost models) |
| `AI_NIDS_TORCH_THREADS` | `int` (`>= 1`) | Overrides `profile.torch_threads` (`torch.set_num_threads`) |
| `AI_NIDS_LOAD_AUTOENCODER` | `bool` (`true`/`false`/`1`/`0`) | Overrides `profile.load_autoencoder` |
| `AI_NIDS_MAX_BATCH_SIZE` | `int` (`>= 1`) | Overrides `profile.max_batch_size` (`MAX_DETECT_BATCH_SIZE` in `/api/v1/detect*`) |
| `AI_NIDS_INFERENCE_RUNTIME` | `str` | Overrides `profile.inference_runtime` (default `xgboost`) |
| `AI_NIDS_SQLITE_BUSY_TIMEOUT_MS` | `int` | SQLite busy timeout in milliseconds (`config.py`, default `5000`) |
| `AI_NIDS_RETENTION_DAYS` | `int` | Default retention window in days for `flask --app run prune-records` (`config.py`, default `30`) |

---

## 3. Flask & `ModelManager` Integration (`config.py`)

During `create_app()`, `Config.init_app(app)` invokes `apply_profile_to_config(app)` **before** `db.init_app(app)`:
- Populates `app.config` keys: `AI_NIDS_PROFILE`, `DEPLOYMENT_PROFILE`, `MAX_DETECT_BATCH_SIZE`, `ENABLE_SHAP`, `SHAP_LAZY`, `XGB_THREADS`, `TORCH_THREADS`, `LOAD_AUTOENCODER`, `SQLITE_WAL_MODE`, and `INFERENCE_RUNTIME`.
- Configures `SQLALCHEMY_ENGINE_OPTIONS` automatically:
  - **PostgreSQL (`postgresql://` / `postgres://`):** `{'pool_pre_ping': True, 'pool_size': 5, 'max_overflow': 10}`.
  - **File-backed SQLite (`sqlite:///...` excluding `:memory:`):** `{'connect_args': {'check_same_thread': False, 'timeout': SQLITE_BUSY_TIMEOUT_MS / 1000.0}}`, followed by `PRAGMA journal_mode=WAL;`, `PRAGMA synchronous=NORMAL;`, `PRAGMA busy_timeout=...;`, and `PRAGMA foreign_keys=ON;` in `app/__init__.py`.
  - **`TestingConfig` (`sqlite:///:memory:`):** Preserves `TESTING=True`, `sqlite:///:memory:`, and `WTF_CSRF_ENABLED=False`.

---

## 4. Hardware Inspection (`utils/hardware.py`)

`get_hardware_info()` collects host metadata for diagnostics and `app.config['HARDWARE_INFO']`:
- Returned keys: `os`, `os_release`, `architecture`, `cpu_model`, `cpu_logical_cores`, `total_ram_gb`, `available_ram_gb`, `python_version`, `is_arm64`, `is_windows`, `is_linux`.
- **Strictly informational:** Never raises if `/proc/meminfo` or `/proc/cpuinfo` is absent (returns `None` for unavailable RAM fields on non-Linux or restricted environments) and never alters model predictions or profile selection automatically.
