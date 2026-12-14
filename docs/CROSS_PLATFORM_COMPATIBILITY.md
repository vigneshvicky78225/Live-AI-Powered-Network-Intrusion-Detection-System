# Cross-Platform Compatibility Matrix

This document summarizes the verified and expected cross-platform compatibility of AI-NIDS across operating systems, CPU architectures, WSGI servers, and dependency bundles.

---

## 1. OS & Architecture Compatibility Matrix

| Platform / Architecture | Verification Status | Evidence & Scope | Known Limitations / Notes |
|---|---|---|---|
| **Linux (`x86-64`)** | **Tested** | Full test suite (`108 passed`), Gunicorn (`wsgi:application`), SQLite WAL, and multi-profile benchmarks (`reports/optimized_benchmark.json`) executed on `x86_64` Linux (`Python 3.12.16`). | Live PostgreSQL server (`localhost:5432`) was unreachable during testing; `SQLALCHEMY_ENGINE_OPTIONS` was verified via unit tests. |
| **Linux (`ARM64` / SBC)** | **Partially tested** | `AI_NIDS_PROFILE=edge`, PEP 562 lazy imports (`ml/__init__.py`, `ml/models/__init__.py`), `requirements-edge.txt`, and `scripts/start_server.py` verified on `x86_64`. | **No live ARM64 / Raspberry Pi hardware execution** was performed; on-device wheel availability and thermal/RAM behavior are not locally measured. |
| **Windows (`x86-64`)** | **Partially tested** | `scripts/start_server.py:build_launch_command(platform_name='Windows')` verified (`waitress`), `requirements-edge.txt` uses `platform_system == "Windows"` marker, and `utils/hardware.py` handles missing `/proc` files. | **No live Windows runtime test** was executed (`waitress` is not installed in the Linux `.venv`). |
| **macOS (`ARM64`)** | **Not tested** | `build_launch_command()` routes `Darwin` to `gunicorn`, and `utils/hardware.py` falls back safely without `/proc`. | **No live macOS execution** or Apple Silicon benchmark was performed. |

---

## 2. Dependency Compatibility (`requirements.txt` vs `requirements-edge.txt`)

- **`requirements.txt` (Full Stack):** Includes `torch`, `shap`, `matplotlib`, `seaborn`, `plotly`, `torch-geometric`, `transformers`, and `scapy`. Intended for `desktop`, `server`, and `high_performance` profiles.
- **`requirements-edge.txt` (Edge / Minimal Stack):** Excludes `torch`, `shap`, `matplotlib`, `seaborn`, `plotly`, `torch-geometric`, `transformers`, and `scapy`, keeping only Flask, SQLAlchemy, tabular ML (`numpy`, `pandas`, `scikit-learn`, `xgboost`, `joblib`, `scipy`), auth/utils, and platform-conditional WSGI servers:
  - Non-Windows (`platform_system != "Windows"`): `gunicorn==21.2.0`
  - Windows (`platform_system == "Windows"`): `waitress>=3.0.0`

Because `ml/__init__.py` and `ml/models/__init__.py` use PEP 562 lazy imports (`__getattr__`), `AI_NIDS_PROFILE=edge` runs `create_app()` and `/api/v1/detect` without importing `torch`, `shap`, or `matplotlib`.

---

## 3. WSGI Server & Service Manager Compatibility

- **Cross-Platform Launcher (`scripts/start_server.py`):**
  - `--mode dev`: Runs `python run.py --host <host> --port <port>` on all platforms.
  - `--mode wsgi` on **Linux / macOS**: Launches `python -m gunicorn --workers <w> --threads <t> --bind <host>:<port> wsgi:application` (Gunicorn is Unix-only; uses `fcntl`/POSIX signals).
  - `--mode wsgi` on **Windows**: Launches `python -m waitress --host <host> --port <port> --threads <t> wsgi:application` (pure-Python WSGI server compatible with Windows).
- **Process Supervision (`deploy/ai-nids.service`):**
  - **Linux-only** (`systemd` unit running Gunicorn as non-root `User=ainids`). Windows and macOS deployments must use their native service managers (e.g., NSSM/Windows Service or `launchd`).

---

## 4. Hardware Detection Fallback (`utils/hardware.py`)

`utils/hardware.py:get_hardware_info()` reads `/proc/meminfo` and `/proc/cpuinfo` when present (Linux) and degrades gracefully on Windows, macOS, or restricted containers where `/proc` files are absent:
- Never raises `FileNotFoundError` or `OSError`.
- Sets `total_ram_gb` / `available_ram_gb` to `None` when `/proc/meminfo` is unavailable.
- Falls back to `platform.processor()` for `cpu_model` when `/proc/cpuinfo` is unavailable.
- Remains strictly informational—deployment profile behavior is governed deterministically by `AI_NIDS_PROFILE` and explicit environment overrides (`ml/inference/profiles.py`).
