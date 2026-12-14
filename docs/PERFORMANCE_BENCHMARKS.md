# AI-NIDS Performance Benchmarks & Optimization Report

All measurements in this document are grounded directly in `reports/baseline_profile.json`, `reports/optimized_benchmark.json`, and the Phase 7 Stage 3 / Stage 6 controlled benchmarks executed via `scripts/benchmark_deployment.py`.

---

## 1. Test Hardware & Software Environment

- **CPU**: `12th Gen Intel(R) Core(TM) i7-1255U` (12 logical cores)
- **RAM**: `15.31 GiB` total (`~9.08–9.53 GiB` available during benchmark runs)
- **OS / Kernel**: Linux `7.3.8-300.fc45.x86_64` (`x86_64`)
- **Python**: `3.12.16` (`.venv`)
- **Core Stack**: `xgboost==2.1.4`, `torch==2.15.0`, `shap==0.49.1`, `scikit-learn==1.9.1`, `Flask==3.0.0`, `SQLAlchemy==2.1.10`, `gunicorn==21.2.0`

---

## 2. Stage 1 Baseline (Before Phase 7 Optimizations)

Captured in `reports/baseline_profile.json` (eager `torch`/`shap`/`matplotlib` imports, default `n_jobs=-1` / 12 threads, per-flow loop in `analyze_batch`, eager SHAP fitting, default SQLite journal mode):

| Metric | Baseline Measurement |
|---|---:|
| Cold Startup (`import` + `create_app('testing')`) | **`61.11 s`** (`46.115 s` import + `14.994 s` app) |
| Idle RSS / Peak RSS | **`1,010.46 MB`** idle / **`1,209.76 MB`** peak |
| Single-Flow Inference (with SHAP, `N=100`) | **`288.83 ms`** avg (`371.38 ms` p95, `3.46 req/s`, `756.0%` CPU) |
| Single-Flow Inference (without SHAP, `N=100`) | **`155.95 ms`** avg (`227.47 ms` p95, `6.41 req/s`, `789.3%` CPU) |
| 500-Flow Batch (`analyze_batch`, with SHAP loop) | **`138.08 s`** (`138,076.82 ms`, `276.15 ms/flow`, `3.62 flows/s`) |
| Concurrent HTTP `POST /api/v1/detect` (`conc=20`, `N=20`) | **`4,181.90 ms`** avg (`5,385.56 ms` p95, **`3.70 req/s`**) |
| SQLite `NetworkFlow` Insert (`100` rows) | **`27.39 ms`** avg (`36.51 inserts/s`) |

---

## 3. Targeted Micro-Benchmarks

### A. CPU Thread Sweep (`AI_NIDS_XGB_THREADS`, Stage 3, `N=100`, No SHAP)

On single-row tabular inference, XGBoost OpenMP thread-pool synchronization across all 12 logical cores caused massive CPU contention (`833.3%` CPU) and degraded latency. Limiting `xgb_threads` to `1–2` eliminated contention:

| `AI_NIDS_XGB_THREADS` | `avg_ms` | `median_ms` | `p95_ms` | `throughput_rps` | `cpu_utilization_pct` |
|---:|---:|---:|---:|---:|---:|
| **`1`** | `80.03` | `77.33` | `95.36` | `12.49` | **`98.3%`** |
| **`2`** | `77.93` | `76.09` | `90.20` | `12.83` | `197.2%` |
| `4` | `82.17` | `76.64` | `129.58` | `12.17` | `356.9%` |
| `12` | `134.46` | `134.33` | `154.94` | `7.44` | **`833.3%`** |

*(Reducing from `12` threads to `1` thread cut CPU utilization from `833.3%` to `98.3%` while improving single-flow throughput.)*

### B. SQLite Default (`delete`) vs. WAL (`wal`, Stage 6, `AI_NIDS_PROFILE=edge`)

Measured on temporary file-backed SQLite databases (`100` `NetworkFlow` inserts, `50` reads, `busy_timeout=5000 ms`):

| Mode (`journal_mode`) | Insert `avg_ms` | Insert `p50_ms` | Insert `p95_ms` | Insert `throughput` | Read `50` `avg_ms` |
|---|---:|---:|---:|---:|---:|
| Default (`delete`) | `6.266` | `5.844` | `7.867` | `159.48 inserts/s` | `3.295` |
| **WAL (`wal`)** | **`4.698`** | **`4.254`** | **`6.123`** | **`212.67 inserts/s`** | `3.531` |

WAL mode improved single-row `NetworkFlow` insert throughput by **33.4%** (`159.48` -> `212.67 inserts/s`) with zero concurrent HTTP write errors.

---

## 4. Stage 10 Multi-Profile Comparison (`reports/optimized_benchmark.json`)

Executed via `.venv/bin/python scripts/benchmark_deployment.py --compare-profiles --output reports/optimized_benchmark.json` (each profile in a fresh subprocess, vectorized `analyze_batch`, fast NumPy `DataPreprocessor.transform`, PEP 562 lazy imports, and WAL-enabled SQLite):

| Profile | Cold Startup (s) | Idle RSS (MB) | Single No-SHAP (ms) | Single w/ SHAP (ms) | Max Batch (`flows/s`) | HTTP `conc=20` (`req/s`) | SQLite Insert (`rows/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`edge`** | **`1.337`** | **`217.57`** | **`6.13`** (`p95: 6.54`) | `skipped` | `100` (**`6,380.56`**) | **`44.16`** (`avg: 309.45 ms`) | `3,346.24` |
| **`desktop`** | `3.396` | `844.68` | `7.29` (`p95: 8.43`) | `30.77` | `500` (`10,325.90`) | `34.29` (`avg: 426.35 ms`) | `3,183.35` |
| **`server`** | `3.326` | `845.25` | `7.79` (`p95: 8.52`) | `30.96` | `500` (`10,681.77`) | `32.37` (`avg: 456.35 ms`) | `3,227.43` |
| **`high_performance`** | `4.495` | `1,019.58` | `7.41` (`p95: 7.84`) | **`17.35`** | `500` (**`17,328.18`**) | `34.05` (`avg: 420.48 ms`) | `4,209.33` |

### Key Gains vs. Stage 1 Baseline

- **Cold Startup**: `61.11 s` -> **`1.337 s`** (`edge`, **45.7x faster**) and **`3.326 s`** (`server`, **18.4x faster**).
- **Memory Footprint**: `1,010.46 MB` -> **`217.57 MB`** (`edge`, **4.6x lower RSS**) by isolating `torch`, `shap`, and `matplotlib` via PEP 562 lazy imports.
- **Single-Flow Latency (No SHAP)**: `155.95 ms` -> **`6.13 ms`** (`edge`, **25.4x faster**).
- **Single-Flow Latency (With SHAP)**: `288.83 ms` -> **`17.35 ms`** (`high_performance`, **16.6x faster**) / **`30.77 ms`** (`desktop`, **9.4x faster**).
- **Batch Throughput (No SHAP)**: `3.62 flows/s` (500-flow baseline) -> **`6,380.56 flows/s`** (`edge` batch-100) / **`17,328.18 flows/s`** (`high_performance` batch-500).
- **Concurrent HTTP (`conc=20`)**: `3.70 req/s` -> **`44.16 req/s`** (`edge`, **11.9x higher**) and **`32.37 req/s`** (`server`, **8.7x higher**).

---

## 5. Methodology & Limitations

- **Reproducibility**: All profile comparisons were executed on the same host via `scripts/benchmark_deployment.py --compare-profiles` using real flows from `data/processed/test.csv` (read-only) and temporary file-backed SQLite databases.
- **Platform Scope**: Measurements were captured exclusively on Linux `x86_64` (`12th Gen Intel Core i7-1255U`). **ARM64 (Raspberry Pi), Windows (`waitress`), and live PostgreSQL** were **not** runtime-benchmarked in this environment; deployment guidance for those targets is derived from configuration and x86-64 profiling rather than direct hardware execution.
- **SHAP Serialization**: Under multi-threaded HTTP load, `SHAPExplainer` uses a `threading.Lock` for thread-safe `TreeExplainer` evaluation, which limits per-worker SHAP-enabled concurrency compared to `edge` (`enable_shap=False`).
