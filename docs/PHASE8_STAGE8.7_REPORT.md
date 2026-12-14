# Phase 8 — Stage 8.7: Controlled Live Network Validation Report

**Project:** AI-Powered Network Intrusion Detection System (AI-NIDS)  
**Stage:** Phase 8 — Stage 8.7 (Controlled Live Network Validation)  
**Status:** Executed and Verified (PCAP Replay End-to-End Pipeline + Reliability Suite Passed `159/159`; Live NIC Capture Blocked in Sandbox by Missing `CAP_NET_RAW`)

---

## 1. Test Environment

| Component | Observed Value |
|---|---|
| **CPU** | 12th Gen Intel(R) Core(TM) i7-1255U (12 logical CPUs) |
| **Memory** | 16,055,688 kB (~15.31 GiB) total; ~7.70 GiB available |
| **Operating System** | `Linux-7.3.8-300.fc45.x86_64-x86_64-with-glibc2.44` |
| **Kernel** | `7.3.8-300.fc45.x86_64` |
| **Network Interfaces** | `lo` (loopback only inside sandbox; lacks `CAP_NET_RAW` capability) |
| **Python / Collector** | Python `3.12.16`, `nfstream==6.6.0` |
| **ML & Web Stack** | `xgboost==2.1.4`, `torch==2.15.0+cu132`, `shap==0.49.1`, `scikit-learn==1.9.1`, `Flask==3.0.0` |
| **Deployment Profiles Tested** | `desktop` and `edge` |
| **Models Loaded** | `models/xgboost_binary_model.pkl`, `models/xgboost_model.pkl`, `models/autoencoder_model.pt` (skipped on `edge`), `models/ensemble_config.json` (`hybrid_ids`) |
| **Traffic Generation Harness** | `scripts/validate_stage8_7.py` (deterministic locally synthesized libpcap frames; zero traffic sent to external/public networks) |

---

## 2. Controlled Traffic Categories & End-to-End Results

Executed `scripts/validate_stage8_7.py` across 8 isolated traffic categories (`30` total flows) through `NFStreamCollector` -> `CICIDS2017FeatureExtractor` -> `POST /api/v1/live/ingest?sync=true` -> SQLite (`NetworkFlow` / `Alert`) -> `GET /dashboard/live/data`:

| # | Category | Ground Truth | Flows Collected & Processed | Observed Prediction | Confidence Range | Collection Time (ms, `edge`) | Ingestion + DB Time (ms, `edge`) |
|---:|---|---|---:|---|---|---:|---:|
| 1 | Normal Browsing (HTTP GET/200) | `BENIGN` | 1 | `BENIGN` | `0.0001–0.0005` | 69.94 | 27.22 |
| 2 | DNS Queries (UDP/53) | `BENIGN` | 1 | `BENIGN` | `0.0001` | 32.09 | 11.82 |
| 3 | HTTP/HTTPS Traffic (TCP/443) | `BENIGN` | 1 | `BENIGN` | `0.0001` | 32.17 | 12.07 |
| 4 | TCP Handshake / Teardown (8080) | `BENIGN` | 1 | `BENIGN` | `0.0006` | 31.97 | 11.79 |
| 5 | UDP Traffic (NTP/123) | `BENIGN` | 1 | `BENIGN` | `0.0001` | 32.21 | 11.74 |
| 6 | Controlled Port Scan (10 ports) | `ATTACK` | 10 | `BENIGN` | `0.0088–0.0097` | 34.60 | 18.49 |
| 7 | Controlled DoS-like Flood (10 flows) | `ATTACK` | 10 | `BENIGN` | `0.0267` | 33.12 | 17.68 |
| 8 | Controlled SSH Burst (5 flows) | `ATTACK` | 5 | `BENIGN` | `0.0213` | 33.64 | 14.64 |

### Dashboard & Database Verification
- `dashboard_integrity_counts` returned: `observed_flows=30`, `processed_flows=30`, `benign_flows=30`, `detected_attacks=0`, `failed_flows=0`, `unprocessed_flows=0`.
- `db_errors=0`, `inference_errors=0`, `dropped_queue_full=0`, `invalid_flows_rejected=0`.

---

## 3. Measured Performance Metrics (`desktop` vs `edge`)

| Metric | `desktop` Profile | `edge` Profile |
|---|---:|---:|
| **Total Flows** | 30 | 30 |
| **Collection Rate** | 72.04 flows/s | 100.09 flows/s |
| **Processing Throughput** | 17.80 flows/s | 239.14 flows/s |
| **Latency (avg)** | 56.195 ms | 4.182 ms |
| **Latency (median)** | 9.687 ms | 1.849 ms |
| **Latency (p95)** | 24.171 ms | 12.070 ms |
| **Latency (min / max)** | 9.575 ms / 1343.523 ms* | 1.768 ms / 27.219 ms |
| **CPU Time** | 1.705 s | 0.189 s |
| **Process RSS Memory** | 1033.25 MB | 248.02 MB |

*\*`1343.523 ms` on `desktop` occurred on the very first flow due to lazy `SHAPExplainer` initialization (`shap_lazy=True`); subsequent flows ran in `9.58–24.17 ms`.*

---

## 4. Controlled Traffic Evaluation vs Formal CICIDS2017 Evaluation

- **Controlled Synthetic Confusion Matrix (`30` flows):** `TP = 0`, `FP = 0`, `TN = 5`, `FN = 25` (`Precision = 0.0`, `Recall = 0.0`, `F1 = 0.0`, `FPR = 0.0`).
- **Why synthetic attack probes scored below threshold (`0.0088–0.0267 < 0.70`):** Hand-crafted 2–4 packet minimal TCP frames lack the full payload-size, TCP-window, and inter-arrival-time signatures produced by real attack tools (`nmap -sS`, `LOIC`, `Hulk`, `Patator`) in CICIDS2017.
- **Separation from Formal Evaluation:** Controlled synthetic traffic validation verifies end-to-end packet collection, 48-feature extraction, HTTP ingestion, DB persistence, and dashboard rendering; it does **not** replace formal offline evaluation on the untouched CICIDS2017 test set (`374,910` rows: Binary XGBoost F1 `0.9974`, Multiclass XGBoost accuracy `0.9986`).

---

## 5. Reliability Tests (`tests/test_phase8_stage7.py`)

All 6 reliability tests passed:
1. **Collector Restart:** `NFStreamCollector` stops after run 1 and cleanly re-initializes and runs run 2.
2. **Flask Application Restart:** `ModelManager.reset_instance()` + new `create_app("development")` on the same persistent SQLite DB retains existing `NetworkFlow` rows and continues ingesting.
3. **Database Unavailability:** Simulated DB failure inside `LiveFlowIngestionService._persist_batch` increments `db_errors` and rolls back without crashing the worker.
4. **Queue Saturation & Sustained Operation:** `queue_maxsize=3` under `reject` raises `QueueFullError`; sustained 60-flow multi-batch (`batch_size=12`) completes with `flows_processed=60`, `inference_errors=0`, `queue_size=0`.
5. **Temporary Network Interruption:** Simulated transient `NFStreamer` failure in `interface` mode (`max_retries=2`) recovers and increments `restarts=2`.
6. **Controlled Validation Harness (`edge`):** Verified `30/30` flows collected, processed, persisted, and reflected in `/dashboard/live/data`.

---

## 6. Known Limitations & Test Summary

1. **Sandbox `CAP_NET_RAW` Restriction:** Live `NFStreamer(source='lo')` raises `ValueError: Unable to activate source` in the unprivileged sandbox; full live-NIC capture requires `CAP_NET_RAW` on the target host.
2. **Synthetic Attack Realism:** Hand-crafted 2–4 packet PCAP frames are useful for pipeline/schema verification but do not trigger CICIDS2017 attack thresholds (`0.7`); real tool-generated lab traffic (`nmap`/`hping3` in an isolated lab) is needed for live attack-alert trigger validation.
3. **Full Regression Suite:** `.venv/bin/python -m pytest -q --tb=short` -> **159 passed, 397 warnings in 24.09s (0 failed, 0 skipped)**.

**Ready for user review and approval.**
