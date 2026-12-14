# AI-NIDS Live Pipeline Troubleshooting Guide

## 1. `CollectorPermissionError: Insufficient permissions ... Unable to activate source`
- **Cause:** Live interface capture (`mode=interface`) requires Linux `CAP_NET_RAW` / `CAP_NET_ADMIN` capabilities (or root/Npcap), which are absent in unprivileged shells or containers.
- **Fix:**
  - For testing/validation without privileges, use `--mode pcap --pcap <file.pcap>`.
  - For production live capture, deploy [deploy/ai-nids-collector.service](file:///home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main/deploy/ai-nids-collector.service) with `AmbientCapabilities=CAP_NET_RAW CAP_NET_ADMIN`.

## 2. `HTTP 503: Detection models are unavailable` on `/api/v1/live/ingest`
- **Cause:** `ModelManager.is_ready()` is `False` (missing `models/*.pkl` / `.pt` artifacts or `SKIP_MODEL_INIT=True`).
- **Fix:** Verify `models/` contains all Phase 3 artifacts (`xgboost_binary_model.pkl`, `xgboost_model.pkl`, `preprocessor.pkl`, `feature_config.json`, `ensemble_config.json`) and `SKIP_MODEL_INIT` is not set in production.

## 3. `HTTP 422` from `/api/v1/live/ingest`
- **Cause:** Incoming `InternalFlowRecord` is missing Stage 8.4 `flow_stats`, missing `tcp_metadata` on a TCP flow, or has an out-of-range `dst_port`.
- **Fix:** Ensure flows are collected via `NFStreamCollector` with `CICIDS2017NFPlugin` (`collect_internal()`), not a bare `RawFlowRecord` without `flow_stats`.

## 4. `HTTP 429: Ingestion queue saturated`
- **Cause:** `LiveFlowIngestionService` bounded queue reached `queue_maxsize` under `backpressure_policy='reject'`.
- **Fix:** Increase `AI_NIDS_PROFILE` (`server` = 5,000, `high_performance` = 10,000), switch to `edge` profile if SHAP is slowing throughput (`229 flows/s` vs `18 flows/s`), or set `LIVE_INGESTION_BACKPRESSURE='drop_oldest'`.

## 5. High First-Request Latency (~1.3–1.4s) on `desktop` / `server`
- **Cause:** `shap_lazy=True` initializes `SHAPExplainer` on the first explained flow.
- **Fix:** Use `high_performance` (`shap_lazy=False`) for eager startup initialization, or use `edge` (`enable_shap=False`) for SBCs.

## 6. SQLite Database Locked / Legacy Schema Columns Missing
- **Fix:** Ensure `run_schema_migrations(db.engine)` runs (automatic on `create_app()`, or run `.venv/bin/flask db-migrate`). For high-concurrency multi-worker deployments, use PostgreSQL via `DATABASE_URL`.
