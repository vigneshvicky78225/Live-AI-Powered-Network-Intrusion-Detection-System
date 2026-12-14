# AI-NIDS Troubleshooting Guide

## 1. Live Collector Issues

### `CollectorPermissionError: Insufficient permissions ... Unable to activate source`
- **Cause:** Live interface capture (`--mode interface`) requires `CAP_NET_RAW` and `CAP_NET_ADMIN`.
- **Fix:**
  - Grant capabilities to the isolated collector Python binary (`sudo setcap cap_net_raw,cap_net_admin=eip /opt/ai-nids/.venv/bin/python3`) or run via `deploy/ai-nids-collector.service` (`AmbientCapabilities=CAP_NET_RAW CAP_NET_ADMIN`).
  - For unprivileged environments or CI, use offline PCAP replay (`--mode pcap --pcap file.pcap`).

### `CollectorConfigError: Conflicting configuration` or `PCAP file does not exist`
- **Cause:** Both `--pcap` and `--interface` were set, or the PCAP path is unreadable.
- **Fix:** Specify only one source matching `--mode`.

---

## 2. Live Ingestion API Issues

### `401 Unauthorized` on `/api/v1/live/*`
- **Cause:** Missing or expired `X-API-Key` header (or unauthenticated session for GET status routes).
- **Fix:** Generate an active API key from the web UI (`/api/v1/keys` or Settings) and pass `-H "X-API-Key: <key>"`.

### `422 Unprocessable Entity` (`flow_stats` or `FeatureExtractionError`)
- **Cause:** Flow payload lacks Stage 8.4 `flow_stats` telemetry or has an out-of-range `dst_port`.
- **Fix:** Ensure flows are collected with `NFStreamCollector` (which attaches `CICIDS2017NFPlugin` telemetry) rather than raw incomplete JSON dicts.

### `429 Too Many Requests` (`Ingestion queue saturated`)
- **Cause:** Incoming flow rate exceeded `queue_maxsize` under `backpressure_policy='reject'`.
- **Fix:** Increase `LIVE_INGESTION_QUEUE_SIZE`, switch to `server` / `high_performance` profile, or use `backpressure_policy='drop_oldest'`.

### `503 Service Unavailable` (`Detection models are unavailable`)
- **Cause:** `ModelManager.is_ready()` is `False` (missing model artifacts in `models/` or `SKIP_MODEL_INIT=True`).
- **Fix:** Verify `models/xgboost_binary_model.pkl`, `models/xgboost_model.pkl`, `models/preprocessor.pkl`, and `models/feature_config.json` exist and `SKIP_MODEL_INIT` is not enabled.

---

## 3. Database & Dashboard Issues

### Missing Columns After Upgrade
- **Cause:** Pre-Stage 8.6 SQLite/PostgreSQL database lacks live-flow metadata columns.
- **Fix:** `create_app()` automatically runs `run_schema_migrations(db.engine)`, or run manually:
  ```bash
  .venv/bin/flask --app wsgi:application db-migrate
  ```

### Database Growth Over Time
- **Fix:** Run retention cleanup (default `RETENTION_DAYS=30`):
  ```bash
  .venv/bin/flask --app wsgi:application cleanup-retention --days 30 --alert-days 30
  ```
