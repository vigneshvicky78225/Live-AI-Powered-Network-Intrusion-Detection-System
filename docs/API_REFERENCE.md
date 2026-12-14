# AI-NIDS REST API Reference

**Base URL Prefix:** `/api/v1` (registered in `app/__init__.py` via `api_bp` from `app/routes/api.py`)  
**Content-Type:** `application/json` for all JSON request/response endpoints  
**Payload Limits (`config.py`):**
- `MAX_CONTENT_LENGTH`: `2097152` bytes (2 MiB) — Flask rejects larger HTTP request bodies with `413 Payload Too Large`.
- `MAX_DETECT_BATCH_SIZE`: `500` flows per request — `/api/v1/detect` and `/api/v1/detect/batch` reject batches exceeding 500 flows with `400 Bad Request`.

---

## Authentication Summary

| Mechanism | Decorator / Header | Behavior |
|---|---|---|
| Public | None | Accessible without credentials (`GET /api/v1/health`, `GET /api/v1/status`, `POST /api/v1/detect`, `GET /api/v1/alerts`, `GET /api/v1/stats/dashboard`, `GET /api/v1/threat-intel`) |
| API Key | `@api_key_required` (`X-API-Key: <key>`) | Checks `APIKey.query.filter_by(key=api_key, is_active=True).first()` and `key.is_valid()` (checks `is_active` and `expires_at`). Returns `401` if missing, invalid, inactive, or expired. |
| Session Auth | `@login_required` (Flask-Login cookie) | Requires an authenticated user session from `/auth/login`. Unauthenticated requests are redirected (`302`) to `/auth/login` or receive `401`. |

---

## Core Endpoints

### 1. `GET /api/v1/health`

Liveness and process uptime check.

- **Auth:** Public
- **Response (`200 OK`):**
```json
{
  "status": "healthy",
  "uptime_seconds": 14.821,
  "started_at": "2026-12-10T16:53:10.123456+00:00",
  "timestamp": "2026-12-10T16:53:24.944567+00:00",
  "version": "1.0.0"
}
```
- **Notes:** `uptime_seconds` is computed dynamically from `APP_START_MONOTONIC` / `APP_START_TIME` set in `create_app()`.

---

### 2. `GET /api/v1/status`

Operational readiness, per-component `ModelManager` availability, and live database counts.

- **Auth:** Public
- **Response (`200 OK`):**
```json
{
  "application_status": "operational",
  "status": "operational",
  "model_manager_initialized": true,
  "ready": true,
  "models_loaded": true,
  "components": {
    "feature_config": {"status": "available", "n_features": 48, "n_classes": 15},
    "preprocessor": {"status": "available", "scaler_type": "standard", "n_features": 48},
    "xgboost_binary": {"status": "available", "n_classes": 2},
    "xgboost_multiclass": {"status": "available", "n_classes": 15},
    "autoencoder": {"status": "available", "threshold": 1.040058},
    "ensemble": {"status": "available", "strategy": "hybrid_ids", "threshold": 0.7},
    "shap_explainer": {"status": "available", "model_type": "tree", "n_features": 48},
    "evaluation_report": {"status": "available"}
  },
  "database": {
    "total_alerts": 1,
    "total_flows": 2
  },
  "uptime_seconds": 18.412,
  "timestamp": "2026-12-10T16:53:28.535678+00:00"
}
```
- **Notes:** When models are missing or corrupted, `ready` is `false` and affected components report `"status": "unavailable"` with an `"error"` message; the endpoint still returns `200`.

---

### 3. `POST /api/v1/detect`

Real-time intrusion detection on one or more network flows using the shared `ModelManager` + `DetectionEngine` + `SHAPExplainer`.

- **Auth:** Public
- **Content-Type:** `application/json`
- **Accepted Payload Shapes:**
  1. Single wrapped flow: `{"flow": {<48 features>, ...}, "src_ip": "...", "dst_ip": "..."}`
  2. Direct feature object: `{<48 features>, "src_ip": "...", "dst_ip": "..."}`
  3. Batch list: `{"flows": [{<48 features>}, ...]}` (1 to `MAX_DETECT_BATCH_SIZE` = 500 flows)

#### Feature Validation Rules (`_validate_flow_payload` & `DetectionEngine._dict_to_array`)
1. **48 Ordered Features Required:** Must include all 48 selected CICIDS2017 features defined in `models/feature_config.json` (canonical names such as `"Destination Port"`, `"Total Length of Fwd Packets"`, `"Init_Win_bytes_forward"`, etc., or supported snake_case aliases such as `dst_port`). Extra metadata keys (e.g. `src_ip`, `dst_ip`, `protocol`) are allowed.
2. **Scalar Numeric Types Only:** Booleans, strings that cannot be parsed as floats, nested `dict`s, and `list`s are rejected with `422`.
3. **Finite Values Only:** `NaN`, `Infinity`, and `-Infinity` are rejected with `422`.
4. **Port Bounds:** `Destination Port` / `dst_port` / `destination_port` must be in `[0, 65535]`; out-of-range values return `422`.

#### Database Persistence & Transaction Behavior
- Every successfully analyzed flow is persisted as a `NetworkFlow` row (`app/models/database.py`).
- When `is_threat` is `true`, an `Alert` row is persisted with `attack_type`, `severity`, `confidence`, `risk_score`, `model_used`, `shap_values` (JSON), and `raw_data`.
- **Batch Alert Deduplication:** Within a single batch request, identical alerts sharing `(source_ip, destination_ip, destination_port, attack_type)` are deduplicated to one `Alert` row while all `NetworkFlow` rows are recorded.
- **Rollback Isolation:** Any exception during inference or `db.session.commit()` triggers `db.session.rollback()`, preventing partial writes and keeping the SQLAlchemy session clean for subsequent requests.

#### Example Request (Single Flow)
```json
{
  "flow": {
    "Destination Port": 51809.0,
    "Total Length of Fwd Packets": 6.0,
    "Total Length of Bwd Packets": 6.0,
    "Fwd Packet Length Max": 6.0,
    "Fwd Packet Length Min": 6.0,
    "Fwd Packet Length Mean": 6.0,
    "Fwd Packet Length Std": 0.0,
    "Bwd Packet Length Min": 6.0,
    "Bwd Packet Length Mean": 6.0,
    "Bwd Packet Length Std": 0.0,
    "Flow Bytes/s": 260869.56,
    "Flow IAT Mean": 46.0,
    "Flow IAT Std": 0.0,
    "Flow IAT Min": 46.0,
    "Fwd IAT Total": 0.0,
    "Fwd IAT Mean": 0.0,
    "Fwd IAT Std": 0.0,
    "Fwd IAT Max": 0.0,
    "Fwd IAT Min": 0.0,
    "Bwd IAT Total": 0.0,
    "Bwd IAT Mean": 0.0,
    "Bwd IAT Std": 0.0,
    "Bwd IAT Max": 0.0,
    "Bwd IAT Min": 0.0,
    "Fwd PSH Flags": 0.0,
    "Fwd Header Length": 20.0,
    "Bwd Header Length": 20.0,
    "Fwd Packets/s": 21739.13,
    "Bwd Packets/s": 21739.13,
    "Min Packet Length": 6.0,
    "Packet Length Std": 0.0,
    "Packet Length Variance": 0.0,
    "FIN Flag Count": 0.0,
    "PSH Flag Count": 0.0,
    "ACK Flag Count": 1.0,
    "URG Flag Count": 1.0,
    "Down/Up Ratio": 1.0,
    "Average Packet Size": 9.0,
    "Init_Win_bytes_forward": 237.0,
    "Init_Win_bytes_backward": 256.0,
    "act_data_pkt_fwd": 0.0,
    "min_seg_size_forward": 20.0,
    "Active Mean": 0.0,
    "Active Std": 0.0,
    "Active Max": 0.0,
    "Active Min": 0.0,
    "Idle Mean": 0.0,
    "Idle Std": 0.0,
    "src_ip": "192.168.1.50",
    "dst_ip": "10.0.0.5"
  }
}
```

#### Example Response (`200 OK` — Single Flow)
```json
{
  "success": true,
  "is_threat": true,
  "attack_type": "Bot",
  "severity": "critical",
  "confidence": 0.97524,
  "prediction": {
    "binary": "ATTACK",
    "binary_probability": 0.97524,
    "ensemble_prediction": "ATTACK",
    "multiclass_prediction": "Bot",
    "multiclass_probabilities": {
      "BENIGN": 0.0041,
      "Bot": 0.9923,
      "DDoS": 0.0002
    }
  },
  "anomaly": {
    "reconstruction_error": 0.412,
    "anomaly_score": 0.104,
    "is_anomaly": false,
    "note": "Heuristic anomaly score derived from reconstruction error (not a calibrated probability)."
  },
  "explanation": {
    "available": true,
    "note": "Statistical feature contributions to model output (not causal root-cause proof).",
    "class_idx": 1,
    "base_value": -4.12,
    "prediction_contribution": 8.95,
    "top_positive_contributors": [["Destination Port", 3.41], ["Init_Win_bytes_forward", 2.18]],
    "top_negative_contributors": [["Flow IAT Mean", -0.32]]
  },
  "model_status": "ready",
  "timestamp": "2026-12-10T16:53:30.112233+00:00"
}
```

#### Example Response (`200 OK` — Batch `"flows"` Mode)
```json
{
  "success": true,
  "results": [ ... ],
  "total_analyzed": 2,
  "threats_detected": 1,
  "model_status": {"initialized": true, "ready": true, "components": { ... }},
  "timestamp": "2026-12-10T16:53:30.112233+00:00"
}
```

#### Status Codes
| Code | Condition |
|---|---|
| `200` | Inference completed and DB records committed. |
| `400` | Malformed/empty JSON, non-object payload, empty `flows: []`, or `len(flows) > MAX_DETECT_BATCH_SIZE` (500). |
| `422` | Missing required features, nested `dict`/`list`, non-numeric/boolean values, `NaN`/`Inf`, or out-of-range port (`<0` or `>65535`). |
| `503` | `ModelManager.is_ready()` is `False` (models/preprocessor unavailable — fails closed, never returns simulated results). |
| `500` | Unexpected internal or DB commit error (sanitized message; full traceback logged server-side only). |

---

### 4. `POST /api/v1/detect/batch`

Authenticated batch intrusion detection endpoint for external collectors and integrations.

- **Auth:** `X-API-Key` required (`@api_key_required`)
- **Required JSON Body:** `{"flows": [<flow_dict>, ...]}` (1 to 500 flow objects)
- **Response (`200 OK`):**
```json
{
  "success": true,
  "results": [ ... ],
  "summary": {
    "total": 2,
    "threats": 1,
    "clean": 1
  },
  "model_status": {"initialized": true, "ready": true, "components": { ... }},
  "timestamp": "2026-12-10T16:53:32.000111+00:00"
}
```
- **Status Codes:** `200`, `400` (invalid JSON / empty or oversized `flows`), `401` (missing, invalid, inactive, or expired `X-API-Key`), `422` (schema/value validation error), `503` (models unavailable), `500` (sanitized internal error).

---

### 5. `GET /api/v1/models/info`

Returns safe model metadata, component readiness, and offline test evaluation metrics from `reports/evaluation_report.json` (no filesystem paths or secrets).

- **Auth:** `@login_required` (session cookie)
- **Response (`200 OK`):**
```json
{
  "models": {
    "ready": true,
    "feature_count": 48,
    "classes": ["BENIGN", "Bot", "DDoS", "..."],
    "components": { ... },
    "evaluation": {
      "dataset": {"n_test_rows": 374910, "n_features": 48, "n_classes": 15},
      "models": { ... }
    },
    "limitations": [ ... ]
  },
  "loaded": true,
  "ready": true
}
```
- **Status Codes:** `200` (authenticated), `302` / `401` (unauthenticated).

---

## Supporting Endpoints in `app/routes/api.py`

| Method & Path | Auth | Purpose |
|---|---|---|
| `GET /api/v1/` | Public | Renders `api_index.html` (or JSON index when `Accept: application/json`). |
| `GET /api/v1/alerts` | Public | Paginated alert list (`page`, `per_page <= 50`, `severity`, `status`, `search`). |
| `GET /api/v1/alerts/<id>` | `@login_required` | Full details for a single `Alert` record. |
| `POST /api/v1/alerts/<id>/acknowledge` | `@login_required` | Marks alert status as `acknowledged`. |
| `POST /api/v1/alerts/<id>/resolve` | `@login_required` | Marks alert status as `resolved`. |
| `GET /api/v1/stats/dashboard` | Public | Live DB `Alert` and `NetworkFlow` counts (`0` when empty). |
| `GET /api/v1/alerts/stats` | `@login_required` | Alert aggregations by severity, status, and top attack types. |
| `GET /api/v1/flows` | `@login_required` | Paginated `NetworkFlow` records. |
| `POST /api/v1/flows/ingest` | `@api_key_required` | Ingests raw `NetworkFlow` records into DB (sanitized `500` on error). |
| `GET /api/v1/analytics/timeline` | `@login_required` | Hourly alert/flow time-series from DB. |
| `GET /api/v1/analytics/top-attackers` | `@login_required` | Top source IPs by alert count. |
| `GET /api/v1/analytics/attack-types` | `@login_required` | Alert counts grouped by `attack_type`. |
| `GET /api/v1/threat-intel` | Public | DB-derived threat IP summary, attack distribution, and IOCs. |
| `POST /api/v1/models/predict` | `@api_key_required` | Direct `ModelPredictor.predict(features)` endpoint (`503` if unloaded). |
| `GET / POST /api/v1/keys` | `@login_required` | List or create API keys for the current user. |
| `DELETE /api/v1/keys/<id>` | `@login_required` | Revoke/delete an owned API key. |
| `GET /api/v1/search` | `@login_required` | Search alerts by IP, attack type, or description (`q`). |

---

## Live Flow Ingestion Endpoints (Phase 8 — Stage 8.5)

All live ingestion endpoints require authentication (`X-API-Key` or active Flask-Login session for read-only endpoints; `X-API-Key` for `POST /api/v1/live/ingest`).

| Method & Path | Auth | Status Codes | Purpose |
|---|---|---|---|
| `POST /api/v1/live/ingest` | `@api_key_required` | `202` (queued), `200` (`?sync=true`), `400`, `401`, `422`, `429` (queue full), `503` (models unavailable) | Ingests `{"flow": {...}}` or `{"flows": [...]}` of serialized `InternalFlowRecord` objects into `LiveFlowIngestionService`, extracts the 48 features via `CICIDS2017FeatureExtractor`, runs `DetectionEngine` + profile-governed SHAP, and persists `NetworkFlow`/`Alert`. |
| `GET /api/v1/live/collector/status` | `@api_key_or_login_required` | `200`, `401` | Returns attached collector connection state (`connected`, `mode`, `health`). |
| `GET /api/v1/live/ingestion/status` | `@api_key_or_login_required` | `200`, `401` | Returns ingestion worker state (`running`, `model_ready`, `queue_size`, `queue_maxsize`, `collector_connected`, `last_processed_at`, `last_error`). |
| `GET /api/v1/live/ingestion/stats` | `@api_key_or_login_required` | `200`, `401` | Returns counters (`flows_submitted`, `flows_processed`, `threats_detected`, `benign_detected`, `invalid_flows_rejected`, `duplicates_skipped`, `dropped_queue_full`, `inference_errors`, `db_errors`, `avg_latency_ms_per_flow`). |
| `GET /api/v1/live/ingestion/config` | `@api_key_or_login_required` | `200`, `401` | Returns non-secret ingestion and active deployment-profile settings (`profile`, `enable_shap`, `load_autoencoder`, `queue_maxsize`, `batch_size`, `backpressure_policy`, `dedup_window_seconds`). |
| `GET /api/v1/live/detections` | `@api_key_or_login_required` | `200`, `401` | Returns recent live detection records (`?limit=50`) with preserved `flow_metadata` alongside `prediction`, `anomaly`, and `explanation`. |
| `POST /api/v1/live/retention/cleanup` | `@api_key_or_login_required` (admin) | `200`, `400`, `401`, `403` | Triggers configurable retention cleanup for expired `NetworkFlow` and resolved `Alert` rows. |
| `GET /live` | `@login_required` | `200`, `302` | Renders the Live Flow Monitor dashboard (`live_monitor.html`). |
| `GET /dashboard/live/data` | `@login_required` | `200`, `400`, `302` | Returns validated, filtered live integrity counts, distributions, alerts, and flows for dashboard polling. |
