# AI-NIDS Live Demonstration Guide

A reproducible, step-by-step guide for demonstrating the AI-Powered Network Intrusion Detection System during project evaluation / viva. All commands assume you are in the project root directory with the `.venv` virtual environment created.

---

## Pre-Demo Checklist (30 Seconds Before Viva)

```bash
# 1. Verify all 9 artifacts exist in models/
ls -lh models/

# 2. Verify test suite passes cleanly
.venv/bin/python -m pytest -v
```
Expected `pytest` summary: `76 passed` (0 failed, 0 errors).

---

## 12-Step Live Demonstration Walkthrough

### Step 1: Start the Flask Application
Start the development server (or Gunicorn for production-mode demonstration):
```bash
# Option A: Flask development server (port 5000)
.venv/bin/python run.py

# Option B: Production WSGI server (1 worker, 4 threads, ~1.02 GB RSS)
.venv/bin/gunicorn --workers 1 --threads 4 --bind 127.0.0.1:5000 wsgi:application
```
> **Examiner Talking Point:** `ModelManager.init_app(app)` loads all trained ML artifacts once at startup rather than per HTTP request.

### Step 2: Verify Model Readiness (`/api/v1/status`)
In a second terminal:
```bash
curl -s http://127.0.0.1:5000/api/v1/status | .venv/bin/python -m json.tool
```
Expected `200 OK` highlights:
- `"application_status": "operational"`
- `"model_manager_initialized": true`
- `"ready": true`
- `"components"`: `feature_config`, `preprocessor`, `xgboost_binary`, `xgboost_multiclass`, `autoencoder`, `ensemble`, `shap_explainer`, and `evaluation_report` all show `"status": "available"`.

### Step 3: Open the Web Dashboard
Open a browser and navigate to:
- `http://127.0.0.1:5000/` (Landing / Overview)
- `http://127.0.0.1:5000/auth/login` (Log in with your created user or dev seed credentials if enabled)
- `http://127.0.0.1:5000/dashboard` (Live DB counts & real process uptime)
- `http://127.0.0.1:5000/showcase` (Offline evaluation metrics from `reports/evaluation_report.json` + live alert counts)
- `http://127.0.0.1:5000/ai-models` (Evaluated local models vs experimental un-evaluated modules)

> **Examiner Talking Point:** Before any `/detect` calls, dashboard alert/flow counts start at `0` (no fabricated numbers or random chart data).

### Step 4: Extract and Submit a Real `BENIGN` Flow from `data/processed/test.csv`
Use this read-only Python snippet to send one held-out `BENIGN` test flow to `POST /api/v1/detect`:
```bash
.venv/bin/python -c "
import json, urllib.request, pandas as pd
df = pd.read_csv('data/processed/test.csv', nrows=500)
row = df[df['Label'] == 'BENIGN'].iloc[0].drop('Label').to_dict()
row.update({'src_ip': '10.0.0.15', 'dst_ip': '10.0.0.1'})
req = urllib.request.Request(
    'http://127.0.0.1:5000/api/v1/detect',
    data=json.dumps({'flow': row}).encode(),
    headers={'Content-Type': 'application/json'},
    method='POST'
)
with urllib.request.urlopen(req) as resp:
    print('HTTP:', resp.status)
    print(json.dumps(json.loads(resp.read()), indent=2))
"
```
Expected result: `HTTP: 200`, `"is_threat": false`, `"attack_type": "BENIGN"`, `"prediction": {"binary": "BENIGN", "binary_probability": ~0.0002}`.

### Step 5: Extract and Submit a Real Attack Flow (`DDoS` or `Bot`) from `data/processed/test.csv`
```bash
.venv/bin/python -c "
import json, urllib.request, pandas as pd
df = pd.read_csv('data/processed/test.csv', nrows=5000)
sub = df[df['Label'] == 'DDoS']
if sub.empty:
    sub = df[df['Label'] != 'BENIGN']
row = sub.iloc[0].drop('Label').to_dict()
row.update({'src_ip': '192.168.1.50', 'dst_ip': '10.0.0.5'})
req = urllib.request.Request(
    'http://127.0.0.1:5000/api/v1/detect',
    data=json.dumps({'flow': row}).encode(),
    headers={'Content-Type': 'application/json'},
    method='POST'
)
with urllib.request.urlopen(req) as resp:
    print('HTTP:', resp.status)
    print(json.dumps(json.loads(resp.read()), indent=2))
"
```
Expected result: `HTTP: 200`, `"is_threat": true`, `"attack_type": "DDoS"` (or `"Bot"`), `"severity": "critical"`.

### Step 6: Inspect the Prediction Structure
Point out the structured `"prediction"` block in the JSON response:
- `"binary"`: `"ATTACK"` vs `"BENIGN"` (from the tuned Hybrid Ensemble)
- `"binary_probability"`: Ensemble attack score
- `"multiclass_prediction"`: Specific CICIDS2017 attack family from Multiclass XGBoost (`"DDoS"`, `"Bot"`, etc.)
- `"multiclass_probabilities"`: Per-class probability distribution across all 15 classes

### Step 7: Explain Confidence vs. Autoencoder Anomaly Score
Point out the `"anomaly"` block in the same response:
- `"confidence"` / `"binary_probability"` comes from supervised XGBoost + tuned ensemble (`threshold=0.7`).
- `"anomaly.reconstruction_error"` and `"anomaly.anomaly_score"` come from the unsupervised Benign-only Autoencoder (`threshold=1.040058`).
- **Key Viva Distinction:** `anomaly_score` is a monotonic heuristic transformation of reconstruction error—explicitly **not** a calibrated probability—and the Autoencoder's tuned ensemble weight is `0.0` because supervised XGBoost outperformed it on validation.

### Step 8: Show SHAP Feature Contributions
Point out the `"explanation"` block in the response:
- `"available": true`
- `"top_positive_contributors"` & `"top_negative_contributors"`: Top features pushing the model output toward or away from the predicted class (e.g., `Init_Win_bytes_forward`, `Destination Port`, `Bwd Packet Length Mean`).
- `"note"`: `"Statistical feature contributions to model output (not causal root-cause proof)."`

### Step 9: Verify Persisted Database Records
Check that the live database recorded both `NetworkFlow` rows and the single `Alert` row:
```bash
curl -s http://127.0.0.1:5000/api/v1/stats/dashboard | .venv/bin/python -m json.tool
curl -s http://127.0.0.1:5000/api/v1/alerts | .venv/bin/python -m json.tool
```
Refresh `/dashboard` and `/alerts/` in the browser to show the UI updating from real DB records.

### Step 10: Demonstrate Input Validation & Fail-Closed Error Handling (`422` & `400`)
```bash
# Missing required features -> HTTP 422
curl -i -s -X POST http://127.0.0.1:5000/api/v1/detect \
  -H "Content-Type: application/json" \
  -d '{"flow": {"Destination Port": 80}}'

# Out-of-range port (> 65535) -> HTTP 422
curl -i -s -X POST http://127.0.0.1:5000/api/v1/detect \
  -H "Content-Type: application/json" \
  -d '{"flow": {"Destination Port": 70000}}'

# Malformed JSON -> HTTP 400
curl -i -s -X POST http://127.0.0.1:5000/api/v1/detect \
  -H "Content-Type: application/json" \
  -d '{bad json'
```
> **Examiner Talking Point:** Invalid inputs never fall back to heuristics or random numbers; they fail explicitly with `400`/`422` (or `503` if models are unavailable).

### Step 11: Show `/api/v1/health` and `/api/v1/status`
```bash
curl -s http://127.0.0.1:5000/api/v1/health | .venv/bin/python -m json.tool
```
Point out real `uptime_seconds` and `started_at` (no hardcoded `99.9%` uptime).

### Step 12: Run the Automated Test Suite
```bash
.venv/bin/python -m pytest -v
```
Show all `76 passed` tests (unit, ML contracts, Phase 4 API/DB integration, Phase 5 security & concurrency).

---

## 5-Minute Demonstration Script (Fast Evaluation)

| Time | Action | What to Highlight |
|---|---|---|
| `0:00 - 0:45` | Start server (`run.py`) & run `curl /api/v1/status` | `ModelManager` loads 8 artifacts once; `ready: true`; zero demo fallback. |
| `0:45 - 1:30` | Open `/dashboard` & `/showcase` in browser | Live DB counts start at `0`; showcase metrics come from `reports/evaluation_report.json` (`374,910` test rows). |
| `1:30 - 3:00` | Run Step 4 (`BENIGN`) & Step 5 (`DDoS`/`Bot`) Python scripts | Show `BENIGN` vs `ATTACK`, multiclass attribution, `anomaly` score note, and `SHAP` top contributors. |
| `3:00 - 3:45` | Refresh `/alerts/` & run `curl /api/v1/stats/dashboard` | Real `NetworkFlow` and `Alert` DB persistence. |
| `3:45 - 4:30` | Run Step 10 invalid input (`422` missing features, `400` bad JSON) | Strict 48-feature schema validation and security headers. |
| `4:30 - 5:00` | Run `.venv/bin/python -m pytest -v` | `76 passed, 0 failed` across unit, integration, security, and concurrency tests. |

---

## 10-Minute Demonstration Script (Deep Technical Viva)

| Time | Action | Technical Depth to Cover |
|---|---|---|
| `0:00 - 1:30` | Problem & Architecture Overview | Show `docs/SYSTEM_ARCHITECTURE.md` Mermaid diagram; explain CICIDS2017 (`2.83M` raw rows -> `2.50M` deduplicated -> `48` train-selected features, zero leakage). |
| `1:30 - 2:30` | Start server & inspect `/api/v1/health` + `/api/v1/status` | Explain `ModelManager` singleton, `APP_START_TIME` real uptime, and component-level status reporting. |
| `2:30 - 4:00` | Dashboard Tour (`/dashboard`, `/showcase`, `/ai-models`) | Distinguish **offline evaluation** (`reports/evaluation_report.json`) vs **live DB metrics** (`Alert`, `NetworkFlow`) vs **experimental modules** (GNN, LSTM, LLMs). |
| `4:00 - 6:00` | Live Detection: `BENIGN` & `DDoS`/`Bot` flows (Steps 4–8) | Walk through `SimpleImputer` + `StandardScaler` transform, Binary XGBoost (`F1=0.9974`), Multiclass XGBoost (`acc=0.9986`), Autoencoder (`threshold=1.040058`, weight `0.0`), and SHAP `TreeExplainer` (`threading.Lock`, non-causality). |
| `6:00 - 7:30` | Database Persistence & Batch Deduplication (Step 9) | Show `NetworkFlow` + `Alert` records; explain rollback on DB commit failure and batch alert deduplication. |
| `7:30 - 8:30` | Validation & Security Hardening (Step 10) | Demo `422` (missing features / out-of-range port / `NaN`), `400` (bad JSON / oversized batch `>500`), security headers, and restricted CORS. |
| `8:30 - 10:00` | Test Suite & Limitations (Step 12) | Run `.venv/bin/python -m pytest -v` (`76 passed`). Candidly discuss rare Web Attack classes (`XSS`, `Sql Injection`), `Destination Port` memorization risk, and offline vs live packet capture scope. |

---

## Troubleshooting

| Issue | Likely Cause | Fix |
|---|---|---|
| `503 Service Unavailable` on `/api/v1/detect` | Missing or unreadable files in `models/` | Check `GET /api/v1/status` to see which component is `unavailable`; re-run `.venv/bin/python scripts/train.py` if artifacts are missing. |
| `422 Unprocessable Entity` on `/api/v1/detect` | Missing one of the 48 features, `NaN`/`Inf`, or port `<0` / `>65535` | Compare payload keys against `models/feature_config.json` (`selected_features`). |
| `Port 5000 already in use` | Previous Flask/Gunicorn process still running | Stop old process (`pkill -f "run.py\|gunicorn"`) or bind another port (`--bind 127.0.0.1:5050`). |
| `pytest` fails with `ModuleNotFoundError` | Using system `python` instead of `.venv` | Always invoke `.venv/bin/python -m pytest -v`. |

---

## Live Flow & PCAP Replay Demo (Phase 8)

1. Start the Flask app (or Gunicorn) and create an API key in Settings.
2. Run the controlled 8-category PCAP validation harness:
   ```bash
   .venv/bin/python scripts/validate_stage8_7.py --profile edge
   ```
3. Or replay any PCAP into `/api/v1/live/ingest` and inspect `/live` in the browser:
   ```bash
   .venv/bin/python scripts/run_live_collector.py --mode pcap --pcap capture.pcap --api-url http://127.0.0.1:5000/api/v1/live/ingest --api-key "<KEY>"
   ```
