# Live Network Collector Setup Guide (Phase 8)

## Overview
AI-NIDS uses **NFStream (`nfstream >= 6.5`)** in a standalone collector process (`collectors/nfstream_collector.py`, `scripts/run_live_collector.py`) to observe traffic passively and forward normalized 48-feature `InternalFlowRecord` batches to `POST /api/v1/live/ingest`.

> **Passive IDS Boundary:** The collector only reads traffic. It never drops, modifies, injects, or blocks packets.

---

## Supported Platforms & Prerequisites
- **OS:** Linux (`x86_64` and `ARM64` SBCs such as Raspberry Pi 4/5 with `libpcap`).
- **Python:** `3.10–3.12` inside `.venv`.
- **Dependencies:** `nfstream==6.6.0` (already installed in `.venv`).

---

## Capture Modes & Privileges

### 1. Offline PCAP Replay (No Elevated Privileges Required)
```bash
.venv/bin/python scripts/run_live_collector.py \
  --mode pcap \
  --pcap /path/to/capture.pcap \
  --profile desktop
```

### 2. Live Network Interface Capture (`CAP_NET_RAW` Required)
Never run the Flask/Gunicorn web server as root. Instead, isolate the collector process and grant `CAP_NET_RAW` only to the collector binary or systemd service:

- **Option A — Systemd Service Isolation (Recommended):**
  Use [deploy/ai-nids-collector.service](file:///home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main/deploy/ai-nids-collector.service), which sets `AmbientCapabilities=CAP_NET_RAW CAP_NET_ADMIN` and `NoNewPrivileges=true` while running as user `ainids`.
- **Option B — Linux File Capabilities (Direct CLI):**
  ```bash
  sudo setcap cap_net_raw,cap_net_admin=eip $(readlink -f .venv/bin/python)
  ```
- **Running Collector Against Flask API:**
  ```bash
  .venv/bin/python scripts/run_live_collector.py \
    --mode interface \
    --interface eth0 \
    --profile edge \
    --api-url http://127.0.0.1:5000/api/v1/live/ingest \
    --api-key <YOUR_API_KEY>
  ```

---

## Collector Environment Variables

| Variable | Default | Description |
|---|---|---|
| `AI_NIDS_COLLECTOR_ENABLED` | `false` | Enables collector configuration |
| `AI_NIDS_COLLECTOR_MODE` | `pcap` | `pcap` or `interface` |
| `AI_NIDS_COLLECTOR_PCAP` | `""` | Path to PCAP file when `mode=pcap` |
| `AI_NIDS_COLLECTOR_INTERFACE` | `""` | Interface name (e.g. `eth0`, `lo`) when `mode=interface` |
| `AI_NIDS_COLLECTOR_IDLE_TIMEOUT` | `30` | Flow idle expiration timeout (seconds) |
| `AI_NIDS_COLLECTOR_ACTIVE_TIMEOUT` | `120` | Flow active expiration timeout (seconds) |
| `AI_NIDS_COLLECTOR_MAX_FLOWS` | profile-based | Max flows (`0` = unlimited) |
| `AI_NIDS_COLLECTOR_BUFFER_SIZE` | profile-based | `edge=500`, `desktop=2000`, `server=10000`, `high_performance=20000` |
| `AI_NIDS_COLLECTOR_BACKPRESSURE` | `drop_oldest` | `drop_oldest` or `block` |
| `AI_NIDS_COLLECTOR_MAX_RETRIES` | `2` | Retries on transient interface errors |
