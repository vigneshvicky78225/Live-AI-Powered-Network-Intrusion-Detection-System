# Phase 8 — Stage 8.2 Report: NFStream Collector Foundation & PCAP Replay

## 1. Implementation Summary
Implemented a standalone, Flask-independent **NFStream traffic collector foundation** supporting offline PCAP replay and optional live network-interface capture. As required by Stage 8.2, collected flow records are diagnostic outputs only and are **not** connected to the AI-NIDS ML inference API, `ModelManager`, `DetectionEngine`, database persistence, or dashboard.

## 2. Architecture
- **Process Isolation:** `collectors/nfstream_collector.py` and `scripts/run_live_collector.py` import zero Flask, `ModelManager`, `DetectionEngine`, or database modules.
- **Lifecycle State Machine:** `INITIALIZING -> RUNNING -> STOPPING -> STOPPED` (or `ERROR` on missing dependency, invalid PCAP/interface, permission denial, or runtime failure), with idempotent `stop()` and `SIGINT`/`SIGTERM` handlers.
- **Plugin Foundation:** `CICIDS2017NFPlugin` hooks into NFStream's `on_init`, `on_update`, and `on_expire` lifecycle to track packet counts and initial TCP directional window metadata (`init_win_fwd_seen`, `init_win_bwd_seen` initialized to `-1`), laying the foundation for Stage 8.4's 48-feature extraction.

## 3. Files Created
- [collectors/exceptions.py](file:///home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main/collectors/exceptions.py)
- [collectors/models.py](file:///home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main/collectors/models.py)
- [collectors/config.py](file:///home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main/collectors/config.py)
- [collectors/nfstream_collector.py](file:///home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main/collectors/nfstream_collector.py)
- [scripts/run_live_collector.py](file:///home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main/scripts/run_live_collector.py)
- [tests/test_collector_config.py](file:///home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main/tests/test_collector_config.py)
- [tests/test_collector_lifecycle.py](file:///home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main/tests/test_collector_lifecycle.py)
- [tests/test_nfstream_collector.py](file:///home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main/tests/test_nfstream_collector.py)
- `docs/PHASE8_STAGE8.2_REPORT.md` (this report)

## 4. Files Modified
- [collectors/__init__.py](file:///home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main/collectors/__init__.py): Exported Stage 8.2 collector classes without altering existing parsers or importing Flask/ML.

## 5. NFStream Version
- Installed and verified in `.venv`: **`nfstream==6.6.0`** (with `cffi==2.1.1`, `dpkt==1.9.8`, `psutil==7.2.2`, `pycparser==3.12`; existing ML & Flask packages preserved).

## 6. Installation Instructions
```bash
.venv/bin/pip install "nfstream>=6.5.0"
```

## 7. Configuration Reference (`AI_NIDS_COLLECTOR_*`)
| Variable | Default | Description |
|---|---|---|
| `AI_NIDS_COLLECTOR_ENABLED` | `false` | Optional collector enable flag |
| `AI_NIDS_COLLECTOR_MODE` | `pcap` | `pcap` or `interface` |
| `AI_NIDS_COLLECTOR_PCAP` | `None` | Path to readable PCAP file (`mode=pcap`) |
| `AI_NIDS_COLLECTOR_INTERFACE` | `None` | Network interface name (`mode=interface`) |
| `AI_NIDS_COLLECTOR_IDLE_TIMEOUT` | `30` | Flow idle timeout in seconds (`1–86400`) |
| `AI_NIDS_COLLECTOR_ACTIVE_TIMEOUT` | `120` | Flow active timeout in seconds (`1–86400`) |
| `AI_NIDS_COLLECTOR_MAX_FLOWS` | Profile-based (`edge=2000`, `desktop=10000`, `server=50000`, `high_performance=100000`) | Max flows (`0` = unlimited) |
| `AI_NIDS_COLLECTOR_STAT_INTERVAL` | `10` | Periodic stats log interval (seconds) |
| `AI_NIDS_COLLECTOR_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` |

## 8. PCAP Replay Instructions
```bash
.venv/bin/python scripts/run_live_collector.py \
  --mode pcap \
  --pcap /path/to/capture.pcap \
  --idle-timeout 30 \
  --active-timeout 120 \
  --output /tmp/collector_flows.json
```

## 9. Live Capture Instructions
Live interface capture is optional and does **not** invoke `sudo` automatically. On Linux, non-root capture requires `CAP_NET_RAW` (e.g., `setcap cap_net_raw,cap_net_admin=eip <python_bin>` or running the isolated collector service with `AmbientCapabilities=CAP_NET_RAW`):
```bash
.venv/bin/python scripts/run_live_collector.py \
  --mode interface \
  --interface eth0 \
  --profile edge
```

## 10. Actual PCAP Replay Evidence
Reproduced using a locally generated synthetic 4-packet bidirectional TCP PCAP (`tests/test_nfstream_collector.py::_write_synthetic_pcap`):
- **Health:** `state="STOPPED"`, `capture_mode="pcap"`, `nfstream_version="6.6.0"`, `packets_observed=4`, `flows_generated=1`, `flow_errors=0`, `error=null`.
- **Flow Record:** `src_ip="192.168.1.10"`, `dst_ip="10.0.0.5"`, `src_port=50000`, `dst_port=80`, `ip_protocol=6`, `application_name="HTTP"`, `flow_start_ms=1700000000100`, `flow_end_ms=1700000000180`, `flow_duration_ms=80`, `fwd_packets=3`, `bwd_packets=1`, `fwd_bytes=180`, `bwd_bytes=54`, `timestamp_unit="ms"`.
- **Plugin Metadata:** `plugin_initialized=true`, `plugin_expired=true`, `packets_seen=4`, `fwd_packets_seen=3`, `bwd_packets_seen=1`, `init_win_fwd_seen=64240`, `init_win_bwd_seen=65160`.

## 11. Test Results
- **Compilation:** `.venv/bin/python -m compileall -q collectors scripts/run_live_collector.py` → Exit code `0`.
- **Stage 8.2 Collector Tests:** `.venv/bin/python -m pytest tests/test_collector_config.py tests/test_collector_lifecycle.py tests/test_nfstream_collector.py -v` → **`18 passed in 0.74s`** (exit code `0`; mocked unit tests + real NFStream PCAP replay + CLI test + import isolation check).
- **Full Repository Regression Suite:** `.venv/bin/python -m pytest -q --tb=short` → **`126 passed, 0 failed, 0 skipped, 263 warnings in 19.93s`** (exit code `0`).

## 12. Resource Usage (Measured Standalone PCAP Replay)
- **Elapsed time:** `0.2682 s`
- **CPU time:** `1.2711 s`
- **Process RSS (`VmRSS`):** **`81.98 MB`**

## 13. Known Limitations
- **Not yet connected to ML/API:** Stage 8.2 outputs `RawFlowRecord` diagnostics only; full 48-feature CICIDS2017 extraction (Stage 8.4) and `/api/v1/detect/batch` ingestion are not yet wired.
- **Live interface capture not executed locally:** Requires `CAP_NET_RAW` / root privileges unavailable in this sandbox; validated via PCAP replay and mocked permission-error tests.
- **Multiprocessing fork warning:** `nfstream` uses `multiprocessing.Process` internally (`popen_fork.py:66` `DeprecationWarning` when invoked from multi-threaded pytest).

## 14. Security Considerations
- Collector runs as an isolated CLI/process separate from Flask/Gunicorn; web workers never require `CAP_NET_RAW`.
- Raw packet payloads are never logged in `RawFlowRecord` or health logs.
- Invalid/conflicting collector settings fail fast with `CollectorConfigError` instead of silently falling back.

## 15. Existing Detection Functionality Unchanged
Verified by the full `126`-test regression suite (`0` failures): `models/preprocessor.pkl`, `models/feature_config.json`, trained `.pkl`/`.pt` models, `ModelManager`, `DetectionEngine`, `/api/v1/*`, and the dashboard remain completely unmodified.
