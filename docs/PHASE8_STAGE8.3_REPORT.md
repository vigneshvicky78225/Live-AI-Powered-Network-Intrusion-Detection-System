# Phase 8 — Stage 8.3: Real Network Flow Collection Report

**Project:** AI-Powered Network Intrusion Detection System (AI-NIDS)  
**Stage:** Phase 8 — Stage 8.3 (Real Network Flow Collection)  
**Status:** Implemented and Verified (PCAP Replay & Mocked Interface Recovery; Live `lo` Blocked by Sandbox `CAP_NET_RAW` Restriction)  

---

## 1. Summary of Stage 8.3 Deliverables

Stage 8.3 extends the Stage 8.2 NFStream collector foundation into a continuous, bounded, normalized flow collection pipeline while remaining strictly isolated from Flask, `ModelManager`, `DetectionEngine`, database persistence, and the dashboard.

### Files Created / Modified
| File | Role |
|---|---|
| `collectors/flow_buffer.py` | Thread-safe `BoundedFlowBuffer` with `drop_oldest` and `block` backpressure policies and drop/drain counters |
| `collectors/models.py` | Added `InternalFlowRecord` normalized schema and extended `CollectorHealth` (`incomplete_flows`, `malformed_flows`, `buffer_size`, `buffer_dropped`, `restarts`) |
| `collectors/config.py` | Added profile-aware `PROFILE_BUFFER_SIZES`, `buffer_size`, `backpressure_policy`, `max_retries`, `retry_delay`, and env parsing/validation |
| `collectors/nfstream_collector.py` | Enhanced `CICIDS2017NFPlugin` TCP metadata capture, added `normalize_flow()`, bounded buffer integration, `collect_internal()`, `drain_buffer()`, transient retry loop, and `_is_permission_error()` classification |
| `collectors/__init__.py` | Exported `BoundedFlowBuffer` and `InternalFlowRecord` |
| `scripts/run_live_collector.py` | Updated CLI runner to call `collector.collect_internal()` and output `health`, `buffer_stats`, `flow_count`, and normalized `flows` |
| `tests/test_phase8_stage3.py` | 8 tests covering bounded buffering/backpressure, normalization/validation, interface retry/permission handling, multi-flow bidirectional PCAP replay, and import isolation |

---

## 2. Normalized Flow Representation (`InternalFlowRecord`)

Every completed (or inspected) flow is normalized by `NFStreamCollector.normalize_flow()` into `InternalFlowRecord` without guessing missing fields or fabricating the 48 ML model features:

- **5-tuple & Protocol:** `src_ip`, `dst_ip`, `src_port`, `dst_port`, `protocol` (int), `protocol_name` (str)
- **Timing (explicitly in milliseconds):** `flow_start_ms`, `flow_end_ms`, `flow_duration_ms`, `timestamp_unit="ms"`
- **Bidirectional Counters:** `fwd_packets`, `bwd_packets`, `fwd_bytes`, `bwd_bytes`
- **TCP Metadata (via `CICIDS2017NFPlugin`):** `init_win_fwd`, `init_win_bwd`, `min_seg_size_fwd`, `fin_count`, `syn_count`, `rst_count`, `psh_count`, `ack_count`, `urg_count`, `ece_count`, `cwr_count`
- **Lifecycle & Validation:** `expiration_reason`, `is_incomplete`, `validation_errors`
- **Provenance & Troubleshooting:** `flow_id`, `collector_id`, `collected_at`, `collector_metadata` (raw capture mode, application name, plugin metadata)

### Validation & Incomplete/Malformed Flow Handling
- Invalid IPv4/IPv6 addresses (`invalid_src_ip`, `invalid_dst_ip`)
- Out-of-range ports (`invalid_src_port`, `invalid_dst_port`, outside `0..65535`)
- Negative packet or byte counts (`negative_packet_count`, `negative_byte_count`)
- Invalid timestamps (`invalid_timestamps` when `flow_duration_ms < 0` or `flow_end_ms < flow_start_ms`)
- Zero-packet flows (`zero_packets`)
- Non-expired flows (`flow_not_expired_by_plugin` when `plugin_expired is False`)

---

## 3. Bounded Buffering, Backpressure & Reliability

- **`BoundedFlowBuffer` (`collectors/flow_buffer.py`):**
  - Profile-based default capacities (`PROFILE_BUFFER_SIZES`): `edge=500`, `desktop=2000`, `server=10000`, `high_performance=20000`.
  - Configurable via `AI_NIDS_COLLECTOR_BUFFER_SIZE` and `AI_NIDS_COLLECTOR_BACKPRESSURE` (`drop_oldest` or `block`).
  - Under `drop_oldest`, full buffers evict the oldest record, increment `dropped_backpressure`, and emit a warning log.
  - Under `block`, full buffers wait up to `block_timeout` before dropping the newest record and incrementing `dropped_backpressure`.
- **Transient Error Recovery & Permission Classification:**
  - In `interface` mode, transient stream errors trigger bounded retries (`max_retries`, `retry_delay`) and increment `CollectorHealth.restarts`.
  - Permission errors (including NFStream's `ValueError: Unable to activate source`) are classified via `_is_permission_error()` into `CollectorPermissionError` and are **not** retried.

---

## 4. Multi-Flow Bidirectional PCAP Validation Output

Executed `.venv/bin/python scripts/run_live_collector.py --mode pcap --pcap /tmp/stage3_demo.pcap --profile edge` on a 3-flow interleaved bidirectional TCP PCAP (ports `443`, `22`, `80`; 10 packets total):

### Collection Metrics (`health` & `buffer_stats`)
```json
{
  "health": {
    "state": "STOPPED",
    "capture_mode": "pcap",
    "source": "/tmp/stage3_demo.pcap",
    "nfstream_version": "6.6.0",
    "uptime_seconds": 0.046,
    "packets_observed": 10,
    "flows_generated": 3,
    "incomplete_flows": 0,
    "malformed_flows": 0,
    "flow_errors": 0,
    "buffer_size": 0,
    "buffer_dropped": 0,
    "restarts": 0,
    "error": null
  },
  "buffer_stats": {
    "current_size": 0,
    "max_size": 2000,
    "enqueued": 3,
    "drained": 3,
    "dropped_backpressure": 0
  },
  "flow_count": 3
}
```

### Sample Sanitized `InternalFlowRecord` (Flow 2 — HTTP)
```json
{
  "flow_id": "2",
  "src_ip": "192.168.1.10",
  "dst_ip": "10.0.0.5",
  "src_port": 50001,
  "dst_port": 80,
  "protocol": 6,
  "protocol_name": "TCP",
  "flow_start_ms": 1700000001100,
  "flow_end_ms": 1700000001170,
  "flow_duration_ms": 70,
  "fwd_packets": 2,
  "bwd_packets": 2,
  "fwd_bytes": 126,
  "bwd_bytes": 127,
  "tcp_metadata": {
    "init_win_fwd": 64240,
    "init_win_bwd": 65160,
    "min_seg_size_fwd": 20,
    "fin_count": 0,
    "syn_count": 2,
    "rst_count": 0,
    "psh_count": 2,
    "ack_count": 3,
    "urg_count": 0,
    "ece_count": 0,
    "cwr_count": 0
  },
  "expiration_reason": "pcap_eof",
  "is_incomplete": false,
  "validation_errors": [],
  "collector_id": "nfstream-default",
  "timestamp_unit": "ms"
}
```

---

## 5. Live Interface Capture Limitation (Environment Constraint)

Attempted live `NFStreamer(source='lo', ...)` in the unprivileged execution sandbox:
- `NFStreamer.__init__` succeeded, but iterating the stream raised `ValueError: Unable to activate source` because the sandbox process lacks `CAP_NET_RAW` / `CAP_NET_ADMIN`.
- `NFStreamCollector` now explicitly catches `"unable to activate source"` and raises `CollectorPermissionError` with instructions regarding `CAP_NET_RAW`.
- Live-interface retry recovery and permission-error non-retry behavior were verified via controlled `NFStreamer` doubles in `tests/test_phase8_stage3.py`.
- Full end-to-end live NIC capture requires running on a host/container with `CAP_NET_RAW` granted to the Python binary (e.g., `setcap cap_net_raw,cap_net_admin=eip`).

---

## 6. Test Verification

- **Syntax / Bytecode Compilation:** `.venv/bin/python -m compileall -q collectors scripts/run_live_collector.py` exited with code `0`.
- **Collector Test Suite:** `.venv/bin/python -m pytest tests/test_collector_config.py tests/test_collector_lifecycle.py tests/test_nfstream_collector.py tests/test_phase8_stage3.py -v` -> **26 passed in 0.89s**.
- **Full Regression Suite:** `.venv/bin/python -m pytest -q --tb=short` -> **134 passed, 265 warnings in 17.89s** (0 failed, 0 skipped).

---

## 7. Isolation & Scope Confirmation

- `test_stage3_collector_remains_isolated_from_flask_and_ml` confirmed `collectors` imports without loading `flask`, `ml.inference.model_manager`, or `detection.detector`.
- No collected flows are forwarded to `ModelManager`, `DetectionEngine`, `/api/v1/detect`, database persistence, or the dashboard.
- No synthetic flows are labeled as live NIC observations, and no 48-feature ML vectors are fabricated.

**Ready for user review and approval before proceeding to Stage 8.4.**
