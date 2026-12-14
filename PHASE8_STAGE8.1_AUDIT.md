# Phase 8 — Stage 8.1: Repository Audit & Live Flow Feature Compatibility Analysis

**Audit Mode:** Read-only inspection (no existing code modified, no models retrained, no feature configuration altered).  
**Scope:** Evaluate how real network traffic can be captured and converted into the exact **48** CICIDS2017-derived features required by the Phase 3–7 AI-NIDS pipeline without breaking detection accuracy, validation, or deployment profiles.

---

## 1. Existing Architecture Findings

### 1.1 Model Artifacts & Serialized Preprocessing (`models/`)
Inspected `models/feature_config.json`, `models/preprocessor.pkl`, `models/xgboost_model.pkl`, `models/xgboost_binary_model.pkl`, `models/autoencoder_model.pt`, and `models/ensemble_config.json`:
- **Exact Feature Count & Ordering:** `feature_config.json` (`selected_features`) and `preprocessor.pkl` (`DataPreprocessor.feature_columns`) match **100%** (`exact_order_match: True`, **48** features).
- **Serialized Imputer & Scaler (`models/preprocessor.pkl`):**
  - `imputer`: `sklearn.impute.SimpleImputer(strategy='median')` fitted on `data/processed/train.csv` (`1,749,680` rows), holding 48 exact feature medians (e.g., `[80.0, 66.0, 156.0, 40.0, 2.0]` for the first 5 features).
  - `scaler`: `sklearn.preprocessing.StandardScaler` fitted on `train.csv` (`mean_[:5] = [8776.84, 613.39, 17503.49, 232.99, 19.07]`, `scale_[:5] = [19085.92, 11539.34, 2275843.15, 761.04, 61.09]`).
- **Model Interfaces:**
  - `xgboost_binary_model.pkl`: Binary `XGBoostClassifier` (`BENIGN=0`, `ATTACK=1`).
  - `xgboost_model.pkl`: 15-class `XGBoostClassifier` (`BENIGN` + 14 CICIDS2017 attack categories).
  - `autoencoder_model.pt`: Benign-only `AnomalyAutoencoder` (`threshold=1.040058`, skipped on `edge` profile).
  - `ensemble_config.json`: `hybrid_ids` strategy (`weights: xgboost_binary=0.6, xgboost=0.4, autoencoder=0.0`, `threshold=0.7`).

### 1.2 Inference, API, Database & Deployment Profiles
- **ModelManager (`ml/inference/model_manager.py`):** Thread-safe, load-once per process (`init_app(app)`), honoring `AI_NIDS_PROFILE` (`edge`, `desktop`, `server`, `high_performance`).
- **DetectionEngine (`detection/detector.py`):**
  - `_dict_to_array()` enforces all **48** features, preserves exact column order, rejects missing features (`ValueError`), nested objects, `NaN`, `Inf`, and out-of-range `Destination Port` (`< 0` or `> 65535`).
  - `analyze_batch()` performs vectorized preprocessing, model inference, and optional/batched SHAP `TreeExplainer` explanations.
- **API Endpoints (`app/routes/api.py`):**
  - `POST /api/v1/detect`: Single flow or `{"flows": [...]}` (public, validates `400`/`422`/`503`).
  - `POST /api/v1/detect/batch`: Batch flows up to `MAX_DETECT_BATCH_SIZE` (`100` on `edge`, `500` on `desktop`/`server`, `1000` on `high_performance`), protected by `@api_key_required` (`X-API-Key` + `key.is_valid()`).
- **Database Models (`app/models/database.py`) & Dashboard:**
  - `NetworkFlow` stores `source_ip`, `destination_ip`, `source_port`, `destination_port`, `protocol`, `duration`, `total_bytes`, `packets_sent`, `packets_recv`, `bytes_sent`, `bytes_recv`, `syn_count`, `ack_count`, `fin_count`, `rst_count`, `predicted_label`, `is_anomaly`, `raw_data`.
  - `Alert` stores `attack_type`, `severity`, `confidence`, `risk_score`, `model_used`, `shap_values`, `raw_data`.
  - Dashboard (`app/routes/dashboard.py`, `alerts.py`, `analytics.py`) queries `Alert` and `NetworkFlow` directly.
- **Existing `collectors/` Directory (Experimental / Unintegrated):**
  - Contains `live_capture.py` (Scapy packet capture, no 48-feature CICIDS2017 flow aggregator), `pcap_handler.py`, `suricata_parser.py`, and `zeek_parser.py`. None of `nfstream`, `nprobe`, `cicflowmeter`, or `tshark` are installed in `.venv` or on `PATH` (only `/usr/bin/tcpdump` is present on the host).

---

## 2. Exact 48-Feature Inventory

Verified from `models/preprocessor.pkl` (`DataPreprocessor.feature_columns`) and `data/processed/train.csv` (first 5,000 rows, all `float64`):

| # | Exact Feature Name | Category / Meaning | Dtype | Expected Unit | Observed Min / Med / Max (`train.csv[:5000]`) |
|---:|---|---|---|---|---|
| 1 | `Destination Port` | Destination TCP/UDP port | `float64` | port (`0–65535`) | `0` / `80` / `65210` |
| 2 | `Total Length of Fwd Packets` | Sum of forward payload bytes | `float64` | bytes | `0` / `64` / `112900` |
| 3 | `Total Length of Bwd Packets` | Sum of backward payload bytes | `float64` | bytes | `0` / `152` / `1424000` |
| 4 | `Fwd Packet Length Max` | Max forward payload length | `float64` | bytes | `0` / `40` / `11600` |
| 5 | `Fwd Packet Length Min` | Min forward payload length | `float64` | bytes | `0` / `2` / `1472` |
| 6 | `Fwd Packet Length Mean` | Mean forward payload length | `float64` | bytes | `0` / `36` / `2595` |
| 7 | `Fwd Packet Length Std` | Std dev of forward payload length | `float64` | bytes | `0` / `0` / `5184` |
| 8 | `Bwd Packet Length Min` | Min backward payload length | `float64` | bytes | `0` / `0` / `1442` |
| 9 | `Bwd Packet Length Mean` | Mean backward payload length | `float64` | bytes | `0` / `84` / `2908` |
| 10 | `Bwd Packet Length Std` | Std dev of backward payload length | `float64` | bytes | `0` / `0` / `5816` |
| 11 | `Flow Bytes/s` | Total payload bytes / flow duration (s) | `float64` | bytes/sec | `0` / `3462` / `1.036e+09` |
| 12 | `Flow IAT Mean` | Mean inter-arrival time (all packets) | `float64` | microseconds (µs) | `0` / `22270` / `8.96e+07` |
| 13 | `Flow IAT Std` | Std dev of inter-arrival time (all) | `float64` | microseconds (µs) | `0` / `12570` / `8.273e+07` |
| 14 | `Flow IAT Min` | Min inter-arrival time (all; `-1` artifact possible) | `float64` | microseconds (µs) | `-1` / `4` / `8.96e+07` |
| 15 | `Fwd IAT Total` | Total time between first & last fwd pkt | `float64` | microseconds (µs) | `0` / `49` / `1.2e+08` |
| 16 | `Fwd IAT Mean` | Mean fwd inter-arrival time | `float64` | microseconds (µs) | `0` / `49` / `1.18e+08` |
| 17 | `Fwd IAT Std` | Std dev of fwd inter-arrival time | `float64` | microseconds (µs) | `0` / `0` / `8.29e+07` |
| 18 | `Fwd IAT Max` | Max fwd inter-arrival time | `float64` | microseconds (µs) | `0` / `49` / `1.2e+08` |
| 19 | `Fwd IAT Min` | Min fwd inter-arrival time | `float64` | microseconds (µs) | `0` / `3` / `1.18e+08` |
| 20 | `Bwd IAT Total` | Total time between first & last bwd pkt | `float64` | microseconds (µs) | `0` / `3` / `1.2e+08` |
| 21 | `Bwd IAT Mean` | Mean bwd inter-arrival time | `float64` | microseconds (µs) | `0` / `3` / `1.18e+08` |
| 22 | `Bwd IAT Std` | Std dev of bwd inter-arrival time | `float64` | microseconds (µs) | `0` / `0` / `8.086e+07` |
| 23 | `Bwd IAT Max` | Max bwd inter-arrival time | `float64` | microseconds (µs) | `0` / `3` / `1.2e+08` |
| 24 | `Bwd IAT Min` | Min bwd inter-arrival time | `float64` | microseconds (µs) | `0` / `2` / `1.18e+08` |
| 25 | `Fwd PSH Flags` | PSH flag count in forward direction | `float64` | count (`0/1+`) | `0` / `0` / `1` |
| 26 | `Fwd Header Length` | Total forward IP/transport header bytes | `float64` | bytes | `0` / `64` / `10700` |
| 27 | `Bwd Header Length` | Total backward IP/transport header bytes | `float64` | bytes | `0` / `40` / `17190` |
| 28 | `Fwd Packets/s` | Forward packets / flow duration (s) | `float64` | packets/sec | `0` / `33.46` / `2e+06` |
| 29 | `Bwd Packets/s` | Backward packets / flow duration (s) | `float64` | packets/sec | `0` / `16.46` / `1e+06` |
| 30 | `Min Packet Length` | Min payload length across flow | `float64` | bytes | `0` / `2` / `337` |
| 31 | `Packet Length Std` | Std dev of packet lengths across flow | `float64` | bytes | `0` / `31.77` / `4380` |
| 32 | `Packet Length Variance` | Variance of packet lengths across flow | `float64` | bytes² | `0` / `1009` / `1.92e+07` |
| 33 | `FIN Flag Count` | Total packets with TCP FIN flag | `float64` | count | `0` / `0` / `1` |
| 34 | `PSH Flag Count` | Total packets with TCP PSH flag | `float64` | count | `0` / `0` / `1` |
| 35 | `ACK Flag Count` | Total packets with TCP ACK flag | `float64` | count | `0` / `0` / `1` |
| 36 | `URG Flag Count` | Total packets with TCP URG flag | `float64` | count | `0` / `0` / `1` |
| 37 | `Down/Up Ratio` | `floor(bwd_packets / fwd_packets)` or ratio | `float64` | ratio | `0` / `1` / `7` |
| 38 | `Average Packet Size` | `(total_bytes) / total_packets` | `float64` | bytes | `0` / `80` / `2068` |
| 39 | `Init_Win_bytes_forward` | Initial TCP window size (fwd; `-1` if unseen/non-TCP) | `float64` | bytes | `-1` / `253` / `65540` |
| 40 | `Init_Win_bytes_backward` | Initial TCP window size (bwd; `-1` if unseen/non-TCP) | `float64` | bytes | `-1` / `0` / `65540` |
| 41 | `act_data_pkt_fwd` | Fwd packets with TCP payload ≥ 1 byte | `float64` | count | `0` / `1` / `532` |
| 42 | `min_seg_size_forward` | Min TCP header size (`doff * 4`) in fwd dir | `float64` | bytes | `0` / `20` / `44` |
| 43 | `Active Mean` | Mean duration of active burst periods | `float64` | microseconds (µs) | `0` / `0` / `1.008e+07` |
| 44 | `Active Std` | Std dev of active burst periods | `float64` | microseconds (µs) | `0` / `0` / `7.494e+06` |
| 45 | `Active Max` | Max duration of active burst periods | `float64` | microseconds (µs) | `0` / `0` / `2.05e+07` |
| 46 | `Active Min` | Min duration of active burst periods | `float64` | microseconds (µs) | `0` / `0` / `1.008e+07` |
| 47 | `Idle Mean` | Mean duration of idle periods (gap > 5s) | `float64` | microseconds (µs) | `0` / `0` / `1.2e+08` |
| 48 | `Idle Std` | Std dev of idle periods (gap > 5s) | `float64` | microseconds (µs) | `0` / `0` / `6.33e+07` |

---

## 3. Feature Compatibility Matrix

Legend:
- **Native:** Directly exported as a built-in column/IE.
- **NFPlugin:** Computed deterministically per packet inside a Python `NFPlugin` (`on_init`, `on_update`, `on_expire`) using packet timestamps, payload/header lengths, TCP flags, and raw packet bytes.
- **Partial / Approx:** Available only with semantic/unit differences or missing sub-fields.
- **Unavailable:** Not exported by standard NetFlow/IPFIX or requires custom C extension.

| # | Model Feature | NFStream (+ `NFPlugin`) | nProbe (NetFlow/IPFIX) | CICFlowMeter | Required Transformation & Reliability |
|---:|---|---|---|---|---|
| 1 | `Destination Port` | **Native** (`dst_port`) | **Native** (`L4_DST_PORT`) | **Native** | Direct integer/float (`0–65535`). **Reliable.** |
| 2 | `Total Length of Fwd Packets` | **Native** (`src2dst_bytes`*) / **NFPlugin** | **Native** (`IN_BYTES`) | **Native** | *Use `NFPlugin` payload-only sum (`ip_len - hdr_len`) to match CICIDS2017 payload semantics vs IP total bytes. **Reliable.** |
| 3 | `Total Length of Bwd Packets` | **Native** (`dst2src_bytes`*) / **NFPlugin** | **Native** (`OUT_BYTES`) | **Native** | Same payload-only distinction via `NFPlugin`. **Reliable.** |
| 4–7 | `Fwd Packet Length {Max,Min,Mean,Std}` | **NFPlugin** (or `statistical_analysis=True`*) | **Unavailable** (no per-packet stats) | **Native** | Compute over forward payload sizes in `NFPlugin` (`0` if 0 payload pkts). **Reliable.** |
| 8–10 | `Bwd Packet Length {Min,Mean,Std}` | **NFPlugin** (or `statistical_analysis=True`*) | **Unavailable** | **Native** | Compute over backward payload sizes in `NFPlugin` (`0` if 0 bwd pkts). **Reliable.** |
| 11 | `Flow Bytes/s` | **NFPlugin** (`total_payload_bytes / dur_s`) | **Partial** (IP bytes / dur) | **Native** | Guard `duration_us == 0` (set `0.0` instead of `inf`, since `/detect` rejects `Inf`). **Reliable with guard.** |
| 12–14 | `Flow IAT {Mean,Std,Min}` | **NFPlugin** / `statistical_analysis=True` | **Unavailable** | **Native** | NFStream times are in **ms**; convert `× 1000.0` to **µs**. Guard `N < 2` -> `0.0`. **Reliable.** |
| 15–19 | `Fwd IAT {Total,Mean,Std,Max,Min}` | **NFPlugin** / `statistical_analysis=True` | **Unavailable** | **Native** | Convert ms → **µs** (`0.0` if `< 2` fwd packets). **Reliable.** |
| 20–24 | `Bwd IAT {Total,Mean,Std,Max,Min}` | **NFPlugin** / `statistical_analysis=True` | **Unavailable** | **Native** | Convert ms → **µs** (`0.0` if `< 2` bwd packets). **Reliable.** |
| 25 | `Fwd PSH Flags` | **NFPlugin** (`packet.psh` when `direction == 0`) | **Partial** (aggregated `TCP_FLAGS`) | **Native** | Count fwd packets with TCP PSH bit set. **Reliable.** |
| 26–27 | `Fwd Header Length`, `Bwd Header Length` | **NFPlugin** (`ip_hdr + l4_hdr`) | **Unavailable** | **Native** | Sum IP + TCP/UDP header bytes per direction via `NFPlugin` (`packet.ip_size` / `raw_size` / `doff`). **Reliable.** |
| 28–29 | `Fwd Packets/s`, `Bwd Packets/s` | **NFPlugin** (`pkts / (dur_us / 1e6)`) | **Partial** | **Native** | Guard `dur_us == 0` -> `0.0` (avoid `inf`). **Reliable with guard.** |
| 30–32 | `Min Packet Length`, `Packet Length {Std,Variance}` | **NFPlugin** | **Unavailable** | **Native** | Compute over all flow packet payload lengths (`0.0` if 1 pkt). **Reliable.** |
| 33–36 | `{FIN,PSH,ACK,URG} Flag Count` | **Native** (`bidirectional_{fin,psh,ack,urg}_packets`) | **Partial** (bitmask, not counts) | **Native** | NFStream `statistical_analysis=True` tracks exact per-flag packet counts! **Reliable.** |
| 37 | `Down/Up Ratio` | **NFPlugin** (`bwd_pkts // fwd_pkts` or `bwd/fwd`) | **Partial** | **Native** | CICFlowMeter computes integer `floor(bwd_pkts / fwd_pkts)` (`0` if `fwd_pkts == 0`). **Reliable.** |
| 38 | `Average Packet Size` | **NFPlugin** (`total_payload_bytes / total_pkts`) | **Partial** | **Native** | Compute in `NFPlugin` (`(sum_fwd + sum_bwd) / total_pkts`). **Reliable.** |
| 39–40 | `Init_Win_bytes_{forward,backward}` | **NFPlugin** (parse TCP `window` from `packet.ip_packet`) | **Unavailable** | **Native** | Must initialize to **`-1`** and overwrite on first TCP packet in each direction (`-1` if non-TCP or no bwd TCP pkt). **Reliable via raw TCP header.** |
| 41 | `act_data_pkt_fwd` | **NFPlugin** | **Unavailable** | **Native** | Count fwd TCP packets with payload length ≥ 1 byte (`0` for UDP/ICMP). **Reliable.** |
| 42 | `min_seg_size_forward` | **NFPlugin** (TCP `doff * 4`) | **Unavailable** | **Native** | Min TCP header length in fwd direction (`20–60` bytes; `0` if non-TCP). **Reliable.** |
| 43–48 | `Active {Mean,Std,Max,Min}`, `Idle {Mean,Std}` | **NFPlugin** (5s idle threshold state machine) | **Unavailable** | **Native** (known quirks) | Track active bursts & idle gaps `> 5,000,000 µs`. **Approximate** (CICIDS2017 Java CICFlowMeter had known edge-case quirks on active/idle). |

---

## 4. Collector Comparison

| Criterion | **NFStream (+ `NFPlugin`)** | **nProbe (NetFlow / IPFIX)** | **CICFlowMeter (Java / Python)** |
|---|---|---|---|
| **48-Feature Compatibility** | **42/48 exact + 6/48 close (`Active`/`Idle`)** via `NFPlugin` | **~10/48** (lacks IAT std/min/max, pkt len std/var, Init_Win, Active/Idle, Header len) | **48/48** (native CICIDS2017 schema, though Python forks diverge from Java) |
| **Python Integration** | **Native Python** (`pip install nfstream`, CFFI + `libpcap`, yields pandas/dicts) | External daemon + ZMQ/JSON collector | Java subprocess CSV polling (original) or unmaintained `scapy`-based Python ports |
| **Linux Support (`x86_64` & `ARM64`)** | **Yes** (`libpcap` + CFFI wheels/source build on Linux x86_64 & ARM64) | Commercial binaries (x86_64/ARM64 paid license) | Java JVM required (heavy on SBCs); Python `scapy` ports are slow |
| **CPU & Memory Footprint** | **Low (~30–80 MB RSS)**, C-level packet dissection | Low C daemon, commercial | Java JVM ~300–500+ MB; `scapy` Python high CPU per packet |
| **Maintenance & Licensing** | **Active open-source (LGPLv3)** | **Commercial / Proprietary** (free demo capped at 25k flows) | **Unmaintained** (Java CICFlowMeter archived; Python forks fragmented) |
| **Suitability (`edge` / `desktop` / `server`)** | **High** (fits `218 MB` `edge` budget + `desktop`/`server`) | Poor for academic/open-source SBC project | Poor (JVM overhead on `edge`, slow `scapy` on `server`) |

---

## 5. Identified Incompatibilities & Pitfalls

1. **Millisecond vs. Microsecond Units:** NFStream exposes timestamps in milliseconds (`ms`), whereas CICIDS2017 `Flow IAT *`, `Fwd IAT *`, `Bwd IAT *`, `Active *`, and `Idle *` are in **microseconds (`µs`)**. Omitting `× 1000.0` would shift all temporal features by `10^3` against `StandardScaler`!
2. **`Init_Win_bytes_{forward,backward}` `-1` Sentinel:** In `train.csv`, non-TCP or unidirectional flows use **`-1`**, not `0`. A naive collector defaulting to `0` would misclassify UDP/unidirectional flows.
3. **Payload Length vs. Wire/IP Length:** CICIDS2017 `Fwd/Bwd Packet Length *` and `Total Length of Fwd/Bwd Packets` measure **transport payload** bytes, whereas NFStream's built-in `src2dst_bytes` counts **IP-layer** bytes. An `NFPlugin` must separate `ip_header + l4_header` from `payload_len`.
4. **Zero-Duration Flows (`Flow Bytes/s`, `Fwd/Bwd Packets/s`):** Single-packet or sub-millisecond flows can have `duration == 0`, producing `Infinity`/`NaN` which `/api/v1/detect` explicitly rejects (`422`). Must clamp `0`-duration rates to `0.0` (matching CICFlowMeter's safe handling / post-cleaning).
5. **Active/Idle Burst Splitting (`5s` threshold):** `Active *` and `Idle *` depend on a `5,000,000 µs` inactivity threshold; short live flow timeouts (`< 5s`) will yield `0.0` for all 6 Active/Idle features.
6. **Live Flow Expiration vs. Offline PCAP EOF:** Live capture must use bounded `idle_timeout` (e.g., `15–60s`) and `active_timeout` (e.g., `120s`) so attacks are detected promptly rather than waiting 1,800s.

---

## 6. Recommended Collector & Justification

**Recommendation: `NFStream` (`nfstream` + custom `NFPlugin` `CICIDS2017Extractor`)**

- **Why NFStream wins:**
  1. **Feature completeness:** With a single `NFPlugin`, it computes all 48 features in the exact units and semantics (`µs`, payload bytes, `-1` TCP window sentinel, TCP header lengths, directional IATs, 5s Active/Idle bursts) without external Java or commercial licenses.
  2. **Edge/SBC viability:** C-level `libpcap` dissection keeps RSS low (`~30–80 MB`), pairing cleanly with the `AI_NIDS_PROFILE=edge` (`217.6 MB` RSS) budget on a 1–2 GB Raspberry Pi.
  3. **Direct Python batching:** Flows yielded on expiration can be buffered into batches of `20–100` and sent directly to `DetectionEngine.analyze_batch()` or `POST /api/v1/detect/batch`.

---

## 7. Proposed Ingestion Architecture (Stage 8.2)

```text
[Network Interface / PCAP]
        │
        ▼ (NFStreamer + CICIDS2017NFPlugin)
[48-Feature Flow Dict + 5-Tuple Metadata]
        │
        ▼ (Micro-batch buffer: N <= profile.max_batch_size)
[POST /api/v1/detect/batch (X-API-Key)  OR  In-process DetectionEngine.analyze_batch()]
        │
        ▼
[DataPreprocessor (48-col StandardScaler) -> XGBoost Binary + Multiclass -> Optional SHAP]
        │
        ▼
[SQLAlchemy: NetworkFlow + Alert (with rollback & dedup) -> Dashboard]
```

- **Isolation:** Keep the live collector as an **independent CLI/worker process** (`scripts/run_live_collector.py` / `collectors/nfstream_collector.py`) posting to `/api/v1/detect/batch` (using an `APIKey`), so packet-capture privileges (`CAP_NET_RAW` / root) are **never** required by the Flask/Gunicorn web process!

---

## 8. Implementation Risks
1. **Privilege & Sandbox Constraints:** Live interface sniffing requires `CAP_NET_RAW` / root; PCAP replay works unprivileged and must be used for automated tests.
2. **Semantic Drift on `Active`/`Idle` & `Packet Length`:** Small differences vs. Java CICFlowMeter can affect borderline flows; must be validated by replaying real/synthetic PCAPs and checking feature ranges against `train.csv` medians/scales.
3. **High-Rate Floods on SBCs:** Under a real DDoS flood, 1-core/4-core SBCs may drop packets in `libpcap` if the Python callback blocks; decoupling capture from HTTP POST via a bounded queue prevents packet-loop stalls.

---

## 9. Stage 8.2 Implementation Plan (Pending Approval)
1. **Install & Verify `nfstream`** in `.venv` (and document optional `nfstream` in `requirements-edge.txt` / `requirements.txt`).
2. **Implement `collectors/nfstream_collector.py`:**
   - `CICIDS2017NFPlugin(NFPlugin)` computing all **48** exact features in `µs` / payload bytes / `-1` TCP window sentinel, plus 5-tuple metadata (`src_ip`, `dst_ip`, `src_port`, `dst_port`, `protocol`).
   - Strict feature-completeness validation (no silent zero-filling of missing/uncomputed fields).
   - `NFStreamCollector` supporting both **PCAP file replay** (`source="file.pcap"`) and **live interface capture** (`source="eth0"`), batching flows to `POST /api/v1/detect/batch` with `X-API-Key` (or `DetectionEngine.analyze_batch()`).
3. **Add `scripts/run_live_collector.py`** CLI (`--source`, `--api-url`, `--api-key`, `--batch-size`, `--idle-timeout`, `--active-timeout`, `--dry-run`).
4. **Validate in `tests/test_phase8_collector.py`:** Generate a valid synthetic PCAP (TCP + UDP flows) using Python (`scapy` or raw struct PCAP writer), run `NFStreamCollector` on it, assert all **48** features are present, finite, and pass `/api/v1/detect/batch` (`200`) + DB persistence (`NetworkFlow`/`Alert`)!

---

## 10. Explicit Go / No-Go Recommendation
**Recommendation: GO (Conditional)**
- Proceed to Stage 8.2 using **NFStream + `CICIDS2017NFPlugin`**, with:
  1. **PCAP replay validation first** (unprivileged, reproducible) before live NIC testing (`CAP_NET_RAW`),
  2. **Strict unit/sentinel parity** (`µs` timestamps, payload bytes, `-1` TCP window sentinel, `0.0` clamp on zero-duration rates), and
  3. **Process isolation** (collector runs separately from Gunicorn/Flask and authenticates via `X-API-Key` to `/api/v1/detect/batch`).

**STOP: Waiting for your explicit approval before proceeding to Stage 8.2.**
