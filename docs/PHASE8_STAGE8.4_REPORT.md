# Phase 8 — Stage 8.4: Model-Compatible Feature Extraction Report

**Project:** AI-Powered Network Intrusion Detection System (AI-NIDS)  
**Stage:** Phase 8 — Stage 8.4 (Model-Compatible Feature Extraction)  
**Status:** Implemented and Verified (Offline Reference Parity, Saved `DataPreprocessor` Integration, Offline Model Input Compatibility, and Full Regression Suite Passed; Live Flows Not Yet Connected to Production API)

---

## 1. Deliverables Summary

| Deliverable | Path / Artifact | Role |
|---|---|---|
| Online Telemetry Extension | `collectors/nfstream_collector.py`, `collectors/models.py` | Enhanced `CICIDS2017NFPlugin` with O(1)-memory Welford (`ddof=1`) length, IAT (`µs`), L4 header bytes, `act_data_pkt_fwd`, directional `Fwd PSH Flags`, and 5s Active/Idle burst tracking; preserved in `InternalFlowRecord.flow_stats` |
| Dedicated Feature Extractor | `collectors/feature_extractor.py`, `collectors/__init__.py` | `CICIDS2017FeatureExtractor`, `FEATURE_COMPATIBILITY`, `FeatureExtractionError` mapping `InternalFlowRecord` telemetry to exact ordered 48 features and integrating `DataPreprocessor.transform()` without refitting |
| Per-Feature Mapping Reference | `docs/FEATURE_MAPPING_STAGE8.4.md` | Exact 48-feature schema order, mathematical sources, units, and semantic notes |
| Automated Validation Tests | `tests/test_phase8_stage4.py` | 7 tests verifying 48-feature order/schema match, explicit rejection of missing telemetry, reference vs live NFStream comparison, `DataPreprocessor` transform shape `(N, 48)`, XGBoost offline input compatibility, and import isolation |
| Stage 8.4 Report | `docs/PHASE8_STAGE8.4_REPORT.md` | Comparison measurements, discrepancy analysis, compatibility counts, and verification results |

---

## 2. Empirical Schema Verification Against Training Data (`data/processed/train.csv`)

Inspecting the actual `1,749,680` training rows in `data/processed/train.csv` and `models/preprocessor.pkl` confirmed three critical domain conventions that `CICIDS2017FeatureExtractor` reproduces explicitly:

1. **Binary Flag Indicators (`{0.0, 1.0}`):** Across all `1,749,680` rows of `train.csv`, `FIN Flag Count`, `PSH Flag Count`, `ACK Flag Count`, `URG Flag Count`, and `Fwd PSH Flags` have maximum value `1.0` (strictly `{0.0, 1.0}` presence encoding rather than raw packet sums). Raw per-packet flag counts remain preserved in `InternalFlowRecord.tcp_metadata`, while `CICIDS2017FeatureExtractor` emits `1.0 if count > 0 else 0.0` to match the trained scaler and models.
2. **Integer `Down/Up Ratio`:** Across all `1,749,680` training rows, `0` non-integer values occur (`bwd_packets // fwd_packets`, `0.0` if `fwd_packets == 0`).
3. **Sample Standard Deviation (`ddof=1`):** Verified on two-packet DNS/TCP flows in `train.csv` (`Packet Length Variance`, `Packet Length Std`) that Apache Commons Math sample variance (`n - 1`) is used.
4. **CICFlowMeter Packet-0 Double-Count Quirk (`flowLengthStats`):** Verified in `train.csv` DNS rows (e.g., `[48, 80]` producing `Average Packet Size = 88.0` and `Packet Length Variance = 341.33334`) that Java CICFlowMeter double-counted packet `0` in `flowLengthStats`. Our extractor computes mathematically clean unique-packet statistics (`sum / N` and `ddof=1` over unique packets), matching CICIDS2017 exactly on TCP flows whose packet `0` is a 0-payload `SYN` while explicitly marking `Average Packet Size`, `Packet Length Std`, and `Packet Length Variance` as **Approximate**.

---

## 3. 48-Feature Compatibility Summary

Verified via `CICIDS2017FeatureExtractor.get_compatibility_report()` (see `docs/FEATURE_MAPPING_STAGE8.4.md` for all 48 individual rows):

| Classification | Count | Features |
|---|---:|---|
| **Exact** | **20** | `Destination Port`, `Total Length of Fwd Packets`, `Total Length of Bwd Packets`, `Fwd Packet Length {Max,Min,Mean,Std}` (4), `Bwd Packet Length {Min,Mean,Std}` (3), `Fwd PSH Flags`, `Min Packet Length`, `{FIN,PSH,ACK,URG} Flag Count` (4), `Down/Up Ratio`, `Init_Win_bytes_{forward,backward}` (2), `act_data_pkt_fwd` |
| **Equivalent** | **3** | `Fwd Header Length`, `Bwd Header Length`, `min_seg_size_forward` (Exact TCP `doff * 4`; reports clean `8B` UDP/ICMP headers and `0.0` `min_seg_size_forward` on non-TCP instead of CICFlowMeter's UDP payload offset artifact) |
| **Approximate** | **25** | `Flow Bytes/s`, `Fwd Packets/s`, `Bwd Packets/s` (3 rates: `1 ms` precision & `0.0` clamp when `duration_ms == 0`), `Flow IAT {Mean,Std,Min}` (3), `Fwd IAT *` (5), `Bwd IAT *` (5), `Packet Length Std`, `Packet Length Variance`, `Average Packet Size` (3), `Active {Mean,Std,Max,Min}` (4), `Idle {Mean,Std}` (2) |
| **Unavailable** | **0** | None — all 48 model features are derived from actual observed packets; missing `flow_stats` raises `FeatureExtractionError` explicitly |

---

## 4. Identical-Traffic Comparison: Offline Reference vs Live NFStream Collector

Because the repository contains offline CICIDS2017 CSVs rather than raw CICIDS2017 `.pcap` captures, we compared an independent pure-Python microsecond packet-level reference extractor (`_reference_extract_single_flow_from_pcap` in `tests/test_phase8_stage4.py`) against `NFStreamCollector` + `CICIDS2017FeatureExtractor` on **identical PCAP files** and transformed outputs through `DataPreprocessor.load("models/preprocessor.pkl")`:

| Scenario | Exact Matches (tol `1e-9`) | Max Abs Diff | Preprocessed Shape & Range | Observed Discrepancies |
|---|---:|---:|---|---|
| **TCP Millisecond-Aligned** (6 pkts, 32B SYN opts + 20B data/FIN) | **48 / 48** | **0.0** | `(1, 48)`, `z ∈ [-1.0258, 7.0140]`, `0` NaN/Inf | None (`0.0` diff across all 48 features) |
| **TCP Sub-ms + Active/Idle Bursts** (500 µs gap, 6s & 8s idle gaps) | **42 / 48** | **500.0 µs** | `(1, 48)`, `z ∈ [-1.0258, 6.9115]`, `0` NaN/Inf | `Flow IAT Min`: `500.0 -> 0.0` (`-500.0`); `Flow IAT Std`: `+0.305`; `Bwd IAT {Total,Mean,Max,Min}`: `+500.0` |
| **UDP DNS-like Flow** (2 pkts, port 53) | **48 / 48** | **0.0** | `(1, 48)`, `z ∈ [-0.6754, 0.4426]`, `0` NaN/Inf | None (`Init_Win_bytes_* = -1.0`, `Fwd/Bwd Header Length = 8.0`) |

### Discrepancy Investigation
1. **Why 6 IAT features differed in the sub-millisecond scenario:** Packet #2 arrived `500 µs` after packet #1. NFStream stores `NFPacket.time` as an integer millisecond timestamp (`uint64_t ms`), truncating `1700000000.000500 s` into the same `ms` bucket as packet #1 (`delta_ms = 0 -> 0.0 µs` instead of `500.0 µs`), shifting subsequent backward packet delta by `+500.0 µs`.
2. **Impact & Boundary Check:** All `Active *` (`Mean=15000 µs`, `Min=10000 µs`, `Max=20000 µs`) and `Idle *` (`Mean=7000000 µs`) features matched accurately on `> 5s` burst boundaries, and all `DataPreprocessor` outputs produced finite `(N, 48)` arrays cleanly compatible with `XGBoostClassifier.predict_proba()`.

---

## 5. Regression & Verification Results

- **Bytecode Compilation:** `.venv/bin/python -m compileall -q collectors` exited with code `0`.
- **Collector & Stage 8.4 Suite:** `.venv/bin/python -m pytest tests/test_collector_config.py tests/test_collector_lifecycle.py tests/test_nfstream_collector.py tests/test_phase8_stage3.py tests/test_phase8_stage4.py -v` -> **33 passed in 37.60s**.
- **Full Regression Suite:** `.venv/bin/python -m pytest -q --tb=short` -> **141 passed, 268 warnings in 222.62s (0 failed, 0 skipped)**.
- **CSV Pipeline & Model Artifact Integrity:** `models/feature_config.json`, `models/preprocessor.pkl`, trained XGBoost/Autoencoder models, and `ml/preprocessing/preprocessor.py` were not modified.
- **API & Pipeline Isolation:** `test_feature_extractor_imports_isolated_from_flask_and_detector` verified `collectors.feature_extractor` does not import `flask`, `ml.inference.model_manager`, or `detection.detector`. No flows are sent to `/api/v1/detect` yet.

**Ready for user review and approval before proceeding to the next stage.**
