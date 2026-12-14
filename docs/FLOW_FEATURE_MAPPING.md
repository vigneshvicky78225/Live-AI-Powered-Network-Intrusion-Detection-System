# Live Flow to 48-Feature Model Mapping

This document summarizes how `collectors/nfstream_collector.py` (`CICIDS2017NFPlugin`) and `collectors/feature_extractor.py` (`CICIDS2017FeatureExtractor`) convert live/PCAP network packets into the exact **48 ordered features** defined in `models/feature_config.json` and `models/preprocessor.pkl`.

For the complete row-by-row 48-feature table, see [FEATURE_MAPPING_STAGE8.4.md](file:///home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main/docs/FEATURE_MAPPING_STAGE8.4.md).

---

## 1. Compatibility Summary

| Classification | Count | Summary |
|---|---:|---|
| **Exact** | **20** | `Destination Port`, `Total Length of Fwd/Bwd Packets`, `Fwd Packet Length {Max,Min,Mean,Std}`, `Bwd Packet Length {Min,Mean,Std}`, `Fwd PSH Flags`, `Min Packet Length`, `{FIN,PSH,ACK,URG} Flag Count`, `Down/Up Ratio`, `Init_Win_bytes_{forward,backward}`, `act_data_pkt_fwd` |
| **Equivalent** | **3** | `Fwd Header Length`, `Bwd Header Length`, `min_seg_size_forward` (exact TCP `doff * 4`; clean `8B` UDP/ICMP headers and `0.0` non-TCP `min_seg_size_forward`) |
| **Approximate** | **25** | `Flow Bytes/s`, `Fwd/Bwd Packets/s` (3 rates), `Flow/Fwd/Bwd IAT *` (13 IATs at 1 ms quantization), `Packet Length Std/Variance`, `Average Packet Size` (3 unique-packet dispersion stats), `Active {Mean,Std,Max,Min}`, `Idle {Mean,Std}` (6 burst stats at 1 ms quantization) |
| **Unavailable** | **0** | Missing `flow_stats` or TCP metadata raises `FeatureExtractionError` explicitly instead of silent zero-filling |

---

## 2. Key Training-Data Parity Rules (`data/processed/train.csv`)

1. **Binary Flag Encoding (`{0.0, 1.0}`):** `FIN Flag Count`, `PSH Flag Count`, `ACK Flag Count`, `URG Flag Count`, and `Fwd PSH Flags` are encoded as `0.0` or `1.0` presence indicators (verified max `1.0` across all `1,749,680` training rows), while raw per-packet counts remain in `InternalFlowRecord.tcp_metadata`.
2. **Sample Standard Deviation (`ddof=1`):** Computed in O(1) memory per flow using Welford online accumulators (`0.0` when `n < 2`).
3. **`Init_Win_bytes_{forward,backward}` `-1` Sentinel:** Initialized to `-1` and preserved as `-1.0` for non-TCP or unseen directions.
4. **Millisecond-to-Microsecond Conversion:** NFStream packet timestamps (`ms`) are multiplied by `1000.0` to match CICIDS2017 microsecond units; sub-millisecond durations (`flow_duration_ms == 0`) clamp rates to `0.0` to guarantee finite inputs.
5. **No Refitting:** Extracted 48-feature DataFrames pass directly through `DataPreprocessor.transform()` from `models/preprocessor.pkl`.
