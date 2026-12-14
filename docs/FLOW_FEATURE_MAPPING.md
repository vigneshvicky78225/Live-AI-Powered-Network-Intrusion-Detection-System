# Live Flow-to-Model Feature Mapping Overview

AI-NIDS expects the **exact 48 ordered features** defined in `models/feature_config.json` and `models/preprocessor.pkl`.

The adapter `CICIDS2017FeatureExtractor` (`collectors/feature_extractor.py`) transforms `InternalFlowRecord` telemetry produced by `CICIDS2017NFPlugin` (`collectors/nfstream_collector.py`) into this 48-feature schema without refitting the scaler or guessing missing fields.

## Compatibility Breakdown
- **Exact (`20` features):** Direct parity with `data/processed/train.csv` (`Destination Port`, `Total Length of Fwd/Bwd Packets`, `Fwd Packet Length {Max,Min,Mean,Std}`, `Bwd Packet Length {Min,Mean,Std}`, `Fwd PSH Flags`, `Min Packet Length`, `{FIN,PSH,ACK,URG} Flag Count` binary `{0,1}` indicators, `Down/Up Ratio` integer floor, `Init_Win_bytes_{forward,backward}` `-1` sentinel, `act_data_pkt_fwd`).
- **Equivalent (`3` features):** `Fwd Header Length`, `Bwd Header Length`, `min_seg_size_forward` (exact TCP `doff * 4`; clean `8B` UDP/ICMP headers and `0.0` `min_seg_size_forward` on non-TCP).
- **Approximate (`25` features):**
  - **16 Temporal & Rate Features** (`Flow Bytes/s`, `Fwd/Bwd Packets/s`, `Flow/Fwd/Bwd IAT *`): NFStream `packet.time` has `1 ms` (`1000 µs`) granularity; sub-ms flow durations (`duration_ms == 0`) clamp rates to `0.0` instead of `Inf`.
  - **3 All-Packet Dispersion Features** (`Packet Length Std`, `Packet Length Variance`, `Average Packet Size`): Unique-packet `ddof=1` and `sum / N` (avoids CICFlowMeter's packet-0 double-count quirk).
  - **6 Active/Idle Features** (`Active {Mean,Std,Max,Min}`, `Idle {Mean,Std}`): `5,000,000 µs` inactivity state machine at `1 ms` resolution.
- **Unavailable (`0` features):** None. Missing `flow_stats` or invalid ports raise `FeatureExtractionError`.

For the complete 48-row feature-by-feature table, see [docs/FEATURE_MAPPING_STAGE8.4.md](file:///home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main/docs/FEATURE_MAPPING_STAGE8.4.md).
