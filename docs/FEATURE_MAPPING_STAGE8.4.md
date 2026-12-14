# Stage 8.4: 48-Feature Mapping & Compatibility Reference

**Module:** [collectors/feature_extractor.py](file:///home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main/collectors/feature_extractor.py) (`CICIDS2017FeatureExtractor`, `FEATURE_COMPATIBILITY`)  
**Telemetry Producer:** `CICIDS2017NFPlugin` in [collectors/nfstream_collector.py](file:///home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main/collectors/nfstream_collector.py)  
**Target Schema:** Exact 48 ordered `selected_features` in [models/feature_config.json](file:///home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main/models/feature_config.json) and `DataPreprocessor.feature_columns` in `models/preprocessor.pkl`.

---

## Classification Definitions

- **Exact (`20` features):** Same semantics, unit, and mathematical calculation as `data/processed/train.csv`.
- **Equivalent (`3` features):** Mathematically equivalent for TCP (`doff * 4`); avoids CICFlowMeter's known UDP/non-TCP jNetPcap payload-offset bug by reporting true L4 header sizes (`8B` for UDP/ICMP, `0` for `min_seg_size_forward` on non-TCP).
- **Approximate (`25` features):** Observable from live/PCAP traffic via `CICIDS2017NFPlugin`, with documented resolution or formula differences:
  - *1 ms Timestamp Quantization (`13` IAT + `3` Rate + `6` Active/Idle):* NFStream `packet.time` has `1 ms` (`1000 µs`) granularity vs microsecond CICIDS2017 offline timestamps; sub-ms flow durations (`flow_duration_ms == 0`) clamp rates to `0.0` rather than `Inf` to stay finite.
  - *Clean Unique-Packet Dispersion (`3` All-Packet Length stats):* Computes `Average Packet Size` (`sum / N`) and `Packet Length Std`/`Variance` (`ddof=1`) over unique observed packets rather than replicating CICFlowMeter's `flowLengthStats` constructor quirk that double-counted packet `0` when packet `0` had non-zero payload.
- **Unavailable (`0` features):** All 48 features are derived from actual observed packets; missing `flow_stats` or TCP metadata triggers `FeatureExtractionError` instead of silent zero-filling.

---

## Complete 48-Feature Ordered Mapping

| # | Feature Name | Classification | Unit | Collector Source / Formula | Notes / Discrepancies |
|---:|---|---|---|---|---|
| 1 | `Destination Port` | Exact | port (`0–65535`) | `InternalFlowRecord.dst_port` (`0.0` for ICMP/ICMPv6) | Raises `FeatureExtractionError` if out of `[0, 65535]`. |
| 2 | `Total Length of Fwd Packets` | Exact | bytes | `flow_stats.fwd_pkt_len.total` | Sum of `packet.payload_size` for `direction == 0`. |
| 3 | `Total Length of Bwd Packets` | Exact | bytes | `flow_stats.bwd_pkt_len.total` | Sum of `packet.payload_size` for `direction == 1`. |
| 4 | `Fwd Packet Length Max` | Exact | bytes | `flow_stats.fwd_pkt_len.max` | `0.0` if 0 fwd packets. |
| 5 | `Fwd Packet Length Min` | Exact | bytes | `flow_stats.fwd_pkt_len.min` | `0.0` if 0 fwd packets. |
| 6 | `Fwd Packet Length Mean` | Exact | bytes | `flow_stats.fwd_pkt_len.mean` | Welford online mean. |
| 7 | `Fwd Packet Length Std` | Exact | bytes | `flow_stats.fwd_pkt_len.std` | Sample std (`ddof=1`, `0.0` if `< 2` pkts). |
| 8 | `Bwd Packet Length Min` | Exact | bytes | `flow_stats.bwd_pkt_len.min` | `0.0` if 0 bwd packets. |
| 9 | `Bwd Packet Length Mean` | Exact | bytes | `flow_stats.bwd_pkt_len.mean` | Welford online mean. |
| 10 | `Bwd Packet Length Std` | Exact | bytes | `flow_stats.bwd_pkt_len.std` | Sample std (`ddof=1`, `0.0` if `< 2` pkts). |
| 11 | `Flow Bytes/s` | Approximate | bytes/sec | `(fwd_total + bwd_total) / (flow_duration_ms / 1000.0)` | `1 ms` resolution; clamps `duration_ms == 0` to `0.0`. |
| 12 | `Flow IAT Mean` | Approximate | µs | `flow_stats.flow_iat_us.mean` | `(t_ms - prev_ms) * 1000.0`. |
| 13 | `Flow IAT Std` | Approximate | µs | `flow_stats.flow_iat_us.std` | Sample std (`ddof=1`) at `1 ms` resolution. |
| 14 | `Flow IAT Min` | Approximate | µs | `flow_stats.flow_iat_us.min` | Clamped `>= 0.0` (`train.csv` has rare `-1` artifacts). |
| 15 | `Fwd IAT Total` | Approximate | µs | `flow_stats.fwd_iat_us.total` | `0.0` if `< 2` fwd packets. |
| 16 | `Fwd IAT Mean` | Approximate | µs | `flow_stats.fwd_iat_us.mean` | `1 ms` quantization. |
| 17 | `Fwd IAT Std` | Approximate | µs | `flow_stats.fwd_iat_us.std` | Sample std (`ddof=1`). |
| 18 | `Fwd IAT Max` | Approximate | µs | `flow_stats.fwd_iat_us.max` | `1 ms` quantization. |
| 19 | `Fwd IAT Min` | Approximate | µs | `flow_stats.fwd_iat_us.min` | `1 ms` quantization. |
| 20 | `Bwd IAT Total` | Approximate | µs | `flow_stats.bwd_iat_us.total` | `0.0` if `< 2` bwd packets. |
| 21 | `Bwd IAT Mean` | Approximate | µs | `flow_stats.bwd_iat_us.mean` | `1 ms` quantization. |
| 22 | `Bwd IAT Std` | Approximate | µs | `flow_stats.bwd_iat_us.std` | Sample std (`ddof=1`). |
| 23 | `Bwd IAT Max` | Approximate | µs | `flow_stats.bwd_iat_us.max` | `1 ms` quantization. |
| 24 | `Bwd IAT Min` | Approximate | µs | `flow_stats.bwd_iat_us.min` | `1 ms` quantization. |
| 25 | `Fwd PSH Flags` | Exact | `{0.0, 1.0}` | `1.0 if (is_tcp and fwd_psh_flags > 0) else 0.0` | Verified `{0, 1}` max `1.0` across `train.csv`. |
| 26 | `Fwd Header Length` | Equivalent | bytes | `flow_stats.fwd_header_bytes` (`transport_size - payload_size`) | Exact TCP `doff * 4`; clean `8B` UDP/ICMP. |
| 27 | `Bwd Header Length` | Equivalent | bytes | `flow_stats.bwd_header_bytes` (`transport_size - payload_size`) | Exact TCP `doff * 4`; clean `8B` UDP/ICMP. |
| 28 | `Fwd Packets/s` | Approximate | pkts/sec | `fwd_packets / (flow_duration_ms / 1000.0)` | `1 ms` resolution; clamps `duration_ms == 0` to `0.0`. |
| 29 | `Bwd Packets/s` | Approximate | pkts/sec | `bwd_packets / (flow_duration_ms / 1000.0)` | `1 ms` resolution; clamps `duration_ms == 0` to `0.0`. |
| 30 | `Min Packet Length` | Exact | bytes | `flow_stats.all_pkt_len.min` | Across all flow packets. |
| 31 | `Packet Length Std` | Approximate | bytes | `flow_stats.all_pkt_len.std` | Unique-packet `ddof=1` (no pkt-0 double count). |
| 32 | `Packet Length Variance` | Approximate | bytes² | `flow_stats.all_pkt_len.var` | Unique-packet `ddof=1` (no pkt-0 double count). |
| 33 | `FIN Flag Count` | Exact | `{0.0, 1.0}` | `1.0 if (is_tcp and tcp_metadata.fin_count > 0) else 0.0` | Matches `{0, 1}` distribution in `train.csv`. |
| 34 | `PSH Flag Count` | Exact | `{0.0, 1.0}` | `1.0 if (is_tcp and tcp_metadata.psh_count > 0) else 0.0` | Matches `{0, 1}` distribution in `train.csv`. |
| 35 | `ACK Flag Count` | Exact | `{0.0, 1.0}` | `1.0 if (is_tcp and tcp_metadata.ack_count > 0) else 0.0` | Matches `{0, 1}` distribution in `train.csv`. |
| 36 | `URG Flag Count` | Exact | `{0.0, 1.0}` | `1.0 if (is_tcp and tcp_metadata.urg_count > 0) else 0.0` | Matches `{0, 1}` distribution in `train.csv`. |
| 37 | `Down/Up Ratio` | Exact | integer ratio | `float(bwd_packets // fwd_packets)` (`0.0` if `fwd == 0`) | Verified 0 non-integers across `train.csv`. |
| 38 | `Average Packet Size` | Approximate | bytes | `all_pkt_len.total / all_pkt_len.count` | Exact on TCP flows starting with 0-payload SYN. |
| 39 | `Init_Win_bytes_forward` | Exact | bytes (`-1` sentinel) | `tcp_metadata.init_win_fwd` (`-1.0` if non-TCP/unseen) | Preserves `-1` sentinel in `train.csv`. |
| 40 | `Init_Win_bytes_backward` | Exact | bytes (`-1` sentinel) | `tcp_metadata.init_win_bwd` (`-1.0` if non-TCP/unseen) | Preserves `-1` sentinel in `train.csv`. |
| 41 | `act_data_pkt_fwd` | Exact | count | `flow_stats.act_data_pkt_fwd` (`0.0` if non-TCP) | Forward TCP packets with `payload_size >= 1`. |
| 42 | `min_seg_size_forward` | Equivalent | bytes | `tcp_metadata.min_seg_size_fwd` (`0.0` if non-TCP) | Exact TCP `doff * 4`; avoids UDP offset bug. |
| 43 | `Active Mean` | Approximate | µs | `flow_stats.active_us.mean` | Bursts ended by `> 5,000,000 µs` gap (`ms` res). |
| 44 | `Active Std` | Approximate | µs | `flow_stats.active_us.std` | Sample std (`ddof=1`) across bursts. |
| 45 | `Active Max` | Approximate | µs | `flow_stats.active_us.max` | Maximum active burst duration. |
| 46 | `Active Min` | Approximate | µs | `flow_stats.active_us.min` | Minimum active burst duration. |
| 47 | `Idle Mean` | Approximate | µs | `flow_stats.idle_us.mean` | Mean gap duration `> 5,000,000 µs`. |
| 48 | `Idle Std` | Approximate | µs | `flow_stats.idle_us.std` | Sample std (`ddof=1`) of idle gaps. |
