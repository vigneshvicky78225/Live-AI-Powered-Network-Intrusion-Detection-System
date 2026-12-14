"""
Phase 8 Stage 8.4 Tests: Model-Compatible 48-Feature Extraction,
Exact Schema/Order Preservation, Explicit Missing-Feature Validation,
Offline-Reference vs NFStream Comparison, and Preprocessor/Model Compatibility.
"""

import json
import math
import socket
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest

from collectors.config import CollectorConfig
from collectors.feature_extractor import (
    CICIDS2017FeatureExtractor,
    FEATURE_COMPATIBILITY,
    FeatureExtractionError,
)
from collectors.models import InternalFlowRecord
from collectors.nfstream_collector import NFStreamCollector
from ml.models.xgboost_classifier import XGBoostClassifier
from ml.preprocessing import DataPreprocessor
from tests.test_nfstream_collector import _build_eth_ipv4_tcp, _ip_checksum


def _build_eth_ipv4_udp(
    src_ip: str,
    dst_ip: str,
    src_port: int,
    dst_port: int,
    payload: bytes,
) -> bytes:
    eth = b"\x00\x11\x22\x33\x44\x55\x66\x77\x88\x99\xaa\xbb\x08\x00"
    src_b = socket.inet_aton(src_ip)
    dst_b = socket.inet_aton(dst_ip)
    udp_hdr = struct.pack("!HHHH", src_port, dst_port, 8 + len(payload), 0)
    total_len = 20 + len(udp_hdr) + len(payload)
    ip_no_csum = struct.pack(
        "!BBHHHBBH4s4s", 0x45, 0, total_len, 1, 0, 64, 17, 0, src_b, dst_b
    )
    ip_csum = _ip_checksum(ip_no_csum)
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s", 0x45, 0, total_len, 1, 0, 64, 17, ip_csum, src_b, dst_b
    )
    return eth + ip_hdr + udp_hdr + payload


def _build_eth_ipv4_tcp_with_opts(
    src_ip: str,
    dst_ip: str,
    src_port: int,
    dst_port: int,
    flags: int,
    seq: int,
    ack: int,
    window: int = 29200,
    tcp_options: bytes = b"\x02\x04\x05\xb4\x04\x02\x08\x0a\x00\x01\x02\x03",
    payload: bytes = b"",
) -> bytes:
    """Build Ethernet/IPv4/TCP frame with custom TCP options (aligned to 4 bytes)."""
    assert len(tcp_options) % 4 == 0
    doff_words = 5 + len(tcp_options) // 4
    eth = b"\x00\x11\x22\x33\x44\x55\x66\x77\x88\x99\xaa\xbb\x08\x00"
    src_b = socket.inet_aton(src_ip)
    dst_b = socket.inet_aton(dst_ip)
    tcp_hdr_no_csum = struct.pack(
        "!HHIIBBHHH",
        src_port,
        dst_port,
        seq,
        ack,
        doff_words << 4,
        flags,
        window,
        0,
        0,
    ) + tcp_options
    tcp_len = len(tcp_hdr_no_csum) + len(payload)
    pseudo = struct.pack("!4s4sBBH", src_b, dst_b, 0, 6, tcp_len)
    csum = _ip_checksum(pseudo + tcp_hdr_no_csum + payload)
    tcp_hdr = struct.pack(
        "!HHIIBBHHH",
        src_port,
        dst_port,
        seq,
        ack,
        doff_words << 4,
        flags,
        window,
        csum,
        0,
    ) + tcp_options
    total_len = 20 + tcp_len
    ip_no_csum = struct.pack(
        "!BBHHHBBH4s4s", 0x45, 0, total_len, 1, 0, 64, 6, 0, src_b, dst_b
    )
    ip_csum = _ip_checksum(ip_no_csum)
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s", 0x45, 0, total_len, 1, 0, 64, 6, ip_csum, src_b, dst_b
    )
    return eth + ip_hdr + tcp_hdr + payload


def _write_pcap(path: Path, packets: List[Tuple[int, int, bytes]]) -> None:
    global_hdr = struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
    with open(path, "wb") as f:
        f.write(global_hdr)
        for ts_sec, ts_usec, frame in packets:
            f.write(struct.pack("<IIII", ts_sec, ts_usec, len(frame), len(frame)))
            f.write(frame)


def _sample_std(vals: List[float]) -> float:
    if len(vals) < 2:
        return 0.0
    return float(np.std(vals, ddof=1))


def _sample_var(vals: List[float]) -> float:
    if len(vals) < 2:
        return 0.0
    return float(np.var(vals, ddof=1))


def _reference_extract_single_flow_from_pcap(path: Path) -> Dict[str, float]:
    """
    Independent pure-Python reference extractor reading microsecond libpcap
    records and IP/L4 headers directly from disk for comparison against NFStream.
    """
    raw = path.read_bytes()
    offset = 24
    pkts: List[Tuple[float, str, int, int, int, int, int, int]] = []
    while offset + 16 <= len(raw):
        ts_sec, ts_usec, incl_len, _orig = struct.unpack_from("<IIII", raw, offset)
        offset += 16
        frame = raw[offset : offset + incl_len]
        offset += incl_len
        t_us = ts_sec * 1_000_000.0 + ts_usec
        ip_pkt = frame[14:]
        ihl = (ip_pkt[0] & 0x0F) * 4
        ip_total = struct.unpack_from("!H", ip_pkt, 2)[0]
        proto = ip_pkt[9]
        src_ip = socket.inet_ntoa(ip_pkt[12:16])
        dst_port = struct.unpack_from("!H", ip_pkt, ihl + 2)[0]
        if proto == 6:
            l4_hdr = ((ip_pkt[ihl + 12] >> 4) & 0x0F) * 4
            flags = ip_pkt[ihl + 13]
            win = struct.unpack_from("!H", ip_pkt, ihl + 14)[0]
        else:
            l4_hdr = 8
            flags = 0
            win = -1
        payload_len = max(0, ip_total - ihl - l4_hdr)
        pkts.append((t_us, src_ip, dst_port, proto, l4_hdr, payload_len, flags, win))

    assert pkts
    initiator_ip = pkts[0][1]
    flow_dst_port = float(pkts[0][2]) if pkts[0][3] in (6, 17) else 0.0
    proto = pkts[0][3]

    fwd_lens, bwd_lens, all_lens = [], [], []
    fwd_times, bwd_times, all_times = [], [], []
    fwd_hdr, bwd_hdr = 0, 0
    fwd_psh, act_data_fwd = 0, 0
    fin_cnt = psh_cnt = ack_cnt = urg_cnt = 0
    init_win_fwd, init_win_bwd = -1, -1
    min_seg_fwd = 0

    for t_us, src_ip, _dp, p, l4_hdr, plen, flags, win in pkts:
        all_lens.append(float(plen))
        all_times.append(t_us)
        is_fwd = src_ip == initiator_ip
        if is_fwd:
            fwd_lens.append(float(plen))
            fwd_times.append(t_us)
            fwd_hdr += l4_hdr
            if p == 6:
                if plen >= 1:
                    act_data_fwd += 1
                if init_win_fwd == -1:
                    init_win_fwd = win
                if l4_hdr > 0 and (min_seg_fwd == 0 or l4_hdr < min_seg_fwd):
                    min_seg_fwd = l4_hdr
                if flags & 0x08:
                    fwd_psh += 1
        else:
            bwd_lens.append(float(plen))
            bwd_times.append(t_us)
            bwd_hdr += l4_hdr
            if p == 6 and init_win_bwd == -1:
                init_win_bwd = win
        if p == 6:
            if flags & 0x01:
                fin_cnt += 1
            if flags & 0x08:
                psh_cnt += 1
            if flags & 0x10:
                ack_cnt += 1
            if flags & 0x20:
                urg_cnt += 1

    flow_iat = [all_times[i] - all_times[i - 1] for i in range(1, len(all_times))]
    fwd_iat = [fwd_times[i] - fwd_times[i - 1] for i in range(1, len(fwd_times))]
    bwd_iat = [bwd_times[i] - bwd_times[i - 1] for i in range(1, len(bwd_times))]

    dur_sec = (all_times[-1] - all_times[0]) / 1_000_000.0
    total_bytes = sum(fwd_lens) + sum(bwd_lens)

    # 5s Active/Idle state machine
    active_bursts, idle_gaps = [], []
    a_start = a_end = all_times[0]
    for t_us in all_times[1:]:
        gap = t_us - a_end
        if gap > 5_000_000.0:
            if a_end - a_start > 0.0:
                active_bursts.append(a_end - a_start)
            idle_gaps.append(gap)
            a_start = a_end = t_us
        elif t_us > a_end:
            a_end = t_us

    return {
        "Destination Port": flow_dst_port,
        "Total Length of Fwd Packets": float(sum(fwd_lens)),
        "Total Length of Bwd Packets": float(sum(bwd_lens)),
        "Fwd Packet Length Max": max(fwd_lens) if fwd_lens else 0.0,
        "Fwd Packet Length Min": min(fwd_lens) if fwd_lens else 0.0,
        "Fwd Packet Length Mean": float(np.mean(fwd_lens)) if fwd_lens else 0.0,
        "Fwd Packet Length Std": _sample_std(fwd_lens),
        "Bwd Packet Length Min": min(bwd_lens) if bwd_lens else 0.0,
        "Bwd Packet Length Mean": float(np.mean(bwd_lens)) if bwd_lens else 0.0,
        "Bwd Packet Length Std": _sample_std(bwd_lens),
        "Flow Bytes/s": (total_bytes / dur_sec) if dur_sec > 0 else 0.0,
        "Flow IAT Mean": float(np.mean(flow_iat)) if flow_iat else 0.0,
        "Flow IAT Std": _sample_std(flow_iat),
        "Flow IAT Min": min(flow_iat) if flow_iat else 0.0,
        "Fwd IAT Total": float(sum(fwd_iat)) if fwd_iat else 0.0,
        "Fwd IAT Mean": float(np.mean(fwd_iat)) if fwd_iat else 0.0,
        "Fwd IAT Std": _sample_std(fwd_iat),
        "Fwd IAT Max": max(fwd_iat) if fwd_iat else 0.0,
        "Fwd IAT Min": min(fwd_iat) if fwd_iat else 0.0,
        "Bwd IAT Total": float(sum(bwd_iat)) if bwd_iat else 0.0,
        "Bwd IAT Mean": float(np.mean(bwd_iat)) if bwd_iat else 0.0,
        "Bwd IAT Std": _sample_std(bwd_iat),
        "Bwd IAT Max": max(bwd_iat) if bwd_iat else 0.0,
        "Bwd IAT Min": min(bwd_iat) if bwd_iat else 0.0,
        "Fwd PSH Flags": 1.0 if fwd_psh > 0 else 0.0,
        "Fwd Header Length": float(fwd_hdr),
        "Bwd Header Length": float(bwd_hdr),
        "Fwd Packets/s": (len(fwd_lens) / dur_sec) if dur_sec > 0 else 0.0,
        "Bwd Packets/s": (len(bwd_lens) / dur_sec) if dur_sec > 0 else 0.0,
        "Min Packet Length": min(all_lens) if all_lens else 0.0,
        "Packet Length Std": _sample_std(all_lens),
        "Packet Length Variance": _sample_var(all_lens),
        "FIN Flag Count": 1.0 if fin_cnt > 0 else 0.0,
        "PSH Flag Count": 1.0 if psh_cnt > 0 else 0.0,
        "ACK Flag Count": 1.0 if ack_cnt > 0 else 0.0,
        "URG Flag Count": 1.0 if urg_cnt > 0 else 0.0,
        "Down/Up Ratio": float(len(bwd_lens) // len(fwd_lens)) if fwd_lens else 0.0,
        "Average Packet Size": float(sum(all_lens) / len(all_lens)) if all_lens else 0.0,
        "Init_Win_bytes_forward": float(init_win_fwd) if proto == 6 else -1.0,
        "Init_Win_bytes_backward": float(init_win_bwd) if proto == 6 else -1.0,
        "act_data_pkt_fwd": float(act_data_fwd) if proto == 6 else 0.0,
        "min_seg_size_forward": float(min_seg_fwd) if proto == 6 else 0.0,
        "Active Mean": float(np.mean(active_bursts)) if active_bursts else 0.0,
        "Active Std": _sample_std(active_bursts),
        "Active Max": max(active_bursts) if active_bursts else 0.0,
        "Active Min": min(active_bursts) if active_bursts else 0.0,
        "Idle Mean": float(np.mean(idle_gaps)) if idle_gaps else 0.0,
        "Idle Std": _sample_std(idle_gaps),
    }


# ---------------------------------------------------------------------------
# 1. Exact 48-Feature Schema & Compatibility Matrix Checks
# ---------------------------------------------------------------------------

def test_feature_schema_matches_config_and_preprocessor():
    extractor = CICIDS2017FeatureExtractor()
    cfg = json.loads(Path("models/feature_config.json").read_text(encoding="utf-8"))
    prep = DataPreprocessor.load("models/preprocessor.pkl")

    assert len(extractor.feature_names) == 48
    assert extractor.feature_names == cfg["selected_features"]
    assert extractor.feature_names == list(prep.feature_columns)

    compat = extractor.get_compatibility_report()
    assert compat["total_features"] == 48
    assert sum(compat["summary_counts"].values()) == 48
    assert set(FEATURE_COMPATIBILITY.keys()) == set(extractor.feature_names)


# ---------------------------------------------------------------------------
# 2. Explicit Rejection of Missing/Malformed Telemetry (No Silent Guessing)
# ---------------------------------------------------------------------------

def test_missing_flow_stats_and_bad_port_rejected_explicitly():
    extractor = CICIDS2017FeatureExtractor()

    no_stats = InternalFlowRecord(
        flow_id="missing-1",
        src_ip="192.168.1.10",
        dst_ip="10.0.0.5",
        src_port=50000,
        dst_port=80,
        protocol=6,
        protocol_name="TCP",
        flow_start_ms=1000,
        flow_end_ms=1100,
        flow_duration_ms=100,
        fwd_packets=1,
        bwd_packets=1,
        fwd_bytes=40,
        bwd_bytes=40,
        tcp_metadata={"init_win_fwd": 64240, "init_win_bwd": 65160},
        flow_stats={},
    )
    with pytest.raises(FeatureExtractionError, match="flow_stats"):
        extractor.extract_features(no_stats)


def test_out_of_range_dst_port_rejected():
    extractor = CICIDS2017FeatureExtractor()
    # Grab a valid stats template from a quick record check
    bad_port = InternalFlowRecord(
        flow_id="bad-port",
        src_ip="192.168.1.10",
        dst_ip="10.0.0.5",
        src_port=50000,
        dst_port=70000,
        protocol=17,
        protocol_name="UDP",
        flow_start_ms=1000,
        flow_end_ms=1100,
        flow_duration_ms=100,
        fwd_packets=1,
        bwd_packets=0,
        fwd_bytes=40,
        bwd_bytes=0,
        flow_stats={
            k: ({"count": 0, "total": 0.0, "mean": 0.0, "std": 0.0, "var": 0.0, "min": 0.0, "max": 0.0}
                if k.endswith(("len", "us")) else 0)
            for k in (
                "fwd_pkt_len", "bwd_pkt_len", "all_pkt_len",
                "flow_iat_us", "fwd_iat_us", "bwd_iat_us", "active_us", "idle_us",
                "fwd_header_bytes", "bwd_header_bytes", "fwd_psh_flags", "act_data_pkt_fwd",
            )
        },
    )
    with pytest.raises(FeatureExtractionError, match="dst_port"):
        extractor.extract_features(bad_port)


# ---------------------------------------------------------------------------
# 3. Identical-Traffic Comparison: Offline Reference vs Live NFStream Collector
# ---------------------------------------------------------------------------

def test_tcp_ms_aligned_exact_parity_with_reference(tmp_path: Path):
    """
    On an integer-millisecond TCP flow with TCP options (SYN 32B hdr, data 20B hdr),
    all 48 features extracted via NFStreamCollector + CICIDS2017FeatureExtractor
    must match the independent reference calculation cleanly.
    """
    pcap = tmp_path / "tcp_exact.pcap"
    packets = [
        # Fwd SYN with 12B TCP options -> 32B TCP header, 0 payload
        (1700000000, 100000, _build_eth_ipv4_tcp_with_opts("192.168.1.10", "10.0.0.5", 50000, 443, 0x02, 100, 0, window=29200)),
        # Bwd SYN-ACK -> 20B TCP header, 0 payload
        (1700000000, 120000, _build_eth_ipv4_tcp("10.0.0.5", "192.168.1.10", 443, 50000, 0x12, 200, 101, window=65160)),
        # Fwd PSH-ACK -> 18B payload
        (1700000000, 150000, _build_eth_ipv4_tcp("192.168.1.10", "10.0.0.5", 50000, 443, 0x18, 101, 201, window=29200, payload=b"A" * 18)),
        # Fwd PSH-ACK -> 42B payload
        (1700000000, 200000, _build_eth_ipv4_tcp("192.168.1.10", "10.0.0.5", 50000, 443, 0x18, 119, 201, window=29200, payload=b"B" * 42)),
        # Bwd PSH-ACK -> 120B payload
        (1700000000, 260000, _build_eth_ipv4_tcp("10.0.0.5", "192.168.1.10", 443, 50000, 0x18, 201, 161, window=65160, payload=b"C" * 120)),
        # Fwd FIN-ACK -> 0B payload
        (1700000000, 310000, _build_eth_ipv4_tcp("192.168.1.10", "10.0.0.5", 50000, 443, 0x11, 161, 321, window=29200)),
    ]
    _write_pcap(pcap, packets)

    ref = _reference_extract_single_flow_from_pcap(pcap)
    collector = NFStreamCollector(CollectorConfig(mode="pcap", pcap_path=str(pcap)))
    records = collector.collect_internal()
    assert len(records) == 1

    extractor = CICIDS2017FeatureExtractor()
    live = extractor.extract_features(records[0], reject_incomplete=True)
    assert list(live.keys()) == extractor.feature_names
    assert len(live) == 48

    for feat in extractor.feature_names:
        assert math.isclose(live[feat], ref[feat], rel_tol=1e-9, abs_tol=1e-9), (
            f"Mismatch for {feat}: live={live[feat]} vs ref={ref[feat]}"
        )


def test_active_idle_burst_and_subms_quantization_comparison(tmp_path: Path):
    """
    Verify Active/Idle state machine on >5s bursts and honestly quantify
    NFStream's 1ms quantization effect on sub-millisecond IAT/rates.
    """
    pcap = tmp_path / "active_idle_subms.pcap"
    packets = [
        # Burst 1: t = 0.000s, +500 us (sub-ms!), +10ms -> burst=10ms
        (1700000000, 0, _build_eth_ipv4_tcp("192.168.1.10", "10.0.0.5", 51000, 80, 0x02, 1, 0)),
        (1700000000, 500, _build_eth_ipv4_tcp("10.0.0.5", "192.168.1.10", 80, 51000, 0x12, 1, 2)),
        (1700000000, 10_000, _build_eth_ipv4_tcp("192.168.1.10", "10.0.0.5", 51000, 80, 0x18, 2, 2, payload=b"GET /")),
        # Idle gap 1: 6.000s (> 5s) -> Active=10ms, Idle=6.000s
        (1700000006, 10_000, _build_eth_ipv4_tcp("192.168.1.10", "10.0.0.5", 51000, 80, 0x18, 7, 2, payload=b"POST")),
        (1700000006, 30_000, _build_eth_ipv4_tcp("10.0.0.5", "192.168.1.10", 80, 51000, 0x18, 2, 11, payload=b"OK")),
        # Idle gap 2: 8.000s (> 5s) -> Active=20ms, Idle=8.000s
        (1700000014, 30_000, _build_eth_ipv4_tcp("192.168.1.10", "10.0.0.5", 51000, 80, 0x11, 11, 4)),
    ]
    _write_pcap(pcap, packets)

    ref = _reference_extract_single_flow_from_pcap(pcap)
    collector = NFStreamCollector(CollectorConfig(mode="pcap", pcap_path=str(pcap)))
    records = collector.collect_internal()
    assert len(records) == 1

    extractor = CICIDS2017FeatureExtractor()
    live = extractor.extract_features(records[0])

    # Active and Idle stats match 1ms timestamps accurately (>5s bursts)
    assert math.isclose(live["Active Mean"], 15_000.0, abs_tol=1e-6)
    assert math.isclose(live["Active Min"], 10_000.0, abs_tol=1e-6)
    assert math.isclose(live["Active Max"], 20_000.0, abs_tol=1e-6)
    assert math.isclose(live["Idle Mean"], 7_000_000.0, abs_tol=1e-6)
    assert live["Idle Std"] > 0.0

    # Sub-ms packet #2 at 500 us is quantized to 0 ms in NFStream:
    assert ref["Flow IAT Min"] == 500.0
    assert live["Flow IAT Min"] == 0.0


def test_udp_flow_sentinel_and_model_preprocessing_compatibility(tmp_path: Path):
    """
    Verify UDP flow produces -1 Init_Win sentinels, 8B UDP headers, valid (N, 48)
    DataPreprocessor output, and clean XGBoost binary/multiclass inference input.
    """
    pcap = tmp_path / "udp_dns.pcap"
    packets = [
        (1700000000, 100000, _build_eth_ipv4_udp("192.168.1.10", "8.8.8.8", 55555, 53, b"QUERY1234567")),
        (1700000000, 115000, _build_eth_ipv4_udp("8.8.8.8", "192.168.1.10", 53, 55555, b"RESPONSE_PAYLOAD_XYZ")),
    ]
    _write_pcap(pcap, packets)

    collector = NFStreamCollector(CollectorConfig(mode="pcap", pcap_path=str(pcap)))
    records = collector.collect_internal()
    assert len(records) == 1

    extractor = CICIDS2017FeatureExtractor()
    feats = extractor.extract_features(records[0])
    assert feats["Destination Port"] == 53.0
    assert feats["Init_Win_bytes_forward"] == -1.0
    assert feats["Init_Win_bytes_backward"] == -1.0
    assert feats["Fwd Header Length"] == 8.0
    assert feats["Bwd Header Length"] == 8.0
    assert feats["min_seg_size_forward"] == 0.0
    assert feats["act_data_pkt_fwd"] == 0.0
    assert feats["Total Length of Fwd Packets"] == 12.0
    assert feats["Total Length of Bwd Packets"] == 20.0

    # Transform using real saved DataPreprocessor without refitting
    prep = DataPreprocessor.load("models/preprocessor.pkl")
    X_scaled = extractor.transform_with_preprocessor(records, preprocessor=prep)
    assert X_scaled.shape == (1, 48)
    assert np.all(np.isfinite(X_scaled))

    # Offline model input compatibility check (no Flask / detection API call)
    xgb_bin = XGBoostClassifier.load("models/xgboost_binary_model.pkl")
    probs_bin = xgb_bin.predict_proba(X_scaled)
    assert probs_bin.shape == (1, 2)
    assert np.all(np.isfinite(probs_bin))
    assert math.isclose(float(probs_bin.sum()), 1.0, rel_tol=1e-5)

    xgb_multi = XGBoostClassifier.load("models/xgboost_model.pkl")
    probs_multi = xgb_multi.predict_proba(X_scaled)
    assert probs_multi.shape == (1, 15)
    assert np.all(np.isfinite(probs_multi))
    assert math.isclose(float(probs_multi.sum()), 1.0, rel_tol=1e-5)


def test_feature_extractor_imports_isolated_from_flask_and_detector():
    code = (
        "import sys; "
        "from collectors.feature_extractor import CICIDS2017FeatureExtractor; "
        "blocked = [m for m in ('flask', 'ml.inference.model_manager', 'detection.detector') if m in sys.modules]; "
        "assert not blocked, f'Unexpected imports: {blocked}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
