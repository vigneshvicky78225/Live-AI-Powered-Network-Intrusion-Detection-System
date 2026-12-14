"""
NFStream Collector Real PCAP Replay, Flow Schema & Isolation Tests (Stage 8.2).
Distinguishes mocked unit checks from actual NFStream PCAP execution.
"""

import json
import socket
import struct
import subprocess
import sys
from pathlib import Path

from collectors.config import CollectorConfig
from collectors.models import CollectorState, RawFlowRecord
from collectors.nfstream_collector import NFStreamCollector


def _ip_checksum(data: bytes) -> int:
    if len(data) % 2 == 1:
        data += b"\x00"
    s = sum(struct.unpack("!%dH" % (len(data) // 2), data))
    s = (s >> 16) + (s & 0xFFFF)
    s += s >> 16
    return ~s & 0xFFFF


def _build_eth_ipv4_tcp(
    src_ip: str,
    dst_ip: str,
    src_port: int,
    dst_port: int,
    flags: int,
    seq: int,
    ack: int,
    window: int = 64240,
    payload: bytes = b"",
) -> bytes:
    eth = b"\x00\x11\x22\x33\x44\x55\x66\x77\x88\x99\xaa\xbb\x08\x00"
    tcp_hdr_no_csum = struct.pack(
        "!HHIIBBHHH",
        src_port,
        dst_port,
        seq,
        ack,
        5 << 4,  # 20-byte TCP header
        flags,
        window,
        0,
        0,
    )
    src_b = socket.inet_aton(src_ip)
    dst_b = socket.inet_aton(dst_ip)
    tcp_len = len(tcp_hdr_no_csum) + len(payload)
    pseudo = struct.pack("!4s4sBBH", src_b, dst_b, 0, 6, tcp_len)
    csum = _ip_checksum(pseudo + tcp_hdr_no_csum + payload)
    tcp_hdr = struct.pack(
        "!HHIIBBHHH",
        src_port,
        dst_port,
        seq,
        ack,
        5 << 4,
        flags,
        window,
        csum,
        0,
    )
    total_len = 20 + tcp_len
    ip_hdr_no_csum = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        total_len,
        1,
        0,
        64,
        6,
        0,
        src_b,
        dst_b,
    )
    ip_csum = _ip_checksum(ip_hdr_no_csum)
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        total_len,
        1,
        0,
        64,
        6,
        ip_csum,
        src_b,
        dst_b,
    )
    return eth + ip_hdr + tcp_hdr + payload


def _write_synthetic_pcap(path: Path) -> None:
    """Write a valid libpcap file with a bidirectional TCP flow (synthetic test traffic)."""
    global_hdr = struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
    packets = [
        (1700000000, 100000, _build_eth_ipv4_tcp("192.168.1.10", "10.0.0.5", 50000, 80, 0x02, 100, 0, 64240)),
        (1700000000, 120000, _build_eth_ipv4_tcp("10.0.0.5", "192.168.1.10", 80, 50000, 0x12, 200, 101, 65160)),
        (1700000000, 140000, _build_eth_ipv4_tcp("192.168.1.10", "10.0.0.5", 50000, 80, 0x18, 101, 201, 64240, b"GET / HTTP/1.1\r\n\r\n")),
        (1700000000, 180000, _build_eth_ipv4_tcp("192.168.1.10", "10.0.0.5", 50000, 80, 0x11, 119, 201, 64240)),
    ]
    with open(path, "wb") as f:
        f.write(global_hdr)
        for ts_sec, ts_usec, frame in packets:
            f.write(struct.pack("<IIII", ts_sec, ts_usec, len(frame), len(frame)))
            f.write(frame)


class TestNFStreamCollector:
    def test_real_nfstream_pcap_replay_and_plugin_lifecycle(self, tmp_path):
        """Real NFStream execution against a locally generated synthetic PCAP."""
        pcap = tmp_path / "synthetic_tcp.pcap"
        _write_synthetic_pcap(pcap)

        cfg = CollectorConfig(mode="pcap", pcap_path=str(pcap), idle_timeout=30, active_timeout=120)
        collector = NFStreamCollector(cfg)
        collector.initialize()
        records = collector.run()

        assert collector.state == CollectorState.STOPPED
        assert len(records) == 1
        rec = records[0]
        assert isinstance(rec, RawFlowRecord)
        assert rec.src_ip == "192.168.1.10"
        assert rec.dst_ip == "10.0.0.5"
        assert rec.src_port == 50000
        assert rec.dst_port == 80
        assert rec.ip_protocol == 6
        assert rec.fwd_packets == 3
        assert rec.bwd_packets == 1
        assert rec.timestamp_unit == "ms"
        assert rec.plugin_metadata.get("plugin_initialized") is True
        assert rec.plugin_metadata.get("plugin_expired") is True
        assert rec.plugin_metadata.get("init_win_fwd_seen") == 64240
        assert rec.plugin_metadata.get("init_win_bwd_seen") == 65160

        serialized = json.dumps(rec.to_dict())
        assert "192.168.1.10" in serialized

    def test_collector_imports_without_flask_or_ml_models(self):
        """Verify collector runs completely isolated from Flask, ModelManager, and DetectionEngine."""
        code = (
            "import sys; "
            "from collectors.nfstream_collector import NFStreamCollector; "
            "from collectors.config import CollectorConfig; "
            "assert 'flask' not in sys.modules; "
            "assert 'ml.inference.model_manager' not in sys.modules; "
            "assert 'detection.detector' not in sys.modules; "
            "print('ISOLATED_OK')"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        assert "ISOLATED_OK" in proc.stdout

    def test_cli_runner_pcap_replay(self, tmp_path):
        pcap = tmp_path / "cli_tcp.pcap"
        out_json = tmp_path / "flows.json"
        _write_synthetic_pcap(pcap)

        proc = subprocess.run(
            [
                sys.executable,
                "scripts/run_live_collector.py",
                "--mode",
                "pcap",
                "--pcap",
                str(pcap),
                "--output",
                str(out_json),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "Wrote 1 flow(s)" in proc.stdout
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["flow_count"] == 1
        assert data["health"]["state"] == "STOPPED"
