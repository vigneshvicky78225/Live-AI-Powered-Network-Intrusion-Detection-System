"""
Phase 8 Stage 8.3 Tests: Real Network Flow Collection, Normalization,
Bounded Buffering, Backpressure, Failure Handling & Multi-Flow PCAP Validation.
"""

import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from collectors.config import CollectorConfig
from collectors.exceptions import CollectorPermissionError, CollectorRuntimeError
from collectors.flow_buffer import BoundedFlowBuffer
from collectors.models import CollectorState, InternalFlowRecord
from collectors.nfstream_collector import NFStreamCollector
from tests.test_nfstream_collector import _build_eth_ipv4_tcp


def _make_record(flow_id: str) -> InternalFlowRecord:
    return InternalFlowRecord(
        flow_id=flow_id,
        src_ip="192.168.1.10",
        dst_ip="10.0.0.5",
        src_port=50000,
        dst_port=80,
        protocol=6,
        protocol_name="TCP",
        flow_start_ms=1700000000000,
        flow_end_ms=1700000000500,
        flow_duration_ms=500,
        fwd_packets=3,
        bwd_packets=2,
        fwd_bytes=180,
        bwd_bytes=120,
        tcp_metadata={"tcp_syn_count": 1, "tcp_ack_count": 3},
        expiration_reason=0,
        is_incomplete=False,
        validation_errors=[],
        collector_id="test-collector",
        collected_at="2026-01-01T00:00:00Z",
    )


def _write_multi_flow_pcap(path: Path) -> None:
    """Write a libpcap file with 3 simultaneous interleaved bidirectional TCP flows."""
    global_hdr = struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
    # Interleave packets from 3 distinct 5-tuples across timestamps
    packets = [
        # Flow 1: 192.168.1.10:50001 -> 10.0.0.5:80 (SYN)
        (1700000001, 100000, _build_eth_ipv4_tcp("192.168.1.10", "10.0.0.5", 50001, 80, 0x02, 100, 0, 64240)),
        # Flow 2: 192.168.1.11:50002 -> 10.0.0.6:443 (SYN)
        (1700000001, 110000, _build_eth_ipv4_tcp("192.168.1.11", "10.0.0.6", 50002, 443, 0x02, 200, 0, 64240)),
        # Flow 3: 192.168.1.12:50003 -> 10.0.0.7:22 (SYN)
        (1700000001, 120000, _build_eth_ipv4_tcp("192.168.1.12", "10.0.0.7", 50003, 22, 0x02, 300, 0, 64240)),
        # Flow 1: SYN-ACK
        (1700000001, 130000, _build_eth_ipv4_tcp("10.0.0.5", "192.168.1.10", 80, 50001, 0x12, 1000, 101, 65160)),
        # Flow 2: SYN-ACK
        (1700000001, 140000, _build_eth_ipv4_tcp("10.0.0.6", "192.168.1.11", 443, 50002, 0x12, 2000, 201, 65160)),
        # Flow 3: SYN-ACK
        (1700000001, 150000, _build_eth_ipv4_tcp("10.0.0.7", "192.168.1.12", 22, 50003, 0x12, 3000, 301, 65160)),
        # Flow 1: PSH-ACK + FIN-ACK
        (1700000001, 160000, _build_eth_ipv4_tcp("192.168.1.10", "10.0.0.5", 50001, 80, 0x18, 101, 1001, 64240, b"GET / HTTP/1.1\r\n\r\n")),
        (1700000001, 170000, _build_eth_ipv4_tcp("10.0.0.5", "192.168.1.10", 80, 50001, 0x18, 1001, 119, 65160, b"HTTP/1.1 200 OK\r\n\r\n")),
        # Flow 2: PSH-ACK
        (1700000001, 180000, _build_eth_ipv4_tcp("192.168.1.11", "10.0.0.6", 50002, 443, 0x18, 201, 2001, 64240, b"CLIENTHELLO")),
        # Flow 3: PSH-ACK
        (1700000001, 190000, _build_eth_ipv4_tcp("192.168.1.12", "10.0.0.7", 50003, 22, 0x18, 301, 3001, 64240, b"SSH-2.0-OpenSSH")),
    ]
    with open(path, "wb") as f:
        f.write(global_hdr)
        for ts_sec, ts_usec, pkt in packets:
            f.write(struct.pack("<IIII", ts_sec, ts_usec, len(pkt), len(pkt)))
            f.write(pkt)


# ---------------------------------------------------------------------------
# 1. BoundedFlowBuffer & Backpressure Tests
# ---------------------------------------------------------------------------

def test_bounded_buffer_drop_oldest_backpressure():
    buf = BoundedFlowBuffer(max_size=2, backpressure_policy="drop_oldest")
    assert buf.put(_make_record("f1")) is True
    assert buf.put(_make_record("f2")) is True
    assert buf.put(_make_record("f3")) is True  # evicts f1

    stats = buf.stats()
    assert stats["current_size"] == 2
    assert stats["max_size"] == 2
    assert stats["enqueued"] == 3
    assert stats["dropped_backpressure"] == 1

    drained = buf.drain()
    assert [r.flow_id for r in drained] == ["f2", "f3"]
    assert buf.stats()["drained"] == 2
    assert buf.stats()["current_size"] == 0


def test_bounded_buffer_block_backpressure_timeout():
    buf = BoundedFlowBuffer(max_size=1, backpressure_policy="block", block_timeout=0.05)
    assert buf.put(_make_record("f1")) is True
    # Buffer is full; block policy times out and drops newest
    assert buf.put(_make_record("f2")) is False

    stats = buf.stats()
    assert stats["current_size"] == 1
    assert stats["dropped_backpressure"] == 1
    drained = buf.drain(max_items=1)
    assert [r.flow_id for r in drained] == ["f1"]


# ---------------------------------------------------------------------------
# 2. InternalFlowRecord Normalization & Validation Tests
# ---------------------------------------------------------------------------

def test_normalize_flow_marks_incomplete_when_not_expired(tmp_path: Path):
    pcap = tmp_path / "dummy.pcap"
    pcap.write_bytes(b"")
    cfg = CollectorConfig(mode="pcap", pcap_path=str(pcap))
    collector = NFStreamCollector(cfg)

    fake_flow = SimpleNamespace(
        id=42,
        src_ip="192.168.1.10",
        dst_ip="10.0.0.5",
        src_port=12345,
        dst_port=80,
        protocol=6,
        application_name="HTTP",
        bidirectional_first_seen_ms=1700000000000,
        bidirectional_last_seen_ms=1700000000250,
        bidirectional_duration_ms=250,
        src2dst_packets=2,
        dst2src_packets=1,
        src2dst_bytes=120,
        dst2src_bytes=60,
        expiration_id=-1,
        udps=SimpleNamespace(
            plugin_expired=False,
            min_seg_size_fwd=20,
            tcp_fin_count=0,
            tcp_syn_count=1,
            tcp_rst_count=0,
            tcp_psh_count=0,
            tcp_ack_count=2,
            tcp_urg_count=0,
            tcp_ece_count=0,
            tcp_cwr_count=0,
        ),
    )

    rec = collector.normalize_flow(fake_flow, index=0)
    assert rec.is_incomplete is True
    assert "flow_not_expired_by_plugin" in rec.validation_errors
    assert rec.tcp_metadata["syn_count"] == 1
    assert rec.tcp_metadata["min_seg_size_fwd"] == 20
    assert rec.timestamp_unit == "ms"


def test_normalize_flow_flags_malformed_fields(tmp_path: Path):
    pcap = tmp_path / "dummy.pcap"
    pcap.write_bytes(b"")
    cfg = CollectorConfig(mode="pcap", pcap_path=str(pcap))
    collector = NFStreamCollector(cfg)

    malformed_flow = SimpleNamespace(
        id=99,
        src_ip="not-an-ip",
        dst_ip="10.0.0.5",
        src_port=70000,  # out of range
        dst_port=80,
        protocol=6,
        bidirectional_first_seen_ms=100,
        bidirectional_last_seen_ms=50,
        bidirectional_duration_ms=-5,
        src2dst_packets=-1,
        dst2src_packets=0,
        src2dst_bytes=0,
        dst2src_bytes=0,
        expiration_id=0,
        udps=SimpleNamespace(plugin_expired=True),
    )

    rec = collector.normalize_flow(malformed_flow, index=0)
    assert rec.is_incomplete is True
    assert any("invalid_src_ip" in e for e in rec.validation_errors)
    assert any("invalid_src_port" in e for e in rec.validation_errors)
    assert "invalid_timestamps" in rec.validation_errors
    assert "negative_packet_count" in rec.validation_errors


# ---------------------------------------------------------------------------
# 3. Interface Retry Recovery & Permission Error Classification Tests
# ---------------------------------------------------------------------------

def test_interface_retry_recovers_from_transient_error():
    cfg = CollectorConfig(
        mode="interface",
        interface="lo",
        max_retries=2,
        retry_delay=0.01,
    )
    collector = NFStreamCollector(cfg)

    attempts = {"count": 0}
    valid_flow = SimpleNamespace(
        id=1,
        src_ip="127.0.0.1",
        dst_ip="127.0.0.1",
        src_port=40000,
        dst_port=8080,
        protocol=6,
        application_name="Unknown",
        bidirectional_first_seen_ms=1700000000000,
        bidirectional_last_seen_ms=1700000000100,
        bidirectional_duration_ms=100,
        src2dst_packets=2,
        dst2src_packets=2,
        src2dst_bytes=120,
        dst2src_bytes=120,
        expiration_id=0,
        udps=SimpleNamespace(plugin_expired=True, tcp_syn_count=1),
    )

    class FlakyStreamer:
        def __init__(self, **kwargs):
            attempts["count"] += 1

        def __iter__(self):
            if attempts["count"] == 1:
                raise RuntimeError("temporary ring buffer glitch")
            return iter([valid_flow])

    fake_nf = SimpleNamespace(__version__="6.6.0", NFPlugin=object, NFStreamer=FlakyStreamer)
    collector = NFStreamCollector(cfg, nfstream_module=fake_nf)
    records = collector.collect_internal(max_records=1)

    assert len(records) == 1
    health = collector.get_health()
    assert health.state == CollectorState.STOPPED.value
    assert health.restarts == 1
    assert health.flows_generated == 1


def test_interface_permission_error_not_retried():
    cfg = CollectorConfig(
        mode="interface",
        interface="lo",
        max_retries=3,
        retry_delay=0.01,
    )
    collector = NFStreamCollector(cfg)

    class DeniedStreamer:
        def __init__(self, **kwargs):
            pass

        def __iter__(self):
            raise ValueError("Unable to activate source")

    fake_nf = SimpleNamespace(__version__="6.6.0", NFPlugin=object, NFStreamer=DeniedStreamer)
    collector = NFStreamCollector(cfg, nfstream_module=fake_nf)
    with pytest.raises(CollectorPermissionError):
        collector.collect_internal()

    health = collector.get_health()
    assert health.state == CollectorState.ERROR.value
    assert health.restarts == 0


# ---------------------------------------------------------------------------
# 4. Real NFStream Multi-Flow Simultaneous Bidirectional PCAP Validation
# ---------------------------------------------------------------------------

def test_real_nfstream_multi_flow_simultaneous_bidirectional(tmp_path: Path):
    pcap = tmp_path / "multi_flow.pcap"
    _write_multi_flow_pcap(pcap)

    cfg = CollectorConfig(
        mode="pcap",
        pcap_path=str(pcap),
        buffer_size=100,
        backpressure_policy="drop_oldest",
    )
    collector = NFStreamCollector(cfg)
    records = collector.collect_internal()

    assert len(records) == 3
    dst_ports = {r.dst_port for r in records}
    assert dst_ports == {80, 443, 22}

    for rec in records:
        assert rec.protocol == 6
        assert rec.protocol_name == "TCP"
        assert rec.fwd_packets >= 2
        assert rec.bwd_packets >= 1
        assert rec.fwd_bytes > 0
        assert rec.bwd_bytes > 0
        assert rec.is_incomplete is False
        assert rec.validation_errors == []
        assert rec.tcp_metadata.get("syn_count", 0) >= 1
        assert rec.tcp_metadata.get("ack_count", 0) >= 1

    health = collector.get_health()
    assert health.state == CollectorState.STOPPED.value
    assert health.flows_generated == 3
    # collect_internal() drains the bounded buffer before returning
    assert health.buffer_size == 0
    assert collector.buffer.stats()["enqueued"] == 3
    assert collector.buffer.stats()["drained"] == 3
    assert health.incomplete_flows == 0
    assert health.malformed_flows == 0

    # Calling run() retains normalized records in the buffer until explicitly drained
    collector2 = NFStreamCollector(cfg)
    collector2.run()
    assert collector2.get_health().buffer_size == 3
    drained = collector2.drain_buffer()
    assert len(drained) == 3
    assert collector2.buffer.stats()["current_size"] == 0


# ---------------------------------------------------------------------------
# 5. Import Isolation Check
# ---------------------------------------------------------------------------

def test_stage3_collector_remains_isolated_from_flask_and_ml():
    code = (
        "import sys; "
        "from collectors import NFStreamCollector, BoundedFlowBuffer, InternalFlowRecord; "
        "blocked = [m for m in ('flask', 'ml.inference.model_manager', 'detection.detector') if m in sys.modules]; "
        "assert not blocked, f'Unexpected imports: {blocked}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
