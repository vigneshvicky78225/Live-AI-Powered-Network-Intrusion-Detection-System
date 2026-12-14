"""
Lifecycle and error-handling tests for NFStreamCollector (Stage 8.2, mocked NFStream).
"""

import signal
from types import SimpleNamespace
import pytest

from collectors.config import CollectorConfig
from collectors.exceptions import (
    CollectorDependencyError,
    CollectorPermissionError,
    CollectorRuntimeError,
)
from collectors.models import CollectorState
from collectors.nfstream_collector import NFStreamCollector


class _FakeNFPlugin:
    pass


class _FakeFlow:
    def __init__(self, idx=0):
        self.id = idx
        self.src_ip = "192.168.1.10"
        self.dst_ip = "10.0.0.5"
        self.src_port = 54321
        self.dst_port = 443
        self.protocol = 6
        self.application_name = "TLS"
        self.bidirectional_first_seen_ms = 1700000000000
        self.bidirectional_last_seen_ms = 1700000000500
        self.bidirectional_duration_ms = 500
        self.src2dst_packets = 3
        self.dst2src_packets = 2
        self.src2dst_bytes = 200
        self.dst2src_bytes = 400
        self.udps = SimpleNamespace(
            plugin_initialized=True,
            plugin_expired=True,
            packets_seen=5,
            init_win_fwd_seen=64240,
            init_win_bwd_seen=65160,
        )


def _make_cfg(tmp_path):
    pcap = tmp_path / "dummy.pcap"
    pcap.write_bytes(b"\xd4\xc3\xb2\xa1" + b"\x00" * 20)
    return CollectorConfig(mode="pcap", pcap_path=str(pcap))


class TestCollectorLifecycle:
    def test_successful_startup_and_shutdown(self, tmp_path):
        class _Streamer:
            def __init__(self, **_kw):
                self.stopped = False

            def __iter__(self):
                return iter([_FakeFlow(0), _FakeFlow(1)])

            def stop(self):
                self.stopped = True

        fake_nf = SimpleNamespace(__version__="6.6.0", NFPlugin=_FakeNFPlugin, NFStreamer=_Streamer)
        collector = NFStreamCollector(_make_cfg(tmp_path), nfstream_module=fake_nf)
        collector.initialize()
        records = collector.run()
        assert len(records) == 2
        assert collector.state == CollectorState.STOPPED
        health = collector.get_health()
        assert health.flows_generated == 2
        assert health.packets_observed == 10

    def test_repeated_shutdown_is_idempotent(self, tmp_path):
        class _Streamer:
            def __init__(self, **_kw):
                self.stop_calls = 0

            def __iter__(self):
                return iter([])

            def stop(self):
                self.stop_calls += 1

        fake_nf = SimpleNamespace(__version__="6.6.0", NFPlugin=_FakeNFPlugin, NFStreamer=_Streamer)
        collector = NFStreamCollector(_make_cfg(tmp_path), nfstream_module=fake_nf)
        collector.initialize()
        collector.stop()
        collector.stop()
        assert collector.state == CollectorState.STOPPED

    def test_sigint_handler_stops_collector(self, tmp_path):
        class _Streamer:
            def __init__(self, **_kw):
                pass

            def __iter__(self):
                return iter([])

            def stop(self):
                pass

        fake_nf = SimpleNamespace(__version__="6.6.0", NFPlugin=_FakeNFPlugin, NFStreamer=_Streamer)
        collector = NFStreamCollector(_make_cfg(tmp_path), nfstream_module=fake_nf)
        collector.initialize()
        prev_int = signal.getsignal(signal.SIGINT)
        try:
            collector.install_signal_handlers()
            handler = signal.getsignal(signal.SIGINT)
            handler(signal.SIGINT, None)
            assert collector.state == CollectorState.STOPPED
        finally:
            signal.signal(signal.SIGINT, prev_int)

    def test_unsupported_nfstream_version_raises(self, tmp_path):
        fake_nf = SimpleNamespace(__version__="5.0.0", NFPlugin=_FakeNFPlugin, NFStreamer=object)
        collector = NFStreamCollector(_make_cfg(tmp_path), nfstream_module=fake_nf)
        with pytest.raises(CollectorDependencyError):
            collector.initialize()
        assert collector.state == CollectorState.ERROR

    def test_permission_denied_raises(self, tmp_path):
        class _PermStreamer:
            def __init__(self, **_kw):
                raise PermissionError("Operation not permitted")

        fake_nf = SimpleNamespace(__version__="6.6.0", NFPlugin=_FakeNFPlugin, NFStreamer=_PermStreamer)
        collector = NFStreamCollector(_make_cfg(tmp_path), nfstream_module=fake_nf)
        with pytest.raises(CollectorPermissionError):
            collector.initialize()
        assert collector.state == CollectorState.ERROR

    def test_runtime_exception_transitions_to_error(self, tmp_path):
        class _BrokenStreamer:
            def __init__(self, **_kw):
                pass

            def __iter__(self):
                raise RuntimeError("boom")

        fake_nf = SimpleNamespace(__version__="6.6.0", NFPlugin=_FakeNFPlugin, NFStreamer=_BrokenStreamer)
        collector = NFStreamCollector(_make_cfg(tmp_path), nfstream_module=fake_nf)
        collector.initialize()
        with pytest.raises(CollectorRuntimeError):
            collector.run()
        assert collector.state == CollectorState.ERROR
