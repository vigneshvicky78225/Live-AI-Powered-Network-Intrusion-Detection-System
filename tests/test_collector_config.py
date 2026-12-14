"""
Configuration tests for the standalone NFStream collector (Stage 8.2).
"""

import pytest

from collectors.config import CollectorConfig
from collectors.exceptions import CollectorConfigError


class TestCollectorConfig:
    def test_valid_pcap_config(self, tmp_path):
        pcap = tmp_path / "sample.pcap"
        pcap.write_bytes(b"\xd4\xc3\xb2\xa1" + b"\x00" * 20)
        cfg = CollectorConfig(mode="pcap", pcap_path=str(pcap))
        assert cfg.mode == "pcap"
        assert cfg.source == str(pcap)

    def test_valid_interface_config(self, monkeypatch):
        monkeypatch.setattr(CollectorConfig, "_validate_interface_exists", staticmethod(lambda _iface: None))
        cfg = CollectorConfig(mode="interface", interface="eth0")
        assert cfg.mode == "interface"
        assert cfg.source == "eth0"

    def test_missing_pcap_raises(self, tmp_path):
        with pytest.raises(CollectorConfigError, match="does not exist"):
            CollectorConfig(mode="pcap", pcap_path=str(tmp_path / "missing.pcap"))

    def test_invalid_interface_raises(self):
        with pytest.raises(CollectorConfigError, match="not found"):
            CollectorConfig(mode="interface", interface="nonexistent_iface_xyz99")

    def test_invalid_mode_raises(self):
        with pytest.raises(CollectorConfigError, match="Invalid capture mode"):
            CollectorConfig(mode="invalid_mode")

    def test_invalid_timeout_raises(self, tmp_path):
        pcap = tmp_path / "sample.pcap"
        pcap.write_bytes(b"\xd4\xc3\xb2\xa1" + b"\x00" * 20)
        with pytest.raises(CollectorConfigError, match="idle_timeout"):
            CollectorConfig(mode="pcap", pcap_path=str(pcap), idle_timeout=0)
        with pytest.raises(CollectorConfigError, match="active_timeout"):
            CollectorConfig(mode="pcap", pcap_path=str(pcap), active_timeout=-5)

    def test_invalid_flow_limit_raises(self, tmp_path):
        pcap = tmp_path / "sample.pcap"
        pcap.write_bytes(b"\xd4\xc3\xb2\xa1" + b"\x00" * 20)
        with pytest.raises(CollectorConfigError, match="max_flows"):
            CollectorConfig(mode="pcap", pcap_path=str(pcap), max_flows=-1)

    def test_conflicting_pcap_and_interface_raises(self, tmp_path):
        pcap = tmp_path / "sample.pcap"
        pcap.write_bytes(b"\xd4\xc3\xb2\xa1" + b"\x00" * 20)
        with pytest.raises(CollectorConfigError, match="Conflicting configuration"):
            CollectorConfig(mode="pcap", pcap_path=str(pcap), interface="eth0")

    def test_profile_default_flow_limits_from_env(self, tmp_path, monkeypatch):
        pcap = tmp_path / "sample.pcap"
        pcap.write_bytes(b"\xd4\xc3\xb2\xa1" + b"\x00" * 20)
        monkeypatch.setenv("AI_NIDS_COLLECTOR_MODE", "pcap")
        monkeypatch.setenv("AI_NIDS_COLLECTOR_PCAP", str(pcap))
        monkeypatch.delenv("AI_NIDS_COLLECTOR_MAX_FLOWS", raising=False)
        cfg = CollectorConfig.from_env(profile_name="edge")
        assert cfg.max_flows == 2000
