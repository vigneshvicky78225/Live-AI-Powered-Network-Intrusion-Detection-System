"""
Configuration and strict validation for the standalone NFStream collector.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from .exceptions import CollectorConfigError

VALID_MODES = ("pcap", "interface")

PROFILE_FLOW_LIMITS: Dict[str, int] = {
    "edge": 2000,
    "desktop": 10000,
    "server": 50000,
    "high_performance": 100000,
}

PROFILE_BUFFER_SIZES: Dict[str, int] = {
    "edge": 500,
    "desktop": 2000,
    "server": 10000,
    "high_performance": 20000,
}


def _parse_bool(value: Optional[str], default: bool) -> bool:
    if value is None:
        return default
    norm = value.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise CollectorConfigError(f"Invalid boolean value: {value!r}")


def _parse_int(value: Optional[str], default: int, name: str) -> int:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise CollectorConfigError(f"{name} must be an integer, got {value!r}") from exc


@dataclass
class CollectorConfig:
    """Validated configuration for NFStreamCollector."""
    enabled: bool = False
    mode: str = "pcap"
    pcap_path: Optional[str] = None
    interface: Optional[str] = None
    idle_timeout: int = 30
    active_timeout: int = 120
    max_flows: int = 10000
    stat_interval: int = 10
    log_level: str = "INFO"
    bpf_filter: Optional[str] = None
    promiscuous_mode: bool = True
    decode_tunnels: bool = True
    statistical_analysis: bool = True
    collector_id: str = "nfstream-default"
    profile: str = "desktop"
    buffer_size: int = 2000
    backpressure_policy: str = "drop_oldest"
    max_retries: int = 2
    retry_delay: float = 1.0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Strictly validate all configuration values; never silently replace invalid ones."""
        if self.mode not in VALID_MODES:
            raise CollectorConfigError(
                f"Invalid capture mode {self.mode!r}. Expected one of {VALID_MODES}."
            )

        if self.pcap_path and self.interface:
            raise CollectorConfigError(
                "Conflicting configuration: both pcap_path and interface cannot be set simultaneously."
            )

        if self.mode == "pcap":
            if not self.pcap_path:
                raise CollectorConfigError("pcap_path is required when mode='pcap'.")
            p = Path(self.pcap_path)
            if not p.exists():
                raise CollectorConfigError(f"PCAP file does not exist: {self.pcap_path}")
            if not p.is_file():
                raise CollectorConfigError(f"PCAP path is not a file: {self.pcap_path}")
            if not os.access(p, os.R_OK):
                raise CollectorConfigError(f"PCAP file is not readable: {self.pcap_path}")

        if self.mode == "interface":
            if not self.interface or not str(self.interface).strip():
                raise CollectorConfigError("interface is required when mode='interface'.")
            self._validate_interface_exists(str(self.interface).strip())

        if not isinstance(self.idle_timeout, int) or self.idle_timeout <= 0 or self.idle_timeout > 86400:
            raise CollectorConfigError(
                f"idle_timeout must be between 1 and 86400 seconds, got {self.idle_timeout!r}"
            )
        if not isinstance(self.active_timeout, int) or self.active_timeout <= 0 or self.active_timeout > 86400:
            raise CollectorConfigError(
                f"active_timeout must be between 1 and 86400 seconds, got {self.active_timeout!r}"
            )
        if not isinstance(self.max_flows, int) or self.max_flows < 0:
            raise CollectorConfigError(
                f"max_flows must be >= 0 (0 = unlimited), got {self.max_flows!r}"
            )
        if not isinstance(self.stat_interval, int) or self.stat_interval <= 0:
            raise CollectorConfigError(
                f"stat_interval must be > 0 seconds, got {self.stat_interval!r}"
            )
        if not isinstance(self.buffer_size, int) or self.buffer_size <= 0:
            raise CollectorConfigError(
                f"buffer_size must be > 0, got {self.buffer_size!r}"
            )
        if self.backpressure_policy not in ("drop_oldest", "block"):
            raise CollectorConfigError(
                f"Invalid backpressure_policy {self.backpressure_policy!r}"
            )
        if not isinstance(self.max_retries, int) or self.max_retries < 0:
            raise CollectorConfigError(
                f"max_retries must be >= 0, got {self.max_retries!r}"
            )

        valid_levels = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
        if str(self.log_level).upper() not in valid_levels:
            raise CollectorConfigError(
                f"Invalid log_level {self.log_level!r}. Expected one of {valid_levels}."
            )
        self.log_level = str(self.log_level).upper()

    @staticmethod
    def _validate_interface_exists(interface: str) -> None:
        """Check interface availability on Linux via /sys/class/net when present."""
        sys_net = Path("/sys/class/net")
        if sys_net.exists():
            available = sorted(p.name for p in sys_net.iterdir())
            if interface not in available:
                raise CollectorConfigError(
                    f"Network interface {interface!r} not found. Available: {available}"
                )

    @property
    def source(self) -> str:
        """Return the NFStreamer source string."""
        return self.pcap_path if self.mode == "pcap" else str(self.interface)

    @classmethod
    def from_env(cls, profile_name: Optional[str] = None) -> "CollectorConfig":
        """Load and validate CollectorConfig from AI_NIDS_COLLECTOR_* environment variables."""
        resolved_profile = (
            profile_name or os.environ.get("AI_NIDS_PROFILE", "desktop")
        ).strip().lower()
        default_max_flows = PROFILE_FLOW_LIMITS.get(resolved_profile, 10000)
        default_buffer_size = PROFILE_BUFFER_SIZES.get(resolved_profile, 2000)

        return cls(
            enabled=_parse_bool(os.environ.get("AI_NIDS_COLLECTOR_ENABLED"), False),
            mode=os.environ.get("AI_NIDS_COLLECTOR_MODE", "pcap").strip().lower(),
            pcap_path=os.environ.get("AI_NIDS_COLLECTOR_PCAP") or None,
            interface=os.environ.get("AI_NIDS_COLLECTOR_INTERFACE") or None,
            idle_timeout=_parse_int(
                os.environ.get("AI_NIDS_COLLECTOR_IDLE_TIMEOUT"), 30, "AI_NIDS_COLLECTOR_IDLE_TIMEOUT"
            ),
            active_timeout=_parse_int(
                os.environ.get("AI_NIDS_COLLECTOR_ACTIVE_TIMEOUT"), 120, "AI_NIDS_COLLECTOR_ACTIVE_TIMEOUT"
            ),
            max_flows=_parse_int(
                os.environ.get("AI_NIDS_COLLECTOR_MAX_FLOWS"), default_max_flows, "AI_NIDS_COLLECTOR_MAX_FLOWS"
            ),
            stat_interval=_parse_int(
                os.environ.get("AI_NIDS_COLLECTOR_STAT_INTERVAL"), 10, "AI_NIDS_COLLECTOR_STAT_INTERVAL"
            ),
            log_level=os.environ.get("AI_NIDS_COLLECTOR_LOG_LEVEL", "INFO"),
            bpf_filter=os.environ.get("AI_NIDS_COLLECTOR_BPF_FILTER") or None,
            profile=resolved_profile,
            buffer_size=_parse_int(
                os.environ.get("AI_NIDS_COLLECTOR_BUFFER_SIZE"), default_buffer_size, "AI_NIDS_COLLECTOR_BUFFER_SIZE"
            ),
            backpressure_policy=os.environ.get("AI_NIDS_COLLECTOR_BACKPRESSURE", "drop_oldest").strip().lower(),
            max_retries=_parse_int(
                os.environ.get("AI_NIDS_COLLECTOR_MAX_RETRIES"), 2, "AI_NIDS_COLLECTOR_MAX_RETRIES"
            ),
        )
