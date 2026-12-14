"""
Structured data models for the standalone NFStream collector (Stages 8.2–8.3).
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional


class CollectorState(str, Enum):
    """Controlled lifecycle states for NFStreamCollector."""
    INITIALIZING = "INITIALIZING"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    ERROR = "ERROR"


@dataclass
class RawFlowRecord:
    """
    Raw bidirectional flow record produced by NFStream (Stage 8.2 foundation).

    Timestamps preserve NFStream's native millisecond (ms) units.
    """
    flow_id: str
    src_ip: str
    dst_ip: str
    src_port: Optional[int]
    dst_port: Optional[int]
    ip_protocol: int
    application_name: Optional[str]
    flow_start_ms: int
    flow_end_ms: int
    flow_duration_ms: int
    fwd_packets: int
    bwd_packets: int
    fwd_bytes: int
    bwd_bytes: int
    collector_id: str
    collected_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    timestamp_unit: str = "ms"
    plugin_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-safe dictionary."""
        return asdict(self)


@dataclass
class InternalFlowRecord:
    """
    Stable normalized internal flow representation (Stage 8.3).

    Does NOT compute or guess the 48 ML model features (Stage 8.4).
    Preserves raw collector metadata for troubleshooting without payload contents.
    """
    flow_id: str
    src_ip: str
    dst_ip: str
    src_port: Optional[int]
    dst_port: Optional[int]
    protocol: int
    protocol_name: str
    flow_start_ms: int
    flow_end_ms: int
    flow_duration_ms: int
    fwd_packets: int
    bwd_packets: int
    fwd_bytes: int
    bwd_bytes: int
    tcp_metadata: Dict[str, Any] = field(default_factory=dict)
    expiration_reason: str = "completed"
    is_incomplete: bool = False
    validation_errors: list = field(default_factory=list)
    collector_id: str = "nfstream-default"
    collected_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    timestamp_unit: str = "ms"
    collector_metadata: Dict[str, Any] = field(default_factory=dict)
    flow_stats: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-safe dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InternalFlowRecord":
        """Reconstruct an InternalFlowRecord from a serialized dictionary."""
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict for InternalFlowRecord, got {type(data).__name__}")
        required = (
            "flow_id",
            "src_ip",
            "dst_ip",
            "protocol",
            "flow_start_ms",
            "flow_end_ms",
            "flow_duration_ms",
            "fwd_packets",
            "bwd_packets",
            "fwd_bytes",
            "bwd_bytes",
        )
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"Missing required InternalFlowRecord fields: {missing}")
        return cls(
            flow_id=str(data["flow_id"]),
            src_ip=str(data["src_ip"]),
            dst_ip=str(data["dst_ip"]),
            src_port=int(data["src_port"]) if data.get("src_port") is not None else None,
            dst_port=int(data["dst_port"]) if data.get("dst_port") is not None else None,
            protocol=int(data["protocol"]),
            protocol_name=str(data.get("protocol_name") or f"PROTO_{data['protocol']}"),
            flow_start_ms=int(data["flow_start_ms"]),
            flow_end_ms=int(data["flow_end_ms"]),
            flow_duration_ms=int(data["flow_duration_ms"]),
            fwd_packets=int(data["fwd_packets"]),
            bwd_packets=int(data["bwd_packets"]),
            fwd_bytes=int(data["fwd_bytes"]),
            bwd_bytes=int(data["bwd_bytes"]),
            tcp_metadata=dict(data.get("tcp_metadata") or {}),
            expiration_reason=str(data.get("expiration_reason", "completed")),
            is_incomplete=bool(data.get("is_incomplete", False)),
            validation_errors=list(data.get("validation_errors") or []),
            collector_id=str(data.get("collector_id", "nfstream-default")),
            collected_at=str(data.get("collected_at") or datetime.now(timezone.utc).isoformat()),
            timestamp_unit=str(data.get("timestamp_unit", "ms")),
            collector_metadata=dict(data.get("collector_metadata") or {}),
            flow_stats=dict(data.get("flow_stats") or {}),
        )


@dataclass
class CollectorHealth:
    """Operational health and statistics snapshot for NFStreamCollector."""
    state: str
    capture_mode: str
    source: str
    nfstream_version: Optional[str]
    started_at: Optional[str]
    uptime_seconds: float
    packets_observed: int
    flows_generated: int
    incomplete_flows: int = 0
    malformed_flows: int = 0
    flow_errors: int = 0
    buffer_size: int = 0
    buffer_dropped: int = 0
    restarts: int = 0
    last_flow_at: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-safe dictionary."""
        return asdict(self)
