"""
Standalone NFStream Collector (Phase 8 — Stages 8.2 & 8.3)
==========================================================
Independent of Flask, ModelManager, DetectionEngine, and the REST API.
Supports offline PCAP replay and continuous live interface capture with:
- Normalized InternalFlowRecord output (preserving raw & TCP metadata)
- BoundedFlowBuffer with explicit backpressure tracking
- Incomplete / malformed flow detection without silent feature guessing
- Graceful SIGINT/SIGTERM shutdown and transient error recovery
"""

import ipaddress
import logging
import math
import signal
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from .config import CollectorConfig
from .exceptions import (
    CollectorDependencyError,
    CollectorPermissionError,
    CollectorRuntimeError,
)
from .flow_buffer import BoundedFlowBuffer
from .models import CollectorHealth, CollectorState, InternalFlowRecord, RawFlowRecord

logger = logging.getLogger(__name__)

MIN_NFSTREAM_VERSION: Tuple[int, int] = (6, 5)

PROTOCOL_NAMES: Dict[int, str] = {
    1: "ICMP",
    6: "TCP",
    17: "UDP",
    58: "ICMPv6",
}


def _parse_version(version_str: str) -> Tuple[int, ...]:
    parts = []
    for token in str(version_str).split("."):
        digits = "".join(ch for ch in token if ch.isdigit())
        if digits:
            parts.append(int(digits))
    return tuple(parts)


def verify_nfstream(nfstream_module: Optional[Any] = None) -> Any:
    """Import and verify NFStream version compatibility."""
    if nfstream_module is None:
        try:
            import nfstream as nfstream_module  # type: ignore[no-redef]
        except ImportError as exc:
            raise CollectorDependencyError(
                "nfstream is not installed. Install with: pip install nfstream"
            ) from exc

    version_str = getattr(nfstream_module, "__version__", "0.0.0")
    parsed = _parse_version(version_str)
    if parsed < MIN_NFSTREAM_VERSION:
        raise CollectorDependencyError(
            f"Unsupported nfstream version {version_str!r}; require >= "
            f"{'.'.join(str(x) for x in MIN_NFSTREAM_VERSION)}"
        )
    return nfstream_module


IDLE_THRESHOLD_US: float = 5_000_000.0


def _stats_init() -> Dict[str, Any]:
    return {"n": 0, "sum": 0.0, "mean": 0.0, "m2": 0.0, "min": 0.0, "max": 0.0}


def _stats_update(st: Dict[str, Any], value: float) -> None:
    val = float(value)
    n = st["n"]
    if n == 0:
        st["min"] = val
        st["max"] = val
    else:
        if val < st["min"]:
            st["min"] = val
        if val > st["max"]:
            st["max"] = val
    n += 1
    st["n"] = n
    st["sum"] += val
    delta = val - st["mean"]
    st["mean"] += delta / n
    delta2 = val - st["mean"]
    st["m2"] += delta * delta2


def _stats_finalize(st: Dict[str, Any]) -> Dict[str, Any]:
    n = int(st.get("n", 0))
    if n <= 0:
        return {"count": 0, "total": 0.0, "mean": 0.0, "std": 0.0, "var": 0.0, "min": 0.0, "max": 0.0}
    var = (st["m2"] / (n - 1)) if n >= 2 else 0.0
    var = max(0.0, var)
    return {
        "count": n,
        "total": float(st["sum"]),
        "mean": float(st["mean"]),
        "std": float(math.sqrt(var)),
        "var": float(var),
        "min": float(st["min"]),
        "max": float(st["max"]),
    }


def _finalize_accum(accum: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "fwd_pkt_len": _stats_finalize(accum["fwd_len"]),
        "bwd_pkt_len": _stats_finalize(accum["bwd_len"]),
        "all_pkt_len": _stats_finalize(accum["all_len"]),
        "flow_iat_us": _stats_finalize(accum["flow_iat"]),
        "fwd_iat_us": _stats_finalize(accum["fwd_iat"]),
        "bwd_iat_us": _stats_finalize(accum["bwd_iat"]),
        "active_us": _stats_finalize(accum["active"]),
        "idle_us": _stats_finalize(accum["idle"]),
        "fwd_header_bytes": int(accum["fwd_header_bytes"]),
        "bwd_header_bytes": int(accum["bwd_header_bytes"]),
        "fwd_psh_flags": int(accum["fwd_psh_flags"]),
        "act_data_pkt_fwd": int(accum["act_data_pkt_fwd"]),
    }


def create_cicids2017_plugin_class(nfstream_module: Any) -> type:
    """
    Build the CICIDS2017NFPlugin subclass against the installed nfstream.NFPlugin.

    Stage 8.4 scope:
    - Computes exact O(1)-memory online Welford statistics (ddof=1) for forward,
      backward, and overall payload packet lengths.
    - Tracks L4 header bytes, active forward data packets, directional PSH flags,
      initial TCP windows (-1 sentinel), min TCP header size, and TCP flag counts.
    - Tracks Flow/Fwd/Bwd inter-arrival times in microseconds (from NFStream ms
      timestamps) and 5-second Active/Idle burst durations.
    """
    NFPluginBase = getattr(nfstream_module, "NFPlugin")

    class CICIDS2017NFPlugin(NFPluginBase):
        """NFPlugin for CICIDS2017-compatible flow & packet telemetry tracking."""

        def on_init(self, packet: Any, flow: Any) -> None:
            t_ms = int(getattr(packet, "time", 0) or 0)
            t_us = float(t_ms) * 1000.0
            direction = int(getattr(packet, "direction", 0) or 0)

            flow.udps.plugin_initialized = True
            flow.udps.plugin_expired = False
            flow.udps.packets_seen = 1
            flow.udps.fwd_packets_seen = 1 if direction == 0 else 0
            flow.udps.bwd_packets_seen = 1 if direction == 1 else 0
            flow.udps.first_packet_ms = t_ms
            flow.udps.last_packet_ms = t_ms
            flow.udps.init_win_fwd_seen = -1
            flow.udps.init_win_bwd_seen = -1
            flow.udps.min_seg_size_fwd = 0
            flow.udps.tcp_fin_count = 0
            flow.udps.tcp_syn_count = 0
            flow.udps.tcp_rst_count = 0
            flow.udps.tcp_psh_count = 0
            flow.udps.tcp_ack_count = 0
            flow.udps.tcp_urg_count = 0
            flow.udps.tcp_ece_count = 0
            flow.udps.tcp_cwr_count = 0
            flow.udps.flow_stats = None

            flow.udps._accum = {
                "fwd_len": _stats_init(),
                "bwd_len": _stats_init(),
                "all_len": _stats_init(),
                "flow_iat": _stats_init(),
                "fwd_iat": _stats_init(),
                "bwd_iat": _stats_init(),
                "active": _stats_init(),
                "idle": _stats_init(),
                "fwd_header_bytes": 0,
                "bwd_header_bytes": 0,
                "fwd_psh_flags": 0,
                "act_data_pkt_fwd": 0,
                "prev_flow_us": t_us,
                "prev_fwd_us": t_us if direction == 0 else None,
                "prev_bwd_us": t_us if direction == 1 else None,
                "active_start_us": t_us,
                "active_end_us": t_us,
            }

            self._capture_tcp_metadata(packet, flow)
            self._record_packet_stats(packet, flow, is_init=True)

        def on_update(self, packet: Any, flow: Any) -> None:
            t_ms = int(getattr(packet, "time", 0) or 0)
            direction = int(getattr(packet, "direction", 0) or 0)

            flow.udps.packets_seen += 1
            if direction == 0:
                flow.udps.fwd_packets_seen += 1
            else:
                flow.udps.bwd_packets_seen += 1
            flow.udps.last_packet_ms = t_ms

            self._capture_tcp_metadata(packet, flow)
            self._record_packet_stats(packet, flow, is_init=False)

        def on_expire(self, flow: Any) -> None:
            flow.udps.plugin_expired = True
            accum = getattr(flow.udps, "_accum", None)
            if isinstance(accum, dict):
                flow.udps.flow_stats = _finalize_accum(accum)

        @staticmethod
        def _infer_l4_header_len(packet: Any, payload_len: int) -> int:
            l4_size = getattr(packet, "transport_size", None)
            if l4_size is not None:
                return max(0, int(l4_size) - payload_len)
            proto = getattr(packet, "protocol", None)
            if proto in (1, 17, 58):
                return 8
            ip_pkt = getattr(packet, "ip_packet", None)
            if proto == 6 and ip_pkt and len(ip_pkt) >= 20:
                ip_ver = (ip_pkt[0] >> 4) & 0x0F
                ihl = 40 if ip_ver == 6 else (ip_pkt[0] & 0x0F) * 4
                if len(ip_pkt) >= ihl + 13:
                    return ((ip_pkt[ihl + 12] >> 4) & 0x0F) * 4
            return 0

        @classmethod
        def _record_packet_stats(cls, packet: Any, flow: Any, is_init: bool) -> None:
            accum = flow.udps._accum
            t_us = float(int(getattr(packet, "time", 0) or 0)) * 1000.0
            direction = int(getattr(packet, "direction", 0) or 0)
            proto = getattr(packet, "protocol", None)
            payload_len = max(0, int(getattr(packet, "payload_size", 0) or 0))
            hdr_len = cls._infer_l4_header_len(packet, payload_len)

            _stats_update(accum["all_len"], payload_len)
            if direction == 0:
                _stats_update(accum["fwd_len"], payload_len)
                accum["fwd_header_bytes"] += hdr_len
                if proto == 6 and payload_len >= 1:
                    accum["act_data_pkt_fwd"] += 1
                if int(getattr(packet, "psh", 0) or 0):
                    accum["fwd_psh_flags"] += 1
                if not is_init:
                    prev_fwd = accum["prev_fwd_us"]
                    if prev_fwd is not None:
                        _stats_update(accum["fwd_iat"], max(0.0, t_us - prev_fwd))
                    accum["prev_fwd_us"] = t_us
            else:
                _stats_update(accum["bwd_len"], payload_len)
                accum["bwd_header_bytes"] += hdr_len
                if not is_init:
                    prev_bwd = accum["prev_bwd_us"]
                    if prev_bwd is not None:
                        _stats_update(accum["bwd_iat"], max(0.0, t_us - prev_bwd))
                    accum["prev_bwd_us"] = t_us

            if not is_init:
                _stats_update(accum["flow_iat"], max(0.0, t_us - accum["prev_flow_us"]))
                accum["prev_flow_us"] = t_us

                gap = t_us - accum["active_end_us"]
                if gap > IDLE_THRESHOLD_US:
                    burst = accum["active_end_us"] - accum["active_start_us"]
                    if burst > 0.0:
                        _stats_update(accum["active"], burst)
                    _stats_update(accum["idle"], gap)
                    accum["active_start_us"] = t_us
                    accum["active_end_us"] = t_us
                elif t_us > accum["active_end_us"]:
                    accum["active_end_us"] = t_us

        @staticmethod
        def _capture_tcp_metadata(packet: Any, flow: Any) -> None:
            if getattr(packet, "protocol", None) != 6:
                return
            ip_pkt = getattr(packet, "ip_packet", None)
            if not ip_pkt or len(ip_pkt) < 20:
                return
            ip_ver = (ip_pkt[0] >> 4) & 0x0F
            ihl = 40 if ip_ver == 6 else (ip_pkt[0] & 0x0F) * 4
            if len(ip_pkt) < ihl + 16:
                return
            tcp_hdr_len = ((ip_pkt[ihl + 12] >> 4) & 0x0F) * 4
            flags = ip_pkt[ihl + 13]
            win = int.from_bytes(ip_pkt[ihl + 14 : ihl + 16], "big")
            direction = getattr(packet, "direction", 0)

            if direction == 0:
                if flow.udps.init_win_fwd_seen == -1:
                    flow.udps.init_win_fwd_seen = win
                if tcp_hdr_len > 0 and (
                    flow.udps.min_seg_size_fwd == 0 or tcp_hdr_len < flow.udps.min_seg_size_fwd
                ):
                    flow.udps.min_seg_size_fwd = tcp_hdr_len
            elif direction == 1 and flow.udps.init_win_bwd_seen == -1:
                flow.udps.init_win_bwd_seen = win

            if flags & 0x01:
                flow.udps.tcp_fin_count += 1
            if flags & 0x02:
                flow.udps.tcp_syn_count += 1
            if flags & 0x04:
                flow.udps.tcp_rst_count += 1
            if flags & 0x08:
                flow.udps.tcp_psh_count += 1
            if flags & 0x10:
                flow.udps.tcp_ack_count += 1
            if flags & 0x20:
                flow.udps.tcp_urg_count += 1
            if flags & 0x40:
                flow.udps.tcp_ece_count += 1
            if flags & 0x80:
                flow.udps.tcp_cwr_count += 1

    return CICIDS2017NFPlugin


class NFStreamCollector:
    """
    Managed lifecycle wrapper around NFStreamer for PCAP replay and continuous
    live interface capture with bounded buffering and flow normalization.
    """

    def __init__(
        self,
        config: CollectorConfig,
        on_flow: Optional[Callable[[RawFlowRecord], None]] = None,
        on_internal_flow: Optional[Callable[[InternalFlowRecord], None]] = None,
        nfstream_module: Optional[Any] = None,
    ):
        self.config = config
        self.on_flow = on_flow
        self.on_internal_flow = on_internal_flow
        self._nfstream_module = nfstream_module
        self._nfstream_version: Optional[str] = None
        self._streamer: Optional[Any] = None

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._state: CollectorState = CollectorState.INITIALIZING
        self._started_at: Optional[datetime] = None
        self._last_flow_at: Optional[datetime] = None
        self._error: Optional[str] = None

        self._packets_observed = 0
        self._flows_generated = 0
        self._incomplete_flows = 0
        self._malformed_flows = 0
        self._flow_errors = 0
        self._restarts = 0

        self.buffer = BoundedFlowBuffer(
            max_size=config.buffer_size,
            backpressure_policy=config.backpressure_policy,
        )
        max_buf = config.max_flows if config.max_flows > 0 else 10000
        self._recent_flows: Deque[RawFlowRecord] = deque(maxlen=min(max_buf, 10000))

    @property
    def state(self) -> CollectorState:
        with self._lock:
            return self._state

    def initialize(self) -> None:
        """Verify NFStream and create the NFStreamer instance."""
        with self._lock:
            self._state = CollectorState.INITIALIZING
            self._error = None

        try:
            nf = verify_nfstream(self._nfstream_module)
            self._nfstream_module = nf
            self._nfstream_version = str(getattr(nf, "__version__", "unknown"))

            plugin_cls = create_cicids2017_plugin_class(nf)
            plugin = plugin_cls()

            streamer_kwargs: Dict[str, Any] = {
                "source": self.config.source,
                "decode_tunnels": self.config.decode_tunnels,
                "bpf_filter": self.config.bpf_filter,
                "promiscuous_mode": self.config.promiscuous_mode,
                "idle_timeout": self.config.idle_timeout,
                "active_timeout": self.config.active_timeout,
                "udps": plugin,
                "statistical_analysis": self.config.statistical_analysis,
                "max_nflows": self.config.max_flows,
            }
            self._streamer = nf.NFStreamer(**streamer_kwargs)
            logger.info(
                "Initialized NFStreamCollector (version=%s, mode=%s, source=%s)",
                self._nfstream_version,
                self.config.mode,
                self.config.source,
            )
        except CollectorDependencyError as exc:
            self._set_error(str(exc))
            raise
        except PermissionError as exc:
            msg = (
                f"Permission denied opening {self.config.source!r}. "
                "Live capture may require CAP_NET_RAW or elevated capture privileges."
            )
            self._set_error(msg)
            raise CollectorPermissionError(msg) from exc
        except Exception as exc:
            msg = str(exc)
            if self._is_permission_error(msg):
                perm_msg = (
                    f"Insufficient permissions for {self.config.source!r}: {msg}. "
                    "Live capture may require CAP_NET_RAW."
                )
                self._set_error(perm_msg)
                raise CollectorPermissionError(perm_msg) from exc
            self._set_error(f"NFStream initialization failed: {msg}")
            raise CollectorRuntimeError(f"NFStream initialization failed: {msg}") from exc

    @staticmethod
    def _is_permission_error(message: str) -> bool:
        low = message.lower()
        return (
            "permission" in low
            or "operation not permitted" in low
            or "unable to activate source" in low
        )

    def _set_error(self, message: str) -> None:
        with self._lock:
            self._state = CollectorState.ERROR
            self._error = message
        logger.error("Collector error: %s", message)

    def _flow_to_record(self, flow: Any, index: int) -> RawFlowRecord:
        """Convert an NFStream NFlow object to a RawFlowRecord without payload logging."""
        udps = getattr(flow, "udps", None)
        plugin_meta: Dict[str, Any] = {}
        if udps is not None:
            for attr in (
                "plugin_initialized",
                "plugin_expired",
                "packets_seen",
                "fwd_packets_seen",
                "bwd_packets_seen",
                "init_win_fwd_seen",
                "init_win_bwd_seen",
                "min_seg_size_fwd",
                "tcp_fin_count",
                "tcp_syn_count",
                "tcp_rst_count",
                "tcp_psh_count",
                "tcp_ack_count",
                "tcp_urg_count",
                "tcp_ece_count",
                "tcp_cwr_count",
            ):
                if hasattr(udps, attr):
                    plugin_meta[attr] = getattr(udps, attr)
            flow_stats = getattr(udps, "flow_stats", None)
            if not isinstance(flow_stats, dict):
                accum = getattr(udps, "_accum", None)
                if isinstance(accum, dict):
                    flow_stats = _finalize_accum(accum)
            if isinstance(flow_stats, dict):
                plugin_meta["flow_stats"] = flow_stats

        fwd_pkts = int(getattr(flow, "src2dst_packets", 0) or 0)
        bwd_pkts = int(getattr(flow, "dst2src_packets", 0) or 0)
        flow_id = str(getattr(flow, "id", index))

        return RawFlowRecord(
            flow_id=flow_id,
            src_ip=str(getattr(flow, "src_ip", "")),
            dst_ip=str(getattr(flow, "dst_ip", "")),
            src_port=int(flow.src_port) if getattr(flow, "src_port", None) is not None else None,
            dst_port=int(flow.dst_port) if getattr(flow, "dst_port", None) is not None else None,
            ip_protocol=int(getattr(flow, "protocol", 0) or 0),
            application_name=getattr(flow, "application_name", None),
            flow_start_ms=int(getattr(flow, "bidirectional_first_seen_ms", 0) or 0),
            flow_end_ms=int(getattr(flow, "bidirectional_last_seen_ms", 0) or 0),
            flow_duration_ms=int(getattr(flow, "bidirectional_duration_ms", 0) or 0),
            fwd_packets=fwd_pkts,
            bwd_packets=bwd_pkts,
            fwd_bytes=int(getattr(flow, "src2dst_bytes", 0) or 0),
            bwd_bytes=int(getattr(flow, "dst2src_bytes", 0) or 0),
            collector_id=self.config.collector_id,
            timestamp_unit="ms",
            plugin_metadata=plugin_meta,
        )

    def normalize_flow(self, flow: Any, index: int = 0) -> InternalFlowRecord:
        """
        Normalize a raw NFStream NFlow (or RawFlowRecord) into an InternalFlowRecord,
        validating fields without guessing missing values or creating ML features.
        """
        raw = flow if isinstance(flow, RawFlowRecord) else self._flow_to_record(flow, index)
        errors: List[str] = []

        for label, ip_val in (("src_ip", raw.src_ip), ("dst_ip", raw.dst_ip)):
            try:
                ipaddress.ip_address(ip_val)
            except ValueError:
                errors.append(f"invalid_{label}:{ip_val!r}")

        for label, port_val in (("src_port", raw.src_port), ("dst_port", raw.dst_port)):
            if port_val is not None and (port_val < 0 or port_val > 65535):
                errors.append(f"invalid_{label}:{port_val}")

        if raw.fwd_packets < 0 or raw.bwd_packets < 0:
            errors.append("negative_packet_count")
        if raw.fwd_bytes < 0 or raw.bwd_bytes < 0:
            errors.append("negative_byte_count")
        if raw.flow_duration_ms < 0 or raw.flow_end_ms < raw.flow_start_ms:
            errors.append("invalid_timestamps")
        if raw.fwd_packets + raw.bwd_packets == 0:
            errors.append("zero_packets")

        plugin_expired = raw.plugin_metadata.get("plugin_expired")
        is_incomplete = bool(errors) or (plugin_expired is False)
        if plugin_expired is False:
            errors.append("flow_not_expired_by_plugin")

        proto_int = int(raw.ip_protocol)
        proto_name = PROTOCOL_NAMES.get(proto_int, f"PROTO_{proto_int}")

        tcp_metadata: Dict[str, Any] = {}
        if proto_int == 6:
            tcp_metadata = {
                "init_win_fwd": raw.plugin_metadata.get("init_win_fwd_seen", -1),
                "init_win_bwd": raw.plugin_metadata.get("init_win_bwd_seen", -1),
                "min_seg_size_fwd": raw.plugin_metadata.get("min_seg_size_fwd", 0),
                "fin_count": raw.plugin_metadata.get("tcp_fin_count", 0),
                "syn_count": raw.plugin_metadata.get("tcp_syn_count", 0),
                "rst_count": raw.plugin_metadata.get("tcp_rst_count", 0),
                "psh_count": raw.plugin_metadata.get("tcp_psh_count", 0),
                "ack_count": raw.plugin_metadata.get("tcp_ack_count", 0),
                "urg_count": raw.plugin_metadata.get("tcp_urg_count", 0),
                "ece_count": raw.plugin_metadata.get("tcp_ece_count", 0),
                "cwr_count": raw.plugin_metadata.get("tcp_cwr_count", 0),
            }

        exp_reason = "incomplete" if is_incomplete else (
            "pcap_eof" if self.config.mode == "pcap" else "completed"
        )
        plugin_meta_copy = dict(raw.plugin_metadata)
        flow_stats = plugin_meta_copy.pop("flow_stats", None)
        if not isinstance(flow_stats, dict):
            flow_stats = {}

        collector_meta = {
            "capture_mode": self.config.mode,
            "application_name": raw.application_name,
            "plugin_metadata": plugin_meta_copy,
        }

        return InternalFlowRecord(
            flow_id=raw.flow_id,
            src_ip=raw.src_ip,
            dst_ip=raw.dst_ip,
            src_port=raw.src_port,
            dst_port=raw.dst_port,
            protocol=proto_int,
            protocol_name=proto_name,
            flow_start_ms=raw.flow_start_ms,
            flow_end_ms=raw.flow_end_ms,
            flow_duration_ms=raw.flow_duration_ms,
            fwd_packets=raw.fwd_packets,
            bwd_packets=raw.bwd_packets,
            fwd_bytes=raw.fwd_bytes,
            bwd_bytes=raw.bwd_bytes,
            tcp_metadata=tcp_metadata,
            expiration_reason=exp_reason,
            is_incomplete=is_incomplete,
            validation_errors=errors,
            collector_id=self.config.collector_id,
            collected_at=raw.collected_at,
            timestamp_unit=raw.timestamp_unit,
            collector_metadata=collector_meta,
            flow_stats=flow_stats,
        )

    def run(self, max_records: Optional[int] = None) -> List[RawFlowRecord]:
        """
        Execute collection loop until source exhaustion (PCAP), max_records, or stop().
        Populates both RawFlowRecord history and Normalized InternalFlowRecord buffer.
        """
        if self._streamer is None:
            self.initialize()

        self._stop_event.clear()
        with self._lock:
            self._state = CollectorState.RUNNING
            self._started_at = datetime.now(timezone.utc)
            self._packets_observed = 0
            self._flows_generated = 0
            self._incomplete_flows = 0
            self._malformed_flows = 0
            self._flow_errors = 0

        collected_raw: List[RawFlowRecord] = []
        last_stat_log = datetime.now(timezone.utc)
        attempt = 0

        while not self._stop_event.is_set():
            try:
                for idx, flow in enumerate(self._streamer):
                    if self._stop_event.is_set():
                        break
                    try:
                        raw_rec = self._flow_to_record(flow, idx)
                        internal_rec = self.normalize_flow(raw_rec, idx)

                        with self._lock:
                            self._flows_generated += 1
                            self._packets_observed += raw_rec.fwd_packets + raw_rec.bwd_packets
                            self._last_flow_at = datetime.now(timezone.utc)
                            if internal_rec.is_incomplete:
                                self._incomplete_flows += 1
                            if internal_rec.validation_errors:
                                self._malformed_flows += 1
                            self._recent_flows.append(raw_rec)

                        self.buffer.put(internal_rec)
                        collected_raw.append(raw_rec)

                        if self.on_flow is not None:
                            self.on_flow(raw_rec)
                        if self.on_internal_flow is not None:
                            self.on_internal_flow(internal_rec)
                    except Exception as exc:
                        with self._lock:
                            self._flow_errors += 1
                        logger.warning("Error processing flow %s: %s", idx, exc)

                    now = datetime.now(timezone.utc)
                    if (now - last_stat_log).total_seconds() >= self.config.stat_interval:
                        logger.info("Collector stats: %s", self.get_health().to_dict())
                        last_stat_log = now

                    if max_records is not None and len(collected_raw) >= max_records:
                        break
                    if self.config.max_flows > 0 and self._flows_generated >= self.config.max_flows:
                        break

                self.stop()
                return collected_raw

            except Exception as exc:
                msg = str(exc)
                if self.config.mode == "interface" and self._is_permission_error(msg):
                    perm_msg = (
                        f"Insufficient permissions for live capture on {self.config.source!r}: {msg}. "
                        "Live capture requires CAP_NET_RAW."
                    )
                    self._set_error(perm_msg)
                    raise CollectorPermissionError(perm_msg) from exc

                attempt += 1
                if self.config.mode == "interface" and attempt <= self.config.max_retries and not self._stop_event.is_set():
                    with self._lock:
                        self._restarts += 1
                    logger.warning(
                        "Transient collector error (%s); retrying (%d/%d)...",
                        msg,
                        attempt,
                        self.config.max_retries,
                    )
                    time.sleep(self.config.retry_delay)
                    self.initialize()
                    with self._lock:
                        self._state = CollectorState.RUNNING
                    continue

                self._set_error(f"Collector runtime failure: {msg}")
                raise CollectorRuntimeError(f"Collector runtime failure: {msg}") from exc

        self.stop()
        return collected_raw

    def collect_internal(self, max_records: Optional[int] = None) -> List[InternalFlowRecord]:
        """Run collection and drain normalized InternalFlowRecord objects from buffer."""
        self.run(max_records=max_records)
        return self.buffer.drain()

    def drain_buffer(self, max_items: Optional[int] = None) -> List[InternalFlowRecord]:
        """Drain buffered InternalFlowRecord items in FIFO order."""
        return self.buffer.drain(max_items=max_items)

    def stop(self) -> None:
        """Idempotent graceful shutdown."""
        with self._lock:
            if self._state in (CollectorState.STOPPED, CollectorState.ERROR):
                self._stop_event.set()
                return
            self._state = CollectorState.STOPPING
            self._stop_event.set()

        streamer = self._streamer
        if streamer is not None and hasattr(streamer, "stop"):
            try:
                streamer.stop()
            except Exception as exc:
                logger.warning("Error stopping NFStreamer: %s", exc)

        with self._lock:
            if self._state != CollectorState.ERROR:
                self._state = CollectorState.STOPPED

    def install_signal_handlers(self) -> None:
        """Register SIGINT and SIGTERM handlers for graceful CLI shutdown."""
        def _handle(signum: int, _frame: Any) -> None:
            logger.info("Received signal %s; stopping collector...", signum)
            self.stop()

        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, _handle)
            signal.signal(signal.SIGTERM, _handle)

    def get_health(self) -> CollectorHealth:
        """Return current CollectorHealth snapshot."""
        buf_stats = self.buffer.stats()
        with self._lock:
            uptime = 0.0
            if self._started_at is not None:
                uptime = round(
                    (datetime.now(timezone.utc) - self._started_at).total_seconds(), 3
                )
            return CollectorHealth(
                state=self._state.value,
                capture_mode=self.config.mode,
                source=self.config.source,
                nfstream_version=self._nfstream_version,
                started_at=self._started_at.isoformat() if self._started_at else None,
                uptime_seconds=uptime,
                packets_observed=self._packets_observed,
                flows_generated=self._flows_generated,
                incomplete_flows=self._incomplete_flows,
                malformed_flows=self._malformed_flows,
                flow_errors=self._flow_errors,
                buffer_size=buf_stats["current_size"],
                buffer_dropped=buf_stats["dropped_backpressure"],
                restarts=self._restarts,
                last_flow_at=self._last_flow_at.isoformat() if self._last_flow_at else None,
                error=self._error,
            )

    def get_recent_flows(self) -> List[RawFlowRecord]:
        """Return bounded snapshot of recent RawFlowRecord entries."""
        with self._lock:
            return list(self._recent_flows)
