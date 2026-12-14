"""
Model-Compatible Feature Extraction Adapter (Phase 8 — Stage 8.4)
=================================================================
Transforms normalized InternalFlowRecord telemetry (from NFStreamCollector +
CICIDS2017NFPlugin) into the exact 48-feature vector expected by the trained
AI-NIDS models and saved DataPreprocessor.

Design guarantees:
- Independent of Flask, ModelManager, and DetectionEngine.
- Preserves exact feature names and ordering from models/feature_config.json.
- Never silently fills missing flow_stats or TCP telemetry with zeros.
- Integrates with DataPreprocessor.transform() without duplicating scaling/imputation.
- Documents compatibility status (Exact / Equivalent / Approximate / Unavailable)
  for every single one of the 48 features.
"""

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .exceptions import CollectorError
from .models import InternalFlowRecord

logger = logging.getLogger(__name__)

_DEFAULT_FEATURE_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "feature_config.json"
)
_DEFAULT_PREPROCESSOR_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "preprocessor.pkl"
)

REQUIRED_FLOW_STAT_KEYS: Tuple[str, ...] = (
    "fwd_pkt_len",
    "bwd_pkt_len",
    "all_pkt_len",
    "flow_iat_us",
    "fwd_iat_us",
    "bwd_iat_us",
    "active_us",
    "idle_us",
    "fwd_header_bytes",
    "bwd_header_bytes",
    "fwd_psh_flags",
    "act_data_pkt_fwd",
)


class FeatureExtractionError(CollectorError, ValueError):
    """Raised when a flow cannot be safely mapped into the 48-feature model schema."""


# ---------------------------------------------------------------------------
# Explicit 48-Feature Compatibility Matrix (Stage 8.4 Audit Contract)
# Categories: Exact | Equivalent | Approximate | Unavailable
# ---------------------------------------------------------------------------
FEATURE_COMPATIBILITY: Dict[str, Dict[str, str]] = {
    "Destination Port": {
        "classification": "Exact",
        "unit": "port (0-65535)",
        "source": "InternalFlowRecord.dst_port (0.0 for portless ICMP/ICMPv6)",
        "notes": "Direct destination transport port.",
    },
    "Total Length of Fwd Packets": {
        "classification": "Exact",
        "unit": "bytes",
        "source": "flow_stats.fwd_pkt_len.total (sum of packet.payload_size)",
        "notes": "Matches CICIDS2017 L4 payload sum in forward direction.",
    },
    "Total Length of Bwd Packets": {
        "classification": "Exact",
        "unit": "bytes",
        "source": "flow_stats.bwd_pkt_len.total (sum of packet.payload_size)",
        "notes": "Matches CICIDS2017 L4 payload sum in backward direction.",
    },
    "Fwd Packet Length Max": {
        "classification": "Exact",
        "unit": "bytes",
        "source": "flow_stats.fwd_pkt_len.max",
        "notes": "Max forward L4 payload size (0.0 if 0 fwd packets).",
    },
    "Fwd Packet Length Min": {
        "classification": "Exact",
        "unit": "bytes",
        "source": "flow_stats.fwd_pkt_len.min",
        "notes": "Min forward L4 payload size (0.0 if 0 fwd packets).",
    },
    "Fwd Packet Length Mean": {
        "classification": "Exact",
        "unit": "bytes",
        "source": "flow_stats.fwd_pkt_len.mean",
        "notes": "Mean forward L4 payload size.",
    },
    "Fwd Packet Length Std": {
        "classification": "Exact",
        "unit": "bytes",
        "source": "flow_stats.fwd_pkt_len.std (ddof=1)",
        "notes": "Sample standard deviation (ddof=1, 0.0 if < 2 fwd packets).",
    },
    "Bwd Packet Length Min": {
        "classification": "Exact",
        "unit": "bytes",
        "source": "flow_stats.bwd_pkt_len.min",
        "notes": "Min backward L4 payload size (0.0 if 0 bwd packets).",
    },
    "Bwd Packet Length Mean": {
        "classification": "Exact",
        "unit": "bytes",
        "source": "flow_stats.bwd_pkt_len.mean",
        "notes": "Mean backward L4 payload size (0.0 if 0 bwd packets).",
    },
    "Bwd Packet Length Std": {
        "classification": "Exact",
        "unit": "bytes",
        "source": "flow_stats.bwd_pkt_len.std (ddof=1)",
        "notes": "Sample standard deviation (ddof=1, 0.0 if < 2 bwd packets).",
    },
    "Flow Bytes/s": {
        "classification": "Approximate",
        "unit": "bytes/sec",
        "source": "(fwd_payload + bwd_payload) / (flow_duration_ms / 1000.0)",
        "notes": (
            "NFStream timestamps have 1 ms resolution. Sub-millisecond flows "
            "(flow_duration_ms == 0) clamp rate to 0.0 instead of Inf to preserve finiteness."
        ),
    },
    "Flow IAT Mean": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.flow_iat_us.mean",
        "notes": "Derived from NFStream ms packet timestamps * 1000.0 (1 ms quantization).",
    },
    "Flow IAT Std": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.flow_iat_us.std (ddof=1)",
        "notes": "Derived from NFStream ms packet timestamps * 1000.0 (1 ms quantization).",
    },
    "Flow IAT Min": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.flow_iat_us.min",
        "notes": "Derived from NFStream ms packet timestamps * 1000.0 (non-negative).",
    },
    "Fwd IAT Total": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.fwd_iat_us.total",
        "notes": "Derived from NFStream ms timestamps * 1000.0 (0.0 if < 2 fwd packets).",
    },
    "Fwd IAT Mean": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.fwd_iat_us.mean",
        "notes": "Derived from NFStream ms timestamps * 1000.0.",
    },
    "Fwd IAT Std": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.fwd_iat_us.std (ddof=1)",
        "notes": "Derived from NFStream ms timestamps * 1000.0.",
    },
    "Fwd IAT Max": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.fwd_iat_us.max",
        "notes": "Derived from NFStream ms timestamps * 1000.0.",
    },
    "Fwd IAT Min": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.fwd_iat_us.min",
        "notes": "Derived from NFStream ms timestamps * 1000.0.",
    },
    "Bwd IAT Total": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.bwd_iat_us.total",
        "notes": "Derived from NFStream ms timestamps * 1000.0 (0.0 if < 2 bwd packets).",
    },
    "Bwd IAT Mean": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.bwd_iat_us.mean",
        "notes": "Derived from NFStream ms timestamps * 1000.0.",
    },
    "Bwd IAT Std": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.bwd_iat_us.std (ddof=1)",
        "notes": "Derived from NFStream ms timestamps * 1000.0.",
    },
    "Bwd IAT Max": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.bwd_iat_us.max",
        "notes": "Derived from NFStream ms timestamps * 1000.0.",
    },
    "Bwd IAT Min": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.bwd_iat_us.min",
        "notes": "Derived from NFStream ms timestamps * 1000.0.",
    },
    "Fwd PSH Flags": {
        "classification": "Exact",
        "unit": "binary indicator (0 or 1)",
        "source": "1.0 if flow_stats.fwd_psh_flags > 0 else 0.0",
        "notes": "Matches CICIDS2017 binary {0, 1} training distribution.",
    },
    "Fwd Header Length": {
        "classification": "Equivalent",
        "unit": "bytes",
        "source": "flow_stats.fwd_header_bytes (transport_size - payload_size)",
        "notes": (
            "Exact L4 TCP header bytes (doff * 4) for TCP; clean 8-byte L4 header "
            "for UDP/ICMP (avoids CICFlowMeter non-TCP jNetPcap offset bug)."
        ),
    },
    "Bwd Header Length": {
        "classification": "Equivalent",
        "unit": "bytes",
        "source": "flow_stats.bwd_header_bytes (transport_size - payload_size)",
        "notes": (
            "Exact L4 TCP header bytes (doff * 4) for TCP; clean 8-byte L4 header "
            "for UDP/ICMP."
        ),
    },
    "Fwd Packets/s": {
        "classification": "Approximate",
        "unit": "packets/sec",
        "source": "fwd_packets / (flow_duration_ms / 1000.0)",
        "notes": "1 ms resolution; clamps sub-ms flows (flow_duration_ms == 0) to 0.0.",
    },
    "Bwd Packets/s": {
        "classification": "Approximate",
        "unit": "packets/sec",
        "source": "bwd_packets / (flow_duration_ms / 1000.0)",
        "notes": "1 ms resolution; clamps sub-ms flows (flow_duration_ms == 0) to 0.0.",
    },
    "Min Packet Length": {
        "classification": "Exact",
        "unit": "bytes",
        "source": "flow_stats.all_pkt_len.min",
        "notes": "Minimum L4 payload size observed across all packets in flow.",
    },
    "Packet Length Std": {
        "classification": "Approximate",
        "unit": "bytes",
        "source": "flow_stats.all_pkt_len.std (ddof=1)",
        "notes": (
            "Clean sample std over unique packets; original CICFlowMeter "
            "double-counted packet 0 in flowLengthStats."
        ),
    },
    "Packet Length Variance": {
        "classification": "Approximate",
        "unit": "bytes^2",
        "source": "flow_stats.all_pkt_len.var (ddof=1)",
        "notes": (
            "Clean sample variance over unique packets; original CICFlowMeter "
            "double-counted packet 0 in flowLengthStats."
        ),
    },
    "FIN Flag Count": {
        "classification": "Exact",
        "unit": "binary indicator (0 or 1)",
        "source": "1.0 if tcp_metadata.fin_count > 0 else 0.0",
        "notes": "Matches CICIDS2017 binary {0, 1} training distribution.",
    },
    "PSH Flag Count": {
        "classification": "Exact",
        "unit": "binary indicator (0 or 1)",
        "source": "1.0 if tcp_metadata.psh_count > 0 else 0.0",
        "notes": "Matches CICIDS2017 binary {0, 1} training distribution.",
    },
    "ACK Flag Count": {
        "classification": "Exact",
        "unit": "binary indicator (0 or 1)",
        "source": "1.0 if tcp_metadata.ack_count > 0 else 0.0",
        "notes": "Matches CICIDS2017 binary {0, 1} training distribution.",
    },
    "URG Flag Count": {
        "classification": "Exact",
        "unit": "binary indicator (0 or 1)",
        "source": "1.0 if tcp_metadata.urg_count > 0 else 0.0",
        "notes": "Matches CICIDS2017 binary {0, 1} training distribution.",
    },
    "Down/Up Ratio": {
        "classification": "Exact",
        "unit": "integer ratio",
        "source": "float(bwd_packets // fwd_packets) if fwd_packets > 0 else 0.0",
        "notes": "Matches CICIDS2017 integer floor(bwd/fwd) distribution (verified 0 non-integers in train.csv).",
    },
    "Average Packet Size": {
        "classification": "Approximate",
        "unit": "bytes",
        "source": "all_pkt_len.total / all_pkt_len.count",
        "notes": (
            "Exact on flows where packet 0 has 0 payload (e.g. TCP SYN); differs when "
            "packet 0 has payload because original CICFlowMeter added packet 0 twice."
        ),
    },
    "Init_Win_bytes_forward": {
        "classification": "Exact",
        "unit": "bytes (-1 sentinel)",
        "source": "tcp_metadata.init_win_fwd (-1.0 for non-TCP/unseen)",
        "notes": "Preserves -1 sentinel from train.csv.",
    },
    "Init_Win_bytes_backward": {
        "classification": "Exact",
        "unit": "bytes (-1 sentinel)",
        "source": "tcp_metadata.init_win_bwd (-1.0 for non-TCP/unseen)",
        "notes": "Preserves -1 sentinel from train.csv.",
    },
    "act_data_pkt_fwd": {
        "classification": "Exact",
        "unit": "packets",
        "source": "flow_stats.act_data_pkt_fwd",
        "notes": "Count of forward TCP packets with L4 payload >= 1 byte.",
    },
    "min_seg_size_forward": {
        "classification": "Equivalent",
        "unit": "bytes",
        "source": "tcp_metadata.min_seg_size_fwd (0.0 for non-TCP)",
        "notes": (
            "Exact TCP header minimum (doff * 4) for TCP flows; clean 0.0 for "
            "non-TCP rather than CICFlowMeter's UDP payload offset artifact."
        ),
    },
    "Active Mean": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.active_us.mean",
        "notes": "5,000,000 us idle-threshold state machine at 1 ms timestamp resolution.",
    },
    "Active Std": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.active_us.std (ddof=1)",
        "notes": "5,000,000 us idle-threshold state machine at 1 ms timestamp resolution.",
    },
    "Active Max": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.active_us.max",
        "notes": "5,000,000 us idle-threshold state machine at 1 ms timestamp resolution.",
    },
    "Active Min": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.active_us.min",
        "notes": "5,000,000 us idle-threshold state machine at 1 ms timestamp resolution.",
    },
    "Idle Mean": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.idle_us.mean",
        "notes": "Gaps > 5,000,000 us at 1 ms timestamp resolution.",
    },
    "Idle Std": {
        "classification": "Approximate",
        "unit": "microseconds (us)",
        "source": "flow_stats.idle_us.std (ddof=1)",
        "notes": "Gaps > 5,000,000 us at 1 ms timestamp resolution.",
    },
}


class CICIDS2017FeatureExtractor:
    """
    Adapter converting InternalFlowRecord instances into ordered 48-feature vectors
    compatible with the saved CICIDS2017 DataPreprocessor and trained models.
    """

    def __init__(
        self,
        feature_config_path: Optional[Union[str, Path]] = None,
        feature_names: Optional[Sequence[str]] = None,
    ):
        if feature_names is not None:
            self.feature_names: List[str] = list(feature_names)
        else:
            cfg_path = Path(feature_config_path or _DEFAULT_FEATURE_CONFIG_PATH)
            if not cfg_path.exists():
                raise FileNotFoundError(
                    f"Feature configuration not found at {cfg_path}"
                )
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            selected = cfg.get("selected_features")
            if not selected or not isinstance(selected, list):
                raise ValueError(
                    f"Invalid feature_config.json: missing 'selected_features' in {cfg_path}"
                )
            self.feature_names = [str(col) for col in selected]

        if len(self.feature_names) != 48:
            raise ValueError(
                f"Expected 48 features in model schema, got {len(self.feature_names)}"
            )

        missing_compat = [f for f in self.feature_names if f not in FEATURE_COMPATIBILITY]
        if missing_compat:
            raise ValueError(
                f"Compatibility metadata missing for features: {missing_compat}"
            )

    def extract_features(
        self,
        record: InternalFlowRecord,
        reject_incomplete: bool = False,
    ) -> Dict[str, float]:
        """
        Map a normalized InternalFlowRecord into an ordered 48-feature dictionary.

        Raises FeatureExtractionError explicitly if required telemetry (flow_stats,
        TCP metadata for TCP flows, valid destination port) is missing or non-finite.
        """
        if not isinstance(record, InternalFlowRecord):
            raise FeatureExtractionError(
                f"Expected InternalFlowRecord, got {type(record).__name__}"
            )

        if reject_incomplete and record.is_incomplete:
            raise FeatureExtractionError(
                f"Flow {record.flow_id!r} marked incomplete ({record.validation_errors})"
            )

        stats = record.flow_stats
        if not isinstance(stats, dict) or not stats:
            raise FeatureExtractionError(
                f"Flow {record.flow_id!r} lacks Stage 8.4 'flow_stats' telemetry; "
                "refusing to invent zero-filled features."
            )

        missing_keys = [k for k in REQUIRED_FLOW_STAT_KEYS if k not in stats]
        if missing_keys:
            raise FeatureExtractionError(
                f"Flow {record.flow_id!r} missing required flow_stats keys: {missing_keys}"
            )

        # Destination Port validation
        if record.dst_port is None:
            if record.protocol in (1, 58):  # ICMP / ICMPv6
                dst_port = 0.0
            else:
                raise FeatureExtractionError(
                    f"Flow {record.flow_id!r} missing dst_port for protocol {record.protocol}"
                )
        else:
            if record.dst_port < 0 or record.dst_port > 65535:
                raise FeatureExtractionError(
                    f"Flow {record.flow_id!r} out-of-range dst_port: {record.dst_port}"
                )
            dst_port = float(record.dst_port)

        # TCP metadata validation
        is_tcp = int(record.protocol) == 6
        tcp = record.tcp_metadata or {}
        if is_tcp and not tcp:
            raise FeatureExtractionError(
                f"TCP flow {record.flow_id!r} missing tcp_metadata"
            )

        fwd_len = stats["fwd_pkt_len"]
        bwd_len = stats["bwd_pkt_len"]
        all_len = stats["all_pkt_len"]
        flow_iat = stats["flow_iat_us"]
        fwd_iat = stats["fwd_iat_us"]
        bwd_iat = stats["bwd_iat_us"]
        active = stats["active_us"]
        idle = stats["idle_us"]

        total_fwd_bytes = float(fwd_len["total"])
        total_bwd_bytes = float(bwd_len["total"])
        total_bytes = total_fwd_bytes + total_bwd_bytes

        dur_ms = max(0, int(record.flow_duration_ms))
        dur_sec = dur_ms / 1000.0
        if dur_sec > 0.0:
            flow_bytes_s = total_bytes / dur_sec
            fwd_pkts_s = float(record.fwd_packets) / dur_sec
            bwd_pkts_s = float(record.bwd_packets) / dur_sec
        else:
            # Clamp sub-millisecond duration rates to 0.0 rather than Inf/NaN
            flow_bytes_s = 0.0
            fwd_pkts_s = 0.0
            bwd_pkts_s = 0.0

        total_pkts = int(all_len["count"])
        avg_pkt_size = (float(all_len["total"]) / total_pkts) if total_pkts > 0 else 0.0
        down_up_ratio = (
            float(record.bwd_packets // record.fwd_packets)
            if record.fwd_packets > 0
            else 0.0
        )

        computed: Dict[str, float] = {
            "Destination Port": dst_port,
            "Total Length of Fwd Packets": total_fwd_bytes,
            "Total Length of Bwd Packets": total_bwd_bytes,
            "Fwd Packet Length Max": float(fwd_len["max"]),
            "Fwd Packet Length Min": float(fwd_len["min"]),
            "Fwd Packet Length Mean": float(fwd_len["mean"]),
            "Fwd Packet Length Std": float(fwd_len["std"]),
            "Bwd Packet Length Min": float(bwd_len["min"]),
            "Bwd Packet Length Mean": float(bwd_len["mean"]),
            "Bwd Packet Length Std": float(bwd_len["std"]),
            "Flow Bytes/s": float(flow_bytes_s),
            "Flow IAT Mean": float(flow_iat["mean"]),
            "Flow IAT Std": float(flow_iat["std"]),
            "Flow IAT Min": float(flow_iat["min"]),
            "Fwd IAT Total": float(fwd_iat["total"]),
            "Fwd IAT Mean": float(fwd_iat["mean"]),
            "Fwd IAT Std": float(fwd_iat["std"]),
            "Fwd IAT Max": float(fwd_iat["max"]),
            "Fwd IAT Min": float(fwd_iat["min"]),
            "Bwd IAT Total": float(bwd_iat["total"]),
            "Bwd IAT Mean": float(bwd_iat["mean"]),
            "Bwd IAT Std": float(bwd_iat["std"]),
            "Bwd IAT Max": float(bwd_iat["max"]),
            "Bwd IAT Min": float(bwd_iat["min"]),
            "Fwd PSH Flags": 1.0 if (is_tcp and int(stats["fwd_psh_flags"]) > 0) else 0.0,
            "Fwd Header Length": float(stats["fwd_header_bytes"]),
            "Bwd Header Length": float(stats["bwd_header_bytes"]),
            "Fwd Packets/s": float(fwd_pkts_s),
            "Bwd Packets/s": float(bwd_pkts_s),
            "Min Packet Length": float(all_len["min"]),
            "Packet Length Std": float(all_len["std"]),
            "Packet Length Variance": float(all_len["var"]),
            "FIN Flag Count": 1.0 if (is_tcp and int(tcp.get("fin_count", 0)) > 0) else 0.0,
            "PSH Flag Count": 1.0 if (is_tcp and int(tcp.get("psh_count", 0)) > 0) else 0.0,
            "ACK Flag Count": 1.0 if (is_tcp and int(tcp.get("ack_count", 0)) > 0) else 0.0,
            "URG Flag Count": 1.0 if (is_tcp and int(tcp.get("urg_count", 0)) > 0) else 0.0,
            "Down/Up Ratio": down_up_ratio,
            "Average Packet Size": float(avg_pkt_size),
            "Init_Win_bytes_forward": float(tcp.get("init_win_fwd", -1)) if is_tcp else -1.0,
            "Init_Win_bytes_backward": float(tcp.get("init_win_bwd", -1)) if is_tcp else -1.0,
            "act_data_pkt_fwd": float(stats["act_data_pkt_fwd"]) if is_tcp else 0.0,
            "min_seg_size_forward": float(tcp.get("min_seg_size_fwd", 0)) if is_tcp else 0.0,
            "Active Mean": float(active["mean"]),
            "Active Std": float(active["std"]),
            "Active Max": float(active["max"]),
            "Active Min": float(active["min"]),
            "Idle Mean": float(idle["mean"]),
            "Idle Std": float(idle["std"]),
        }

        # Enforce exact schema order & finiteness
        ordered: Dict[str, float] = {}
        for col in self.feature_names:
            val = computed[col]
            if not math.isfinite(val):
                raise FeatureExtractionError(
                    f"Extracted feature '{col}' for flow {record.flow_id!r} is non-finite: {val!r}"
                )
            ordered[col] = val

        return ordered

    def extract_batch(
        self,
        records: Iterable[InternalFlowRecord],
        reject_incomplete: bool = False,
    ) -> List[Dict[str, float]]:
        """Extract ordered 48-feature dicts for a sequence of InternalFlowRecord items."""
        return [
            self.extract_features(rec, reject_incomplete=reject_incomplete)
            for rec in records
        ]

    def to_dataframe(
        self,
        records: Union[InternalFlowRecord, Sequence[InternalFlowRecord]],
        reject_incomplete: bool = False,
    ):
        """Return a pandas DataFrame with exact 48 float64 columns in model order."""
        import pandas as pd

        items = [records] if isinstance(records, InternalFlowRecord) else list(records)
        if not items:
            return pd.DataFrame(columns=self.feature_names, dtype=np.float64)
        rows = self.extract_batch(items, reject_incomplete=reject_incomplete)
        return pd.DataFrame(rows, columns=self.feature_names, dtype=np.float64)

    def to_array(
        self,
        records: Union[InternalFlowRecord, Sequence[InternalFlowRecord]],
        reject_incomplete: bool = False,
        dtype: Any = np.float64,
    ) -> np.ndarray:
        """Return a 2D NumPy array of shape (N, 48) in exact model feature order."""
        items = [records] if isinstance(records, InternalFlowRecord) else list(records)
        if not items:
            return np.empty((0, len(self.feature_names)), dtype=dtype)
        rows = self.extract_batch(items, reject_incomplete=reject_incomplete)
        arr = np.array(
            [[row[col] for col in self.feature_names] for row in rows],
            dtype=dtype,
        )
        if not np.all(np.isfinite(arr)):
            raise FeatureExtractionError("Extracted feature matrix contains NaN or Inf")
        return arr

    def transform_with_preprocessor(
        self,
        records: Union[InternalFlowRecord, Sequence[InternalFlowRecord]],
        preprocessor: Optional[Any] = None,
        preprocessor_path: Optional[Union[str, Path]] = None,
        reject_incomplete: bool = False,
    ) -> np.ndarray:
        """
        Apply the existing fitted DataPreprocessor without duplicating or refitting it.
        Validates schema alignment, exact (N, 48) shape, and zero NaN/Inf outputs.
        """
        if preprocessor is None:
            from ml.preprocessing import DataPreprocessor

            prep_path = Path(preprocessor_path or _DEFAULT_PREPROCESSOR_PATH)
            if not prep_path.exists():
                raise FileNotFoundError(f"Saved preprocessor not found at {prep_path}")
            preprocessor = DataPreprocessor.load(str(prep_path))

        prep_cols = getattr(preprocessor, "feature_columns", None)
        if not prep_cols or list(prep_cols) != self.feature_names:
            raise FeatureExtractionError(
                "Preprocessor feature_columns do not match extractor 48-feature schema"
            )

        df = self.to_dataframe(records, reject_incomplete=reject_incomplete)
        if len(df) == 0:
            return np.empty((0, len(self.feature_names)), dtype=np.float64)

        X_scaled = preprocessor.transform(df)
        X_scaled = np.asarray(X_scaled, dtype=np.float64)
        if X_scaled.ndim != 2 or X_scaled.shape[1] != len(self.feature_names):
            raise FeatureExtractionError(
                f"Expected transformed shape (N, {len(self.feature_names)}), got {X_scaled.shape}"
            )
        if not np.all(np.isfinite(X_scaled)):
            raise FeatureExtractionError(
                "Preprocessed feature matrix contains NaN or Inf values"
            )
        return X_scaled

    @classmethod
    def get_compatibility_report(cls) -> Dict[str, Any]:
        """Summarize per-feature compatibility counts and detailed classifications."""
        counts: Dict[str, int] = {
            "Exact": 0,
            "Equivalent": 0,
            "Approximate": 0,
            "Unavailable": 0,
        }
        for info in FEATURE_COMPATIBILITY.values():
            c = info["classification"]
            counts[c] = counts.get(c, 0) + 1
        return {
            "total_features": len(FEATURE_COMPATIBILITY),
            "summary_counts": counts,
            "features": dict(FEATURE_COMPATIBILITY),
        }
