"""
Live Flow Ingestion Service (Phase 8 — Stage 8.5)
=================================================
Connects normalized InternalFlowRecord telemetry (from NFStreamCollector +
CICIDS2017FeatureExtractor) to the existing AI-NIDS ModelManager and
DetectionEngine via a bounded, thread-safe handoff queue.

Design guarantees:
- Reuses ModelManager and DetectionEngine (no duplicate model loading).
- Respects DeploymentProfile restrictions (e.g., disables SHAP on 'edge').
- Non-blocking packet capture handoff via bounded Queue + backpressure.
- Duplicate-flow suppression via bounded time-windowed cache.
- Error isolation for invalid flows, model unavailability, and DB errors.
- Graceful background worker startup and shutdown.
"""

from collections import OrderedDict, deque
from datetime import datetime, timezone
import logging
import queue
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple, Union

from collectors.feature_extractor import (
    CICIDS2017FeatureExtractor,
    FeatureExtractionError,
)
from collectors.models import InternalFlowRecord

logger = logging.getLogger(__name__)

PROFILE_INGESTION_QUEUE_SIZES: Dict[str, int] = {
    "edge": 250,
    "desktop": 1000,
    "server": 5000,
    "high_performance": 10000,
}


class QueueFullError(RuntimeError):
    """Raised when the bounded ingestion queue is saturated under 'reject' policy."""


class LiveFlowIngestionService:
    """
    Thread-safe live flow ingestion orchestrator with bounded queuing,
    backpressure, duplicate suppression, and background inference.
    """

    def __init__(
        self,
        model_manager: Any,
        detection_engine: Optional[Any] = None,
        feature_extractor: Optional[CICIDS2017FeatureExtractor] = None,
        app: Optional[Any] = None,
        queue_maxsize: Optional[int] = None,
        batch_size: Optional[int] = None,
        backpressure_policy: str = "reject",
        dedup_window_seconds: float = 60.0,
        dedup_max_entries: int = 10000,
        recent_limit: int = 200,
        reject_incomplete: bool = False,
        persist_to_db: bool = True,
        persist_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any], Optional[set]], None]] = None,
    ):
        self.model_manager = model_manager
        if detection_engine is not None:
            self.detection_engine = detection_engine
        else:
            from detection.detector import DetectionEngine

            self.detection_engine = DetectionEngine.from_model_manager(model_manager)

        self.feature_extractor = feature_extractor or CICIDS2017FeatureExtractor()
        self.app = app

        profile = getattr(model_manager, "profile", None)
        profile_name = getattr(profile, "name", "desktop") if profile is not None else "desktop"
        profile_max_batch = int(getattr(profile, "max_batch_size", 500)) if profile is not None else 500
        self.profile_enable_shap: bool = (
            bool(getattr(profile, "enable_shap", True)) if profile is not None else True
        )

        default_q = PROFILE_INGESTION_QUEUE_SIZES.get(profile_name, 1000)
        self.queue_maxsize = int(queue_maxsize if queue_maxsize is not None else default_q)
        if self.queue_maxsize < 1:
            raise ValueError(f"queue_maxsize must be >= 1, got {self.queue_maxsize}")

        default_batch = min(32, profile_max_batch)
        self.batch_size = int(batch_size if batch_size is not None else default_batch)
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.batch_size > profile_max_batch:
            self.batch_size = profile_max_batch

        if backpressure_policy not in ("reject", "drop_oldest"):
            raise ValueError(
                f"backpressure_policy must be 'reject' or 'drop_oldest', got {backpressure_policy!r}"
            )
        self.backpressure_policy = backpressure_policy
        self.dedup_window_seconds = float(dedup_window_seconds)
        self.dedup_max_entries = int(dedup_max_entries)
        self.recent_limit = int(recent_limit)
        self.reject_incomplete = bool(reject_incomplete)
        self.persist_to_db = bool(persist_to_db)
        self._persist_fn = persist_fn

        self._queue: queue.Queue = queue.Queue(maxsize=self.queue_maxsize)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._running = False

        self._collector: Optional[Any] = None
        self._dedup_cache: OrderedDict[Tuple[Any, ...], float] = OrderedDict()
        self._recent_detections: Deque[Dict[str, Any]] = deque(maxlen=self.recent_limit)

        # Processing statistics
        self._flows_submitted = 0
        self._flows_processed = 0
        self._threats_detected = 0
        self._benign_detected = 0
        self._invalid_flows_rejected = 0
        self._duplicates_skipped = 0
        self._dropped_queue_full = 0
        self._inference_errors = 0
        self._db_errors = 0
        self._total_latency_ms = 0.0
        self._last_processed_at: Optional[str] = None
        self._last_error: Optional[str] = None
        self._started_at: Optional[str] = None

    # ------------------------------------------------------------------
    # Collector Attachment & Status
    # ------------------------------------------------------------------

    def attach_collector(self, collector: Any) -> None:
        """Attach an NFStreamCollector and wire non-blocking flow handoff."""
        with self._lock:
            self._collector = collector
            if collector is not None and hasattr(collector, "on_internal_flow"):
                collector.on_internal_flow = self.on_collector_flow

    def detach_collector(self) -> None:
        """Detach any attached collector safely."""
        with self._lock:
            if self._collector is not None and getattr(self._collector, "on_internal_flow", None) == self.on_collector_flow:
                self._collector.on_internal_flow = None
            self._collector = None

    def on_collector_flow(self, record: InternalFlowRecord) -> None:
        """
        Callback invoked by NFStreamCollector for each completed flow.
        Never raises back into the packet-capture loop.
        """
        try:
            self.submit_flow(record)
        except Exception as exc:
            logger.warning("Live ingestion handoff dropped flow %s: %s", getattr(record, "flow_id", "?"), exc)

    def get_collector_status(self) -> Dict[str, Any]:
        """Return collector connection & health status without raising."""
        with self._lock:
            collector = self._collector
        if collector is None:
            return {
                "connected": False,
                "mode": "unattached",
                "health": None,
            }
        try:
            health = collector.get_health().to_dict()
            state = health.get("state")
            connected = state in ("RUNNING", "INITIALIZING")
            return {
                "connected": connected,
                "mode": health.get("capture_mode"),
                "health": health,
            }
        except Exception as exc:
            return {
                "connected": False,
                "mode": "error",
                "health": {"state": "ERROR", "error": str(exc)},
            }

    # ------------------------------------------------------------------
    # Worker Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start background inference worker thread idempotently."""
        with self._lock:
            if self._running and self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stop_event.clear()
            self._running = True
            self._started_at = datetime.now(timezone.utc).isoformat()
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="ai-nids-live-ingestion",
                daemon=True,
            )
            self._worker_thread.start()
            logger.info(
                "LiveFlowIngestionService started (queue_maxsize=%d, batch_size=%d, policy=%s)",
                self.queue_maxsize,
                self.batch_size,
                self.backpressure_policy,
            )

    def stop(self, timeout: float = 5.0, drain: bool = True) -> None:
        """Stop background inference worker gracefully."""
        with self._lock:
            if not self._running and self._worker_thread is None:
                return
            self._stop_event.set()
            worker = self._worker_thread

        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)

        if drain and not self._queue.empty():
            self._drain_remaining_sync()

        with self._lock:
            self._running = False
            self._worker_thread = None
        logger.info("LiveFlowIngestionService stopped")

    def _drain_remaining_sync(self) -> None:
        """Drain any remaining queued batches during graceful shutdown."""
        while not self._queue.empty():
            batch = []
            for _ in range(self.batch_size):
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            if batch:
                self._execute_batch(batch)

    # ------------------------------------------------------------------
    # Normalization, Validation & Deduplication
    # ------------------------------------------------------------------

    def _coerce_record(self, item: Union[InternalFlowRecord, Dict[str, Any]]) -> InternalFlowRecord:
        if isinstance(item, InternalFlowRecord):
            return item
        if isinstance(item, dict):
            return InternalFlowRecord.from_dict(item)
        raise FeatureExtractionError(f"Unsupported flow item type: {type(item).__name__}")

    @staticmethod
    def _dedup_key(record: InternalFlowRecord) -> Tuple[Any, ...]:
        return (
            record.flow_id,
            record.src_ip,
            record.dst_ip,
            record.src_port,
            record.dst_port,
            record.protocol,
            record.flow_start_ms,
            record.fwd_packets,
            record.bwd_packets,
        )

    def _is_duplicate(self, record: InternalFlowRecord) -> bool:
        if self.dedup_window_seconds <= 0:
            return False
        now = time.monotonic()
        key = self._dedup_key(record)
        with self._lock:
            # Prune expired entries from oldest end
            while self._dedup_cache:
                oldest_key, oldest_ts = next(iter(self._dedup_cache.items()))
                if now - oldest_ts > self.dedup_window_seconds:
                    self._dedup_cache.popitem(last=False)
                else:
                    break
            if key in self._dedup_cache:
                return True
            self._dedup_cache[key] = now
            while len(self._dedup_cache) > self.dedup_max_entries:
                self._dedup_cache.popitem(last=False)
            return False

    def _resolve_explain(self, requested_explain: Optional[bool]) -> bool:
        """Enforce deployment profile SHAP restrictions."""
        if not self.profile_enable_shap:
            return False
        if requested_explain is None:
            return self.profile_enable_shap
        return bool(requested_explain)

    def _prepare_flow_payload(
        self,
        item: Union[InternalFlowRecord, Dict[str, Any]],
    ) -> Tuple[InternalFlowRecord, Dict[str, Any]]:
        """Validate record, extract 48 features, and attach preserved flow metadata."""
        try:
            record = self._coerce_record(item)
            features = self.feature_extractor.extract_features(
                record, reject_incomplete=self.reject_incomplete
            )
        except Exception as exc:
            with self._lock:
                self._invalid_flows_rejected += 1
                self._last_error = str(exc)
            if isinstance(exc, FeatureExtractionError):
                raise
            raise FeatureExtractionError(str(exc)) from exc

        enriched: Dict[str, Any] = dict(features)
        enriched.update(
            {
                "flow_id": record.flow_id,
                "collector_id": record.collector_id,
                "flow_start_ms": record.flow_start_ms,
                "src_ip": record.src_ip,
                "dst_ip": record.dst_ip,
                "src_port": record.src_port,
                "dst_port": record.dst_port,
                "protocol": record.protocol,
                "protocol_name": record.protocol_name,
                "fwd_packets": record.fwd_packets,
                "bwd_packets": record.bwd_packets,
                "Flow Duration": float(record.flow_duration_ms) * 1000.0,
                "bytes_sent": int(record.fwd_bytes),
                "bytes_recv": int(record.bwd_bytes),
            }
        )
        return record, enriched

    # ------------------------------------------------------------------
    # Public Submission & Synchronous Processing
    # ------------------------------------------------------------------

    def submit_flow(
        self,
        item: Union[InternalFlowRecord, Dict[str, Any]],
        explain: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Validate and enqueue a single InternalFlowRecord (or serialized dict)
        for asynchronous inference without blocking packet capture.
        """
        with self._lock:
            self._flows_submitted += 1

        record, enriched = self._prepare_flow_payload(item)
        if self._is_duplicate(record):
            with self._lock:
                self._duplicates_skipped += 1
            return {
                "accepted": True,
                "duplicate": True,
                "flow_id": record.flow_id,
            }

        eff_explain = self._resolve_explain(explain)
        payload = (record, enriched, eff_explain)

        try:
            self._queue.put_nowait(payload)
            return {
                "accepted": True,
                "duplicate": False,
                "flow_id": record.flow_id,
                "queue_size": self._queue.qsize(),
            }
        except queue.Full:
            if self.backpressure_policy == "drop_oldest":
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(payload)
                except queue.Full:
                    with self._lock:
                        self._dropped_queue_full += 1
                    raise QueueFullError("Ingestion queue saturated")
                with self._lock:
                    self._dropped_queue_full += 1
                logger.warning("Ingestion queue full; evicted oldest flow (drop_oldest)")
                return {
                    "accepted": True,
                    "duplicate": False,
                    "evicted_oldest": True,
                    "flow_id": record.flow_id,
                    "queue_size": self._queue.qsize(),
                }

            with self._lock:
                self._dropped_queue_full += 1
            logger.warning("Ingestion queue full (%d); rejecting flow %s", self.queue_maxsize, record.flow_id)
            raise QueueFullError(
                f"Ingestion queue saturated (maxsize={self.queue_maxsize})"
            )

    def process_records(
        self,
        items: List[Union[InternalFlowRecord, Dict[str, Any]]],
        explain: Optional[bool] = None,
        persist: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Synchronously validate, deduplicate, infer, and optionally persist
        a batch of InternalFlowRecord items or serialized dicts.
        """
        if not self.model_manager or not self.model_manager.is_ready():
            raise RuntimeError("Detection models are unavailable.")

        eff_explain = self._resolve_explain(explain)
        prepared: List[Tuple[InternalFlowRecord, Dict[str, Any], bool]] = []
        duplicates = 0

        for item in items:
            with self._lock:
                self._flows_submitted += 1
            record, enriched = self._prepare_flow_payload(item)
            if self._is_duplicate(record):
                duplicates += 1
                with self._lock:
                    self._duplicates_skipped += 1
                continue
            prepared.append((record, enriched, eff_explain))

        if not prepared:
            return {
                "processed": 0,
                "duplicates_skipped": duplicates,
                "threats_detected": 0,
                "results": [],
            }

        results = self._execute_batch(prepared, persist_override=persist, raise_on_error=True)
        return {
            "processed": len(results),
            "duplicates_skipped": duplicates,
            "threats_detected": sum(1 for r in results if r.get("is_threat")),
            "results": results,
        }

    # ------------------------------------------------------------------
    # Worker Loop & Inference Execution
    # ------------------------------------------------------------------

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                first = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            batch = [first]
            while len(batch) < self.batch_size:
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break

            self._execute_batch(batch)

    def _execute_batch(
        self,
        batch: List[Tuple[InternalFlowRecord, Dict[str, Any], bool]],
        persist_override: Optional[bool] = None,
        raise_on_error: bool = False,
    ) -> List[Dict[str, Any]]:
        if not self.model_manager or not self.model_manager.is_ready():
            err_msg = "Detection models are unavailable."
            with self._lock:
                self._inference_errors += len(batch)
                self._last_error = err_msg
            if raise_on_error:
                raise RuntimeError(err_msg)
            return []

        t0 = time.perf_counter()
        # Group by effective explain flag (usually uniform)
        eff_explain = any(item[2] for item in batch) and self.profile_enable_shap
        flow_dicts = [item[1] for item in batch]

        try:
            raw_results = self.detection_engine.analyze_batch(
                flow_dicts, explain=eff_explain
            )
        except Exception as exc:
            with self._lock:
                self._inference_errors += len(batch)
                self._last_error = str(exc)
            logger.error("Live inference error for batch of %d: %s", len(batch), exc)
            should_persist = self.persist_to_db if persist_override is None else bool(persist_override)
            if should_persist and self.app is not None:
                self._persist_failed_batch([item[0] for item in batch], str(exc))
            if raise_on_error:
                raise
            return []

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        detection_records: List[Dict[str, Any]] = []
        now_iso = datetime.now(timezone.utc).isoformat()

        for (record, _enriched, _exp), res in zip(batch, raw_results):
            det_rec = self._build_detection_record(record, res, now_iso)
            detection_records.append(det_rec)

        should_persist = self.persist_to_db if persist_override is None else bool(persist_override)
        if should_persist and self.app is not None:
            self._persist_batch(flow_dicts, raw_results)

        with self._lock:
            n = len(detection_records)
            threats = sum(1 for r in detection_records if r["is_threat"])
            self._flows_processed += n
            self._threats_detected += threats
            self._benign_detected += n - threats
            self._total_latency_ms += elapsed_ms
            self._last_processed_at = now_iso
            for det_rec in detection_records:
                self._recent_detections.appendleft(det_rec)

        return detection_records

    @staticmethod
    def _build_detection_record(
        record: InternalFlowRecord,
        res: Dict[str, Any],
        processed_at: str,
    ) -> Dict[str, Any]:
        """Combine preserved flow metadata with ML detection output."""
        return {
            "flow_id": record.flow_id,
            "collector_id": record.collector_id,
            "collected_at": record.collected_at,
            "processed_at": processed_at,
            "flow_metadata": {
                "src_ip": record.src_ip,
                "dst_ip": record.dst_ip,
                "src_port": record.src_port,
                "dst_port": record.dst_port,
                "protocol": record.protocol,
                "protocol_name": record.protocol_name,
                "flow_start_ms": record.flow_start_ms,
                "flow_end_ms": record.flow_end_ms,
                "flow_duration_ms": record.flow_duration_ms,
                "fwd_packets": record.fwd_packets,
                "bwd_packets": record.bwd_packets,
                "fwd_bytes": record.fwd_bytes,
                "bwd_bytes": record.bwd_bytes,
                "is_incomplete": record.is_incomplete,
            },
            "is_threat": bool(res.get("is_threat", False)),
            "attack_type": res.get("attack_type", "BENIGN"),
            "severity": res.get("severity", "info"),
            "confidence": float(res.get("confidence", 0.0)),
            "model_used": res.get("model_used"),
            "prediction": res.get("prediction", {}),
            "anomaly": res.get("anomaly", {}),
            "explanation": res.get("explanation", {}),
        }

    def _persist_batch(
        self,
        flow_dicts: List[Dict[str, Any]],
        raw_results: List[Dict[str, Any]],
    ) -> None:
        """Persist NetworkFlow and Alert rows safely inside app context."""
        try:
            with self.app.app_context():
                from app import db

                persist_fn = self._persist_fn
                if persist_fn is None:
                    from app.routes.api import _persist_detection

                    persist_fn = _persist_detection

                seen_alerts: set = set()
                for flow, res in zip(flow_dicts, raw_results):
                    persist_fn(flow, res, seen_alerts=seen_alerts)
                db.session.commit()
        except Exception as exc:
            with self._lock:
                self._db_errors += 1
                self._last_error = f"DB persistence error: {exc}"
            logger.error("Live ingestion DB persistence failed: %s", exc)
            try:
                with self.app.app_context():
                    from app import db

                    db.session.rollback()
            except Exception:
                pass

    def _persist_failed_batch(
        self,
        records: List[InternalFlowRecord],
        error_msg: str,
    ) -> None:
        """Persist failed flows explicitly with processing_status='failed' (never as BENIGN)."""
        try:
            with self.app.app_context():
                from app import db
                from app.models.database import NetworkFlow

                for rec in records:
                    nf = NetworkFlow(
                        flow_id=rec.flow_id,
                        source_ip=rec.src_ip,
                        destination_ip=rec.dst_ip,
                        source_port=rec.src_port,
                        destination_port=rec.dst_port,
                        protocol=rec.protocol_name or str(rec.protocol),
                        duration=float(rec.flow_duration_ms) * 1000.0,
                        total_bytes=int(rec.fwd_bytes) + int(rec.bwd_bytes),
                        packets_sent=int(rec.fwd_packets),
                        packets_recv=int(rec.bwd_packets),
                        bytes_sent=int(rec.fwd_bytes),
                        bytes_recv=int(rec.bwd_bytes),
                        label=None,
                        predicted_label=None,
                        binary_prediction=None,
                        is_anomaly=False,
                        collector_source=rec.collector_id,
                        processing_status="failed",
                        error_message=error_msg[:1000],
                    )
                    db.session.add(nf)
                db.session.commit()
        except Exception as exc:
            with self._lock:
                self._db_errors += 1
            logger.error("Failed to persist failed-flow batch: %s", exc)
            try:
                with self.app.app_context():
                    from app import db

                    db.session.rollback()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Status, Statistics, Configuration & Recent Detections
    # ------------------------------------------------------------------

    def get_status(self) -> Dict[str, Any]:
        collector_status = self.get_collector_status()
        model_ready = bool(self.model_manager and self.model_manager.is_ready())
        with self._lock:
            return {
                "running": self._running,
                "started_at": self._started_at,
                "model_ready": model_ready,
                "queue_size": self._queue.qsize(),
                "queue_maxsize": self.queue_maxsize,
                "collector_connected": collector_status["connected"],
                "collector": collector_status,
                "last_processed_at": self._last_processed_at,
                "last_error": self._last_error,
            }

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            avg_latency = (
                round(self._total_latency_ms / self._flows_processed, 3)
                if self._flows_processed > 0
                else 0.0
            )
            return {
                "flows_submitted": self._flows_submitted,
                "flows_processed": self._flows_processed,
                "threats_detected": self._threats_detected,
                "benign_detected": self._benign_detected,
                "invalid_flows_rejected": self._invalid_flows_rejected,
                "duplicates_skipped": self._duplicates_skipped,
                "dropped_queue_full": self._dropped_queue_full,
                "inference_errors": self._inference_errors,
                "db_errors": self._db_errors,
                "queue_size": self._queue.qsize(),
                "queue_maxsize": self.queue_maxsize,
                "avg_latency_ms_per_flow": avg_latency,
                "last_processed_at": self._last_processed_at,
                "last_error": self._last_error,
            }

    def get_config(self) -> Dict[str, Any]:
        profile = getattr(self.model_manager, "profile", None) if self.model_manager else None
        return {
            "profile": getattr(profile, "name", "unknown") if profile else "unknown",
            "enable_shap": self.profile_enable_shap,
            "load_autoencoder": bool(getattr(profile, "load_autoencoder", False)) if profile else False,
            "max_batch_size": int(getattr(profile, "max_batch_size", self.batch_size)) if profile else self.batch_size,
            "queue_maxsize": self.queue_maxsize,
            "batch_size": self.batch_size,
            "backpressure_policy": self.backpressure_policy,
            "dedup_window_seconds": self.dedup_window_seconds,
            "dedup_max_entries": self.dedup_max_entries,
            "recent_limit": self.recent_limit,
            "reject_incomplete": self.reject_incomplete,
            "persist_to_db": self.persist_to_db,
        }

    def get_recent_detections(self, limit: int = 50) -> List[Dict[str, Any]]:
        clamped = max(1, min(int(limit), self.recent_limit))
        with self._lock:
            return list(self._recent_detections)[:clamped]
