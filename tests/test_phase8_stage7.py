"""
Phase 8 Stage 8.7 Reliability & Controlled Validation Tests:
- Collector restart
- Flask application restart (DB persistence continuity)
- Database unavailability recovery
- Queue saturation
- Temporary network interruption recovery
- Sustained multi-batch operation
- Controlled validation harness execution
"""

from pathlib import Path
from types import SimpleNamespace
import time

import pytest

from app import create_app, db
from app.models.database import APIKey, NetworkFlow, User
from app.models.migrations import run_schema_migrations
from collectors.config import CollectorConfig
from collectors.models import CollectorState
from collectors.nfstream_collector import NFStreamCollector
from detection.live_ingestion import LiveFlowIngestionService, QueueFullError
from ml.inference.model_manager import ModelManager
from scripts.validate_stage8_7 import run_validation
from tests.test_phase8_stage5 import _make_live_record_from_pcap


def test_collector_restart_across_runs(tmp_path):
    rec_src = _make_live_record_from_pcap(tmp_path, dst_port=80, flow_idx=1)
    pcap = tmp_path / "stage5_80_1.pcap"
    cfg = CollectorConfig(mode="pcap", pcap_path=str(pcap))
    collector = NFStreamCollector(cfg)

    r1 = collector.collect_internal()
    assert len(r1) == 1
    assert collector.state == CollectorState.STOPPED

    # Re-initialize & run again
    collector.initialize()
    r2 = collector.collect_internal()
    assert len(r2) == 1
    assert collector.state == CollectorState.STOPPED
    assert r1[0].src_ip == rec_src.src_ip


def test_flask_application_restart_preserves_db_and_resumes(monkeypatch, tmp_path):
    from config import DevelopmentConfig
    monkeypatch.setenv("AI_NIDS_PROFILE", "edge")
    db_file = tmp_path / "restart.db"
    monkeypatch.setattr(DevelopmentConfig, "SQLALCHEMY_DATABASE_URI", f"sqlite:///{db_file}")
    monkeypatch.setattr(DevelopmentConfig, "SQLALCHEMY_ECHO", False)
    ModelManager.reset_instance()

    app1 = create_app("development")
    app1.config["TESTING"] = True
    with app1.app_context():
        u = User(username="radmin", email="r@e.com", role="admin")
        u.set_password("StrongPass123!")
        db.session.add(u)
        db.session.commit()
        k = APIKey.generate_key(u.id, name="restart-key")
        db.session.add(k)
        db.session.commit()
        key_val = k.key

    rec1 = _make_live_record_from_pcap(tmp_path, dst_port=80, flow_idx=11)
    resp1 = app1.test_client().post(
        "/api/v1/live/ingest?sync=true",
        json={"flow": rec1.to_dict()},
        headers={"X-API-Key": key_val},
    )
    assert resp1.status_code == 200

    # Simulate full Flask + ModelManager restart on same persistent SQLite DB
    ModelManager.reset_instance()
    app2 = create_app("development")
    app2.config["TESTING"] = True
    rec2 = _make_live_record_from_pcap(tmp_path, dst_port=443, flow_idx=12)
    resp2 = app2.test_client().post(
        "/api/v1/live/ingest?sync=true",
        json={"flow": rec2.to_dict()},
        headers={"X-API-Key": key_val},
    )
    assert resp2.status_code == 200

    with app2.app_context():
        assert NetworkFlow.query.count() == 2
    ModelManager.reset_instance()


def test_database_unavailability_does_not_crash_ingestion_worker(monkeypatch, tmp_path):
    monkeypatch.setenv("AI_NIDS_PROFILE", "edge")
    ModelManager.reset_instance()
    app = create_app("testing")
    mgr = ModelManager.get_instance(profile="edge")

    def failing_persist(_flow, _res, seen_alerts=None):
        raise RuntimeError("simulated DB connection lost")

    svc = LiveFlowIngestionService(
        model_manager=mgr,
        app=app,
        persist_to_db=True,
        persist_fn=failing_persist,
        dedup_window_seconds=0.0,
    )
    svc.start()
    rec = _make_live_record_from_pcap(tmp_path, dst_port=80, flow_idx=21)
    svc.submit_flow(rec)

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if svc.get_stats()["db_errors"] >= 1:
            break
        time.sleep(0.05)

    svc.stop(timeout=2.0, drain=False)
    stats = svc.get_stats()
    assert stats["db_errors"] >= 1
    assert stats["flows_processed"] == 1
    assert "simulated DB connection lost" in (stats["last_error"] or "")
    ModelManager.reset_instance()


def test_queue_saturation_and_sustained_multibatch_processing(monkeypatch, tmp_path):
    monkeypatch.setenv("AI_NIDS_PROFILE", "edge")
    ModelManager.reset_instance()
    mgr = ModelManager.get_instance(profile="edge")

    # 1. Queue saturation under reject policy
    svc_sat = LiveFlowIngestionService(
        model_manager=mgr,
        queue_maxsize=3,
        backpressure_policy="reject",
        dedup_window_seconds=0.0,
        persist_to_db=False,
    )
    rec = _make_live_record_from_pcap(tmp_path, dst_port=80, flow_idx=31)
    for _ in range(3):
        svc_sat.submit_flow(rec)
    with pytest.raises(QueueFullError):
        svc_sat.submit_flow(rec)
    assert svc_sat.get_stats()["dropped_queue_full"] == 1

    # 2. Sustained 60-flow multi-batch processing
    svc_long = LiveFlowIngestionService(
        model_manager=mgr,
        queue_maxsize=100,
        batch_size=12,
        dedup_window_seconds=0.0,
        persist_to_db=False,
    )
    svc_long.start()
    for _ in range(60):
        svc_long.submit_flow(rec)

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if svc_long.get_stats()["flows_processed"] == 60:
            break
        time.sleep(0.05)

    svc_long.stop(timeout=3.0)
    stats = svc_long.get_stats()
    assert stats["flows_processed"] == 60
    assert stats["inference_errors"] == 0
    assert stats["queue_size"] == 0
    ModelManager.reset_instance()


def test_temporary_network_interruption_recovery():
    cfg = CollectorConfig(mode="interface", interface="lo", max_retries=2, retry_delay=0.01)
    attempts = {"n": 0}
    sample_flow = SimpleNamespace(
        id=1, src_ip="127.0.0.1", dst_ip="127.0.0.1", src_port=50000, dst_port=80,
        protocol=6, application_name="HTTP", bidirectional_first_seen_ms=1000,
        bidirectional_last_seen_ms=1050, bidirectional_duration_ms=50,
        src2dst_packets=2, dst2src_packets=1, src2dst_bytes=120, dst2src_bytes=60,
        expiration_id=0, udps=SimpleNamespace(plugin_expired=True, tcp_syn_count=1),
    )

    class FlakyNet:
        def __init__(self, **_kwargs):
            attempts["n"] += 1

        def __iter__(self):
            if attempts["n"] <= 2:
                raise RuntimeError("temporary interface reset")
            return iter([sample_flow])

    fake_nf = SimpleNamespace(__version__="6.6.0", NFPlugin=object, NFStreamer=FlakyNet)
    collector = NFStreamCollector(cfg, nfstream_module=fake_nf)
    recs = collector.collect_internal(max_records=1)
    assert len(recs) == 1
    assert collector.get_health().restarts == 2


def test_controlled_validation_harness_edge_profile():
    summary = run_validation(profile_name="edge")
    assert summary["total_scenarios"] == 8
    assert summary["total_flows"] == 30
    assert summary["ingestion_stats"]["flows_processed"] == 30
    assert summary["ingestion_stats"]["inference_errors"] == 0
    assert summary["ingestion_stats"]["db_errors"] == 0
    assert summary["dashboard_integrity_counts"]["processed_flows"] == 30
