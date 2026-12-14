"""
Phase 8 Stage 8.5 Tests: Live Flow Ingestion Service, API Endpoints,
Authentication, Backpressure, Deduplication, Error Isolation, and Concurrency.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
import time

import pytest

from app import create_app, db
from app.models.database import APIKey, NetworkFlow, User
from collectors.config import CollectorConfig
from collectors.models import CollectorState, InternalFlowRecord
from collectors.nfstream_collector import NFStreamCollector
from detection.live_ingestion import LiveFlowIngestionService, QueueFullError
from ml.inference.model_manager import ModelManager
from tests.test_nfstream_collector import _build_eth_ipv4_tcp
from tests.test_phase8_stage4 import _write_pcap


def _make_live_record_from_pcap(tmp_path: Path, dst_port: int = 80, flow_idx: int = 0) -> InternalFlowRecord:
    pcap = tmp_path / f"stage5_{dst_port}_{flow_idx}.pcap"
    packets = [
        (1700000000 + flow_idx, 100000, _build_eth_ipv4_tcp("192.168.1.10", "10.0.0.5", 50000 + flow_idx, dst_port, 0x02, 100, 0, 29200)),
        (1700000000 + flow_idx, 120000, _build_eth_ipv4_tcp("10.0.0.5", "192.168.1.10", dst_port, 50000 + flow_idx, 0x12, 200, 101, 65160)),
        (1700000000 + flow_idx, 150000, _build_eth_ipv4_tcp("192.168.1.10", "10.0.0.5", 50000 + flow_idx, dst_port, 0x18, 101, 201, 29200, b"GET / HTTP/1.1\r\n\r\n")),
        (1700000000 + flow_idx, 180000, _build_eth_ipv4_tcp("10.0.0.5", "192.168.1.10", dst_port, 50000 + flow_idx, 0x18, 201, 119, 65160, b"HTTP/1.1 200 OK\r\n\r\n")),
    ]
    _write_pcap(pcap, packets)
    collector = NFStreamCollector(CollectorConfig(mode="pcap", pcap_path=str(pcap)))
    records = collector.collect_internal()
    assert len(records) == 1
    return records[0]


@pytest.fixture
def live_app(monkeypatch, tmp_path):
    """Create a real-model Flask app in desktop profile with isolated SQLite DB."""
    ModelManager.reset_instance()
    monkeypatch.setenv("AI_NIDS_PROFILE", "desktop")
    db_file = tmp_path / "stage5_test.db"
    app = create_app("testing")
    app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{db_file}"
    app.config["SKIP_MODEL_INIT"] = False

    with app.app_context():
        db.drop_all()
        db.create_all()
        user = User(username="stage5admin", email="s5@example.com", role="admin")
        user.set_password("StrongPass123!")
        db.session.add(user)
        db.session.commit()

        active_key = APIKey.generate_key(user.id, name="live-collector-key")
        expired_key = APIKey.generate_key(user.id, name="expired-key")
        expired_key.expires_at = datetime.now(timezone.utc) - timedelta(days=1)
        db.session.add_all([active_key, expired_key])
        db.session.commit()
        app.config["TEST_API_KEY"] = active_key.key
        app.config["TEST_EXPIRED_KEY"] = expired_key.key

    mgr = ModelManager.get_instance(profile="desktop")
    app.extensions["model_manager"] = mgr

    yield app

    svc = app.extensions.get("live_ingestion")
    if svc is not None:
        svc.stop(timeout=2.0, drain=False)
    ModelManager.reset_instance()


# ---------------------------------------------------------------------------
# 1. Authentication & Endpoint Protection
# ---------------------------------------------------------------------------

def test_live_endpoints_require_authentication(live_app):
    client = live_app.test_client()
    for path in (
        "/api/v1/live/collector/status",
        "/api/v1/live/ingestion/status",
        "/api/v1/live/ingestion/stats",
        "/api/v1/live/ingestion/config",
        "/api/v1/live/detections",
    ):
        resp = client.get(path)
        assert resp.status_code == 401, f"Expected 401 for unauthenticated GET {path}"

    resp_post = client.post("/api/v1/live/ingest", json={"flow": {}})
    assert resp_post.status_code == 401

    resp_exp = client.get(
        "/api/v1/live/ingestion/status",
        headers={"X-API-Key": live_app.config["TEST_EXPIRED_KEY"]},
    )
    assert resp_exp.status_code == 401


# ---------------------------------------------------------------------------
# 2. Valid Live Flow Processing (Sync + Async + Metadata + DB Persistence)
# ---------------------------------------------------------------------------

def test_live_ingest_sync_and_async_end_to_end(live_app, tmp_path):
    client = live_app.test_client()
    headers = {"X-API-Key": live_app.config["TEST_API_KEY"]}

    rec1 = _make_live_record_from_pcap(tmp_path, dst_port=80, flow_idx=1)
    rec2 = _make_live_record_from_pcap(tmp_path, dst_port=443, flow_idx=2)

    # Sync ingestion with real ModelManager + DetectionEngine + SHAP
    resp = client.post(
        "/api/v1/live/ingest?sync=true&explain=true",
        json={"flows": [rec1.to_dict()]},
        headers=headers,
    )
    assert resp.status_code == 200, resp.get_json()
    body = resp.get_json()
    assert body["success"] is True
    assert body["mode"] == "sync"
    assert body["processed"] == 1
    det = body["results"][0]
    assert det["flow_id"] == rec1.flow_id
    assert det["flow_metadata"]["src_ip"] == "192.168.1.10"
    assert det["flow_metadata"]["dst_port"] == 80
    assert det["prediction"]["binary"] in ("BENIGN", "ATTACK")
    assert det["explanation"]["available"] is True

    # Async queued ingestion
    resp_q = client.post(
        "/api/v1/live/ingest",
        json={"flow": rec2.to_dict()},
        headers=headers,
    )
    assert resp_q.status_code == 202
    assert resp_q.get_json()["accepted"] == 1

    # Wait briefly for background worker to drain
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        stats_resp = client.get("/api/v1/live/ingestion/stats", headers=headers).get_json()
        if stats_resp["stats"]["flows_processed"] >= 2:
            break
        time.sleep(0.05)

    stats = client.get("/api/v1/live/ingestion/stats", headers=headers).get_json()["stats"]
    assert stats["flows_processed"] == 2
    assert stats["inference_errors"] == 0

    recent = client.get("/api/v1/live/detections?limit=10", headers=headers).get_json()
    assert recent["count"] == 2

    with live_app.app_context():
        assert NetworkFlow.query.count() == 2

    # Existing core endpoints still operational
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/status").status_code == 200


# ---------------------------------------------------------------------------
# 3. Edge Profile Disables SHAP Explanations
# ---------------------------------------------------------------------------

def test_edge_profile_disables_shap_even_when_requested(monkeypatch, tmp_path):
    ModelManager.reset_instance()
    monkeypatch.setenv("AI_NIDS_PROFILE", "edge")
    mgr = ModelManager.get_instance(profile="edge")
    rec = _make_live_record_from_pcap(tmp_path, dst_port=80, flow_idx=3)

    svc = LiveFlowIngestionService(model_manager=mgr, persist_to_db=False)
    out = svc.process_records([rec], explain=True, persist=False)
    assert out["processed"] == 1
    assert out["results"][0]["explanation"]["available"] is False
    ModelManager.reset_instance()


# ---------------------------------------------------------------------------
# 4. Invalid Flow Rejection, Duplicate Suppression & Queue Saturation
# ---------------------------------------------------------------------------

def test_invalid_flow_rejected_422_and_dedup_and_queue_saturation(live_app, tmp_path):
    client = live_app.test_client()
    headers = {"X-API-Key": live_app.config["TEST_API_KEY"]}

    # Missing flow_stats -> 422
    bad_rec = _make_live_record_from_pcap(tmp_path, dst_port=80, flow_idx=4).to_dict()
    bad_rec["flow_stats"] = {}
    resp_bad = client.post("/api/v1/live/ingest?sync=true", json={"flow": bad_rec}, headers=headers)
    assert resp_bad.status_code == 422

    # Direct service tests for dedup & queue saturation
    mgr = live_app.extensions["model_manager"]
    rec = _make_live_record_from_pcap(tmp_path, dst_port=443, flow_idx=5)

    svc_reject = LiveFlowIngestionService(
        model_manager=mgr,
        queue_maxsize=2,
        backpressure_policy="reject",
        dedup_window_seconds=60.0,
        persist_to_db=False,
    )
    # Duplicate detection
    r1 = svc_reject.submit_flow(rec)
    assert r1["accepted"] is True and r1["duplicate"] is False
    r_dup = svc_reject.submit_flow(rec)
    assert r_dup["duplicate"] is True

    # Saturate queue (capacity=2; 1 already queued)
    rec_b = _make_live_record_from_pcap(tmp_path, dst_port=22, flow_idx=6)
    rec_c = _make_live_record_from_pcap(tmp_path, dst_port=8080, flow_idx=7)
    svc_reject.submit_flow(rec_b)
    with pytest.raises(QueueFullError):
        svc_reject.submit_flow(rec_c)
    assert svc_reject.get_stats()["dropped_queue_full"] == 1

    # drop_oldest policy evicts oldest without raising
    svc_drop = LiveFlowIngestionService(
        model_manager=mgr,
        queue_maxsize=1,
        backpressure_policy="drop_oldest",
        dedup_window_seconds=0.0,
        persist_to_db=False,
    )
    svc_drop.submit_flow(rec)
    res_evict = svc_drop.submit_flow(rec_b)
    assert res_evict["evicted_oldest"] is True
    assert svc_drop.get_stats()["dropped_queue_full"] == 1


# ---------------------------------------------------------------------------
# 5. Model Unavailable (503), Inference Failure Isolation & Collector Disconnect
# ---------------------------------------------------------------------------

def test_unavailable_models_returns_503_and_inference_error_isolated(monkeypatch, tmp_path):
    ModelManager.reset_instance()
    app = create_app("testing")
    missing_mgr = ModelManager(model_dir=str(tmp_path / "missing_models"))
    missing_mgr.initialize()
    assert missing_mgr.is_ready() is False
    app.extensions["model_manager"] = missing_mgr
    with app.app_context():
        db.create_all()
        u = User(username="u503", email="u503@example.com", role="admin")
        u.set_password("StrongPass123!")
        db.session.add(u)
        db.session.commit()
        k = APIKey.generate_key(u.id, name="k503")
        db.session.add(k)
        db.session.commit()
        key_val = k.key

    rec = _make_live_record_from_pcap(tmp_path, dst_port=80, flow_idx=8)
    client = app.test_client()
    resp = client.post(
        "/api/v1/live/ingest",
        json={"flow": rec.to_dict()},
        headers={"X-API-Key": key_val},
    )
    assert resp.status_code == 503

    # Inference exception inside worker is isolated without crashing
    fake_mgr = SimpleNamespace(is_ready=lambda: True, profile=SimpleNamespace(name="edge", enable_shap=False, load_autoencoder=False, max_batch_size=100))
    broken_engine = SimpleNamespace(analyze_batch=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("simulated model crash")))
    svc = LiveFlowIngestionService(
        model_manager=fake_mgr,
        detection_engine=broken_engine,
        persist_to_db=False,
    )
    svc.start()
    svc.submit_flow(rec)
    time.sleep(0.25)
    svc.stop(timeout=2.0, drain=False)
    stats = svc.get_stats()
    assert stats["inference_errors"] >= 1
    assert "simulated model crash" in (stats["last_error"] or "")


def test_collector_disconnection_reported_cleanly(live_app, tmp_path):
    client = live_app.test_client()
    headers = {"X-API-Key": live_app.config["TEST_API_KEY"]}
    svc = LiveFlowIngestionService(
        model_manager=live_app.extensions["model_manager"],
        persist_to_db=False,
    )
    live_app.extensions["live_ingestion"] = svc

    # Simulate attached collector transitioning to ERROR (disconnected)
    fake_collector = SimpleNamespace(
        on_internal_flow=None,
        get_health=lambda: SimpleNamespace(
            to_dict=lambda: {"state": CollectorState.ERROR.value, "capture_mode": "interface", "error": "NIC link down"}
        ),
    )
    svc.attach_collector(fake_collector)
    status_resp = client.get("/api/v1/live/collector/status", headers=headers).get_json()
    assert status_resp["collector"]["connected"] is False
    assert status_resp["collector"]["health"]["state"] == "ERROR"

    svc.detach_collector()
    status_resp2 = client.get("/api/v1/live/collector/status", headers=headers).get_json()
    assert status_resp2["collector"]["connected"] is False
    assert status_resp2["collector"]["mode"] == "unattached"


# ---------------------------------------------------------------------------
# 6. Concurrent Flow Processing
# ---------------------------------------------------------------------------

def test_concurrent_live_flow_ingestion(live_app, tmp_path):
    mgr = live_app.extensions["model_manager"]
    svc = LiveFlowIngestionService(
        model_manager=mgr,
        queue_maxsize=100,
        batch_size=8,
        dedup_window_seconds=0.0,
        persist_to_db=False,
    )
    svc.start()
    records = [_make_live_record_from_pcap(tmp_path, dst_port=8000 + i, flow_idx=10 + i) for i in range(12)]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(svc.submit_flow, records))

    assert all(r["accepted"] for r in results)
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        if svc.get_stats()["flows_processed"] == 12:
            break
        time.sleep(0.05)

    svc.stop(timeout=3.0)
    stats = svc.get_stats()
    assert stats["flows_processed"] == 12
    assert stats["inference_errors"] == 0
