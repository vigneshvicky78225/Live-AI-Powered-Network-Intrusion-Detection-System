"""
Phase 8 Stage 8.6 Tests: Schema Migrations, Live Alert/Flow Persistence,
Duplicate Suppression Without Merging Separate Flows, Retention Cleanup,
Data Integrity (Failed != Benign), Dashboard Filtering, Auth & XSS Safety.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, inspect, text

from app import create_app, db
from app.models.database import APIKey, Alert, NetworkFlow, User
from app.models.migrations import MIGRATION_ID_STAGE86, run_schema_migrations
from app.models.retention import cleanup_expired_records
from detection.live_ingestion import LiveFlowIngestionService
from ml.inference.model_manager import ModelManager
from tests.test_phase8_stage5 import _make_live_record_from_pcap


@pytest.fixture
def stage6_app(monkeypatch, tmp_path):
    ModelManager.reset_instance()
    monkeypatch.setenv("AI_NIDS_PROFILE", "desktop")
    db_file = tmp_path / "stage6.db"
    app = create_app("testing")
    app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{db_file}"
    app.config["WTF_CSRF_ENABLED"] = False

    with app.app_context():
        db.drop_all()
        db.create_all()
        run_schema_migrations(db.engine)

        admin = User(username="s6admin", email="s6admin@example.com", role="admin")
        admin.set_password("StrongPass123!")
        db.session.add(admin)
        db.session.commit()

        api_key = APIKey.generate_key(admin.id, name="s6-key")
        db.session.add(api_key)
        db.session.commit()
        app.config["TEST_API_KEY"] = api_key.key

    mgr = ModelManager.get_instance(profile="desktop")
    app.extensions["model_manager"] = mgr
    yield app

    svc = app.extensions.get("live_ingestion")
    if svc is not None:
        svc.stop(timeout=2.0, drain=False)
    ModelManager.reset_instance()


# ---------------------------------------------------------------------------
# 1. Idempotent Schema Migration on Legacy DB
# ---------------------------------------------------------------------------

def test_idempotent_schema_migration_preserves_legacy_rows(tmp_path):
    legacy_db = tmp_path / "legacy.db"
    engine = create_engine(f"sqlite:///{legacy_db}")
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE network_flows (
                id INTEGER PRIMARY KEY,
                timestamp DATETIME,
                source_ip VARCHAR(45),
                destination_ip VARCHAR(45),
                source_port INTEGER,
                destination_port INTEGER,
                protocol VARCHAR(20),
                predicted_label VARCHAR(50)
            )
        """))
        conn.execute(text("""
            CREATE TABLE alerts (
                id INTEGER PRIMARY KEY,
                timestamp DATETIME,
                source_ip VARCHAR(45),
                destination_ip VARCHAR(45),
                attack_type VARCHAR(100),
                severity VARCHAR(20)
            )
        """))
        conn.execute(text(
            "INSERT INTO network_flows (id, source_ip, destination_ip, protocol, predicted_label) "
            "VALUES (1, '192.168.1.2', '10.0.0.1', 'TCP', 'BENIGN')"
        ))

    res1 = run_schema_migrations(engine)
    assert res1["version"] == MIGRATION_ID_STAGE86
    assert "network_flows.flow_id" in res1["added_columns"]
    assert "network_flows.processing_status" in res1["added_columns"]
    assert "alerts.flow_id" in res1["added_columns"]

    # Second run must be a safe no-op
    res2 = run_schema_migrations(engine)
    assert res2["added_columns"] == []
    assert res2["created_indexes"] == []

    insp = inspect(engine)
    nf_cols = {c["name"] for c in insp.get_columns("network_flows")}
    assert {"flow_id", "binary_prediction", "confidence", "anomaly_score", "collector_source", "processing_status", "flow_dedup_hash"}.issubset(nf_cols)

    with engine.connect() as conn:
        row = conn.execute(text("SELECT source_ip, predicted_label FROM network_flows WHERE id = 1")).fetchone()
        assert tuple(row) == ("192.168.1.2", "BENIGN")
    engine.dispose()


# ---------------------------------------------------------------------------
# 2. Live Persistence Metadata & Duplicate Suppression (No Flow Merging)
# ---------------------------------------------------------------------------

def test_live_persistence_metadata_and_distinct_vs_duplicate_flows(stage6_app, tmp_path):
    client = stage6_app.test_client()
    headers = {"X-API-Key": stage6_app.config["TEST_API_KEY"]}

    # Two separate flows to same dst_port=80 with different src_port / flow_id
    rec_a = _make_live_record_from_pcap(tmp_path, dst_port=80, flow_idx=1)
    rec_b = _make_live_record_from_pcap(tmp_path, dst_port=80, flow_idx=2)

    resp = client.post(
        "/api/v1/live/ingest?sync=true&explain=true",
        json={"flows": [rec_a.to_dict(), rec_b.to_dict()]},
        headers=headers,
    )
    assert resp.status_code == 200
    assert resp.get_json()["processed"] == 2

    with stage6_app.app_context():
        assert NetworkFlow.query.count() == 2
        row_a = NetworkFlow.query.order_by(NetworkFlow.id.asc()).first()
        assert row_a.flow_id == rec_a.flow_id
        assert row_a.packets_sent == rec_a.fwd_packets
        assert row_a.packets_recv == rec_a.bwd_packets
        assert row_a.total_bytes == rec_a.fwd_bytes + rec_a.bwd_bytes
        assert row_a.binary_prediction in ("BENIGN", "ATTACK")
        assert row_a.confidence is not None
        assert row_a.collector_source == "nfstream-default"
        assert row_a.processing_status == "processed"
        assert row_a.flow_dedup_hash is not None
        assert row_a.explanation_metadata is not None

    # Re-ingest rec_a via stateless fresh service instance -> DB dedup must block duplicate insert
    stage6_app.extensions.pop("live_ingestion", None)
    resp_dup = client.post(
        "/api/v1/live/ingest?sync=true",
        json={"flow": rec_a.to_dict()},
        headers=headers,
    )
    assert resp_dup.status_code == 200
    with stage6_app.app_context():
        assert NetworkFlow.query.count() == 2


# ---------------------------------------------------------------------------
# 3. Data Integrity: Failed Flows Never Marked Benign
# ---------------------------------------------------------------------------

def test_failed_flows_persisted_as_failed_never_benign(stage6_app, tmp_path):
    rec = _make_live_record_from_pcap(tmp_path, dst_port=443, flow_idx=9)
    fake_mgr = SimpleNamespace(
        is_ready=lambda: True,
        profile=SimpleNamespace(name="desktop", enable_shap=False, load_autoencoder=False, max_batch_size=100),
    )
    broken_engine = SimpleNamespace(
        analyze_batch=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom-inference"))
    )
    svc = LiveFlowIngestionService(
        model_manager=fake_mgr,
        detection_engine=broken_engine,
        app=stage6_app,
        persist_to_db=True,
    )
    with pytest.raises(RuntimeError, match="boom-inference"):
        svc.process_records([rec], persist=True)

    with stage6_app.app_context():
        nf = NetworkFlow.query.one()
        assert nf.processing_status == "failed"
        assert nf.binary_prediction is None
        assert nf.predicted_label is None
        assert "boom-inference" in (nf.error_message or "")

    # Log in as admin to check /dashboard/live/data integrity counts
    client = stage6_app.test_client()
    client.post("/auth/login", data={"username": "s6admin", "password": "StrongPass123!"})
    data = client.get("/dashboard/live/data").get_json()
    ic = data["integrity_counts"]
    assert ic["observed_flows"] == 1
    assert ic["failed_flows"] == 1
    assert ic["processed_flows"] == 0
    assert ic["benign_flows"] == 0
    assert ic["detected_attacks"] == 0


# ---------------------------------------------------------------------------
# 4. Configurable Retention & Cleanup
# ---------------------------------------------------------------------------

def test_retention_cleanup_purges_old_flows_and_resolved_alerts(stage6_app):
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    old_ts = now - timedelta(days=45)
    recent_ts = now - timedelta(days=1)

    with stage6_app.app_context():
        db.session.add_all([
            NetworkFlow(timestamp=old_ts, source_ip="1.1.1.1", destination_ip="2.2.2.2", protocol="TCP", processing_status="processed"),
            NetworkFlow(timestamp=recent_ts, source_ip="1.1.1.2", destination_ip="2.2.2.2", protocol="TCP", processing_status="processed"),
            Alert(timestamp=old_ts, source_ip="1.1.1.1", destination_ip="2.2.2.2", attack_type="DDoS", severity="high", resolved=True),
            Alert(timestamp=old_ts, source_ip="1.1.1.3", destination_ip="2.2.2.2", attack_type="PortScan", severity="low", resolved=False),
            Alert(timestamp=recent_ts, source_ip="1.1.1.4", destination_ip="2.2.2.2", attack_type="Bot", severity="critical", resolved=True),
        ])
        db.session.commit()

    client = stage6_app.test_client()
    resp = client.post(
        "/api/v1/live/retention/cleanup",
        json={"retention_days": 30, "alert_retention_days": 30},
        headers={"X-API-Key": stage6_app.config["TEST_API_KEY"]},
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["flows_deleted"] == 1
    assert body["alerts_deleted"] == 1  # only old resolved alert

    with stage6_app.app_context():
        assert NetworkFlow.query.count() == 1
        assert Alert.query.count() == 2


# ---------------------------------------------------------------------------
# 5. Live Dashboard Rendering, Filters, Pagination, Auth & XSS Safety
# ---------------------------------------------------------------------------

def test_live_dashboard_auth_rendering_filters_and_xss_protection(stage6_app):
    client = stage6_app.test_client()
    # Unauthenticated blocked
    assert client.get("/live").status_code == 302
    assert client.get("/dashboard/live/data").status_code in (302, 401)

    with stage6_app.app_context():
        db.session.add_all([
            NetworkFlow(
                source_ip="192.168.10.5",
                destination_ip="10.0.0.8",
                source_port=44444,
                destination_port=22,
                protocol="TCP",
                binary_prediction="ATTACK",
                predicted_label="SSH-Patator",
                processing_status="processed",
            ),
            NetworkFlow(
                source_ip="192.168.10.9",
                destination_ip="8.8.8.8",
                source_port=5353,
                destination_port=53,
                protocol="UDP",
                binary_prediction="BENIGN",
                predicted_label="BENIGN",
                processing_status="processed",
            ),
            Alert(
                source_ip="192.168.10.5",
                destination_ip="10.0.0.8",
                source_port=44444,
                destination_port=22,
                protocol="TCP",
                attack_type="<script>alert(1)</script>",
                severity="high",
                confidence=0.95,
                binary_prediction="ATTACK",
                collector_source="nfstream-default",
            ),
        ])
        db.session.commit()

    # Login
    login_resp = client.post("/auth/login", data={"username": "s6admin", "password": "StrongPass123!"})
    assert login_resp.status_code in (200, 302)

    page_resp = client.get("/live")
    assert page_resp.status_code == 200
    html = page_resp.get_data(as_text=True)
    assert "Live Flow Monitor" in html
    assert "escapeHtml(" in html

    # Filter validation rejects XSS / invalid values
    assert client.get("/dashboard/live/data?source_ip=<script>").status_code == 400
    assert client.get("/dashboard/live/data?severity=bogus").status_code == 400
    assert client.get("/dashboard/live/data?hours=-5").status_code == 400

    # Valid filtered query
    filtered = client.get("/dashboard/live/data?protocol=TCP&severity=high&source_ip=192.168.10.5").get_json()
    assert filtered["success"] is True
    assert len(filtered["recent_flows"]) == 1
    assert filtered["recent_flows"][0]["predicted_label"] == "SSH-Patator"
    assert len(filtered["recent_alerts"]) == 1
    assert filtered["integrity_counts"]["detected_attacks"] == 1
    assert filtered["integrity_counts"]["benign_flows"] == 1
