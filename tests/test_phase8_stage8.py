"""
Phase 8 Stage 8.8 Tests: All-Profile Live Ingestion Validation,
Security & Authorization Boundaries, Secret Non-Exposure, and Release Checks.
"""

import json

import pytest

from app import create_app, db
from app.models.database import APIKey, User
from app.models.migrations import run_schema_migrations
from detection.live_ingestion import LiveFlowIngestionService, PROFILE_INGESTION_QUEUE_SIZES
from ml.inference.model_manager import ModelManager
from tests.test_phase8_stage5 import _make_live_record_from_pcap


@pytest.mark.parametrize("profile_name", ["edge", "desktop", "server", "high_performance"])
def test_all_deployment_profiles_live_ingestion(monkeypatch, tmp_path, profile_name):
    monkeypatch.setenv("AI_NIDS_PROFILE", profile_name)
    ModelManager.reset_instance()
    mgr = ModelManager.get_instance(profile=profile_name)
    rec = _make_live_record_from_pcap(tmp_path, dst_port=80, flow_idx=1)

    svc = LiveFlowIngestionService(model_manager=mgr, persist_to_db=False)
    cfg = svc.get_config()
    assert cfg["profile"] == profile_name
    assert cfg["queue_maxsize"] == PROFILE_INGESTION_QUEUE_SIZES[profile_name]

    out = svc.process_records([rec], explain=True, persist=False)
    assert out["processed"] == 1
    det = out["results"][0]
    if profile_name == "edge":
        assert det["explanation"]["available"] is False
    else:
        assert det["explanation"]["available"] is True
    ModelManager.reset_instance()


def test_security_boundaries_no_secret_leakage_and_role_enforcement(monkeypatch, tmp_path):
    monkeypatch.setenv("AI_NIDS_PROFILE", "edge")
    ModelManager.reset_instance()
    db_file = tmp_path / "sec88.db"
    app = create_app("testing")
    app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{db_file}"
    app.config["WTF_CSRF_ENABLED"] = False

    with app.app_context():
        db.drop_all()
        db.create_all()
        run_schema_migrations(db.engine)
        analyst = User(username="analyst88", email="a88@example.com", role="analyst")
        analyst.set_password("StrongPass123!")
        db.session.add(analyst)
        db.session.commit()

        api_key = APIKey.generate_key(analyst.id, name="sec-key")
        db.session.add(api_key)
        db.session.commit()
        key_val = api_key.key

    client = app.test_client()

    # 1. Unauthenticated retention cleanup blocked (401)
    assert client.post("/api/v1/live/retention/cleanup", json={}).status_code == 401

    # 2. Non-admin session user gets 403 on retention cleanup
    client.post("/auth/login", data={"username": "analyst88", "password": "StrongPass123!"})
    assert client.post("/api/v1/live/retention/cleanup", json={}).status_code == 403

    # 3. Config & status endpoints must not leak secrets or API keys
    cfg_resp = client.get("/api/v1/live/ingestion/config", headers={"X-API-Key": key_val})
    assert cfg_resp.status_code == 200
    cfg_text = json.dumps(cfg_resp.get_json())
    assert key_val not in cfg_text
    assert app.config["SECRET_KEY"] not in cfg_text

    status_resp = client.get("/api/v1/status")
    assert status_resp.status_code == 200
    status_text = json.dumps(status_resp.get_json())
    assert app.config["SECRET_KEY"] not in status_text
    ModelManager.reset_instance()
