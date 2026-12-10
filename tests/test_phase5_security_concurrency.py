"""
Phase 5 Security, Validation, Database Integrity & Concurrency Tests
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / 'models'
TEST_CSV = PROJECT_ROOT / 'data' / 'processed' / 'test.csv'


@pytest.fixture(scope='module')
def real_test_flows():
    """Load one real BENIGN row and one real ATTACK row from data/processed/test.csv (read-only)."""
    df = pd.read_csv(TEST_CSV, nrows=500)
    benign_row = df[df['Label'] == 'BENIGN'].iloc[0].drop('Label').to_dict()
    attack_row = df[df['Label'] != 'BENIGN'].iloc[0].drop('Label').to_dict()
    return benign_row, attack_row


@pytest.fixture(scope='function')
def p5_app():
    """Create a fresh TestingConfig Flask app with an isolated in-memory SQLite DB."""
    from app import create_app
    from app.models.database import db

    app = create_app('testing')
    with app.app_context():
        db.create_all()
        yield app
        db.session.remove()
        db.drop_all()


class TestSecurityAndValidation:
    """1. Security headers, CORS, cookies, auth, and payload validation."""

    def test_security_headers_and_cors_restriction(self, p5_app):
        client = p5_app.test_client()
        resp = client.get('/api/v1/health', headers={'Origin': 'https://evil.example'})
        assert resp.status_code == 200
        assert resp.headers.get('X-Content-Type-Options') == 'nosniff'
        assert resp.headers.get('X-Frame-Options') == 'SAMEORIGIN'
        assert resp.headers.get('Referrer-Policy') == 'strict-origin-when-cross-origin'
        assert resp.headers.get('Content-Security-Policy')
        assert resp.headers.get('Access-Control-Allow-Origin') != '*'
        assert resp.headers.get('Access-Control-Allow-Origin') != 'https://evil.example'

    def test_session_cookie_security_config(self, p5_app):
        from config import ProductionConfig

        assert p5_app.config['SESSION_COOKIE_HTTPONLY'] is True
        assert p5_app.config['SESSION_COOKIE_SAMESITE'] == 'Lax'
        assert ProductionConfig.SESSION_COOKIE_SECURE is True
        assert ProductionConfig.SESSION_COOKIE_HTTPONLY is True

    def test_expired_and_inactive_api_key_rejected_and_models_info_protected(self, p5_app, real_test_flows):
        from app.models.database import APIKey, User, db

        benign_row, _ = real_test_flows
        with p5_app.app_context():
            user = User(username='key_owner', email='key_owner@example.com', role='analyst')
            user.set_password('SecretPass123!')
            db.session.add(user)
            db.session.flush()

            expired_key = APIKey(
                key='expired-test-key-123',
                name='Expired Key',
                user_id=user.id,
                is_active=True,
                expires_at=datetime.now(timezone.utc) - timedelta(days=1),
            )
            inactive_key = APIKey(
                key='inactive-test-key-456',
                name='Inactive Key',
                user_id=user.id,
                is_active=False,
            )
            db.session.add_all([expired_key, inactive_key])
            db.session.commit()

        client = p5_app.test_client()

        r_exp = client.post(
            '/api/v1/detect/batch',
            json={'flows': [benign_row]},
            headers={'X-API-Key': 'expired-test-key-123'},
        )
        assert r_exp.status_code == 401

        r_inact = client.post(
            '/api/v1/detect/batch',
            json={'flows': [benign_row]},
            headers={'X-API-Key': 'inactive-test-key-456'},
        )
        assert r_inact.status_code == 401

        r_unauth = client.get('/api/v1/models/info')
        assert r_unauth.status_code in (302, 401)

    def test_batch_limits_and_payload_validation(self, p5_app, real_test_flows):
        benign_row, _ = real_test_flows
        client = p5_app.test_client()

        # Empty batch -> 400
        r_empty = client.post('/api/v1/detect', json={'flows': []})
        assert r_empty.status_code == 400

        # Oversized batch (> MAX_DETECT_BATCH_SIZE) -> 400
        p5_app.config['MAX_DETECT_BATCH_SIZE'] = 3
        r_over = client.post('/api/v1/detect', json={'flows': [benign_row] * 4})
        assert r_over.status_code == 400

        # Nested dict/list feature value -> 422
        nested_dict = dict(benign_row)
        nested_dict['Destination Port'] = {'bad': 80}
        assert client.post('/api/v1/detect', json={'flow': nested_dict}).status_code == 422

        nested_list = dict(benign_row)
        nested_list['Flow Bytes/s'] = [1.0, 2.0]
        assert client.post('/api/v1/detect', json={'flow': nested_list}).status_code == 422

        # Out-of-range Destination Port (< 0 or > 65535) -> 422
        neg_port = dict(benign_row)
        neg_port['Destination Port'] = -1
        assert client.post('/api/v1/detect', json={'flow': neg_port}).status_code == 422

        high_port = dict(benign_row)
        high_port['Destination Port'] = 70000
        assert client.post('/api/v1/detect', json={'flow': high_port}).status_code == 422


class TestDatabaseIntegrity:
    """2. Persistence, batch alert deduplication, and rollback on commit failure."""

    def test_persistence_and_batch_duplicate_alert_suppression(self, p5_app, real_test_flows):
        from app.models.database import Alert, NetworkFlow

        _, attack_row = real_test_flows
        client = p5_app.test_client()

        flow_a = dict(attack_row, src_ip='192.168.10.5', dst_ip='10.0.0.8')
        flow_b = dict(attack_row, src_ip='192.168.10.5', dst_ip='10.0.0.8')
        resp = client.post('/api/v1/detect', json={'flows': [flow_a, flow_b]})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['total_analyzed'] == 2
        assert data['threats_detected'] == 2

        with p5_app.app_context():
            assert NetworkFlow.query.count() == 2
            # Duplicate identical attack tuple in same batch suppressed to 1 Alert
            assert Alert.query.count() == 1

    def test_rollback_on_commit_failure_leaves_session_usable(self, p5_app, real_test_flows):
        from app.models.database import Alert, NetworkFlow, db

        _, attack_row = real_test_flows
        client = p5_app.test_client()

        with patch.object(db.session, 'commit', side_effect=OSError('simulated DB commit failure')):
            resp = client.post('/api/v1/detect', json={'flow': attack_row, 'src_ip': '1.2.3.4', 'dst_ip': '5.6.7.8'})
            assert resp.status_code == 500
            assert 'simulated DB commit failure' not in resp.get_json().get('error', '')

        with p5_app.app_context():
            assert NetworkFlow.query.count() == 0
            assert Alert.query.count() == 0

        # Session must remain usable for subsequent requests
        resp_ok = client.post('/api/v1/detect', json={'flow': attack_row, 'src_ip': '1.2.3.4', 'dst_ip': '5.6.7.8'})
        assert resp_ok.status_code == 200
        with p5_app.app_context():
            assert NetworkFlow.query.count() == 1
            assert Alert.query.count() == 1


class TestConcurrency:
    """3. Thread-safety of ModelManager.initialize() and DetectionEngine + SHAP."""

    def test_concurrent_model_manager_initialize(self):
        from ml.inference.model_manager import ModelManager

        ModelManager.reset_instance()

        def _get_mgr(_):
            return ModelManager.get_instance(model_dir=str(MODELS_DIR))

        with ThreadPoolExecutor(max_workers=8) as pool:
            managers = list(pool.map(_get_mgr, range(8)))

        first = managers[0]
        assert first.is_ready() is True
        assert all(m is first for m in managers)
        assert len({m.initialized_at for m in managers}) == 1
        ModelManager.reset_instance()

    def test_concurrent_detection_and_shap_across_8_threads(self, real_test_flows):
        from detection.detector import DetectionEngine
        from ml.inference.model_manager import ModelManager

        benign_row, attack_row = real_test_flows
        manager = ModelManager(model_dir=str(MODELS_DIR))
        manager.initialize()
        engine = DetectionEngine.from_model_manager(manager)
        engine.reset_stats()

        baseline_ben = engine.analyze_flow(benign_row)
        baseline_atk = engine.analyze_flow(attack_row)
        engine.reset_stats()

        tasks = [benign_row if i % 2 == 0 else attack_row for i in range(16)]

        def _run_one(flow):
            return engine.analyze_flow(flow)

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_run_one, tasks))

        assert len(results) == 16
        for idx, res in enumerate(results):
            expected = baseline_ben if idx % 2 == 0 else baseline_atk
            assert res['is_threat'] == expected['is_threat']
            assert res['attack_type'] == expected['attack_type']
            assert res['confidence'] == pytest.approx(expected['confidence'])
            assert res['explanation']['available'] is True

        stats = engine.get_stats()
        assert stats['total_detections'] == 16
        assert stats['attacks_detected'] == 8
        assert stats['normal_traffic'] == 8
