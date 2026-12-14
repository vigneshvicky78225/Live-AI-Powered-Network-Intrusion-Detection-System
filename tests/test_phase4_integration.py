"""
Phase 4 Integration & Verification Tests
Covers ModelManager, DetectionEngine inference, SHAP explainability,
Flask API endpoints, Dashboard metrics, and End-to-End DB integration.
"""

import json
from pathlib import Path
import shutil
import numpy as np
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
    attack_series = df[df['Label'] != 'BENIGN'].iloc[0]
    attack_label = str(attack_series['Label'])
    attack_row = attack_series.drop('Label').to_dict()
    return benign_row, attack_row, attack_label


@pytest.fixture(scope='module')
def shared_model_manager():
    """Shared ModelManager initialized once from real models/."""
    from ml.inference.model_manager import ModelManager

    manager = ModelManager(model_dir=str(MODELS_DIR))
    manager.initialize()
    return manager


class TestModelManager:
    """1. ModelManager lifecycle, error handling, and singleton tests."""

    def test_load_real_models(self, shared_model_manager):
        assert shared_model_manager.is_ready() is True
        assert len(shared_model_manager.feature_names) == 48
        assert len(shared_model_manager.label_classes) == 15
        status = shared_model_manager.get_status()
        assert status['ready'] is True
        assert status['components']['preprocessor']['status'] == 'available'
        assert status['components']['xgboost_binary']['status'] == 'available'
        assert status['components']['xgboost_multiclass']['status'] == 'available'
        assert status['components']['ensemble']['status'] == 'available'
        assert status['components']['shap_explainer']['status'] in ('available', 'lazy_pending')
        assert shared_model_manager.get_shap_explainer() is not None
        assert shared_model_manager.get_status()['components']['shap_explainer']['status'] == 'available'

    def test_missing_artifacts_non_raising(self, tmp_path):
        from ml.inference.model_manager import ModelManager

        manager = ModelManager(model_dir=str(tmp_path), evaluation_report_path=str(tmp_path / 'none.json'))
        status = manager.initialize()
        assert manager.is_ready() is False
        assert status['ready'] is False
        assert status['components']['preprocessor']['status'] == 'unavailable'

    def test_corrupted_artifact_handling(self, tmp_path):
        from ml.inference.model_manager import ModelManager

        shutil.copy(MODELS_DIR / 'feature_config.json', tmp_path / 'feature_config.json')
        shutil.copy(MODELS_DIR / 'preprocessor.pkl', tmp_path / 'preprocessor.pkl')
        (tmp_path / 'xgboost_model.pkl').write_bytes(b'corrupted-bytes')
        (tmp_path / 'xgboost_binary_model.pkl').write_bytes(b'corrupted-bytes')

        manager = ModelManager(model_dir=str(tmp_path))
        status = manager.initialize()
        assert manager.is_ready() is False
        assert status['components']['feature_config']['status'] == 'available'
        assert status['components']['preprocessor']['status'] == 'available'
        assert status['components']['xgboost_multiclass']['status'] == 'unavailable'
        assert status['components']['xgboost_binary']['status'] == 'unavailable'

    def test_singleton_and_no_reload_on_repeat_calls(self):
        from ml.inference.model_manager import ModelManager

        ModelManager.reset_instance()
        m1 = ModelManager.get_instance(model_dir=str(MODELS_DIR))
        m2 = ModelManager.get_instance(model_dir=str(MODELS_DIR))
        assert m1 is m2
        init_ts = m1.initialized_at
        m1.initialize()  # Repeat call without force=True must not reload
        assert m1.initialized_at == init_ts
        ModelManager.reset_instance()

    def test_partial_availability_binary_only(self, tmp_path):
        from ml.inference.model_manager import ModelManager

        shutil.copy(MODELS_DIR / 'feature_config.json', tmp_path / 'feature_config.json')
        shutil.copy(MODELS_DIR / 'preprocessor.pkl', tmp_path / 'preprocessor.pkl')
        shutil.copy(MODELS_DIR / 'xgboost_binary_model.pkl', tmp_path / 'xgboost_binary_model.pkl')

        manager = ModelManager(model_dir=str(tmp_path))
        status = manager.initialize()
        assert manager.is_ready() is True
        assert status['components']['xgboost_binary']['status'] == 'available'
        assert status['components']['autoencoder']['status'] == 'unavailable'
        assert status['components']['ensemble']['status'] == 'unavailable'


class TestInferenceEngine:
    """2. Real inference, schema validation, and error handling tests."""

    def test_benign_and_attack_flow_inference(self, shared_model_manager, real_test_flows):
        from detection.detector import DetectionEngine

        benign_row, attack_row, attack_label = real_test_flows
        engine = DetectionEngine.from_model_manager(shared_model_manager)

        res_benign = engine.analyze_flow(benign_row)
        assert res_benign['is_threat'] is False
        assert res_benign['prediction']['binary'] == 'BENIGN'
        assert 'anomaly_score' in res_benign['anomaly']

        res_attack = engine.analyze_flow(attack_row)
        assert res_attack['is_threat'] is True
        assert res_attack['prediction']['binary'] == 'ATTACK'
        assert res_attack['attack_type'] == attack_label
        assert isinstance(res_attack['prediction']['multiclass_probabilities'], dict)

    def test_feature_ordering_and_extra_features(self, shared_model_manager, real_test_flows):
        from detection.detector import DetectionEngine

        benign_row, _, _ = real_test_flows
        engine = DetectionEngine.from_model_manager(shared_model_manager)

        canonical = engine.analyze_flow(benign_row)
        reversed_keys = list(benign_row.keys())[::-1]
        reordered = {k: benign_row[k] for k in reversed_keys}
        reordered['extra_unused_field'] = 'ignored'
        reordered_res = engine.analyze_flow(reordered)

        assert canonical['confidence'] == pytest.approx(reordered_res['confidence'])
        assert canonical['attack_type'] == reordered_res['attack_type']

    def test_validation_rejects_missing_nan_inf_and_bad_types(self, shared_model_manager, real_test_flows):
        from detection.detector import DetectionEngine

        benign_row, _, _ = real_test_flows
        engine = DetectionEngine.from_model_manager(shared_model_manager)

        with pytest.raises(ValueError, match='Missing required features'):
            engine.analyze_flow({'Destination Port': 80})

        nan_row = dict(benign_row)
        nan_row['Destination Port'] = float('nan')
        with pytest.raises(ValueError, match='finite'):
            engine.analyze_flow(nan_row)

        inf_row = dict(benign_row)
        inf_row['Flow Bytes/s'] = float('inf')
        with pytest.raises(ValueError, match='finite'):
            engine.analyze_flow(inf_row)

        bad_type_row = dict(benign_row)
        bad_type_row['Destination Port'] = 'not-a-number'
        with pytest.raises(ValueError, match='non-numeric'):
            engine.analyze_flow(bad_type_row)


class TestSHAPIntegration:
    """3. Real SHAP explanation & graceful failure tests."""

    def test_shap_multiclass_explanation_and_failure_isolation(self, shared_model_manager, real_test_flows):
        from detection.detector import DetectionEngine

        _, attack_row, _ = real_test_flows
        engine = DetectionEngine.from_model_manager(shared_model_manager)

        res = engine.analyze_flow(attack_row)
        exp = res['explanation']
        assert exp['available'] is True
        assert isinstance(exp['top_positive_contributors'], list)
        assert 'not causal' in exp['note'].lower()

        # Disabled explanation must not break detection
        engine_no_shap = DetectionEngine.from_model_manager(
            shared_model_manager, config={'enable_explanation': False}
        )
        res_disabled = engine_no_shap.analyze_flow(attack_row)
        assert res_disabled['is_threat'] is True
        assert res_disabled['explanation']['available'] is False

        # Failing explainer must not break detection
        class BrokenExplainer:
            def explain_single(self, *args, **kwargs):
                raise RuntimeError('simulated SHAP failure')

        engine_broken = DetectionEngine.from_model_manager(shared_model_manager)
        engine_broken.explainer = BrokenExplainer()
        res_broken = engine_broken.analyze_flow(attack_row)
        assert res_broken['is_threat'] is True
        assert res_broken['explanation']['available'] is False
        assert 'simulated SHAP failure' in res_broken['explanation']['reason']


class TestPhase4APIAndDashboard:
    """4, 5 & 6. Flask API, Dashboard real metrics, and End-to-End DB integration tests."""

    def test_api_endpoints_and_end_to_end_workflow(self, real_test_flows):
        from app import create_app
        from app.models.database import Alert, NetworkFlow, User, db

        benign_row, attack_row, _ = real_test_flows
        app = create_app('testing')

        with app.app_context():
            db.create_all()
            user = User(username='p4_tester', email='p4@example.com', role='admin')
            user.set_password('TestPass123!')
            db.session.add(user)
            db.session.commit()

            client = app.test_client()

            # /health
            r_health = client.get('/api/v1/health')
            assert r_health.status_code == 200
            h_data = r_health.get_json()
            assert h_data['status'] == 'healthy'
            assert isinstance(h_data['uptime_seconds'], (int, float))

            # /status
            r_status = client.get('/api/v1/status')
            assert r_status.status_code == 200
            s_data = r_status.get_json()
            assert s_data['ready'] is True
            assert s_data['model_manager_initialized'] is True

            # Empty DB dashboard stats must not fabricate 15420 / 98.5 / 99.9%
            r_dash_empty = client.get('/api/v1/stats/dashboard')
            assert r_dash_empty.status_code == 200
            d_empty = r_dash_empty.get_json()
            assert d_empty['stats']['total']['flows'] == 0
            assert d_empty['stats']['total']['alerts'] == 0

            # /detect with benign & attack flows -> persists NetworkFlow (2) and Alert (1)
            r_ben = client.post('/api/v1/detect', json={'flow': benign_row, 'src_ip': '10.0.0.1', 'dst_ip': '10.0.0.2'})
            assert r_ben.status_code == 200
            assert r_ben.get_json()['prediction']['binary'] == 'BENIGN'

            r_atk = client.post('/api/v1/detect', json={'flow': attack_row, 'src_ip': '192.168.1.50', 'dst_ip': '10.0.0.5'})
            assert r_atk.status_code == 200
            atk_json = r_atk.get_json()
            assert atk_json['prediction']['binary'] == 'ATTACK'
            assert atk_json['explanation']['available'] is True

            assert NetworkFlow.query.count() == 2
            assert Alert.query.count() == 1

            # Dashboard stats reflect real DB counts
            r_dash_after = client.get('/api/v1/stats/dashboard')
            assert r_dash_after.status_code == 200
            d_after = r_dash_after.get_json()
            assert d_after['stats']['total']['flows'] == 2
            assert d_after['stats']['total']['alerts'] == 1

            # Malformed JSON -> 400; invalid/missing features -> 422
            r_bad_json = client.post('/api/v1/detect', data='{bad json', content_type='application/json')
            assert r_bad_json.status_code == 400

            r_missing = client.post('/api/v1/detect', json={'flow': {'Destination Port': 80}})
            assert r_missing.status_code == 422

            # Login to test authenticated /models/info and showcase routes
            client.post('/auth/login', data={'username': 'p4_tester', 'password': 'TestPass123!'}, follow_redirects=True)
            r_info = client.get('/api/v1/models/info')
            assert r_info.status_code == 200
            info_json = r_info.get_json()
            assert info_json['ready'] is True

            r_showcase = client.get('/api/showcase/stats')
            assert r_showcase.status_code == 200
            sc_json = r_showcase.get_json()
            assert sc_json['stats']['total_alerts'] == 1
            assert sc_json['stats']['total_alerts'] != 15420

            db.drop_all()

    def test_detect_returns_503_when_models_unavailable(self):
        from app import create_app

        app = create_app('testing')
        # Simulate unloaded models
        app.config['SKIP_MODEL_INIT'] = True
        from ml.inference.model_manager import ModelManager
        unloaded_mgr = ModelManager(model_dir='/tmp/nonexistent_models_dir_p4_test')
        unloaded_mgr.initialize()
        app.extensions['model_manager'] = unloaded_mgr

        client = app.test_client()
        r_det = client.post('/api/v1/detect', json={'flow': {'Destination Port': 80}})
        assert r_det.status_code == 503
