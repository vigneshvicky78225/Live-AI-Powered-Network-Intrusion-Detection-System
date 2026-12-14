"""
Phase 7 Stage 5 Vectorized Batch Inference & Batch Limit Tests
"""

from pathlib import Path
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / 'models'
TEST_CSV = PROJECT_ROOT / 'data' / 'processed' / 'test.csv'


@pytest.fixture(scope='module')
def mixed_test_flows():
    """Load real BENIGN, DDoS, and Bot flows from data/processed/test.csv (read-only)."""
    df = pd.read_csv(TEST_CSV, nrows=5000)
    benign = df[df['Label'] == 'BENIGN'].iloc[0].drop('Label').to_dict()
    ddos_df = df[df['Label'] == 'DDoS']
    ddos = (ddos_df if not ddos_df.empty else df[df['Label'] != 'BENIGN']).iloc[0].drop('Label').to_dict()
    bot_df = df[df['Label'] == 'Bot']
    bot = (bot_df if not bot_df.empty else df[df['Label'] != 'BENIGN']).iloc[0].drop('Label').to_dict()
    return benign, ddos, bot


class TestPhase7Stage5BatchVectorization:
    """Verify vectorized analyze_batch parity, ordering, validation, and profile limits."""

    @pytest.mark.parametrize('explain_flag', [False, True])
    def test_analyze_batch_exact_parity_with_analyze_flow(self, monkeypatch, mixed_test_flows, explain_flag):
        from detection.detector import DetectionEngine
        from ml.inference.model_manager import ModelManager

        monkeypatch.setenv('AI_NIDS_PROFILE', 'desktop')
        mm = ModelManager(model_dir=str(MODELS_DIR))
        mm.initialize()
        engine = DetectionEngine.from_model_manager(mm)

        benign, ddos, bot = mixed_test_flows
        flows = [dict(benign), dict(ddos), dict(benign), dict(bot)]

        batch_res = engine.analyze_batch(flows, explain=explain_flag)
        single_res = [engine.analyze_flow(f, explain=explain_flag) for f in flows]

        assert len(batch_res) == len(single_res) == 4
        for b, s in zip(batch_res, single_res):
            assert b['is_threat'] == s['is_threat']
            assert b['attack_type'] == s['attack_type']
            assert b['severity'] == s['severity']
            assert b['prediction']['binary_probability'] == pytest.approx(
                s['prediction']['binary_probability'], rel=1e-6, abs=1e-6
            )
            assert b['prediction']['multiclass_prediction'] == s['prediction']['multiclass_prediction']
            assert b['anomaly']['reconstruction_error'] == pytest.approx(
                s['anomaly']['reconstruction_error'], rel=1e-5, abs=1e-5
            )
            assert b['explanation']['available'] == s['explanation']['available']
            if explain_flag:
                b_top = b['explanation']['top_positive_contributors']
                s_top = s['explanation']['top_positive_contributors']
                assert len(b_top) == len(s_top)
                for (bf, bv), (sf, sv) in zip(b_top, s_top):
                    assert bf == sf
                    assert bv == pytest.approx(sv, rel=1e-5, abs=1e-5)

    def test_alternating_row_order_preserved(self, monkeypatch, mixed_test_flows):
        from detection.detector import DetectionEngine
        from ml.inference.model_manager import ModelManager

        monkeypatch.setenv('AI_NIDS_PROFILE', 'desktop')
        mm = ModelManager(model_dir=str(MODELS_DIR))
        mm.initialize()
        engine = DetectionEngine.from_model_manager(mm)

        benign, ddos, bot = mixed_test_flows
        flows = [dict(benign), dict(ddos), dict(benign), dict(bot)]
        results = engine.analyze_batch(flows, explain=False)

        assert [r['is_threat'] for r in results] == [False, True, False, True]
        assert results[0]['attack_type'] == 'BENIGN'
        assert results[2]['attack_type'] == 'BENIGN'
        assert results[1]['attack_type'] != 'BENIGN'
        assert results[3]['attack_type'] != 'BENIGN'

    def test_batch_validation_rejects_nan_inf_and_missing(self, monkeypatch, mixed_test_flows):
        from detection.detector import DetectionEngine
        from ml.inference.model_manager import ModelManager

        monkeypatch.setenv('AI_NIDS_PROFILE', 'desktop')
        mm = ModelManager(model_dir=str(MODELS_DIR))
        mm.initialize()
        engine = DetectionEngine.from_model_manager(mm)

        benign, ddos, _ = mixed_test_flows

        bad_nan = dict(ddos)
        bad_nan['Destination Port'] = float('nan')
        with pytest.raises(ValueError, match='finite'):
            engine.analyze_batch([benign, bad_nan])

        bad_inf = dict(ddos)
        bad_inf['Flow Bytes/s'] = float('inf')
        with pytest.raises(ValueError, match='finite'):
            engine.analyze_batch([benign, bad_inf])

        with pytest.raises(ValueError, match='Missing required features'):
            engine.analyze_batch([benign, {'Destination Port': 80}])

    def test_edge_profile_enforces_max_batch_size_100_on_detect_batch(self, monkeypatch, mixed_test_flows):
        from app import create_app
        from app.models.database import APIKey, User, db

        monkeypatch.setenv('AI_NIDS_PROFILE', 'edge')
        app = create_app('testing')
        benign, _, _ = mixed_test_flows

        try:
            with app.app_context():
                db.create_all()
                user = User(username='batch_tester', email='batch@example.com', role='analyst')
                user.set_password('BatchPass123!')
                db.session.add(user)
                db.session.flush()
                api_key = APIKey(key='valid-edge-batch-key', name='Edge Key', user_id=user.id, is_active=True)
                db.session.add(api_key)
                db.session.commit()

            client = app.test_client()
            resp_ok = client.post(
                '/api/v1/detect/batch',
                json={'flows': [benign] * 100},
                headers={'X-API-Key': 'valid-edge-batch-key'},
            )
            assert resp_ok.status_code == 200
            assert resp_ok.get_json()['summary']['total'] == 100

            resp_over = client.post(
                '/api/v1/detect/batch',
                json={'flows': [benign] * 101},
                headers={'X-API-Key': 'valid-edge-batch-key'},
            )
            assert resp_over.status_code == 400
        finally:
            with app.app_context():
                db.session.remove()
                db.drop_all()
