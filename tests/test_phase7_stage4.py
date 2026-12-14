"""
Phase 7 Stage 4 Lazy & Profile-Controlled SHAP Explainability Tests
"""

from pathlib import Path
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_CSV = PROJECT_ROOT / 'data' / 'processed' / 'test.csv'


@pytest.fixture(scope='module')
def sample_attack_flow():
    """Load one real attack row from data/processed/test.csv (read-only)."""
    df = pd.read_csv(TEST_CSV, nrows=500)
    return df[df['Label'] != 'BENIGN'].iloc[0].drop('Label').to_dict()


def _make_app(monkeypatch, profile_name: str):
    from app import create_app
    from app.models.database import db

    monkeypatch.setenv('AI_NIDS_PROFILE', profile_name)
    app = create_app('testing')
    with app.app_context():
        db.create_all()
    return app


class TestPhase7Stage4LazySHAP:
    """Verify disabled, lazy_pending -> available, and per-request ?explain overrides."""

    def test_edge_profile_disables_shap_and_detect_succeeds(self, monkeypatch, sample_attack_flow):
        from app.models.database import db

        app = _make_app(monkeypatch, 'edge')
        try:
            mm = app.extensions['model_manager']
            assert mm.get_status()['components']['shap_explainer']['status'] == 'disabled'

            client = app.test_client()
            resp = client.post('/api/v1/detect', json={'flow': sample_attack_flow})
            assert resp.status_code == 200
            data = resp.get_json()
            assert data['is_threat'] is True
            assert data['explanation']['available'] is False
        finally:
            with app.app_context():
                db.session.remove()
                db.drop_all()

    def test_desktop_profile_lazy_shap_transitions_to_available(self, monkeypatch, sample_attack_flow):
        from app.models.database import db

        app = _make_app(monkeypatch, 'desktop')
        try:
            mm = app.extensions['model_manager']
            assert mm.get_status()['components']['shap_explainer']['status'] == 'lazy_pending'

            client = app.test_client()
            resp = client.post('/api/v1/detect', json={'flow': sample_attack_flow})
            assert resp.status_code == 200
            data = resp.get_json()
            assert data['is_threat'] is True
            assert data['explanation']['available'] is True
            assert len(data['explanation']['top_positive_contributors']) > 0
            assert mm.get_status()['components']['shap_explainer']['status'] == 'available'
        finally:
            with app.app_context():
                db.session.remove()
                db.drop_all()

    def test_explicit_explain_false_on_desktop_skips_shap(self, monkeypatch, sample_attack_flow):
        from app.models.database import db

        app = _make_app(monkeypatch, 'desktop')
        try:
            client = app.test_client()
            resp = client.post('/api/v1/detect?explain=false', json={'flow': sample_attack_flow})
            assert resp.status_code == 200
            data = resp.get_json()
            assert data['is_threat'] is True
            assert data['explanation']['available'] is False
        finally:
            with app.app_context():
                db.session.remove()
                db.drop_all()

    def test_explicit_explain_true_on_edge_computes_shap_on_demand(self, monkeypatch, sample_attack_flow):
        from app.models.database import db

        app = _make_app(monkeypatch, 'edge')
        try:
            client = app.test_client()
            resp = client.post('/api/v1/detect?explain=true', json={'flow': sample_attack_flow})
            assert resp.status_code == 200
            data = resp.get_json()
            assert data['is_threat'] is True
            assert data['explanation']['available'] is True
            assert len(data['explanation']['top_positive_contributors']) > 0
        finally:
            with app.app_context():
                db.session.remove()
                db.drop_all()
