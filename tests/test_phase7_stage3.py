"""
Phase 7 Stage 3 Profile-Driven ModelManager & Threading Tests
"""

from pathlib import Path
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / 'models'
TEST_CSV = PROJECT_ROOT / 'data' / 'processed' / 'test.csv'


@pytest.fixture(scope='module')
def benign_and_ddos_flows():
    """Load one real BENIGN row and one real DDoS (or attack) row from data/processed/test.csv."""
    df = pd.read_csv(TEST_CSV, nrows=5000)
    benign_row = df[df['Label'] == 'BENIGN'].iloc[0].drop('Label').to_dict()
    ddos_df = df[df['Label'] == 'DDoS']
    if ddos_df.empty:
        ddos_df = df[df['Label'] != 'BENIGN']
    attack_row = ddos_df.iloc[0].drop('Label').to_dict()
    return benign_row, attack_row


class TestPhase7Stage3Profiles:
    """Verify edge, desktop, and server profile behaviors in ModelManager."""

    def test_edge_profile_skips_autoencoder_and_matches_desktop_predictions(
        self, monkeypatch, benign_and_ddos_flows
    ):
        from detection.detector import DetectionEngine
        from ml.inference.model_manager import ModelManager

        benign_row, attack_row = benign_and_ddos_flows

        monkeypatch.setenv('AI_NIDS_PROFILE', 'edge')
        mm_edge = ModelManager(model_dir=str(MODELS_DIR))
        status_edge = mm_edge.initialize()

        assert mm_edge.is_ready() is True
        assert status_edge['profile'] == 'edge'
        assert status_edge['xgb_threads'] == 1
        assert status_edge['components']['autoencoder']['status'] == 'skipped'
        assert mm_edge.autoencoder_model is None
        assert mm_edge.xgboost_binary_model.model.get_params()['n_jobs'] == 1
        assert mm_edge.xgboost_model.model.get_params()['n_jobs'] == 1

        monkeypatch.setenv('AI_NIDS_PROFILE', 'desktop')
        mm_desktop = ModelManager(model_dir=str(MODELS_DIR))
        mm_desktop.initialize()

        eng_edge = DetectionEngine.from_model_manager(mm_edge)
        eng_desktop = DetectionEngine.from_model_manager(mm_desktop)

        for flow in (benign_row, attack_row):
            r_edge = eng_edge.analyze_flow(flow)
            r_desk = eng_desktop.analyze_flow(flow)
            assert r_edge['is_threat'] == r_desk['is_threat']
            assert r_edge['attack_type'] == r_desk['attack_type']
            assert r_edge['prediction']['binary'] == r_desk['prediction']['binary']
            assert r_edge['prediction']['multiclass_prediction'] == r_desk['prediction']['multiclass_prediction']
            assert r_edge['confidence'] == pytest.approx(r_desk['confidence'])

    def test_desktop_profile_loads_autoencoder_and_sets_n_jobs_1(self, monkeypatch):
        from ml.inference.model_manager import ModelManager

        monkeypatch.setenv('AI_NIDS_PROFILE', 'desktop')
        mm = ModelManager(model_dir=str(MODELS_DIR))
        status = mm.initialize()

        assert mm.is_ready() is True
        assert status['profile'] == 'desktop'
        assert status['components']['autoencoder']['status'] == 'available'
        assert mm.autoencoder_model is not None
        assert mm.xgboost_binary_model.model.get_params()['n_jobs'] == 1
        assert mm.xgboost_model.model.get_params()['n_jobs'] == 1

    def test_server_profile_sets_n_jobs_2_and_torch_threads_2(self, monkeypatch):
        import torch
        from ml.inference.model_manager import ModelManager

        monkeypatch.setenv('AI_NIDS_PROFILE', 'server')
        mm = ModelManager(model_dir=str(MODELS_DIR))
        status = mm.initialize()

        assert mm.is_ready() is True
        assert status['profile'] == 'server'
        assert status['xgb_threads'] == 2
        assert mm.xgboost_binary_model.model.get_params()['n_jobs'] == 2
        assert mm.xgboost_model.model.get_params()['n_jobs'] == 2
        assert torch.get_num_threads() == 2
