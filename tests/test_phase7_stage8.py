"""
Phase 7 Stage 8 Lazy Imports & Edge Mode Without torch/shap/matplotlib Tests
"""

import json
import os
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestPhase7Stage8LazyImportsAndEdgeIsolation:
    """Verify edge mode runs without torch/shap/matplotlib and lazy imports stay compatible."""

    def test_edge_mode_succeeds_with_torch_shap_matplotlib_blocked(self):
        script = """
import importlib.abc
import sys
import pandas as pd

class _BlockHeavyDeps(importlib.abc.MetaPathFinder):
    BLOCKED = {'torch', 'shap', 'matplotlib'}
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in self.BLOCKED:
            raise ImportError(f"Blocked import in edge mode test: {fullname}")
        return None

sys.meta_path.insert(0, _BlockHeavyDeps())

from app import create_app
from app.models.database import db

app = create_app('testing')
mm = app.extensions['model_manager']
assert mm.is_ready() is True, f"ModelManager not ready: {mm.get_status()}"
status = mm.get_status()
assert status['components']['autoencoder']['status'] == 'skipped'
assert status['components']['shap_explainer']['status'] == 'disabled'
assert 'torch' not in sys.modules
assert 'shap' not in sys.modules
assert 'matplotlib' not in sys.modules

df = pd.read_csv('data/processed/test.csv', nrows=5000)
benign = df[df['Label'] == 'BENIGN'].iloc[0].drop('Label').to_dict()
ddos_df = df[df['Label'] == 'DDoS']
attack = (ddos_df if not ddos_df.empty else df[df['Label'] != 'BENIGN']).iloc[0].drop('Label').to_dict()

with app.app_context():
    db.create_all()
    client = app.test_client()

    r_ben = client.post('/api/v1/detect', json={'flow': benign})
    assert r_ben.status_code == 200, r_ben.get_data(as_text=True)
    d_ben = r_ben.get_json()
    assert d_ben['is_threat'] is False
    assert d_ben['explanation']['available'] is False

    r_atk = client.post('/api/v1/detect', json={'flow': attack})
    assert r_atk.status_code == 200, r_atk.get_data(as_text=True)
    d_atk = r_atk.get_json()
    assert d_atk['is_threat'] is True
    assert d_atk['explanation']['available'] is False

    db.session.remove()
    db.drop_all()

print('EDGE_ISOLATION_OK')
"""
        env = dict(os.environ)
        env['AI_NIDS_PROFILE'] = 'edge'
        proc = subprocess.run(
            [sys.executable, '-c', script],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert 'EDGE_ISOLATION_OK' in proc.stdout

    def test_lazy_import_backward_compatibility(self):
        from ml import AnomalyAutoencoder, SHAPExplainer, XGBoostClassifier
        from ml.models import EnsembleDetector, LSTMDetector

        assert AnomalyAutoencoder is not None
        assert SHAPExplainer is not None
        assert XGBoostClassifier is not None
        assert LSTMDetector is not None
        assert EnsembleDetector is not None
