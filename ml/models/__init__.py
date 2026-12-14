"""
ML Models Package
=================
Commercial-Grade AI Network Intrusion Detection Models.
Uses PEP 562 lazy imports for PyTorch and optional experimental modules so
lightweight / edge deployments do not eagerly import `torch`.
"""

import importlib
from typing import Any, Dict, Tuple

from .xgboost_classifier import XGBoostClassifier, create_xgboost_classifier
from .ensemble import EnsembleDetector, create_ensemble

_LAZY_IMPORTS: Dict[str, Tuple[str, str]] = {
    # PyTorch models (lazy)
    'AnomalyAutoencoder': ('.autoencoder', 'AnomalyAutoencoder'),
    'create_autoencoder': ('.autoencoder', 'create_autoencoder'),
    'LSTMDetector': ('.lstm_detector', 'LSTMDetector'),
    'create_lstm_detector': ('.lstm_detector', 'create_lstm_detector'),
    # Optional experimental GNN models
    'GNNIntrusionDetector': ('.gnn_detector', 'GNNIntrusionDetector'),
    'create_gnn_detector': ('.gnn_detector', 'create_gnn_detector'),
    'NetworkGraphBuilder': ('.gnn_detector', 'NetworkGraphBuilder'),
    'GNNTrainer': ('.gnn_detector', 'GNNTrainer'),
    'ATTACK_LABELS': ('.gnn_detector', 'ATTACK_LABELS'),
    # Optional experimental temporal models
    'MultiWindowTemporalDetector': ('.temporal_windows', 'MultiWindowTemporalDetector'),
    'TemporalAnomalyAnalyzer': ('.temporal_windows', 'TemporalAnomalyAnalyzer'),
    'create_temporal_detector': ('.temporal_windows', 'create_temporal_detector'),
    'TemporalDataBuffer': ('.temporal_windows', 'TemporalDataBuffer'),
    'WINDOW_1MIN': ('.temporal_windows', 'WINDOW_1MIN'),
    'WINDOW_15MIN': ('.temporal_windows', 'WINDOW_15MIN'),
    'WINDOW_1HOUR': ('.temporal_windows', 'WINDOW_1HOUR'),
    'WINDOW_24HOUR': ('.temporal_windows', 'WINDOW_24HOUR'),
    # Optional experimental adaptive ensemble
    'AdaptiveEnsemble': ('.adaptive_ensemble', 'AdaptiveEnsemble'),
    'create_adaptive_ensemble': ('.adaptive_ensemble', 'create_adaptive_ensemble'),
    'LSTMWeightController': ('.adaptive_ensemble', 'LSTMWeightController'),
    'ModelPerformanceTracker': ('.adaptive_ensemble', 'ModelPerformanceTracker'),
    'ContextFeatures': ('.adaptive_ensemble', 'ContextFeatures'),
    'NetworkState': ('.adaptive_ensemble', 'NetworkState'),
}

__all__ = [
    'XGBoostClassifier', 'create_xgboost_classifier',
    'EnsembleDetector', 'create_ensemble',
    *_LAZY_IMPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_IMPORTS:
        module_name, attr_name = _LAZY_IMPORTS[name]
        module = importlib.import_module(module_name, package=__name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(set(globals().keys()) | set(__all__))
