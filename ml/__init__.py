"""
AI-NIDS Machine Learning Package
Complete ML pipeline for network intrusion detection.
Uses PEP 562 lazy imports for PyTorch and SHAP components.
"""

import importlib
from typing import Any, Dict, Tuple

from .preprocessing import DataPreprocessor, FeatureEngineer, create_preprocessor
from .models import (
    XGBoostClassifier, create_xgboost_classifier,
    EnsembleDetector, create_ensemble,
)

__version__ = '1.0.0'

_LAZY_IMPORTS: Dict[str, Tuple[str, str]] = {
    'AnomalyAutoencoder': ('.models.autoencoder', 'AnomalyAutoencoder'),
    'create_autoencoder': ('.models.autoencoder', 'create_autoencoder'),
    'LSTMDetector': ('.models.lstm_detector', 'LSTMDetector'),
    'create_lstm_detector': ('.models.lstm_detector', 'create_lstm_detector'),
    'SHAPExplainer': ('.explainability.shap_explainer', 'SHAPExplainer'),
    'create_explainer': ('.explainability.shap_explainer', 'create_explainer'),
}

__all__ = [
    # Preprocessing
    'DataPreprocessor', 'FeatureEngineer', 'create_preprocessor',
    # Models
    'XGBoostClassifier', 'create_xgboost_classifier',
    'AnomalyAutoencoder', 'create_autoencoder',
    'LSTMDetector', 'create_lstm_detector',
    'EnsembleDetector', 'create_ensemble',
    # Explainability
    'SHAPExplainer', 'create_explainer',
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
