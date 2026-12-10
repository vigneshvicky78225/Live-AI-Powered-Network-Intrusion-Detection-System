"""
AI-NIDS Model Manager
=====================
Centralized, thread-safe lifecycle manager for trained ML models,
preprocessor, SHAP explainer, and evaluation metadata.
Loads artifacts once per process/Flask app and never falls back to
random or demo predictions.
"""

import json
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class ModelManager:
    """
    Shared model & artifact loader for inference and explainability.
    """

    _instance: Optional['ModelManager'] = None
    _instance_lock = threading.Lock()

    def __init__(
        self,
        model_dir: Optional[str] = None,
        evaluation_report_path: Optional[str] = None,
    ):
        base_dir = Path(__file__).resolve().parent.parent.parent
        self.model_dir = Path(model_dir) if model_dir else (base_dir / 'models')
        self.evaluation_report_path = (
            Path(evaluation_report_path)
            if evaluation_report_path
            else (base_dir / 'reports' / 'evaluation_report.json')
        )

        self._lock = threading.RLock()
        self.initialized = False
        self.initialized_at: Optional[str] = None

        # Loaded artifacts
        self.feature_config: Dict[str, Any] = {}
        self.feature_names: List[str] = []
        self.label_classes: List[str] = []
        self.preprocessor: Optional[Any] = None
        self.xgboost_model: Optional[Any] = None
        self.xgboost_binary_model: Optional[Any] = None
        self.autoencoder_model: Optional[Any] = None
        self.ensemble_model: Optional[Any] = None
        self.shap_explainer: Optional[Any] = None
        self.evaluation_report: Optional[Dict[str, Any]] = None

        self.component_status: Dict[str, Dict[str, Any]] = {
            'feature_config': {'status': 'unavailable', 'error': 'Not initialized'},
            'preprocessor': {'status': 'unavailable', 'error': 'Not initialized'},
            'xgboost_binary': {'status': 'unavailable', 'error': 'Not initialized'},
            'xgboost_multiclass': {'status': 'unavailable', 'error': 'Not initialized'},
            'autoencoder': {'status': 'unavailable', 'error': 'Not initialized'},
            'ensemble': {'status': 'unavailable', 'error': 'Not initialized'},
            'shap_explainer': {'status': 'unavailable', 'error': 'Not initialized'},
            'evaluation_report': {'status': 'unavailable', 'error': 'Not initialized'},
        }

    @classmethod
    def get_instance(
        cls,
        model_dir: Optional[str] = None,
        evaluation_report_path: Optional[str] = None,
    ) -> 'ModelManager':
        """Return process-wide singleton ModelManager (initializing on first access)."""
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls(
                    model_dir=model_dir,
                    evaluation_report_path=evaluation_report_path,
                )
            if not cls._instance.initialized:
                cls._instance.initialize()
            return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton instance (primarily for testing)."""
        with cls._instance_lock:
            cls._instance = None

    @classmethod
    def init_app(cls, app: Any) -> 'ModelManager':
        """Initialize and attach ModelManager to `app.extensions['model_manager']`."""
        model_dir = app.config.get('MODELS_DIR')
        eval_path = app.config.get('EVALUATION_REPORT_PATH')
        manager = cls(
            model_dir=str(model_dir) if model_dir else None,
            evaluation_report_path=str(eval_path) if eval_path else None,
        )
        manager.initialize()
        if not hasattr(app, 'extensions') or app.extensions is None:
            app.extensions = {}
        app.extensions['model_manager'] = manager
        return manager

    def _mark_available(self, name: str, **details: Any) -> None:
        self.component_status[name] = {'status': 'available', **details}

    def _mark_unavailable(self, name: str, error: str) -> None:
        self.component_status[name] = {'status': 'unavailable', 'error': error}

    def initialize(self, force: bool = False) -> Dict[str, Any]:
        """
        Load all available ML artifacts once. Never raises on missing/corrupted
        artifacts; logs errors and marks affected components unavailable.
        """
        with self._lock:
            if self.initialized and not force:
                return self.get_status()

            # 1. feature_config.json
            fc_path = self.model_dir / 'feature_config.json'
            try:
                if not fc_path.exists():
                    raise FileNotFoundError("feature_config.json not found")
                with open(fc_path, 'r', encoding='utf-8') as f:
                    self.feature_config = json.load(f)
                self.feature_names = list(self.feature_config.get('selected_features', []))
                self.label_classes = list(self.feature_config.get('label_classes', []))
                self._mark_available(
                    'feature_config',
                    n_features=len(self.feature_names),
                    n_classes=len(self.label_classes),
                )
            except Exception as exc:
                logger.warning(f"feature_config unavailable: {exc}")
                self._mark_unavailable('feature_config', str(exc))

            # 2. preprocessor.pkl
            prep_path = self.model_dir / 'preprocessor.pkl'
            try:
                if not prep_path.exists():
                    raise FileNotFoundError("preprocessor.pkl not found")
                from ml.preprocessing.preprocessor import DataPreprocessor
                self.preprocessor = DataPreprocessor.load(str(prep_path))
                if not self.feature_names and getattr(self.preprocessor, 'feature_columns', None):
                    self.feature_names = list(self.preprocessor.feature_columns)
                self._mark_available(
                    'preprocessor',
                    n_features=len(getattr(self.preprocessor, 'feature_columns', [])),
                    scaler_type=getattr(self.preprocessor, 'scaler_type', 'standard'),
                )
            except Exception as exc:
                logger.warning(f"preprocessor unavailable: {exc}")
                self.preprocessor = None
                self._mark_unavailable('preprocessor', str(exc))

            # 3. xgboost_binary_model.pkl
            xgb_bin_path = self.model_dir / 'xgboost_binary_model.pkl'
            try:
                if not xgb_bin_path.exists():
                    raise FileNotFoundError("xgboost_binary_model.pkl not found")
                from ml.models.xgboost_classifier import XGBoostClassifier
                self.xgboost_binary_model = XGBoostClassifier.load(str(xgb_bin_path))
                self._mark_available('xgboost_binary')
            except Exception as exc:
                logger.warning(f"xgboost_binary unavailable: {exc}")
                self.xgboost_binary_model = None
                self._mark_unavailable('xgboost_binary', str(exc))

            # 4. xgboost_model.pkl (multiclass)
            xgb_mc_path = self.model_dir / 'xgboost_model.pkl'
            try:
                if not xgb_mc_path.exists():
                    raise FileNotFoundError("xgboost_model.pkl not found")
                from ml.models.xgboost_classifier import XGBoostClassifier
                self.xgboost_model = XGBoostClassifier.load(str(xgb_mc_path))
                if not self.label_classes and getattr(self.xgboost_model, 'class_names', None):
                    self.label_classes = list(self.xgboost_model.class_names)
                self._mark_available(
                    'xgboost_multiclass',
                    n_classes=len(getattr(self.xgboost_model, 'class_names', None) or self.label_classes),
                )
            except Exception as exc:
                logger.warning(f"xgboost_multiclass unavailable: {exc}")
                self.xgboost_model = None
                self._mark_unavailable('xgboost_multiclass', str(exc))

            # 5. autoencoder_model.pt (+ companion config/threshold)
            ae_path = self.model_dir / 'autoencoder_model.pt'
            try:
                if not ae_path.exists():
                    raise FileNotFoundError("autoencoder_model.pt not found")
                from ml.models.autoencoder import AnomalyAutoencoder
                self.autoencoder_model = AnomalyAutoencoder.load(str(ae_path))
                self._mark_available(
                    'autoencoder',
                    threshold=float(self.autoencoder_model.threshold)
                    if self.autoencoder_model.threshold is not None
                    else None,
                )
            except Exception as exc:
                logger.warning(f"autoencoder unavailable: {exc}")
                self.autoencoder_model = None
                self._mark_unavailable('autoencoder', str(exc))

            # 6. ensemble_config.json
            ens_path = self.model_dir / 'ensemble_config.json'
            try:
                if not ens_path.exists():
                    raise FileNotFoundError("ensemble_config.json not found")
                from ml.models.ensemble import EnsembleDetector
                loaded_models: Dict[str, Any] = {}
                if self.xgboost_model is not None:
                    loaded_models['xgboost'] = self.xgboost_model
                if self.xgboost_binary_model is not None:
                    loaded_models['xgboost_binary'] = self.xgboost_binary_model
                if self.autoencoder_model is not None:
                    loaded_models['autoencoder'] = self.autoencoder_model
                self.ensemble_model = EnsembleDetector.load(
                    str(ens_path),
                    models=loaded_models if loaded_models else None,
                )
                self._mark_available(
                    'ensemble',
                    strategy=self.ensemble_model.strategy,
                    threshold=float(self.ensemble_model.threshold),
                    components=list(self.ensemble_model.models.keys()),
                )
            except Exception as exc:
                logger.warning(f"ensemble unavailable: {exc}")
                self.ensemble_model = None
                self._mark_unavailable('ensemble', str(exc))

            # 7. SHAPExplainer (deterministic zero-centered background)
            try:
                if self.xgboost_model is None:
                    raise RuntimeError("Multiclass XGBoost model not available for SHAP")
                n_feat = len(self.feature_names) or len(self.xgboost_model.feature_names or [])
                if n_feat <= 0:
                    raise RuntimeError("Feature count unknown for SHAP")
                feat_names = self.feature_names or list(self.xgboost_model.feature_names)
                from ml.explainability.shap_explainer import SHAPExplainer
                explainer = SHAPExplainer(
                    model=self.xgboost_model,
                    feature_names=feat_names,
                    model_type='tree',
                    background_samples=10,
                )
                background = np.zeros((10, n_feat), dtype=np.float32)
                explainer.fit(background)
                self.shap_explainer = explainer
                self._mark_available('shap_explainer', model_type='tree', n_features=n_feat)
            except Exception as exc:
                logger.warning(f"shap_explainer unavailable: {exc}")
                self.shap_explainer = None
                self._mark_unavailable('shap_explainer', str(exc))

            # 8. evaluation_report.json (optional read-only metrics)
            try:
                if not self.evaluation_report_path.exists():
                    raise FileNotFoundError("evaluation_report.json not found")
                with open(self.evaluation_report_path, 'r', encoding='utf-8') as f:
                    self.evaluation_report = json.load(f)
                self._mark_available('evaluation_report')
            except Exception as exc:
                logger.info(f"evaluation_report unavailable: {exc}")
                self.evaluation_report = None
                self._mark_unavailable('evaluation_report', str(exc))

            self.initialized = True
            self.initialized_at = datetime.now().isoformat()
            return self.get_status()

    def is_ready(self) -> bool:
        """
        Return True if preprocessor is loaded AND at least one primary
        detection model (ensemble, xgboost_binary, or xgboost_multiclass) is loaded.
        """
        has_model = any(
            m is not None
            for m in (self.ensemble_model, self.xgboost_binary_model, self.xgboost_model)
        )
        return self.preprocessor is not None and has_model

    def get_status(self) -> Dict[str, Any]:
        """Return safe component availability status without filesystem paths."""
        with self._lock:
            return {
                'ready': self.is_ready(),
                'initialized': self.initialized,
                'initialized_at': self.initialized_at,
                'n_features': len(self.feature_names),
                'n_classes': len(self.label_classes),
                'components': {k: dict(v) for k, v in self.component_status.items()},
            }

    def get_models_info(self) -> Dict[str, Any]:
        """Return safe model metadata and evaluation metrics (no paths/secrets)."""
        with self._lock:
            info: Dict[str, Any] = {
                'ready': self.is_ready(),
                'initialized': self.initialized,
                'initialized_at': self.initialized_at,
                'n_features': len(self.feature_names),
                'feature_names': list(self.feature_names),
                'label_classes': list(self.label_classes),
                'components': {k: dict(v) for k, v in self.component_status.items()},
            }
            if self.ensemble_model is not None:
                info['ensemble'] = {
                    'strategy': self.ensemble_model.strategy,
                    'threshold': float(self.ensemble_model.threshold),
                    'weights': dict(
                        self.ensemble_model.hybrid_weights
                        if self.ensemble_model.strategy == 'hybrid_ids'
                        else self.ensemble_model.weights
                    ),
                    'models': list(self.ensemble_model.models.keys()),
                }
            if self.evaluation_report is not None:
                info['evaluation_metrics'] = self.evaluation_report.get('models', {})
                info['evaluation_metadata'] = self.evaluation_report.get('metadata', {})
            return info

