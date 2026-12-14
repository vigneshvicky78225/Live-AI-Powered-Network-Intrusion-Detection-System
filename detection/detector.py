"""
AI-NIDS Detection Engine
Core detection logic integrating trained ML models, preprocessing, and SHAP explainability.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import logging
import math
import os
import queue
import threading
from typing import Any, Dict, List, Optional, Tuple, Union

import copy
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ThreatSeverity(Enum):
    """Threat severity levels."""
    CRITICAL = 5
    HIGH = 4
    MEDIUM = 3
    LOW = 2
    INFO = 1


@dataclass
class DetectionResult:
    """Represents a single detection result."""
    is_attack: bool
    attack_type: str
    confidence: float
    severity: ThreatSeverity
    model_used: str
    timestamp: datetime = field(default_factory=datetime.utcnow)
    source_ip: Optional[str] = None
    destination_ip: Optional[str] = None
    source_port: Optional[int] = None
    destination_port: Optional[int] = None
    protocol: Optional[str] = None
    raw_features: Optional[Dict] = None
    shap_explanation: Optional[Dict] = None
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'is_attack': self.is_attack,
            'attack_type': self.attack_type,
            'confidence': self.confidence,
            'severity': self.severity.name,
            'model_used': self.model_used,
            'timestamp': self.timestamp.isoformat(),
            'source_ip': self.source_ip,
            'destination_ip': self.destination_ip,
            'source_port': self.source_port,
            'destination_port': self.destination_port,
            'protocol': self.protocol,
            'shap_explanation': self.shap_explanation,
            'metadata': self.metadata,
        }


# Common snake_case/lowercase aliases -> canonical CICIDS2017 feature names
_FEATURE_ALIASES: Dict[str, str] = {
    'dst_port': 'Destination Port',
    'destination_port': 'Destination Port',
    'total_fwd_bytes': 'Total Length of Fwd Packets',
    'total_bwd_bytes': 'Total Length of Bwd Packets',
    'fwd_pkt_len_max': 'Fwd Packet Length Max',
    'fwd_pkt_len_min': 'Fwd Packet Length Min',
    'fwd_pkt_len_mean': 'Fwd Packet Length Mean',
    'fwd_pkt_len_std': 'Fwd Packet Length Std',
    'bwd_pkt_len_min': 'Bwd Packet Length Min',
    'bwd_pkt_len_mean': 'Bwd Packet Length Mean',
    'bwd_pkt_len_std': 'Bwd Packet Length Std',
    'flow_bytes_s': 'Flow Bytes/s',
    'flow_iat_mean': 'Flow IAT Mean',
    'flow_iat_std': 'Flow IAT Std',
    'flow_iat_min': 'Flow IAT Min',
    'fwd_iat_total': 'Fwd IAT Total',
    'fwd_iat_mean': 'Fwd IAT Mean',
    'fwd_iat_std': 'Fwd IAT Std',
    'fwd_iat_max': 'Fwd IAT Max',
    'fwd_iat_min': 'Fwd IAT Min',
    'bwd_iat_total': 'Bwd IAT Total',
    'bwd_iat_mean': 'Bwd IAT Mean',
    'bwd_iat_std': 'Bwd IAT Std',
    'bwd_iat_max': 'Bwd IAT Max',
    'bwd_iat_min': 'Bwd IAT Min',
    'fwd_psh_flags': 'Fwd PSH Flags',
    'fwd_header_len': 'Fwd Header Length',
    'bwd_header_len': 'Bwd Header Length',
    'fwd_pkts_s': 'Fwd Packets/s',
    'bwd_pkts_s': 'Bwd Packets/s',
    'min_pkt_len': 'Min Packet Length',
    'pkt_len_std': 'Packet Length Std',
    'pkt_len_var': 'Packet Length Variance',
    'fin_flag_cnt': 'FIN Flag Count',
    'psh_flag_cnt': 'PSH Flag Count',
    'ack_flag_cnt': 'ACK Flag Count',
    'urg_flag_cnt': 'URG Flag Count',
    'down_up_ratio': 'Down/Up Ratio',
    'avg_pkt_size': 'Average Packet Size',
    'init_win_bytes_fwd': 'Init_Win_bytes_forward',
    'init_win_bytes_bwd': 'Init_Win_bytes_backward',
    'act_data_pkt_fwd': 'act_data_pkt_fwd',
    'min_seg_size_fwd': 'min_seg_size_forward',
    'active_mean': 'Active Mean',
    'active_std': 'Active Std',
    'active_max': 'Active Max',
    'active_min': 'Active Min',
    'idle_mean': 'Idle Mean',
    'idle_std': 'Idle Std',
}


class DetectionEngine:
    """
    Main detection engine for AI-NIDS.
    Orchestrates ML models, preprocessing, and SHAP explainability without heuristic/random fallbacks.
    """

    SEVERITY_MAP = {
        'DDoS': ThreatSeverity.CRITICAL,
        'DoS': ThreatSeverity.HIGH,
        'DoS Hulk': ThreatSeverity.HIGH,
        'DoS GoldenEye': ThreatSeverity.HIGH,
        'DoS Slowhttptest': ThreatSeverity.HIGH,
        'DoS slowloris': ThreatSeverity.HIGH,
        'Bot': ThreatSeverity.CRITICAL,
        'Infiltration': ThreatSeverity.CRITICAL,
        'Brute Force': ThreatSeverity.HIGH,
        'SSH-Patator': ThreatSeverity.HIGH,
        'FTP-Patator': ThreatSeverity.HIGH,
        'Web Attack': ThreatSeverity.HIGH,
        'Web Attack - Brute Force': ThreatSeverity.HIGH,
        'Web Attack - Sql Injection': ThreatSeverity.CRITICAL,
        'Web Attack - XSS': ThreatSeverity.MEDIUM,
        'XSS': ThreatSeverity.MEDIUM,
        'SQL Injection': ThreatSeverity.CRITICAL,
        'Heartbleed': ThreatSeverity.CRITICAL,
        'PortScan': ThreatSeverity.LOW,
        'Reconnaissance': ThreatSeverity.LOW,
        'Exploits': ThreatSeverity.CRITICAL,
        'Fuzzers': ThreatSeverity.MEDIUM,
        'Generic': ThreatSeverity.MEDIUM,
        'Shellcode': ThreatSeverity.CRITICAL,
        'Worms': ThreatSeverity.CRITICAL,
        'Backdoor': ThreatSeverity.CRITICAL,
        'Analysis': ThreatSeverity.LOW,
        'Unknown': ThreatSeverity.MEDIUM,
        'Unknown Attack': ThreatSeverity.MEDIUM,
        'BENIGN': ThreatSeverity.INFO,
        'Benign': ThreatSeverity.INFO,
        'Normal': ThreatSeverity.INFO,
    }

    def __init__(
        self,
        preprocessor: Any = None,
        ensemble_model: Any = None,
        xgboost_model: Any = None,
        autoencoder_model: Any = None,
        lstm_model: Any = None,
        explainer: Any = None,
        config: Optional[Dict[str, Any]] = None,
        model_manager: Any = None,
        xgboost_binary_model: Any = None,
        feature_names: Optional[List[str]] = None,
        class_names: Optional[List[str]] = None,
    ):
        self.preprocessor = preprocessor
        self.ensemble_model = ensemble_model
        self.xgboost_model = xgboost_model
        self.xgboost_binary_model = xgboost_binary_model
        self.autoencoder_model = autoencoder_model
        self.lstm_model = lstm_model
        self.explainer = explainer
        self.config = config or {}
        self.model_manager = model_manager
        self.feature_names = list(feature_names) if feature_names else None
        self.class_names = list(class_names) if class_names else None

        self.detection_threshold = float(self.config.get('detection_threshold', 0.5))
        self.enable_explanation = bool(self.config.get('enable_explanation', True))
        self.batch_size = int(self.config.get('batch_size', 100))

        self.stats: Dict[str, Any] = {
            'total_detections': 0,
            'attacks_detected': 0,
            'normal_traffic': 0,
            'by_attack_type': {},
            'by_severity': {s.name: 0 for s in ThreatSeverity},
        }
        self._stats_lock = threading.Lock()

        self.detection_queue: queue.Queue = queue.Queue()
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None

        if self.model_manager is not None:
            self._bind_model_manager(self.model_manager)

        logger.info("DetectionEngine initialized")

    def _bind_model_manager(self, model_manager: Any) -> None:
        """Bind artifacts from a shared ModelManager without reloading from disk."""
        self.model_manager = model_manager
        self.preprocessor = getattr(model_manager, 'preprocessor', self.preprocessor)
        self.ensemble_model = getattr(model_manager, 'ensemble_model', self.ensemble_model)
        self.xgboost_model = getattr(model_manager, 'xgboost_model', self.xgboost_model)
        self.xgboost_binary_model = getattr(model_manager, 'xgboost_binary_model', self.xgboost_binary_model)
        self.autoencoder_model = getattr(model_manager, 'autoencoder_model', self.autoencoder_model)
        self.lstm_model = getattr(model_manager, 'lstm_model', self.lstm_model)
        self.explainer = (
            getattr(model_manager, 'shap_explainer', None)
            or getattr(model_manager, 'explainer', None)
            or self.explainer
        )

        feat_names = getattr(model_manager, 'feature_names', None)
        if feat_names:
            self.feature_names = list(feat_names)
        cls_names = getattr(model_manager, 'label_classes', None) or getattr(model_manager, 'class_names', None)
        if cls_names:
            self.class_names = list(cls_names)

    @classmethod
    def from_model_manager(
        cls,
        model_manager: Any,
        config: Optional[Dict[str, Any]] = None,
    ) -> 'DetectionEngine':
        """Create a DetectionEngine backed by a shared ModelManager instance."""
        effective_config = dict(config) if config else {}
        if 'enable_explanation' not in effective_config and model_manager is not None:
            profile = getattr(model_manager, 'profile', None)
            if profile is not None and hasattr(profile, 'enable_shap'):
                effective_config['enable_explanation'] = bool(profile.enable_shap)
        return cls(model_manager=model_manager, config=effective_config)

    def has_models(self) -> bool:
        """Return True when at least one ML model is loaded."""
        return any(
            m is not None
            for m in (
                self.ensemble_model,
                self.xgboost_model,
                self.xgboost_binary_model,
                self.autoencoder_model,
                self.lstm_model,
            )
        )

    def is_ready(self) -> bool:
        """Return True when models (and preprocessor when required) are ready for inference."""
        if self.model_manager is not None and hasattr(self.model_manager, 'is_ready'):
            return bool(self.model_manager.is_ready()) and self.has_models()
        return self.has_models()

    def load_models(
        self,
        preprocessor_path: str,
        xgboost_path: Optional[str] = None,
        autoencoder_path: Optional[str] = None,
        lstm_path: Optional[str] = None,
        ensemble_path: Optional[str] = None,
        xgboost_binary_path: Optional[str] = None,
    ) -> None:
        """Load preprocessor and trained models from disk."""
        import joblib
        from ml.models import AnomalyAutoencoder, EnsembleDetector, LSTMDetector, XGBoostClassifier

        if os.path.exists(preprocessor_path):
            try:
                self.preprocessor = joblib.load(preprocessor_path)
            except Exception:
                from ml.preprocessing import DataPreprocessor
                self.preprocessor = DataPreprocessor.load(preprocessor_path)

        if xgboost_path and os.path.exists(xgboost_path):
            self.xgboost_model = XGBoostClassifier.load(xgboost_path)
            logger.info("Loaded multiclass XGBoost model")

        if xgboost_binary_path and os.path.exists(xgboost_binary_path):
            self.xgboost_binary_model = XGBoostClassifier.load(xgboost_binary_path)
            logger.info("Loaded binary XGBoost model")

        if autoencoder_path and os.path.exists(autoencoder_path):
            self.autoencoder_model = AnomalyAutoencoder.load(autoencoder_path)
            logger.info("Loaded Autoencoder model")

        if lstm_path and os.path.exists(lstm_path):
            self.lstm_model = LSTMDetector.load(lstm_path)
            logger.info("Loaded LSTM model")

        if ensemble_path and os.path.exists(ensemble_path):
            models = {}
            if self.xgboost_model is not None:
                models['xgboost'] = self.xgboost_model
            if self.xgboost_binary_model is not None:
                models['xgboost_binary'] = self.xgboost_binary_model
            if self.autoencoder_model is not None:
                models['autoencoder'] = self.autoencoder_model
            if self.lstm_model is not None:
                models['lstm'] = self.lstm_model
            self.ensemble_model = EnsembleDetector.load(ensemble_path, models=models or None)
        elif self.has_models():
            from ml.models import create_ensemble
            self.ensemble_model = create_ensemble(
                xgboost_model=self.xgboost_model,
                xgboost_binary_model=self.xgboost_binary_model,
                autoencoder_model=self.autoencoder_model,
                lstm_model=self.lstm_model,
            )

        logger.info("DetectionEngine models loaded")

    def _get_expected_feature_names(self) -> Optional[List[str]]:
        """Resolve ordered feature names from config/preprocessor."""
        if self.feature_names:
            return self.feature_names
        if isinstance(self.preprocessor, dict):
            cols = self.preprocessor.get('feature_columns')
            if cols:
                return list(cols)
        elif self.preprocessor is not None and getattr(self.preprocessor, 'feature_columns', None):
            return list(self.preprocessor.feature_columns)
        return None

    def _get_class_names(self) -> Optional[List[str]]:
        """Resolve ordered class names from XGBoost model or ensemble (never label_encoder fallback)."""
        if self.class_names:
            return self.class_names
        if self.xgboost_model is not None and getattr(self.xgboost_model, 'class_names', None):
            return list(self.xgboost_model.class_names)
        if self.ensemble_model is not None and getattr(self.ensemble_model, 'class_names', None):
            return list(self.ensemble_model.class_names)
        return None

    def _extract_metadata(self, flow: Dict[str, Any]) -> Dict[str, Any]:
        """Extract network metadata from flow dictionary."""
        return {
            'source_ip': flow.get('Source IP', flow.get('src_ip')),
            'destination_ip': flow.get('Destination IP', flow.get('dst_ip')),
            'source_port': flow.get('Source Port', flow.get('src_port')),
            'destination_port': flow.get('Destination Port', flow.get('dst_port')),
            'protocol': flow.get('Protocol', flow.get('protocol')),
        }

    def _resolve_flow_value(self, flow: Dict[str, Any], canonical_name: str) -> Tuple[bool, Any]:
        """Look up canonical feature name or known alias in incoming flow dict."""
        if canonical_name in flow:
            return True, flow[canonical_name]
        stripped = canonical_name.strip()
        if stripped in flow:
            return True, flow[stripped]
        for alias, target in _FEATURE_ALIASES.items():
            if target == canonical_name and alias in flow:
                return True, flow[alias]
        return False, None

    def _dict_to_array(self, flows: List[Dict[str, Any]]) -> np.ndarray:
        """
        Validate and convert flow dictionaries into an ordered float32 array.
        Raises ValueError on missing required features, invalid types, or non-finite values.
        """
        if not flows:
            raise ValueError("Empty flow list provided")

        expected_cols = self._get_expected_feature_names()
        if not expected_cols:
            raise ValueError("Ordered feature schema is unavailable; cannot validate flow dictionary")

        rows: List[List[float]] = []
        for idx, flow in enumerate(flows):
            if not isinstance(flow, dict):
                raise ValueError(f"Flow at index {idx} must be a dict")

            missing: List[str] = []
            row_vals: List[float] = []
            for col in expected_cols:
                found, raw_val = self._resolve_flow_value(flow, col)
                if not found:
                    missing.append(col)
                    continue
                if isinstance(raw_val, bool):
                    raise ValueError(f"Feature '{col}' must be numeric, got bool")
                try:
                    val = float(raw_val)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Feature '{col}' has invalid non-numeric value: {raw_val!r}") from exc
                if not math.isfinite(val):
                    raise ValueError(f"Feature '{col}' must be finite, got {val!r}")
                row_vals.append(val)

            if missing:
                preview = ', '.join(missing[:5])
                suffix = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
                raise ValueError(f"Missing required features ({len(missing)}): {preview}{suffix}")

            rows.append(row_vals)

        return np.asarray(rows, dtype=np.float32)

    def _transform_features(self, X: np.ndarray) -> np.ndarray:
        """Apply fitted preprocessor without refitting."""
        if self.preprocessor is None:
            return X.astype(np.float32)

        if isinstance(self.preprocessor, dict):
            imputer = self.preprocessor.get('imputer')
            scaler = self.preprocessor.get('scaler')
            arr = X
            if imputer is not None:
                arr = imputer.transform(arr)
            if scaler is not None:
                arr = scaler.transform(arr)
            return np.asarray(arr, dtype=np.float32)

        if hasattr(self.preprocessor, 'transform'):
            if isinstance(X, np.ndarray) and self._get_expected_feature_names():
                cols = self._get_expected_feature_names()
                if cols and X.shape[1] == len(cols):
                    df = pd.DataFrame(X, columns=cols)
                    return np.asarray(self.preprocessor.transform(df), dtype=np.float32)
            return np.asarray(self.preprocessor.transform(X), dtype=np.float32)

        raise RuntimeError("Loaded preprocessor does not expose a transform interface")

    def _prepare_input(
        self,
        features: Union[np.ndarray, Dict[str, Any], List[Dict[str, Any]]],
    ) -> Tuple[np.ndarray, Optional[List[Dict[str, Any]]]]:
        """Validate and preprocess input features for detection."""
        metadata = None

        if isinstance(features, dict):
            metadata = [self._extract_metadata(features)]
            X_raw = self._dict_to_array([features])
        elif isinstance(features, list):
            if not features or not isinstance(features[0], dict):
                raise ValueError("List input must be a non-empty list of flow dicts")
            metadata = [self._extract_metadata(f) for f in features]
            X_raw = self._dict_to_array(features)
        elif isinstance(features, np.ndarray):
            X_raw = features if features.ndim == 2 else features.reshape(1, -1)
            if not np.all(np.isfinite(X_raw)):
                raise ValueError("Input feature array contains NaN or Inf values")
        else:
            raise ValueError(f"Unsupported input type: {type(features)}")

        X_scaled = self._transform_features(X_raw)
        return X_scaled, metadata

    def detect(
        self,
        features: Union[np.ndarray, Dict[str, Any], List[Dict[str, Any]]],
        metadata: Optional[Dict[str, Any]] = None,
        explain: Optional[bool] = None,
    ) -> Union[DetectionResult, List[DetectionResult]]:
        """Perform ML-based intrusion detection on input features."""
        if not self.has_models():
            raise RuntimeError("Detection models are not loaded")

        X, flow_metadata = self._prepare_input(features)
        if len(X) == 1:
            meta = flow_metadata[0] if flow_metadata else metadata
            return self._detect_single(X[0], meta, explain=explain)
        return self._detect_batch(X, flow_metadata or [metadata] * len(X), explain=explain)

    def _build_shap_explanation(
        self,
        x: np.ndarray,
        class_idx: Optional[int],
        explain: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Compute SHAP feature contribution explanation safely without failing detection."""
        should_explain = self.enable_explanation if explain is None else bool(explain)
        if not should_explain:
            return {'available': False, 'reason': 'Disabled by deployment profile or request'}

        explainer = self.explainer
        if explainer is None and self.model_manager is not None and hasattr(self.model_manager, 'get_shap_explainer'):
            explainer = self.model_manager.get_shap_explainer(allow_on_demand=(explain is True))
            if explainer is not None:
                self.explainer = explainer

        if explainer is None:
            return {'available': False, 'reason': 'SHAP explainer not initialized'}

        try:
            raw_exp = explainer.explain_single(x, class_idx=class_idx)
            return {
                'available': True,
                'note': 'Statistical feature contributions to model output (not causal root-cause proof).',
                'class_idx': raw_exp.get('class_idx', class_idx),
                'base_value': raw_exp.get('base_value'),
                'prediction_contribution': raw_exp.get('prediction_contribution'),
                'top_positive_contributors': raw_exp.get('top_positive_contributors', [])[:5],
                'top_negative_contributors': raw_exp.get('top_negative_contributors', [])[:5],
            }
        except Exception as exc:
            logger.warning(f"SHAP explanation failed: {exc}")
            return {'available': False, 'reason': str(exc)}

    def _detect_single(
        self,
        x: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None,
        explain: Optional[bool] = None,
    ) -> DetectionResult:
        """Detect on a single preprocessed sample."""
        if not self.has_models():
            raise RuntimeError("Detection models are not loaded")

        x = x.reshape(1, -1)
        class_names = self._get_class_names()
        benign_idx = class_names.index('BENIGN') if class_names and 'BENIGN' in class_names else 0

        is_attack = False
        confidence = 0.0
        attack_type = 'BENIGN'
        model_used = 'ensemble'
        predicted_class_idx: Optional[int] = None

        structured_prediction: Dict[str, Any] = {}
        structured_anomaly: Dict[str, Any] = {}

        if self.ensemble_model is not None and hasattr(self.ensemble_model, 'predict_details'):
            details = self.ensemble_model.predict_details(x)
            is_attack = bool(details['is_attack'][0])
            confidence = float(details['attack_probability'][0])
            model_used = f"ensemble:{getattr(self.ensemble_model, 'strategy', 'hybrid_ids')}"
            structured_prediction['binary'] = 'ATTACK' if is_attack else 'BENIGN'
            structured_prediction['binary_probability'] = confidence
            structured_prediction['ensemble_prediction'] = 'ATTACK' if is_attack else 'BENIGN'

            if 'predicted_class' in details:
                predicted_class_idx = int(details['predicted_class'][0])
                if 'predicted_label' in details:
                    attack_type = str(details['predicted_label'][0])
                elif class_names and 0 <= predicted_class_idx < len(class_names):
                    attack_type = class_names[predicted_class_idx]
                else:
                    attack_type = f"Class_{predicted_class_idx}" if is_attack else 'BENIGN'
            else:
                attack_type = 'ATTACK' if is_attack else 'BENIGN'

            structured_prediction['multiclass_prediction'] = attack_type

            if 'autoencoder_reconstruction_error' in details:
                structured_anomaly = {
                    'reconstruction_error': float(details['autoencoder_reconstruction_error'][0]),
                    'anomaly_score': float(details['autoencoder_anomaly_score'][0]),
                    'is_anomaly': bool(details['autoencoder_is_anomaly'][0]),
                    'note': 'Heuristic anomaly score derived from reconstruction error (not a calibrated probability).',
                }
        elif self.ensemble_model is not None:
            proba = np.asarray(self.ensemble_model.predict_proba(x)[0])
            pred = int(self.ensemble_model.predict(x)[0])
            is_attack = bool(pred == 1 or (proba.ndim > 0 and proba[-1] >= self.detection_threshold))
            confidence = float(proba[1]) if proba.ndim > 0 and len(proba) > 1 else float(proba.ravel()[0])
            attack_type = 'ATTACK' if is_attack else 'BENIGN'
            structured_prediction = {
                'binary': attack_type,
                'binary_probability': confidence,
                'ensemble_prediction': attack_type,
            }
        elif self.xgboost_model is not None:
            proba = np.asarray(self.xgboost_model.predict_proba(x)[0])
            pred = int(self.xgboost_model.predict(x)[0])
            model_used = 'xgboost'
            predicted_class_idx = pred
            if proba.ndim > 0 and len(proba) > 2:
                is_attack = bool(pred != benign_idx)
                confidence = float(1.0 - proba[benign_idx]) if is_attack else float(proba[benign_idx])
                if class_names and 0 <= pred < len(class_names):
                    attack_type = class_names[pred]
                else:
                    attack_type = f"Class_{pred}" if is_attack else 'BENIGN'
            else:
                is_attack = bool(pred == 1)
                confidence = float(proba[1]) if len(proba) > 1 else float(proba[0])
                attack_type = 'ATTACK' if is_attack else 'BENIGN'
            structured_prediction = {
                'binary': 'ATTACK' if is_attack else 'BENIGN',
                'binary_probability': float(1.0 - proba[benign_idx]) if len(proba) > 2 else float(proba[-1]),
                'multiclass_prediction': attack_type,
            }
        elif self.autoencoder_model is not None:
            model_used = 'autoencoder'
            if hasattr(self.autoencoder_model, 'predict_anomaly_details'):
                ae_det = self.autoencoder_model.predict_anomaly_details(x)
                is_attack = bool(ae_det['is_anomaly'][0])
                confidence = float(ae_det['anomaly_score'][0])
                structured_anomaly = {
                    'reconstruction_error': float(ae_det['reconstruction_error'][0]),
                    'anomaly_score': confidence,
                    'is_anomaly': is_attack,
                    'note': 'Heuristic anomaly score derived from reconstruction error (not a calibrated probability).',
                }
            else:
                score = float(np.asarray(self.autoencoder_model.predict_proba(x)).ravel()[0])
                pred = int(self.autoencoder_model.predict(x)[0])
                is_attack = bool(pred == 1)
                confidence = score
            attack_type = 'Anomalous Traffic' if is_attack else 'BENIGN'
            structured_prediction = {'binary': 'ATTACK' if is_attack else 'BENIGN'}

        # Populate multiclass probabilities if multiclass XGBoost is available
        if self.xgboost_model is not None:
            mc_proba = np.asarray(self.xgboost_model.predict_proba(x)[0], dtype=float)
            if class_names and len(class_names) == len(mc_proba):
                structured_prediction['multiclass_probabilities'] = {
                    cname: float(p) for cname, p in zip(class_names, mc_proba)
                }
                if predicted_class_idx is None:
                    predicted_class_idx = int(np.argmax(mc_proba))

        severity = self._get_severity(attack_type, confidence)
        shap_explanation = self._build_shap_explanation(x, predicted_class_idx, explain=explain)

        self._update_stats(is_attack, attack_type, severity)

        return DetectionResult(
            is_attack=is_attack,
            attack_type=attack_type,
            confidence=confidence,
            severity=severity,
            model_used=model_used,
            source_ip=metadata.get('source_ip') if metadata else None,
            destination_ip=metadata.get('destination_ip') if metadata else None,
            source_port=metadata.get('source_port') if metadata else None,
            destination_port=metadata.get('destination_port') if metadata else None,
            protocol=metadata.get('protocol') if metadata else None,
            shap_explanation=shap_explanation,
            metadata={
                'prediction': structured_prediction,
                'anomaly': structured_anomaly,
                'model_status': 'ready' if self.is_ready() else 'degraded',
            },
        )

    def _detect_batch(
        self,
        X: np.ndarray,
        metadata: List[Dict[str, Any]],
        explain: Optional[bool] = None,
    ) -> List[DetectionResult]:
        """Detect on a batch of samples."""
        results = []
        for i, x in enumerate(X):
            meta = metadata[i] if i < len(metadata) else None
            results.append(self._detect_single(x, meta, explain=explain))
        return results

    def _get_severity(self, attack_type: str, confidence: float) -> ThreatSeverity:
        """Determine severity based on attack type and confidence."""
        base_severity = self.SEVERITY_MAP.get(attack_type, ThreatSeverity.MEDIUM)
        if base_severity == ThreatSeverity.INFO:
            return ThreatSeverity.INFO
        if confidence > 0.9:
            return base_severity
        if confidence > 0.7:
            return ThreatSeverity(max(base_severity.value - 1, 1))
        return ThreatSeverity(max(base_severity.value - 2, 1))

    def _update_stats(self, is_attack: bool, attack_type: str, severity: ThreatSeverity) -> None:
        """Update detection statistics (thread-safe)."""
        with self._stats_lock:
            self.stats['total_detections'] += 1
            if is_attack:
                self.stats['attacks_detected'] += 1
                self.stats['by_attack_type'][attack_type] = self.stats['by_attack_type'].get(attack_type, 0) + 1
            else:
                self.stats['normal_traffic'] += 1
            self.stats['by_severity'][severity.name] += 1

    def get_stats(self) -> Dict[str, Any]:
        """Get a thread-safe snapshot of detection statistics."""
        with self._stats_lock:
            snapshot = copy.deepcopy(self.stats)
        snapshot['detection_rate'] = snapshot['attacks_detected'] / max(snapshot['total_detections'], 1)
        return snapshot

    def analyze_flow(self, flow: Dict[str, Any], explain: Optional[bool] = None) -> Dict[str, Any]:
        """
        Analyze a single network flow for intrusion detection using real ML models.
        Raises RuntimeError if no ML models are loaded (never fabricates predictions).
        """
        if not self.has_models():
            raise RuntimeError("Detection models are not loaded")

        result = self.detect(flow, explain=explain)
        if isinstance(result, list):
            result = result[0]

        severity_str = result.severity.name.lower() if hasattr(result.severity, 'name') else str(result.severity).lower()
        return {
            'is_threat': result.is_attack,
            'attack_type': result.attack_type,
            'severity': severity_str,
            'confidence': result.confidence,
            'description': (
                f"Detected {result.attack_type} ({result.confidence:.1%} confidence)"
                if result.is_attack
                else f"Benign traffic ({result.confidence:.1%} attack score)"
            ),
            'model_used': result.model_used,
            'source_ip': flow.get('Source IP', flow.get('src_ip')),
            'destination_ip': flow.get('Destination IP', flow.get('dst_ip')),
            'prediction': result.metadata.get('prediction', {}),
            'anomaly': result.metadata.get('anomaly', {}),
            'explanation': result.shap_explanation,
            'model_status': result.metadata.get('model_status', 'ready'),
        }

    def _build_batch_shap_explanations(
        self,
        X_scaled: np.ndarray,
        class_indices: List[Optional[int]],
        explain: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Compute batched SHAP explanations in a single TreeExplainer call."""
        n_rows = len(X_scaled)
        should_explain = self.enable_explanation if explain is None else bool(explain)
        if not should_explain:
            return [
                {'available': False, 'reason': 'Disabled by deployment profile or request'}
                for _ in range(n_rows)
            ]

        explainer = self.explainer
        if explainer is None and self.model_manager is not None and hasattr(self.model_manager, 'get_shap_explainer'):
            explainer = self.model_manager.get_shap_explainer(allow_on_demand=(explain is True))
            if explainer is not None:
                self.explainer = explainer

        if explainer is None:
            return [{'available': False, 'reason': 'SHAP explainer not initialized'} for _ in range(n_rows)]

        try:
            shap_input = X_scaled
            if getattr(explainer, 'model_type', None) == 'deep':
                import torch
                shap_input = torch.FloatTensor(X_scaled)

            lock = getattr(explainer, '_lock', None)
            if lock is not None:
                with lock:
                    raw_sv = explainer.explainer.shap_values(shap_input)
                    raw_ev = explainer.explainer.expected_value
            else:
                raw_sv = explainer.explainer.shap_values(shap_input)
                raw_ev = explainer.explainer.expected_value

            feature_names = list(explainer.feature_names)
            explanations: List[Dict[str, Any]] = []

            for i in range(n_rows):
                c_idx = class_indices[i]
                if isinstance(raw_sv, list):
                    resolved_idx = c_idx if (c_idx is not None and 0 <= c_idx < len(raw_sv)) else (1 if len(raw_sv) == 2 else 0)
                    sv_row = np.asarray(raw_sv[resolved_idx][i], dtype=float)
                    base_val = float(raw_ev[resolved_idx]) if isinstance(raw_ev, (list, np.ndarray)) else float(raw_ev)
                else:
                    sv_arr = np.asarray(raw_sv)
                    if sv_arr.ndim == 3:
                        n_classes = sv_arr.shape[2]
                        resolved_idx = c_idx if (c_idx is not None and 0 <= c_idx < n_classes) else (1 if n_classes == 2 else 0)
                        sv_row = np.asarray(sv_arr[i, :, resolved_idx], dtype=float)
                        if isinstance(raw_ev, (list, np.ndarray)) and len(raw_ev) > resolved_idx:
                            base_val = float(raw_ev[resolved_idx])
                        else:
                            base_val = float(np.asarray(raw_ev).ravel()[0])
                    else:
                        resolved_idx = c_idx
                        sv_row = np.asarray(sv_arr[i], dtype=float)
                        base_val = float(np.asarray(raw_ev).ravel()[0]) if isinstance(raw_ev, (list, np.ndarray)) else float(raw_ev)

                pairs = list(zip(feature_names, sv_row.tolist()))
                pairs.sort(key=lambda item: abs(item[1]), reverse=True)
                top_pos = [(f, float(v)) for f, v in pairs if v > 0][:5]
                top_neg = [(f, float(v)) for f, v in pairs if v < 0][:5]

                explanations.append({
                    'available': True,
                    'note': 'Statistical feature contributions to model output (not causal root-cause proof).',
                    'class_idx': resolved_idx,
                    'base_value': base_val,
                    'prediction_contribution': float(np.sum(sv_row)),
                    'top_positive_contributors': top_pos,
                    'top_negative_contributors': top_neg,
                })
            return explanations
        except Exception as exc:
            logger.warning(f"Batched SHAP explanation failed: {exc}")
            return [{'available': False, 'reason': str(exc)} for _ in range(n_rows)]

    def analyze_batch(self, flows: List[Dict[str, Any]], explain: Optional[bool] = None) -> List[Dict[str, Any]]:
        """
        Analyze multiple flows in a vectorized batch (single preprocessing pass,
        single model inference pass, and single batched SHAP call).
        """
        if not flows:
            return []
        if not self.has_models():
            raise RuntimeError("Detection models are not loaded")

        X_raw = self._dict_to_array(flows)
        X_scaled = self._transform_features(X_raw)
        n_rows = len(X_scaled)

        class_names = self._get_class_names()
        benign_idx = class_names.index('BENIGN') if class_names and 'BENIGN' in class_names else 0
        model_status = 'ready' if self.is_ready() else 'degraded'

        details = None
        ens_probas = None
        ens_preds = None
        xgb_probas = None
        xgb_preds = None
        ae_det = None
        ae_probas = None
        ae_preds = None

        if self.ensemble_model is not None and hasattr(self.ensemble_model, 'predict_details'):
            details = self.ensemble_model.predict_details(X_scaled)
        elif self.ensemble_model is not None:
            ens_probas = np.asarray(self.ensemble_model.predict_proba(X_scaled))
            ens_preds = np.asarray(self.ensemble_model.predict(X_scaled))
        elif self.xgboost_model is not None:
            xgb_probas = np.asarray(self.xgboost_model.predict_proba(X_scaled))
            xgb_preds = np.asarray(self.xgboost_model.predict(X_scaled))
        elif self.autoencoder_model is not None:
            if hasattr(self.autoencoder_model, 'predict_anomaly_details'):
                ae_det = self.autoencoder_model.predict_anomaly_details(X_scaled)
            else:
                ae_probas = np.asarray(self.autoencoder_model.predict_proba(X_scaled)).ravel()
                ae_preds = np.asarray(self.autoencoder_model.predict(X_scaled)).ravel()

        mc_probas = (
            np.asarray(self.xgboost_model.predict_proba(X_scaled), dtype=float)
            if self.xgboost_model is not None
            else None
        )

        row_records: List[Dict[str, Any]] = []
        pred_class_indices: List[Optional[int]] = []

        for i in range(n_rows):
            is_attack = False
            confidence = 0.0
            attack_type = 'BENIGN'
            model_used = 'ensemble'
            predicted_class_idx: Optional[int] = None
            structured_prediction: Dict[str, Any] = {}
            structured_anomaly: Dict[str, Any] = {}

            if details is not None:
                is_attack = bool(details['is_attack'][i])
                confidence = float(details['attack_probability'][i])
                model_used = f"ensemble:{getattr(self.ensemble_model, 'strategy', 'hybrid_ids')}"
                structured_prediction['binary'] = 'ATTACK' if is_attack else 'BENIGN'
                structured_prediction['binary_probability'] = confidence
                structured_prediction['ensemble_prediction'] = 'ATTACK' if is_attack else 'BENIGN'

                if 'predicted_class' in details:
                    predicted_class_idx = int(details['predicted_class'][i])
                    if 'predicted_label' in details:
                        attack_type = str(details['predicted_label'][i])
                    elif class_names and 0 <= predicted_class_idx < len(class_names):
                        attack_type = class_names[predicted_class_idx]
                    else:
                        attack_type = f"Class_{predicted_class_idx}" if is_attack else 'BENIGN'
                else:
                    attack_type = 'ATTACK' if is_attack else 'BENIGN'

                structured_prediction['multiclass_prediction'] = attack_type

                if 'autoencoder_reconstruction_error' in details:
                    structured_anomaly = {
                        'reconstruction_error': float(details['autoencoder_reconstruction_error'][i]),
                        'anomaly_score': float(details['autoencoder_anomaly_score'][i]),
                        'is_anomaly': bool(details['autoencoder_is_anomaly'][i]),
                        'note': 'Heuristic anomaly score derived from reconstruction error (not a calibrated probability).',
                    }
            elif ens_probas is not None:
                proba = np.asarray(ens_probas[i])
                pred = int(ens_preds[i])
                is_attack = bool(pred == 1 or (proba.ndim > 0 and proba[-1] >= self.detection_threshold))
                confidence = float(proba[1]) if proba.ndim > 0 and len(proba) > 1 else float(proba.ravel()[0])
                attack_type = 'ATTACK' if is_attack else 'BENIGN'
                structured_prediction = {
                    'binary': attack_type,
                    'binary_probability': confidence,
                    'ensemble_prediction': attack_type,
                }
            elif xgb_probas is not None:
                proba = np.asarray(xgb_probas[i])
                pred = int(xgb_preds[i])
                model_used = 'xgboost'
                predicted_class_idx = pred
                if proba.ndim > 0 and len(proba) > 2:
                    is_attack = bool(pred != benign_idx)
                    confidence = float(1.0 - proba[benign_idx]) if is_attack else float(proba[benign_idx])
                    if class_names and 0 <= pred < len(class_names):
                        attack_type = class_names[pred]
                    else:
                        attack_type = f"Class_{pred}" if is_attack else 'BENIGN'
                else:
                    is_attack = bool(pred == 1)
                    confidence = float(proba[1]) if len(proba) > 1 else float(proba[0])
                    attack_type = 'ATTACK' if is_attack else 'BENIGN'
                structured_prediction = {
                    'binary': 'ATTACK' if is_attack else 'BENIGN',
                    'binary_probability': float(1.0 - proba[benign_idx]) if len(proba) > 2 else float(proba[-1]),
                    'multiclass_prediction': attack_type,
                }
            elif self.autoencoder_model is not None:
                model_used = 'autoencoder'
                if ae_det is not None:
                    is_attack = bool(ae_det['is_anomaly'][i])
                    confidence = float(ae_det['anomaly_score'][i])
                    structured_anomaly = {
                        'reconstruction_error': float(ae_det['reconstruction_error'][i]),
                        'anomaly_score': confidence,
                        'is_anomaly': is_attack,
                        'note': 'Heuristic anomaly score derived from reconstruction error (not a calibrated probability).',
                    }
                else:
                    is_attack = bool(int(ae_preds[i]) == 1)
                    confidence = float(ae_probas[i])
                attack_type = 'Anomalous Traffic' if is_attack else 'BENIGN'
                structured_prediction = {'binary': 'ATTACK' if is_attack else 'BENIGN'}

            if mc_probas is not None:
                mc_row = mc_probas[i]
                if class_names and len(class_names) == len(mc_row):
                    structured_prediction['multiclass_probabilities'] = {
                        cname: float(p) for cname, p in zip(class_names, mc_row)
                    }
                    if predicted_class_idx is None:
                        predicted_class_idx = int(np.argmax(mc_row))

            severity = self._get_severity(attack_type, confidence)
            pred_class_indices.append(predicted_class_idx)
            row_records.append({
                'is_attack': is_attack,
                'attack_type': attack_type,
                'severity': severity,
                'confidence': confidence,
                'model_used': model_used,
                'structured_prediction': structured_prediction,
                'structured_anomaly': structured_anomaly,
            })

        explanations = self._build_batch_shap_explanations(X_scaled, pred_class_indices, explain=explain)

        results: List[Dict[str, Any]] = []
        for i, flow in enumerate(flows):
            rec = row_records[i]
            self._update_stats(rec['is_attack'], rec['attack_type'], rec['severity'])
            sev_str = rec['severity'].name.lower() if hasattr(rec['severity'], 'name') else str(rec['severity']).lower()
            results.append({
                'is_threat': rec['is_attack'],
                'attack_type': rec['attack_type'],
                'severity': sev_str,
                'confidence': rec['confidence'],
                'description': (
                    f"Detected {rec['attack_type']} ({rec['confidence']:.1%} confidence)"
                    if rec['is_attack']
                    else f"Benign traffic ({rec['confidence']:.1%} attack score)"
                ),
                'model_used': rec['model_used'],
                'source_ip': flow.get('Source IP', flow.get('src_ip')),
                'destination_ip': flow.get('Destination IP', flow.get('dst_ip')),
                'prediction': rec['structured_prediction'],
                'anomaly': rec['structured_anomaly'],
                'explanation': explanations[i],
                'model_status': model_status,
            })

        return results

    def reset_stats(self) -> None:
        """Reset detection statistics (thread-safe)."""
        with self._stats_lock:
            self.stats = {
                'total_detections': 0,
                'attacks_detected': 0,
                'normal_traffic': 0,
                'by_attack_type': {},
                'by_severity': {s.name: 0 for s in ThreatSeverity},
            }

    # ===== Async Processing =====

    def start_async_detection(self) -> None:
        """Start asynchronous detection processing."""
        if self._running:
            return
        self._running = True
        self._worker_thread = threading.Thread(target=self._detection_worker, daemon=True)
        self._worker_thread.start()
        logger.info("Started async detection worker")

    def stop_async_detection(self) -> None:
        """Stop asynchronous detection processing."""
        self._running = False
        if self._worker_thread:
            self._worker_thread.join(timeout=5)
        logger.info("Stopped async detection worker")

    def _detection_worker(self) -> None:
        """Worker thread for async detection."""
        while self._running:
            try:
                batch = []
                while len(batch) < self.batch_size:
                    try:
                        item = self.detection_queue.get(timeout=0.1)
                        batch.append(item)
                    except queue.Empty:
                        break

                if batch:
                    features = [item['features'] for item in batch]
                    callbacks = [item.get('callback') for item in batch]
                    results = self.detect(features)
                    for result, callback in zip(results, callbacks):
                        if callback:
                            callback(result)
            except Exception as e:
                logger.error(f"Detection worker error: {e}")

    def queue_detection(
        self,
        features: Union[np.ndarray, Dict[str, Any]],
        callback: Optional[Any] = None,
    ) -> None:
        """Queue features for async detection."""
        self.detection_queue.put({'features': features, 'callback': callback})


def create_detection_engine(
    model_dir: str = 'models',
    config: Optional[Dict[str, Any]] = None,
) -> DetectionEngine:
    """
    Factory function to create and configure DetectionEngine from a model directory.
    """
    engine = DetectionEngine(config=config)

    preprocessor_path = os.path.join(model_dir, 'preprocessor.pkl')
    xgboost_path = os.path.join(model_dir, 'xgboost_model.pkl')
    xgboost_binary_path = os.path.join(model_dir, 'xgboost_binary_model.pkl')
    autoencoder_path = os.path.join(model_dir, 'autoencoder_model.pt')
    lstm_path = os.path.join(model_dir, 'lstm_model.pt')
    ensemble_path = os.path.join(model_dir, 'ensemble_config.json')

    if os.path.exists(preprocessor_path):
        engine.load_models(
            preprocessor_path=preprocessor_path,
            xgboost_path=xgboost_path if os.path.exists(xgboost_path) else None,
            xgboost_binary_path=xgboost_binary_path if os.path.exists(xgboost_binary_path) else None,
            autoencoder_path=autoencoder_path if os.path.exists(autoencoder_path) else None,
            lstm_path=lstm_path if os.path.exists(lstm_path) else None,
            ensemble_path=ensemble_path if os.path.exists(ensemble_path) else None,
        )
    else:
        logger.warning(f"Preprocessor not found at {preprocessor_path}. Engine initialized without models.")

    return engine
