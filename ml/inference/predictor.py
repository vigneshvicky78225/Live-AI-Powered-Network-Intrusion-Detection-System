"""
Model Predictor
===============
Real-time prediction interface for ML models.
Connects to ModelManager for shared model/preprocessor loading and inference.
Never falls back to simulated or demo predictions.
"""

from datetime import datetime
import json
import logging
import os
from typing import Any, Dict, List, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)


class ModelPredictor:
    """
    Real-time model predictor for network intrusion detection.
    Uses ModelManager (or a provided ModelManager instance) without demo fallbacks.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        config: Optional[Dict] = None,
        model_manager: Optional[Any] = None,
    ):
        self.model_path = model_path or os.getenv("MODEL_PATH", "models")
        self.config = config or {}
        self.model_manager = model_manager

        # Model & preprocessor references populated from ModelManager
        self.preprocessor = None
        self.ensemble = None
        self.autoencoder = None
        self.lstm = None
        self.xgboost = None
        self.xgboost_binary = None

        self.threshold = float(self.config.get("threshold", 0.5))
        self.batch_size = int(self.config.get("batch_size", 32))

        self.feature_names: List[str] = []
        self.num_features = 0

        self.predictions_count = 0
        self.last_prediction_time: Optional[datetime] = None

        self.metadata: Dict[str, Any] = {
            "initialized_at": datetime.now().isoformat(),
            "version": "2.0.0",
            "status": "unavailable",
        }

        self._load_models()

    def _load_models(self) -> bool:
        """Bind to ModelManager and populate model/preprocessor references."""
        try:
            if self.model_manager is None:
                from ml.inference.model_manager import ModelManager

                mm = ModelManager.get_instance(model_dir=self.model_path)
                if os.path.abspath(str(getattr(mm, "model_dir", self.model_path))) != os.path.abspath(self.model_path):
                    mm = ModelManager(model_dir=self.model_path)
                if not mm.is_ready():
                    mm.initialize()
                self.model_manager = mm

            mm = self.model_manager
            self.preprocessor = getattr(mm, "preprocessor", None)
            self.ensemble = getattr(mm, "ensemble_model", None) or getattr(mm, "ensemble", None)
            self.autoencoder = getattr(mm, "autoencoder_model", None) or getattr(mm, "autoencoder", None)
            self.lstm = getattr(mm, "lstm_model", None) or getattr(mm, "lstm", None)
            self.xgboost = (
                getattr(mm, "xgboost_model", None)
                or getattr(mm, "xgboost", None)
                or getattr(mm, "xgboost_multiclass", None)
            )
            self.xgboost_binary = getattr(mm, "xgboost_binary_model", None) or getattr(mm, "xgboost_binary", None)

            feature_config = getattr(mm, "feature_config", None) or {}
            self.feature_names = list(
                feature_config.get("selected_features")
                or (getattr(self.preprocessor, "feature_columns", None) or [])
            )
            self.num_features = len(self.feature_names)

            if self.is_loaded():
                self.metadata["status"] = "loaded"
                logger.info("ModelPredictor connected to ModelManager (%d features)", self.num_features)
                return True

            self.metadata["status"] = "unavailable"
            logger.warning("ModelPredictor initialized but models/preprocessor are unavailable")
            return False

        except Exception as e:
            self.metadata["status"] = "unavailable"
            self.metadata["error"] = str(e)
            logger.error("Error connecting ModelPredictor to ModelManager: %s", e)
            return False

    def is_loaded(self) -> bool:
        """Return True iff preprocessor and at least one primary detector are loaded."""
        if self.model_manager is not None and hasattr(self.model_manager, "is_ready"):
            if self.model_manager.is_ready():
                return True
        has_detector = any(m is not None for m in (self.ensemble, self.xgboost_binary, self.xgboost))
        return self.preprocessor is not None and has_detector

    def _prepare_array(
        self, features: Union[np.ndarray, List[float], Dict[str, float]]
    ) -> np.ndarray:
        """Convert dict/list/ndarray into a 2D float array and apply fitted preprocessor."""
        if isinstance(features, dict):
            if not self.feature_names:
                raise ValueError("Feature names not configured; cannot map dict input")
            arr = np.array([[float(features.get(f, 0.0)) for f in self.feature_names]], dtype=float)
        else:
            arr = np.asarray(features, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)

        if not np.all(np.isfinite(arr)):
            raise ValueError("Input features contain NaN or Inf values")

        if self.preprocessor is not None:
            return self.preprocessor.transform(arr)
        return arr

    def predict(
        self, features: Union[np.ndarray, List[float], Dict[str, float]]
    ) -> Dict[str, Any]:
        """Make a single prediction using loaded ML models. Never fabricates results."""
        if not self.is_loaded():
            return {
                "error": "Models unavailable",
                "model_status": "unavailable",
                "timestamp": datetime.now().isoformat(),
            }

        try:
            X_scaled = self._prepare_array(features)

            if self.ensemble is not None and hasattr(self.ensemble, "predict_details"):
                details = self.ensemble.predict_details(X_scaled)
                probability = float(details["attack_probability"][0])
                is_attack = bool(details["is_attack"][0])
                predicted_label = str(details["predicted_label"][0])
                label = "malicious" if is_attack else "benign"
            elif self.ensemble is not None:
                proba = self.ensemble.predict_proba(X_scaled)
                probability = float(proba[0, 1] if proba.ndim == 2 else proba[0])
                label = "malicious" if probability >= self.threshold else "benign"
                predicted_label = label.upper()
            elif self.xgboost_binary is not None:
                proba = self.xgboost_binary.predict_proba(X_scaled)
                probability = float(proba[0, 1])
                label = "malicious" if probability >= self.threshold else "benign"
                predicted_label = "ATTACK" if label == "malicious" else "BENIGN"
            else:
                proba = self.xgboost.predict_proba(X_scaled)
                class_names = getattr(self.xgboost, "class_names", None) or []
                benign_idx = class_names.index("BENIGN") if "BENIGN" in class_names else 0
                probability = float(1.0 - proba[0, benign_idx])
                pred_idx = int(np.argmax(proba[0]))
                predicted_label = class_names[pred_idx] if pred_idx < len(class_names) else str(pred_idx)
                label = "malicious" if probability >= self.threshold else "benign"

            self.predictions_count += 1
            self.last_prediction_time = datetime.now()

            return {
                "probability": probability,
                "label": label,
                "predicted_class": predicted_label,
                "threshold": self.threshold,
                "confidence": float(abs(probability - 0.5) * 2.0),
                "timestamp": datetime.now().isoformat(),
                "model_version": self.metadata.get("version", "2.0.0"),
                "model_status": "loaded",
            }
        except Exception as e:
            logger.error("Prediction error: %s", e)
            return {
                "error": str(e),
                "model_status": self.metadata.get("status", "unknown"),
                "timestamp": datetime.now().isoformat(),
            }

    def predict_batch(
        self, features_batch: Union[np.ndarray, List[List[float]]]
    ) -> List[Dict[str, Any]]:
        """Make predictions on a batch of samples. Never fabricates results."""
        if not self.is_loaded():
            return [
                {
                    "error": "Models unavailable",
                    "model_status": "unavailable",
                    "timestamp": datetime.now().isoformat(),
                }
            ]

        try:
            X_scaled = self._prepare_array(features_batch)
            results: List[Dict[str, Any]] = []

            if self.ensemble is not None and hasattr(self.ensemble, "predict_details"):
                details = self.ensemble.predict_details(X_scaled)
                for i in range(len(X_scaled)):
                    prob = float(details["attack_probability"][i])
                    is_atk = bool(details["is_attack"][i])
                    results.append({
                        "probability": prob,
                        "label": "malicious" if is_atk else "benign",
                        "predicted_class": str(details["predicted_label"][i]),
                        "confidence": float(abs(prob - 0.5) * 2.0),
                    })
            elif self.ensemble is not None:
                proba = self.ensemble.predict_proba(X_scaled)
                probs = proba[:, 1] if proba.ndim == 2 else proba
                for prob in probs:
                    p = float(prob)
                    results.append({
                        "probability": p,
                        "label": "malicious" if p >= self.threshold else "benign",
                        "confidence": float(abs(p - 0.5) * 2.0),
                    })
            elif self.xgboost_binary is not None:
                probs = self.xgboost_binary.predict_proba(X_scaled)[:, 1]
                for prob in probs:
                    p = float(prob)
                    results.append({
                        "probability": p,
                        "label": "malicious" if p >= self.threshold else "benign",
                        "confidence": float(abs(p - 0.5) * 2.0),
                    })
            else:
                proba = self.xgboost.predict_proba(X_scaled)
                class_names = getattr(self.xgboost, "class_names", None) or []
                benign_idx = class_names.index("BENIGN") if "BENIGN" in class_names else 0
                for row_p in proba:
                    p = float(1.0 - row_p[benign_idx])
                    results.append({
                        "probability": p,
                        "label": "malicious" if p >= self.threshold else "benign",
                        "confidence": float(abs(p - 0.5) * 2.0),
                    })

            self.predictions_count += len(X_scaled)
            self.last_prediction_time = datetime.now()
            return results
        except Exception as e:
            logger.error("Batch prediction error: %s", e)
            return [{"error": str(e)}]

    def get_feature_importance(self) -> Dict[str, float]:
        """Return real feature importance scores from loaded XGBoost model, or empty dict if unavailable."""
        model = self.xgboost or self.xgboost_binary
        if model is not None and getattr(model, "feature_importances_", None) is not None:
            importances = model.feature_importances_
            names = self.feature_names or getattr(model, "feature_names", None) or [
                f"feature_{i}" for i in range(len(importances))
            ]
            return {str(n): float(v) for n, v in zip(names, importances)}
        return {}

    def get_model_info(self) -> Dict[str, Any]:
        """Return model metadata and statistics."""
        return {
            "status": "loaded" if self.is_loaded() else "unavailable",
            "models_loaded": self.is_loaded(),
            "version": self.metadata.get("version", "2.0.0"),
            "initialized_at": self.metadata.get("initialized_at"),
            "predictions_count": self.predictions_count,
            "last_prediction": self.last_prediction_time.isoformat() if self.last_prediction_time else None,
            "threshold": self.threshold,
            "num_features": self.num_features,
            "feature_names": self.feature_names,
        }

    def update_threshold(self, threshold: float) -> None:
        """Update classification threshold."""
        if 0.0 <= threshold <= 1.0:
            self.threshold = float(threshold)
            logger.info("Updated threshold to %s", threshold)
        else:
            raise ValueError("Threshold must be between 0.0 and 1.0")

    def health_check(self) -> Dict[str, Any]:
        """Perform health check on the predictor without fabricating success when unloaded."""
        loaded = self.is_loaded()
        uptime = (
            datetime.now()
            - datetime.fromisoformat(self.metadata.get("initialized_at", datetime.now().isoformat()))
        ).total_seconds()

        status: Dict[str, Any] = {
            "healthy": loaded,
            "status": "loaded" if loaded else "unavailable",
            "models_loaded": loaded,
            "predictions_count": self.predictions_count,
            "uptime": uptime,
        }

        if not loaded:
            status["inference_test"] = "skipped: models unavailable"
            return status

        try:
            test_input = np.zeros((1, max(1, self.num_features)), dtype=float)
            res = self.predict(test_input)
            if "error" in res:
                status["healthy"] = False
                status["inference_test"] = f"failed: {res['error']}"
            else:
                status["inference_test"] = "passed"
        except Exception as e:
            status["healthy"] = False
            status["inference_test"] = f"failed: {e}"

        return status
