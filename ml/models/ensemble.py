"""
Ensemble Model for Network Intrusion Detection
Combines XGBoost (multiclass and binary), Autoencoder, and optional LSTM for robust detection.
"""

from datetime import datetime
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

_DEFAULT_MODEL_FILES = {
    'xgboost': 'xgboost_model.pkl',
    'xgboost_binary': 'xgboost_binary_model.pkl',
    'autoencoder': 'autoencoder_model.pt',
    'lstm': 'lstm_model.pt',
}


def _to_numpy(data: Any) -> np.ndarray:
    """Convert DataFrame/Series/array-like to a numpy ndarray."""
    if hasattr(data, 'to_numpy'):
        return data.to_numpy()
    return np.asarray(data)


class EnsembleDetector:
    """
    Ensemble detector combining multiple models for robust intrusion detection.
    Implements 'hybrid_ids', 'weighted_average', 'voting', and 'stacking' strategies.
    """

    def __init__(
        self,
        models: Optional[Dict[str, Any]] = None,
        weights: Optional[Dict[str, float]] = None,
        strategy: str = 'weighted_average',
        threshold: float = 0.5,
        model_dir: Optional[str] = None,
        hybrid_weights: Optional[Dict[str, float]] = None,
        benign_index: int = 0,
        class_names: Optional[List[str]] = None,
    ):
        """
        Initialize ensemble detector.

        Args:
            models: Dictionary of model instances {'name': model}
            weights: Model weights for ensemble {'name': weight}
            strategy: Ensemble strategy ('hybrid_ids', 'voting', 'weighted_average', 'stacking')
            threshold: Classification threshold for binary attack decision
            model_dir: Optional directory for saving/loading ensemble and component artifacts
            hybrid_weights: Component weights for 'hybrid_ids' strategy
            benign_index: Class index representing BENIGN traffic in multiclass predictions
            class_names: Optional list of class names indexed by class ID
        """
        self.models: Dict[str, Any] = dict(models) if models else {}
        self.weights: Dict[str, float] = dict(weights) if weights else {}
        self.strategy = strategy
        self.threshold = float(threshold)
        self.model_dir = model_dir
        self.benign_index = int(benign_index)
        self.class_names: Optional[List[str]] = list(class_names) if class_names else None

        self.hybrid_weights: Dict[str, float] = dict(hybrid_weights) if hybrid_weights else {
            'xgboost_binary': 0.50,
            'xgboost': 0.35,
            'autoencoder': 0.15,
        }

        if self.weights:
            self._normalize_weights()

        self.meta_learner = None
        self.model_performance: Dict[str, Dict] = {}
        self.model_files: Dict[str, str] = {}

        self.metadata: Dict[str, Any] = {
            'created_at': datetime.now().isoformat(),
            'version': '2.0.0',
            'model_type': 'ensemble_detector',
            'strategy': strategy,
        }

        logger.info(f"Initialized EnsembleDetector with strategy: {strategy}")

    @property
    def xgboost(self) -> Optional[Any]:
        return self.models.get('xgboost')

    @xgboost.setter
    def xgboost(self, model: Optional[Any]) -> None:
        if model is None:
            self.models.pop('xgboost', None)
        else:
            self.models['xgboost'] = model

    @property
    def xgboost_binary(self) -> Optional[Any]:
        return self.models.get('xgboost_binary')

    @xgboost_binary.setter
    def xgboost_binary(self, model: Optional[Any]) -> None:
        if model is None:
            self.models.pop('xgboost_binary', None)
        else:
            self.models['xgboost_binary'] = model

    @property
    def autoencoder(self) -> Optional[Any]:
        return self.models.get('autoencoder')

    @autoencoder.setter
    def autoencoder(self, model: Optional[Any]) -> None:
        if model is None:
            self.models.pop('autoencoder', None)
        else:
            self.models['autoencoder'] = model

    @property
    def lstm(self) -> Optional[Any]:
        return self.models.get('lstm')

    @lstm.setter
    def lstm(self, model: Optional[Any]) -> None:
        if model is None:
            self.models.pop('lstm', None)
        else:
            self.models['lstm'] = model

    def _normalize_weights(self) -> None:
        total = sum(self.weights.values())
        if total > 0:
            self.weights = {k: v / total for k, v in self.weights.items()}

    def _resolve_benign_index(self, model: Any = None) -> int:
        names = self.class_names or getattr(model, 'class_names', None)
        if names:
            for idx, name in enumerate(names):
                if str(name).strip().upper() == 'BENIGN':
                    return idx
        return self.benign_index

    def add_model(self, name: str, model: object, weight: float = 1.0) -> None:
        """
        Add a model to the ensemble.

        Args:
            name: Model name
            model: Model instance (must have predict and predict_proba methods)
            weight: Model weight
        """
        self.models[name] = model
        self.weights[name] = float(weight)
        self._normalize_weights()
        logger.info(f"Added model '{name}' with weight {weight}")

    def remove_model(self, name: str) -> None:
        """Remove a model from the ensemble."""
        if name in self.models:
            del self.models[name]
            self.weights.pop(name, None)
            if self.weights:
                self._normalize_weights()
            logger.info(f"Removed model '{name}'")

    def train(
        self,
        X_train: Any,
        y_train: Any,
        X_val: Optional[Any] = None,
        y_val: Optional[Any] = None,
        train_autoencoder: bool = True,
        xgb_params: Optional[Dict[str, Any]] = None,
        ae_epochs: int = 10,
        class_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Train ensemble component models on tabular flow features.

        Supports both binary labels and multiclass labels (e.g., 15 CICIDS2017 classes,
        where it trains multiclass XGBoost, binary XGBoost, and benign-only Autoencoder).
        """
        from ml.models.xgboost_classifier import XGBoostClassifier

        X_tr = _to_numpy(X_train).astype(np.float32)
        y_tr = _to_numpy(y_train).ravel()
        X_va = _to_numpy(X_val).astype(np.float32) if X_val is not None else None
        y_va = _to_numpy(y_val).ravel() if y_val is not None else None

        if class_names is not None:
            self.class_names = list(class_names)
            self.benign_index = self._resolve_benign_index()

        unique_classes = np.unique(y_tr)
        n_classes = len(unique_classes)
        xgb_cfg = dict(xgb_params) if xgb_params else {}
        xgb_cfg.setdefault('n_estimators', 50)
        xgb_cfg.setdefault('max_depth', 6)

        history: Dict[str, Any] = {}

        if n_classes > 2:
            mc_params = dict(xgb_cfg)
            mc_params['objective'] = 'multi:softprob'
            mc_params['eval_metric'] = 'mlogloss'
            xgb_mc = XGBoostClassifier(**mc_params)
            history['xgboost'] = xgb_mc.train(X_tr, y_tr, X_val=X_va, y_val=y_va, verbose=False)
            if self.class_names is not None:
                xgb_mc.class_names = list(self.class_names)
            self.add_model('xgboost', xgb_mc, weight=0.35)

            y_tr_bin = (y_tr != self.benign_index).astype(int)
            y_va_bin = (y_va != self.benign_index).astype(int) if y_va is not None else None
            bin_params = dict(xgb_cfg)
            bin_params['objective'] = 'binary:logistic'
            bin_params['eval_metric'] = 'logloss'
            xgb_bin = XGBoostClassifier(**bin_params)
            history['xgboost_binary'] = xgb_bin.train(
                X_tr, y_tr_bin, X_val=X_va, y_val=y_va_bin, verbose=False
            )
            self.add_model('xgboost_binary', xgb_bin, weight=0.50)
        else:
            bin_params = dict(xgb_cfg)
            bin_params['objective'] = 'binary:logistic'
            bin_params['eval_metric'] = 'logloss'
            xgb_model = XGBoostClassifier(**bin_params)
            history['xgboost'] = xgb_model.train(
                X_tr, y_tr.astype(int), X_val=X_va, y_val=y_va.astype(int) if y_va is not None else None,
                verbose=False,
            )
            self.add_model('xgboost', xgb_model, weight=0.70)
            y_tr_bin = (y_tr != self.benign_index).astype(int)
            y_va_bin = (y_va != self.benign_index).astype(int) if y_va is not None else None

        if train_autoencoder:
            benign_mask = y_tr == self.benign_index
            X_benign = X_tr[benign_mask]
            if len(X_benign) >= 4:
                try:
                    from ml.models.autoencoder import AnomalyAutoencoder

                    n_features = X_tr.shape[1]
                    ae = AnomalyAutoencoder(
                        input_dim=n_features,
                        encoding_dims=[max(n_features, 8), max(n_features // 2, 4)],
                    )
                    batch_size = min(64, max(2, len(X_benign) // 2))
                    if len(X_benign) % batch_size == 1 and batch_size > 2:
                        batch_size -= 1
                    history['autoencoder'] = ae.train(
                        X_benign, epochs=ae_epochs, batch_size=batch_size, verbose=False
                    )
                    self.add_model('autoencoder', ae, weight=0.15)
                except Exception as exc:
                    logger.warning(f"Skipping autoencoder training in ensemble: {exc}")

        if X_va is not None and y_va_bin is not None and len(np.unique(y_va_bin)) > 1:
            if self.strategy == 'hybrid_ids':
                self.tune_hybrid_ids(X_va, y_va_bin)

        self.metadata['trained_at'] = datetime.now().isoformat()
        self.metadata['n_classes'] = int(n_classes)
        return history

    def _extract_attack_probability(self, name: str, model: Any, X: np.ndarray, **kwargs) -> np.ndarray:
        """
        Extract a 1D attack probability/score in [0, 1] from any supported model.
        For multiclass models, uses 1 - P(BENIGN).
        For autoencoders, uses the heuristic anomaly score (not a calibrated probability).
        """
        model_kwargs = kwargs.get(name, {})
        if name == 'autoencoder' and hasattr(model, 'predict_anomaly_details'):
            details = model.predict_anomaly_details(X)
            return np.asarray(details['anomaly_score'], dtype=np.float64).ravel()

        proba = np.asarray(model.predict_proba(X, **model_kwargs), dtype=np.float64)
        if proba.ndim == 1:
            return np.clip(proba, 0.0, 1.0)
        if proba.shape[1] == 2:
            return np.clip(proba[:, 1], 0.0, 1.0)
        benign_idx = self._resolve_benign_index(model)
        benign_idx = benign_idx if 0 <= benign_idx < proba.shape[1] else 0
        return np.clip(1.0 - proba[:, benign_idx], 0.0, 1.0)

    def _hybrid_attack_score(self, X: np.ndarray, **kwargs) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Compute hybrid IDS attack score combining binary XGBoost, multiclass XGBoost,
        and autoencoder anomaly score using normalized weights.
        """
        X_arr = _to_numpy(X)
        component_scores: Dict[str, np.ndarray] = {}
        active_weights: Dict[str, float] = {}

        for name, model in self.models.items():
            try:
                score = self._extract_attack_probability(name, model, X_arr, **kwargs)
                component_scores[name] = score
                w = self.hybrid_weights.get(name, self.weights.get(name, 1.0))
                if w > 0:
                    active_weights[name] = float(w)
            except Exception as exc:
                logger.warning(f"Hybrid component '{name}' failed: {exc}")

        if not component_scores:
            raise ValueError("All model predictions failed in hybrid_ids")

        if not active_weights:
            active_weights = {name: 1.0 for name in component_scores}

        total_w = sum(active_weights.values())
        combined = np.zeros(len(X_arr), dtype=np.float64)
        for name, score in component_scores.items():
            w = active_weights.get(name, 0.0) / total_w
            combined += w * score

        return np.clip(combined, 0.0, 1.0), component_scores

    def tune_hybrid_ids(
        self,
        X_val: Any,
        y_val_binary: Any,
        metric: str = 'f1',
    ) -> Dict[str, Any]:
        """
        Tune hybrid_ids component weights and binary decision threshold on validation data.
        """
        from sklearn.metrics import balanced_accuracy_score, f1_score

        X_va = _to_numpy(X_val)
        y_va = _to_numpy(y_val_binary).ravel().astype(int)

        _, component_scores = self._hybrid_attack_score(X_va)
        names = [n for n in ('xgboost_binary', 'xgboost', 'autoencoder') if n in component_scores]
        if not names:
            names = list(component_scores.keys())

        def score_fn(y_true: np.ndarray, y_pred: np.ndarray) -> float:
            if metric == 'balanced_accuracy':
                return float(balanced_accuracy_score(y_true, y_pred))
            return float(f1_score(y_true, y_pred, zero_division=0))

        best_score = -1.0
        best_weights = dict(self.hybrid_weights)
        best_threshold = self.threshold

        # Generate simplex weight candidates over available components
        if len(names) == 1:
            weight_candidates = [{names[0]: 1.0}]
        elif len(names) == 2:
            weight_candidates = [
                {names[0]: round(w, 2), names[1]: round(1.0 - w, 2)}
                for w in np.linspace(0.1, 0.9, 9)
            ]
        else:
            weight_candidates = []
            for w0 in (0.4, 0.5, 0.6, 0.7):
                for w1 in (0.2, 0.3, 0.4, 0.5):
                    w2 = round(1.0 - w0 - w1, 2)
                    if 0.0 <= w2 <= 0.35:
                        weight_candidates.append({names[0]: w0, names[1]: w1, names[2]: w2})

        thresholds = np.linspace(0.25, 0.75, 21)
        for wc in weight_candidates:
            combined = np.zeros(len(X_va), dtype=np.float64)
            for n, w in wc.items():
                combined += w * component_scores[n]
            for thr in thresholds:
                preds = (combined >= thr).astype(int)
                val_score = score_fn(y_va, preds)
                if val_score > best_score:
                    best_score = val_score
                    best_weights = dict(wc)
                    best_threshold = float(thr)

        self.hybrid_weights.update(best_weights)
        self.threshold = best_threshold
        self.metadata['tuned_hybrid'] = {
            'metric': metric,
            'best_score': best_score,
            'hybrid_weights': self.hybrid_weights,
            'threshold': self.threshold,
        }
        return self.metadata['tuned_hybrid']

    def predict_details(self, X: Any, **kwargs) -> Dict[str, Any]:
        """
        Produce rich hybrid detection outputs including binary flag, attack score,
        multiclass attack attribution, and per-model signals.
        """
        if not self.models:
            raise ValueError("No models in ensemble. Add models first.")

        X_arr = _to_numpy(X)
        attack_prob, component_scores = self._hybrid_attack_score(X_arr, **kwargs)
        is_attack = (attack_prob >= self.threshold).astype(int)

        details: Dict[str, Any] = {
            'is_attack': is_attack,
            'attack_probability': attack_prob,
            'threshold': self.threshold,
            'component_scores': component_scores,
        }

        mc_model = self.models.get('xgboost')
        if mc_model is not None:
            mc_proba = np.asarray(mc_model.predict_proba(X_arr), dtype=np.float64)
            if mc_proba.ndim == 2 and mc_proba.shape[1] > 2:
                benign_idx = self._resolve_benign_index(mc_model)
                raw_mc_pred = np.argmax(mc_proba, axis=1)
                final_class = raw_mc_pred.copy()
                # If hybrid flags attack but multiclass top class was benign, pick top attack class
                attack_only_proba = mc_proba.copy()
                attack_only_proba[:, benign_idx] = -1.0
                top_attack_class = np.argmax(attack_only_proba, axis=1)
                override_attack = (is_attack == 1) & (raw_mc_pred == benign_idx)
                final_class[override_attack] = top_attack_class[override_attack]
                final_class[is_attack == 0] = benign_idx
                details['predicted_class'] = final_class
                names = self.class_names or getattr(mc_model, 'class_names', None)
                if names:
                    details['predicted_label'] = [
                        names[c] if 0 <= c < len(names) else str(c) for c in final_class
                    ]

        ae_model = self.models.get('autoencoder')
        if ae_model is not None and hasattr(ae_model, 'predict_anomaly_details'):
            ae_details = ae_model.predict_anomaly_details(X_arr)
            details['autoencoder_reconstruction_error'] = ae_details['reconstruction_error']
            details['autoencoder_anomaly_score'] = ae_details['anomaly_score']
            details['autoencoder_is_anomaly'] = ae_details['is_anomaly']

        return details

    def predict(self, X: Any, **kwargs) -> np.ndarray:
        """
        Make ensemble predictions.

        Args:
            X: Input features
            **kwargs: Additional arguments passed to individual models

        Returns:
            Predicted labels
        """
        if not self.models:
            raise ValueError("No models in ensemble. Add models first.")

        X_arr = _to_numpy(X)
        if self.strategy == 'hybrid_ids':
            attack_prob, _ = self._hybrid_attack_score(X_arr, **kwargs)
            return (attack_prob >= self.threshold).astype(int)

        proba = self.predict_proba(X_arr, **kwargs)
        if proba.ndim == 1:
            return (proba >= self.threshold).astype(int)
        if proba.shape[1] == 2:
            return (proba[:, 1] >= self.threshold).astype(int)
        return np.argmax(proba, axis=1)

    def predict_proba(self, X: Any, **kwargs) -> np.ndarray:
        """
        Get ensemble probability predictions.

        Args:
            X: Input features
            **kwargs: Additional arguments passed to individual models

        Returns:
            Probability predictions
        """
        if not self.models:
            raise ValueError("No models in ensemble. Add models first.")

        X_arr = _to_numpy(X)
        if self.strategy == 'hybrid_ids':
            attack_prob, _ = self._hybrid_attack_score(X_arr, **kwargs)
            return np.column_stack([1.0 - attack_prob, attack_prob])
        if self.strategy == 'voting':
            return self._voting_predict(X_arr, **kwargs)
        if self.strategy == 'weighted_average':
            return self._weighted_average_predict(X_arr, **kwargs)
        if self.strategy == 'stacking':
            return self._stacking_predict(X_arr, **kwargs)
        raise ValueError(f"Unknown strategy: {self.strategy}")

    def _voting_predict(self, X: np.ndarray, **kwargs) -> np.ndarray:
        """Hard voting ensemble."""
        predictions = []
        for name, model in self.models.items():
            try:
                pred = np.asarray(model.predict(X, **kwargs.get(name, {})))
                if name == 'xgboost' and pred.max(initial=0) > 1:
                    pred = (pred != self._resolve_benign_index(model)).astype(int)
                predictions.append(pred)
            except Exception as e:
                logger.warning(f"Model {name} prediction failed: {e}")

        if not predictions:
            raise ValueError("All model predictions failed")

        predictions_arr = np.array(predictions)
        return np.mean(predictions_arr, axis=0)

    def _weighted_average_predict(self, X: np.ndarray, **kwargs) -> np.ndarray:
        """Weighted average of probabilities, handling heterogeneous output dimensions."""
        all_proba = []
        all_weights = []

        for name, model in self.models.items():
            try:
                proba = np.asarray(model.predict_proba(X, **kwargs.get(name, {})), dtype=np.float64)
                if proba.ndim == 1:
                    proba = np.column_stack([1.0 - proba, proba])
                all_proba.append(proba)
                all_weights.append(self.weights.get(name, 1.0))
            except Exception as e:
                logger.warning(f"Model {name} prediction failed: {e}")

        if not all_proba:
            raise ValueError("All model predictions failed")

        shapes = {p.shape for p in all_proba}
        if len(shapes) > 1:
            # Align heterogeneous outputs (e.g. 15-class + binary + autoencoder) to binary attack prob
            aligned = []
            for name, model in self.models.items():
                try:
                    p_atk = self._extract_attack_probability(name, model, X, **kwargs)
                    aligned.append(np.column_stack([1.0 - p_atk, p_atk]))
                except Exception:
                    pass
            all_proba = aligned

        all_proba_arr = np.array(all_proba)
        all_weights_arr = np.array(all_weights, dtype=np.float64)
        all_weights_arr = all_weights_arr / all_weights_arr.sum()
        return np.tensordot(all_weights_arr, all_proba_arr, axes=([0], [0]))

    def _stacking_predict(self, X: np.ndarray, **kwargs) -> np.ndarray:
        """Stacking with meta-learner."""
        if self.meta_learner is None:
            logger.warning("Meta-learner not trained. Falling back to weighted average.")
            return self._weighted_average_predict(X, **kwargs)

        meta_features = self._get_meta_features(X, **kwargs)
        return self.meta_learner.predict_proba(meta_features)

    def _get_meta_features(self, X: np.ndarray, **kwargs) -> np.ndarray:
        """Get meta-features from base models for stacking."""
        meta_features = []
        for name, model in self.models.items():
            try:
                meta_features.append(self._extract_attack_probability(name, model, X, **kwargs))
            except Exception as e:
                logger.warning(f"Model {name} failed: {e}")
                meta_features.append(np.zeros(len(X)))
        return np.column_stack(meta_features)

    def train_meta_learner(
        self,
        X: np.ndarray,
        y: np.ndarray,
        meta_model: str = 'logistic',
        **kwargs
    ) -> None:
        """
        Train meta-learner for stacking ensemble.
        """
        meta_features = self._get_meta_features(_to_numpy(X), **kwargs)
        if meta_model == 'logistic':
            from sklearn.linear_model import LogisticRegression
            self.meta_learner = LogisticRegression(max_iter=1000)
        elif meta_model == 'xgboost':
            import xgboost as xgb
            self.meta_learner = xgb.XGBClassifier(n_estimators=50, max_depth=3)
        else:
            raise ValueError(f"Unknown meta-model: {meta_model}")

        self.meta_learner.fit(meta_features, _to_numpy(y).ravel())
        logger.info(f"Trained {meta_model} meta-learner")

    def evaluate(self, X: Any, y: Any, **kwargs) -> Dict:
        """
        Evaluate ensemble and individual models.
        """
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        )

        X_arr = _to_numpy(X)
        y_arr = _to_numpy(y).ravel()
        results: Dict[str, Dict] = {'ensemble': {}, 'individual': {}}

        predictions = self.predict(X_arr, **kwargs)
        proba = self.predict_proba(X_arr, **kwargs)

        results['ensemble'] = {
            'accuracy': float(accuracy_score(y_arr, predictions)),
            'precision': float(precision_score(y_arr, predictions, average='weighted', zero_division=0)),
            'recall': float(recall_score(y_arr, predictions, average='weighted', zero_division=0)),
            'f1': float(f1_score(y_arr, predictions, average='weighted', zero_division=0)),
        }

        if proba.ndim == 2 and proba.shape[1] == 2 and len(np.unique(y_arr)) == 2:
            results['ensemble']['auc_roc'] = float(roc_auc_score(y_arr, proba[:, 1]))

        for name, model in self.models.items():
            try:
                pred = model.predict(X_arr, **kwargs.get(name, {}))
                results['individual'][name] = {
                    'accuracy': float(accuracy_score(y_arr, pred)),
                    'precision': float(precision_score(y_arr, pred, average='weighted', zero_division=0)),
                    'recall': float(recall_score(y_arr, pred, average='weighted', zero_division=0)),
                    'f1': float(f1_score(y_arr, pred, average='weighted', zero_division=0)),
                    'weight': self.weights.get(name, 1.0),
                }
            except Exception as e:
                logger.warning(f"Evaluation failed for {name}: {e}")

        self.model_performance = results
        return results

    def optimize_weights(
        self,
        X_val: Any,
        y_val: Any,
        metric: str = 'f1',
        **kwargs
    ) -> Dict[str, float]:
        """
        Optimize model weights using validation data.
        """
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        from scipy.optimize import minimize

        X_va = _to_numpy(X_val)
        y_va = _to_numpy(y_val).ravel()

        metric_funcs = {
            'accuracy': lambda y, p: accuracy_score(y, (p >= self.threshold).astype(int)),
            'f1': lambda y, p: f1_score(y, (p >= self.threshold).astype(int), average='weighted', zero_division=0),
            'precision': lambda y, p: precision_score(y, (p >= self.threshold).astype(int), average='weighted', zero_division=0),
            'recall': lambda y, p: recall_score(y, (p >= self.threshold).astype(int), average='weighted', zero_division=0),
        }
        metric_func = metric_funcs.get(metric, metric_funcs['f1'])

        model_proba = {}
        for name, model in self.models.items():
            try:
                model_proba[name] = self._extract_attack_probability(name, model, X_va, **kwargs)
            except Exception:
                pass

        if not model_proba:
            return self.weights

        model_names = list(model_proba.keys())
        proba_matrix = np.column_stack([model_proba[n] for n in model_names])

        def objective(weights):
            weights = np.array(weights)
            weights = weights / weights.sum()
            ensemble_proba = np.dot(proba_matrix, weights)
            return -metric_func(y_va, ensemble_proba)

        n_models = len(model_names)
        initial_weights = np.ones(n_models) / n_models
        constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        bounds = [(0, 1) for _ in range(n_models)]

        result = minimize(
            objective,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
        )

        optimized_weights = result.x / result.x.sum()
        self.weights = {name: float(w) for name, w in zip(model_names, optimized_weights)}
        logger.info(f"Optimized weights: {self.weights}")
        return self.weights

    def get_model_contributions(self, X: Any, **kwargs) -> Dict[str, np.ndarray]:
        """
        Get individual model contributions to predictions.
        """
        X_arr = _to_numpy(X)
        contributions = {}
        weight_map = self.hybrid_weights if self.strategy == 'hybrid_ids' else self.weights

        for name, model in self.models.items():
            try:
                proba = self._extract_attack_probability(name, model, X_arr, **kwargs)
                contributions[name] = proba * weight_map.get(name, 1.0)
            except Exception as e:
                logger.warning(f"Model {name} failed: {e}")

        return contributions

    def save(self, path: Optional[str] = None, save_models: bool = False) -> str:
        """
        Save ensemble configuration (and optionally component models).

        Args:
            path: File path (e.g., models/ensemble_config.json) or directory.
                  Defaults to <model_dir>/ensemble_config.json when model_dir is set.
            save_models: Whether to also save individual models alongside the config.

        Returns:
            Path to saved ensemble configuration file.
        """
        if path is None:
            if not self.model_dir:
                raise ValueError("No save path provided and model_dir is not set.")
            config_path = os.path.join(self.model_dir, 'ensemble_config.json')
        elif os.path.isdir(path) or path.endswith(os.sep):
            config_path = os.path.join(path, 'ensemble_config.json')
        else:
            config_path = path

        save_dir = os.path.dirname(config_path) or '.'
        os.makedirs(save_dir, exist_ok=True)

        model_files = dict(self.model_files)
        for name in self.models:
            if name not in model_files:
                model_files[name] = _DEFAULT_MODEL_FILES.get(name, f'{name}.pkl')

        if save_models:
            for name, model in self.models.items():
                if hasattr(model, 'save'):
                    target = os.path.join(save_dir, model_files[name])
                    model.save(target)

        self.model_files = model_files
        config = {
            'weights': self.weights,
            'hybrid_weights': self.hybrid_weights,
            'strategy': self.strategy,
            'threshold': self.threshold,
            'benign_index': self.benign_index,
            'class_names': self.class_names,
            'model_names': list(self.models.keys()),
            'model_files': model_files,
            'model_performance': self.model_performance,
            'metadata': self.metadata,
        }

        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

        logger.info(f"Saved ensemble configuration to {config_path}")
        return config_path

    @classmethod
    def load(cls, path: str, models: Optional[Dict[str, Any]] = None) -> 'EnsembleDetector':
        """
        Load ensemble from configuration, automatically reloading component models from
        the same directory when `models` is not explicitly provided.

        Args:
            path: Path to ensemble_config.json or directory containing it.
            models: Optional pre-loaded dictionary of model instances.

        Returns:
            EnsembleDetector instance
        """
        config_path = os.path.join(path, 'ensemble_config.json') if os.path.isdir(path) else path
        with open(config_path, 'r') as f:
            config = json.load(f)

        model_dir = os.path.dirname(config_path) or '.'
        loaded_models: Dict[str, Any] = dict(models) if models is not None else {}

        if models is None:
            model_files = config.get('model_files', {})
            candidates = list(config.get('model_names', [])) or list(model_files.keys())
            for name in candidates:
                filename = model_files.get(name) or _DEFAULT_MODEL_FILES.get(name)
                if not filename:
                    continue
                candidate_path = os.path.join(model_dir, filename)
                if not os.path.exists(candidate_path):
                    continue
                try:
                    if name in ('xgboost', 'xgboost_binary'):
                        from ml.models.xgboost_classifier import XGBoostClassifier
                        loaded_models[name] = XGBoostClassifier.load(candidate_path)
                    elif name == 'autoencoder':
                        from ml.models.autoencoder import AnomalyAutoencoder
                        loaded_models[name] = AnomalyAutoencoder.load(candidate_path)
                    elif name == 'lstm':
                        from ml.models.lstm_detector import LSTMDetector
                        loaded_models[name] = LSTMDetector.load(candidate_path)
                except Exception as exc:
                    logger.warning(f"Failed to reload component model '{name}' from {candidate_path}: {exc}")

        ensemble = cls(
            models=loaded_models,
            weights=config.get('weights', {}),
            strategy=config.get('strategy', 'weighted_average'),
            threshold=config.get('threshold', 0.5),
            model_dir=model_dir,
            hybrid_weights=config.get('hybrid_weights'),
            benign_index=config.get('benign_index', 0),
            class_names=config.get('class_names'),
        )
        ensemble.model_files = config.get('model_files', {})
        ensemble.model_performance = config.get('model_performance', {})
        ensemble.metadata = config.get('metadata', ensemble.metadata)

        logger.info(f"Loaded ensemble configuration from {config_path} (models={list(loaded_models.keys())})")
        return ensemble


def create_ensemble(
    xgboost_model=None,
    autoencoder_model=None,
    lstm_model=None,
    xgboost_binary_model=None,
    weights: Optional[Dict[str, float]] = None,
    strategy: str = 'weighted_average',
) -> EnsembleDetector:
    """
    Factory function to create an EnsembleDetector with common models.
    """
    models = {}
    default_weights = {}

    if xgboost_model is not None:
        models['xgboost'] = xgboost_model
        default_weights['xgboost'] = 0.4

    if xgboost_binary_model is not None:
        models['xgboost_binary'] = xgboost_binary_model
        default_weights['xgboost_binary'] = 0.4

    if autoencoder_model is not None:
        models['autoencoder'] = autoencoder_model
        default_weights['autoencoder'] = 0.3

    if lstm_model is not None:
        models['lstm'] = lstm_model
        default_weights['lstm'] = 0.3

    return EnsembleDetector(
        models=models,
        weights=weights or default_weights,
        strategy=strategy,
    )
