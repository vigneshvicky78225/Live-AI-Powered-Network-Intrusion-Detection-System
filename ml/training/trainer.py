"""
Model Trainer
=============
Production training pipeline for AI-NIDS using preprocessed CICIDS2017 splits.
Trains and tunes Multiclass XGBoost, Binary XGBoost, Benign-only Autoencoder,
and Hybrid Ensemble on `data/processed/train.csv` and `validation.csv` ONLY.
"""

import importlib.util
import json
import logging
import os
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_sample_weight

logger = logging.getLogger(__name__)


def _load_module_direct(module_name: str, file_path: Path):
    """Load a module directly by file path without triggering `ml/__init__.py`."""
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {module_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ModelTrainer:
    """
    Model trainer for AI-NIDS Phase 3 pipeline.
    Strictly requires preprocessed `train.csv`, `validation.csv`, `preprocessor.pkl`,
    and `feature_config.json`. Never touches `test.csv` during training or tuning.
    """

    def __init__(
        self,
        model_dir: str = 'models',
        data_dir: str = 'data',
        random_state: int = 42,
        reports_dir: str = 'reports'
    ):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir = Path(data_dir)
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.random_state = random_state

        self.history: Dict[str, List[Dict]] = {}
        self.training_metadata: Dict[str, Any] = {}

        self.config = {
            'xgboost': {
                'enabled': True,
                'n_estimators': 120,
                'early_stopping_rounds': 15,
            },
            'xgboost_binary': {
                'enabled': True,
                'n_estimators': 120,
                'early_stopping_rounds': 15,
            },
            'autoencoder': {
                'enabled': True,
                'encoding_dims': [32, 16, 8],
                'epochs': 20,
                'batch_size': 2048,
                'learning_rate': 1e-3,
                'threshold_percentile': 95.0,
            },
            'ensemble': {
                'enabled': True,
                'strategy': 'hybrid_ids',
            },
        }

        logger.info(
            f"ModelTrainer initialized (model_dir={self.model_dir}, "
            f"data_dir={self.data_dir}, random_state={self.random_state})"
        )

    def _load_feature_config(self) -> Dict[str, Any]:
        config_path = self.model_dir / 'feature_config.json'
        if not config_path.exists():
            raise FileNotFoundError(
                f"Missing feature config at {config_path}. Run scripts/run_preprocessing.py first."
            )
        with open(config_path, 'r', encoding='utf-8') as f:
            cfg = json.load(f)
        if not cfg.get('selected_features'):
            raise ValueError(f"Invalid feature_config.json at {config_path}: missing 'selected_features'.")
        return cfg

    def _load_preprocessor(self):
        prep_path = self.model_dir / 'preprocessor.pkl'
        if not prep_path.exists():
            raise FileNotFoundError(
                f"Missing preprocessor at {prep_path}. Run scripts/run_preprocessing.py first."
            )
        project_root = Path(__file__).resolve().parent.parent.parent
        prep_mod = _load_module_direct(
            'ml.preprocessing.preprocessor',
            project_root / 'ml' / 'preprocessing' / 'preprocessor.py',
        )
        return prep_mod.DataPreprocessor.load(str(prep_path))

    def load_processed_splits(
        self,
        target_column: str = 'Label'
    ) -> Dict[str, Any]:
        """
        Load `data/processed/train.csv` and `data/processed/validation.csv`
        along with `preprocessor.pkl` and `feature_config.json`.
        Never loads `test.csv`.
        """
        processed_dir = self.data_dir / 'processed'
        train_path = processed_dir / 'train.csv'
        val_path = processed_dir / 'validation.csv'

        for p in (train_path, val_path):
            if not p.exists():
                raise FileNotFoundError(
                    f"Required processed split not found: {p}. Run scripts/run_preprocessing.py first."
                )

        feature_config = self._load_feature_config()
        preprocessor = self._load_preprocessor()
        selected_features: List[str] = feature_config['selected_features']

        if preprocessor.feature_columns and list(preprocessor.feature_columns) != list(selected_features):
            raise ValueError(
                "Mismatch between preprocessor.feature_columns and feature_config.json selected_features."
            )

        logger.info(f"Loading train split from {train_path}...")
        train_df = pd.read_csv(train_path, low_memory=False)
        logger.info(f"Loading validation split from {val_path}...")
        val_df = pd.read_csv(val_path, low_memory=False)

        for name, df in (('train', train_df), ('validation', val_df)):
            missing_cols = [c for c in selected_features if c not in df.columns]
            if missing_cols:
                raise ValueError(f"{name}.csv missing expected features: {missing_cols[:5]}")
            if target_column not in df.columns:
                raise ValueError(f"{name}.csv missing target column '{target_column}'")
            if df[target_column].isna().any():
                raise ValueError(f"{name}.csv contains missing labels in '{target_column}'")

        class_names = sorted(feature_config.get('label_classes') or train_df[target_column].unique().tolist())
        label_mapping = {label: idx for idx, label in enumerate(class_names)}

        y_train_mc = train_df[target_column].map(label_mapping).to_numpy(dtype=np.int64)
        y_val_mc = val_df[target_column].map(label_mapping).to_numpy(dtype=np.int64)
        if np.isnan(y_train_mc).any() or np.isnan(y_val_mc).any():
            raise ValueError("Unmapped label values found in train or validation split.")

        y_train_bin = (train_df[target_column] != 'BENIGN').astype(np.int64).to_numpy()
        y_val_bin = (val_df[target_column] != 'BENIGN').astype(np.int64).to_numpy()

        X_train = preprocessor.transform(train_df[selected_features]).astype(np.float32)
        X_val = preprocessor.transform(val_df[selected_features]).astype(np.float32)

        if np.isnan(X_train).any() or np.isinf(X_train).any():
            raise ValueError("NaN or Inf detected in transformed X_train.")
        if np.isnan(X_val).any() or np.isinf(X_val).any():
            raise ValueError("NaN or Inf detected in transformed X_val.")

        return {
            'X_train': X_train,
            'X_val': X_val,
            'y_train_mc': y_train_mc,
            'y_val_mc': y_val_mc,
            'y_train_bin': y_train_bin,
            'y_val_bin': y_val_bin,
            'feature_names': selected_features,
            'class_names': class_names,
            'label_mapping': label_mapping,
            'feature_config': feature_config,
            'preprocessor': preprocessor,
        }

    def train_xgboost(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        feature_names: Optional[List[str]] = None,
        class_names: Optional[List[str]] = None,
        label_mapping: Optional[Dict[str, int]] = None,
        tune: bool = True,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Train and tune 15-class XGBoost classifier on train/validation splits."""
        project_root = Path(__file__).resolve().parent.parent.parent
        xgb_mod = _load_module_direct(
            'ml.models.xgboost_classifier',
            project_root / 'ml' / 'models' / 'xgboost_classifier.py',
        )
        XGBoostClassifier = xgb_mod.XGBoostClassifier

        logger.info("Training Multiclass XGBoost Classifier...")
        sample_weight = compute_sample_weight(class_weight='balanced', y=y_train)

        candidates = [
            {'max_depth': 6, 'learning_rate': 0.1, 'min_child_weight': 3, 'subsample': 0.8, 'colsample_bytree': 0.8},
            {'max_depth': 8, 'learning_rate': 0.1, 'min_child_weight': 2, 'subsample': 0.85, 'colsample_bytree': 0.85},
        ] if tune else [
            {'max_depth': 8, 'learning_rate': 0.1, 'min_child_weight': 2, 'subsample': 0.85, 'colsample_bytree': 0.85}
        ]

        best_model = None
        best_val_macro_f1 = -1.0
        best_params = None
        tuning_trials = []

        for idx, cand in enumerate(candidates):
            model = XGBoostClassifier(
                n_estimators=self.config['xgboost']['n_estimators'],
                random_state=self.random_state,
                **cand,
            )
            model.train(
                X_train,
                y_train,
                X_val=X_val,
                y_val=y_val,
                feature_names=feature_names,
                early_stopping_rounds=self.config['xgboost']['early_stopping_rounds'],
                sample_weight=sample_weight,
                class_names=class_names,
                label_mapping=label_mapping,
                verbose=False,
            )
            val_preds = model.predict(X_val)
            val_macro_f1 = float(f1_score(y_val, val_preds, average='macro', zero_division=0))
            val_weighted_f1 = float(f1_score(y_val, val_preds, average='weighted', zero_division=0))
            val_acc = float(accuracy_score(y_val, val_preds))

            trial_info = {
                'trial': idx,
                'params': cand,
                'val_macro_f1': val_macro_f1,
                'val_weighted_f1': val_weighted_f1,
                'val_accuracy': val_acc,
                'best_iteration': model.training_history.get('best_iteration'),
            }
            tuning_trials.append(trial_info)
            logger.info(
                f"  Multiclass trial {idx}: macro_f1={val_macro_f1:.4f}, "
                f"weighted_f1={val_weighted_f1:.4f}, acc={val_acc:.4f}"
            )

            if val_macro_f1 > best_val_macro_f1:
                best_val_macro_f1 = val_macro_f1
                best_model = model
                best_params = cand

        model_path = self.model_dir / 'xgboost_model.pkl'
        best_model.save(str(model_path))
        metrics = self.evaluate_model(best_model, X_val, y_val, model_name='XGBoost_Multiclass_Val')
        metrics['val_macro_f1'] = best_val_macro_f1
        metrics['best_params'] = best_params
        metrics['tuning_trials'] = tuning_trials
        return best_model, metrics

    def train_xgboost_binary(
        self,
        X_train: np.ndarray,
        y_train_bin: np.ndarray,
        X_val: np.ndarray,
        y_val_bin: np.ndarray,
        feature_names: Optional[List[str]] = None,
        tune: bool = True,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Train and tune binary (BENIGN=0 vs ATTACK=1) XGBoost classifier."""
        project_root = Path(__file__).resolve().parent.parent.parent
        xgb_mod = _load_module_direct(
            'ml.models.xgboost_classifier',
            project_root / 'ml' / 'models' / 'xgboost_classifier.py',
        )
        XGBoostClassifier = xgb_mod.XGBoostClassifier

        logger.info("Training Binary XGBoost Classifier...")
        n_neg = int((y_train_bin == 0).sum())
        n_pos = int((y_train_bin == 1).sum())
        scale_pos_weight = float(n_neg / max(n_pos, 1))

        candidates = [
            {'max_depth': 6, 'learning_rate': 0.1, 'scale_pos_weight': scale_pos_weight},
            {'max_depth': 8, 'learning_rate': 0.1, 'scale_pos_weight': 1.0},
        ] if tune else [
            {'max_depth': 8, 'learning_rate': 0.1, 'scale_pos_weight': scale_pos_weight}
        ]

        best_model = None
        best_val_f1 = -1.0
        best_params = None
        tuning_trials = []

        for idx, cand in enumerate(candidates):
            model = XGBoostClassifier(
                n_estimators=self.config['xgboost_binary']['n_estimators'],
                objective='binary:logistic',
                eval_metric='logloss',
                random_state=self.random_state,
                **cand,
            )
            model.train(
                X_train,
                y_train_bin,
                X_val=X_val,
                y_val=y_val_bin,
                feature_names=feature_names,
                early_stopping_rounds=self.config['xgboost_binary']['early_stopping_rounds'],
                class_names=['BENIGN', 'ATTACK'],
                label_mapping={'BENIGN': 0, 'ATTACK': 1},
                verbose=False,
            )
            val_preds = model.predict(X_val)
            val_f1 = float(f1_score(y_val_bin, val_preds, zero_division=0))
            val_acc = float(accuracy_score(y_val_bin, val_preds))

            tuning_trials.append({
                'trial': idx,
                'params': cand,
                'val_f1_binary': val_f1,
                'val_accuracy': val_acc,
                'best_iteration': model.training_history.get('best_iteration'),
            })
            logger.info(f"  Binary trial {idx}: f1={val_f1:.4f}, acc={val_acc:.4f}")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_model = model
                best_params = cand

        model_path = self.model_dir / 'xgboost_binary_model.pkl'
        best_model.save(str(model_path))
        metrics = self.evaluate_model(best_model, X_val, y_val_bin, model_name='XGBoost_Binary_Val')
        metrics['best_params'] = best_params
        metrics['tuning_trials'] = tuning_trials
        return best_model, metrics

    def train_autoencoder(
        self,
        X_train_benign: np.ndarray,
        X_val_benign: np.ndarray,
        X_val_all: np.ndarray,
        y_val_bin: np.ndarray,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Train AnomalyAutoencoder on BENIGN train rows only, monitor BENIGN val loss,
        and tune threshold on validation.csv using benign FPR <= 5% / F1 criteria.
        """
        from ml.models.autoencoder import AnomalyAutoencoder

        ae_cfg = self.config['autoencoder']
        epochs = epochs or ae_cfg['epochs']
        batch_size = batch_size or ae_cfg['batch_size']

        logger.info(
            f"Training Autoencoder on {len(X_train_benign):,} BENIGN samples "
            f"(val_benign={len(X_val_benign):,})..."
        )

        model = AnomalyAutoencoder(
            input_dim=X_train_benign.shape[1],
            encoding_dims=ae_cfg['encoding_dims'],
            learning_rate=ae_cfg['learning_rate'],
            batch_size=batch_size,
            epochs=epochs,
            threshold_percentile=ae_cfg['threshold_percentile'],
        )
        history = model.train(X_train_benign, X_val=X_val_benign, verbose=True)

        # Tune threshold on validation.csv (never test.csv)
        val_errors = model.get_reconstruction_error(X_val_all)
        benign_errors = val_errors[y_val_bin == 0]

        best_threshold = float(np.percentile(benign_errors, 95.0))
        best_f1 = -1.0
        best_fpr = 1.0
        threshold_candidates = []

        for pct in (90.0, 92.5, 95.0, 97.0, 98.0, 99.0):
            thresh = float(np.percentile(benign_errors, pct))
            preds = (val_errors > thresh).astype(int)
            fpr = float(((preds == 1) & (y_val_bin == 0)).sum() / max((y_val_bin == 0).sum(), 1))
            f1 = float(f1_score(y_val_bin, preds, zero_division=0))
            threshold_candidates.append({
                'percentile': pct,
                'threshold': thresh,
                'val_benign_fpr': fpr,
                'val_f1_binary': f1,
            })
            if fpr <= 0.055 and f1 > best_f1:
                best_f1 = f1
                best_fpr = fpr
                best_threshold = thresh

        model.threshold = best_threshold
        model_path = self.model_dir / 'autoencoder_model.pt'
        model.save(str(model_path))

        # Ensure companion threshold/config JSONs exist
        thresh_path = self.model_dir / 'autoencoder_threshold.json'
        with open(thresh_path, 'w', encoding='utf-8') as f:
            json.dump(
                {
                    'threshold': best_threshold,
                    'val_benign_fpr': best_fpr,
                    'val_f1_binary': best_f1,
                    'selection_criterion': 'max_val_f1_subject_to_benign_fpr_le_5pct',
                    'candidates': threshold_candidates,
                },
                f,
                indent=2,
            )

        metrics = self.evaluate_model(model, X_val_all, y_val_bin, model_name='Autoencoder_Val')
        metrics['threshold'] = best_threshold
        metrics['val_benign_fpr'] = best_fpr
        metrics['history_epochs'] = len(history.get('train_loss', []))
        return model, metrics

    def train_ensemble(
        self,
        xgb_multi: Any,
        xgb_bin: Any,
        autoencoder: Any,
        X_val: np.ndarray,
        y_val_mc: np.ndarray,
        y_val_bin: np.ndarray,
        class_names: List[str],
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Combine Multiclass XGBoost, Binary XGBoost, and Autoencoder into
        EnsembleDetector (`hybrid_ids`) and tune weights/threshold on validation.csv ONLY.
        """
        from ml.models.ensemble import EnsembleDetector

        logger.info("Training/Tuning Hybrid Ensemble on validation split...")
        models = {
            'xgboost': xgb_multi,
            'xgboost_binary': xgb_bin,
            'autoencoder': autoencoder,
        }
        benign_index = class_names.index('BENIGN') if 'BENIGN' in class_names else 0

        ensemble = EnsembleDetector(
            models=models,
            strategy='hybrid_ids',
            threshold=0.5,
            benign_index=benign_index,
            class_names=class_names,
            model_dir=str(self.model_dir),
        )
        tuned_info = ensemble.tune_hybrid_ids(X_val, y_val_bin, metric='f1')

        # Evaluate ensemble vs individual models on validation.csv
        eval_summary = ensemble.evaluate(X_val, y_val_bin)
        ens_config_path = self.model_dir / 'ensemble_config.json'
        ensemble.save(str(ens_config_path))

        metrics = {
            'best_weights': tuned_info.get('hybrid_weights', ensemble.hybrid_weights),
            'best_threshold': tuned_info.get('threshold', ensemble.threshold),
            'val_f1_binary': tuned_info.get('best_score', 0.0),
            'validation_comparison': eval_summary,
        }
        return ensemble, metrics

    def evaluate_model(
        self,
        model: Any,
        X_val: np.ndarray,
        y_val: np.ndarray,
        model_name: str = 'model'
    ) -> Dict[str, Any]:
        """Evaluate a trained model on validation data."""
        logger.info(f"Evaluating {model_name}...")
        y_pred = model.predict(X_val)

        metrics: Dict[str, Any] = {
            'accuracy': float(accuracy_score(y_val, y_pred)),
            'precision_weighted': float(precision_score(y_val, y_pred, average='weighted', zero_division=0)),
            'recall_weighted': float(recall_score(y_val, y_pred, average='weighted', zero_division=0)),
            'f1_weighted': float(f1_score(y_val, y_pred, average='weighted', zero_division=0)),
            'f1_macro': float(f1_score(y_val, y_pred, average='macro', zero_division=0)),
        }

        if len(np.unique(y_val)) == 2:
            metrics['precision_binary'] = float(precision_score(y_val, y_pred, zero_division=0))
            metrics['recall_binary'] = float(recall_score(y_val, y_pred, zero_division=0))
            metrics['f1_binary'] = float(f1_score(y_val, y_pred, zero_division=0))
            if hasattr(model, 'predict_proba'):
                try:
                    y_prob = model.predict_proba(X_val)
                    y_prob_pos = y_prob[:, 1] if y_prob.ndim > 1 else y_prob
                    metrics['roc_auc'] = float(roc_auc_score(y_val, y_prob_pos))
                except Exception:
                    pass

        self.history.setdefault(model_name, []).append({
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics,
        })
        return metrics

    def save_training_report(self, report_path: Optional[str] = None) -> None:
        """Save training report to `models/training_report.json` and `reports/training_report.json`."""
        report = {
            'generated_at': datetime.now().isoformat(),
            'metadata': self.training_metadata,
            'models': self.history,
        }
        targets = [Path(report_path)] if report_path else [
            self.model_dir / 'training_report.json',
            self.reports_dir / 'training_report.json',
        ]
        for target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2)
            logger.info(f"Saved training report to {target}")

    def train_all(
        self,
        data_path: Optional[str] = None,
        target_column: str = 'Label',
        tune: bool = True,
        skip_existing: bool = False,
    ) -> Dict[str, Any]:
        """
        Execute the full Phase 3 training pipeline on `data/processed/train.csv`
        and `data/processed/validation.csv`. Fails explicitly if artifacts are missing.
        """
        logger.info("=" * 60)
        logger.info("Starting AI-NIDS Phase 3 Training Pipeline")
        logger.info("=" * 60)

        splits = self.load_processed_splits(target_column=target_column)
        X_train = splits['X_train']
        X_val = splits['X_val']
        y_train_mc = splits['y_train_mc']
        y_val_mc = splits['y_val_mc']
        y_train_bin = splits['y_train_bin']
        y_val_bin = splits['y_val_bin']
        feature_names = splits['feature_names']
        class_names = splits['class_names']
        label_mapping = splits['label_mapping']

        self.training_metadata = {
            'trained_at': datetime.now().isoformat(),
            'dataset_source': 'CICIDS2017 (data/processed/train.csv + validation.csv)',
            'train_rows': int(len(X_train)),
            'validation_rows': int(len(X_val)),
            'n_features': int(len(feature_names)),
            'feature_names': feature_names,
            'class_names': class_names,
            'label_mapping': label_mapping,
            'random_state': self.random_state,
            'config': self.config,
            'package_versions': {
                'python': sys.version.split()[0],
                'platform': platform.platform(),
                'numpy': np.__version__,
                'pandas': pd.__version__,
                'scikit_learn': sklearn.__version__,
                'xgboost': xgb.__version__,
            },
        }

        results: Dict[str, Any] = {
            'started_at': datetime.now().isoformat(),
            'models': {},
            'success': True,
        }

        xgb_mc_path = self.model_dir / 'xgboost_model.pkl'
        xgb_bin_path = self.model_dir / 'xgboost_binary_model.pkl'
        ae_path = self.model_dir / 'autoencoder_model.pt'

        if skip_existing and xgb_mc_path.exists():
            from ml.models.xgboost_classifier import XGBoostClassifier
            logger.info(f"Loading existing Multiclass XGBoost from {xgb_mc_path}")
            xgb_multi = XGBoostClassifier.load(str(xgb_mc_path))
            xgb_mc_metrics = self.evaluate_model(xgb_multi, X_val, y_val_mc, model_name='XGBoost_Multiclass_Val')
        else:
            xgb_multi, xgb_mc_metrics = self.train_xgboost(
                X_train, y_train_mc, X_val, y_val_mc,
                feature_names=feature_names,
                class_names=class_names,
                label_mapping=label_mapping,
                tune=tune,
            )
        results['models']['xgboost_multiclass'] = {'status': 'success', 'metrics': xgb_mc_metrics}

        if skip_existing and xgb_bin_path.exists():
            from ml.models.xgboost_classifier import XGBoostClassifier
            logger.info(f"Loading existing Binary XGBoost from {xgb_bin_path}")
            xgb_bin = XGBoostClassifier.load(str(xgb_bin_path))
            xgb_bin_metrics = self.evaluate_model(xgb_bin, X_val, y_val_bin, model_name='XGBoost_Binary_Val')
        else:
            xgb_bin, xgb_bin_metrics = self.train_xgboost_binary(
                X_train, y_train_bin, X_val, y_val_bin,
                feature_names=feature_names,
                tune=tune,
            )
        results['models']['xgboost_binary'] = {'status': 'success', 'metrics': xgb_bin_metrics}

        if skip_existing and ae_path.exists():
            from ml.models.autoencoder import AnomalyAutoencoder
            logger.info(f"Loading existing Autoencoder from {ae_path}")
            ae_model = AnomalyAutoencoder.load(str(ae_path))
            ae_metrics = self.evaluate_model(ae_model, X_val, y_val_bin, model_name='Autoencoder_Val')
            ae_metrics['threshold'] = float(ae_model.threshold)
        else:
            train_benign_mask = y_train_bin == 0
            val_benign_mask = y_val_bin == 0
            ae_model, ae_metrics = self.train_autoencoder(
                X_train[train_benign_mask],
                X_val[val_benign_mask],
                X_val,
                y_val_bin,
            )
        results['models']['autoencoder'] = {'status': 'success', 'metrics': ae_metrics}

        _, ens_metrics = self.train_ensemble(
            xgb_multi, xgb_bin, ae_model,
            X_val, y_val_mc, y_val_bin, class_names,
        )
        results['models']['ensemble'] = {'status': 'success', 'metrics': ens_metrics}

        results['completed_at'] = datetime.now().isoformat()
        self.save_training_report()
        return results


def tuning_trials_summary(trials: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
    """Return top_k tuning trials sorted by val_f1_binary descending."""
    return sorted(trials, key=lambda t: t.get('val_f1_binary', 0.0), reverse=True)[:top_k]


def train_all_models(
    data_path: Optional[str] = None,
    model_dir: str = 'models',
    data_dir: str = 'data'
) -> Dict[str, Any]:
    """Convenience function to run the Phase 3 training pipeline."""
    trainer = ModelTrainer(model_dir=model_dir, data_dir=data_dir)
    return trainer.train_all(data_path=data_path)
