"""
Phase 3 Evaluation & Explainability Runner (Sections 8 & 9)
Evaluates trained models on untouched data/processed/test.csv, generates
confusion matrices, comparison charts, SHAP explanations, and JSON/MD reports.
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any, Dict, List, Optional

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.explainability.shap_explainer import SHAPExplainer
from ml.models.autoencoder import AnomalyAutoencoder
from ml.models.ensemble import EnsembleDetector
from ml.models.xgboost_classifier import XGBoostClassifier

SEED = 42


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Compute binary classification metrics including FPR = FP / (FP + TN)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    metrics: Dict[str, Any] = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'fpr': fpr,
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'tp': int(tp),
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        metrics['roc_auc'] = float(roc_auc_score(y_true, y_score))
        metrics['pr_auc'] = float(average_precision_score(y_true, y_score))
    return metrics


def _multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    class_names: List[str],
) -> Dict[str, Any]:
    """Compute multiclass metrics including per-class P/R/F1 and OvR FPR."""
    n_classes = len(class_names)
    labels = list(range(n_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names, output_dict=True, zero_division=0
    )

    per_class: Dict[str, Dict[str, Any]] = {}
    total = cm.sum()
    for idx, name in enumerate(class_names):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        tn = int(total - tp - fp - fn)
        ovr_fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        cls_rep = report.get(name, {})
        per_class[name] = {
            'precision': float(cls_rep.get('precision', 0.0)),
            'recall': float(cls_rep.get('recall', 0.0)),
            'f1': float(cls_rep.get('f1-score', 0.0)),
            'support': int(cls_rep.get('support', 0)),
            'ovr_fpr': ovr_fpr,
        }

    metrics: Dict[str, Any] = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_precision': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
        'macro_recall': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'weighted_precision': float(precision_score(y_true, y_pred, average='weighted', zero_division=0)),
        'weighted_recall': float(recall_score(y_true, y_pred, average='weighted', zero_division=0)),
        'weighted_f1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        'per_class': per_class,
        'confusion_matrix': cm.tolist(),
    }

    if y_proba is not None and y_proba.shape[1] == n_classes:
        try:
            metrics['roc_auc_ovr_weighted'] = float(
                roc_auc_score(y_true, y_proba, multi_class='ovr', average='weighted', labels=labels)
            )
            metrics['roc_auc_ovr_macro'] = float(
                roc_auc_score(y_true, y_proba, multi_class='ovr', average='macro', labels=labels)
            )
        except ValueError:
            pass

    return metrics


def _plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str],
    title: str,
    save_path: Path,
    normalize: bool = True,
) -> None:
    """Save a readable confusion matrix heatmap."""
    fig_size = (12, 10) if len(labels) > 4 else (6, 5)
    fig, ax = plt.subplots(figsize=fig_size)
    display_cm = cm.astype(np.float64)
    if normalize:
        row_sums = display_cm.sum(axis=1, keepdims=True)
        display_cm = np.divide(display_cm, row_sums, out=np.zeros_like(display_cm), where=row_sums > 0)

    im = ax.imshow(display_cm, interpolation='nearest', cmap='Blues')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title=title,
        ylabel='True Label',
        xlabel='Predicted Label',
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor', fontsize=8 if len(labels) > 4 else 10)
    plt.setp(ax.get_yticklabels(), fontsize=8 if len(labels) > 4 else 10)

    thresh = display_cm.max() / 2.0 if display_cm.size else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text = f"{display_cm[i, j]:.2f}\n({cm[i, j]})" if normalize and len(labels) <= 4 else (
                f"{display_cm[i, j]:.2f}" if normalize else str(cm[i, j])
            )
            ax.text(
                j, i, text,
                ha='center', va='center',
                color='white' if display_cm[i, j] > thresh else 'black',
                fontsize=7 if len(labels) > 4 else 9,
            )

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def _plot_model_comparison(
    binary_results: Dict[str, Dict[str, Any]],
    roc_data: Dict[str, tuple],
    mc_per_class: Dict[str, Dict[str, Any]],
    save_path: Path,
) -> None:
    """Create a 3-panel comparison figure: Binary Metrics, ROC Curves, and Per-Class F1."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # Panel 1: Binary metrics bar chart
    model_names = list(binary_results.keys())
    metric_keys = ['accuracy', 'precision', 'recall', 'f1']
    x = np.arange(len(model_names))
    width = 0.18
    for idx, mk in enumerate(metric_keys):
        vals = [binary_results[m][mk] for m in model_names]
        axes[0].bar(x + (idx - 1.5) * width, vals, width, label=mk.upper())
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_names, rotation=20, ha='right')
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title('Binary Detection Metrics (Test Set)')
    axes[0].legend(fontsize=8)
    axes[0].grid(axis='y', alpha=0.3)

    # Panel 2: ROC Curves
    for m_name, (y_true, y_score, auc_val) in roc_data.items():
        fpr_arr, tpr_arr, _ = roc_curve(y_true, y_score)
        axes[1].plot(fpr_arr, tpr_arr, label=f"{m_name} (AUC={auc_val:.4f})")
    axes[1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('Binary ROC Curves')
    axes[1].legend(fontsize=8, loc='lower right')
    axes[1].grid(alpha=0.3)

    # Panel 3: Multiclass Per-Class F1
    classes = list(mc_per_class.keys())
    f1_vals = [mc_per_class[c]['f1'] for c in classes]
    y_pos = np.arange(len(classes))
    axes[2].barh(y_pos, f1_vals, color='steelblue')
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(classes, fontsize=8)
    axes[2].set_xlim(0, 1.05)
    axes[2].set_xlabel('F1 Score')
    axes[2].set_title('Multiclass XGBoost Per-Class F1')
    axes[2].grid(axis='x', alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def run_evaluation(
    model_dir: Path,
    data_path: Path,
    reports_dir: Path,
    shap_samples: int = 1000,
) -> Dict[str, Any]:
    """Run full Phase 3 evaluation and SHAP explainability on test.csv."""
    np.random.seed(SEED)
    reports_dir.mkdir(parents=True, exist_ok=True)

    with open(model_dir / 'feature_config.json', 'r') as f:
        feature_config = json.load(f)
    selected_features: List[str] = feature_config['selected_features']
    class_names: List[str] = feature_config['label_classes']
    benign_idx = class_names.index('BENIGN') if 'BENIGN' in class_names else 0

    preprocessor = joblib.load(model_dir / 'preprocessor.pkl')
    imputer = preprocessor['imputer']
    scaler = preprocessor['scaler']
    label_encoder = preprocessor['label_encoder']

    print(f"Loading test dataset from {data_path}...")
    df_test = pd.read_csv(data_path)
    X_raw = df_test[selected_features].replace([np.inf, -np.inf], np.nan)
    X_test = scaler.transform(imputer.transform(X_raw)).astype(np.float32)
    y_mc = label_encoder.transform(df_test['Label'].astype(str)).astype(int)
    y_bin = (y_mc != benign_idx).astype(int)
    print(f"Loaded {len(X_test):,} test rows, {X_test.shape[1]} features, {len(class_names)} classes.")

    # Load trained models
    xgb_mc = XGBoostClassifier.load(str(model_dir / 'xgboost_model.pkl'))
    xgb_bin = XGBoostClassifier.load(str(model_dir / 'xgboost_binary_model.pkl'))
    ae_model = AnomalyAutoencoder.load(str(model_dir / 'autoencoder_model.pt'))
    ensemble = EnsembleDetector.load(str(model_dir / 'ensemble_config.json'))

    # 1. Multiclass XGBoost
    mc_proba = xgb_mc.predict_proba(X_test)
    mc_pred = np.argmax(mc_proba, axis=1)
    mc_metrics = _multiclass_metrics(y_mc, mc_pred, mc_proba, class_names)
    _plot_confusion_matrix(
        np.array(mc_metrics['confusion_matrix']),
        class_names,
        'Multiclass XGBoost Confusion Matrix (Row-Normalized)',
        reports_dir / 'confusion_matrix_multiclass.png',
        normalize=True,
    )

    # 2. Binary XGBoost
    bin_proba = xgb_bin.predict_proba(X_test)[:, 1]
    bin_pred = (bin_proba >= 0.5).astype(int)
    bin_metrics = _binary_metrics(y_bin, bin_pred, bin_proba)
    _plot_confusion_matrix(
        confusion_matrix(y_bin, bin_pred, labels=[0, 1]),
        ['BENIGN', 'ATTACK'],
        'Binary XGBoost Confusion Matrix',
        reports_dir / 'confusion_matrix_binary.png',
        normalize=True,
    )

    # 3. Anomaly Autoencoder (binary anomaly detector, not multiclass)
    ae_details = ae_model.predict_anomaly_details(X_test)
    ae_pred = ae_details['is_anomaly'].astype(int)
    ae_err = ae_details['reconstruction_error']
    ae_metrics = _binary_metrics(y_bin, ae_pred, ae_err)
    ae_metrics['threshold'] = float(ae_model.threshold)
    ae_metrics['note'] = (
        'Binary unsupervised anomaly detector trained on BENIGN traffic only; '
        'reconstruction error is not a calibrated probability and cannot classify attack families.'
    )
    _plot_confusion_matrix(
        confusion_matrix(y_bin, ae_pred, labels=[0, 1]),
        ['BENIGN', 'ANOMALY'],
        'Autoencoder Anomaly Detection Confusion Matrix',
        reports_dir / 'confusion_matrix_autoencoder.png',
        normalize=True,
    )

    # 4. Hybrid Ensemble
    ens_proba = ensemble.predict_proba(X_test)[:, 1]
    ens_pred = ensemble.predict(X_test).astype(int)
    ens_metrics = _binary_metrics(y_bin, ens_pred, ens_proba)
    ens_metrics['strategy'] = ensemble.strategy
    ens_metrics['threshold'] = float(ensemble.threshold)
    ens_metrics['hybrid_weights'] = ensemble.hybrid_weights
    _plot_confusion_matrix(
        confusion_matrix(y_bin, ens_pred, labels=[0, 1]),
        ['BENIGN', 'ATTACK'],
        f'Hybrid Ensemble ({ensemble.strategy}) Confusion Matrix',
        reports_dir / 'confusion_matrix_ensemble.png',
        normalize=True,
    )

    # Comparison figure
    binary_summary = {
        'Binary XGBoost': bin_metrics,
        'Multiclass XGB (Benign vs Attack)': _binary_metrics(
            y_bin, (mc_pred != benign_idx).astype(int), 1.0 - mc_proba[:, benign_idx]
        ),
        'Autoencoder (Anomaly)': ae_metrics,
        'Hybrid Ensemble': ens_metrics,
    }
    roc_data = {
        'Binary XGBoost': (y_bin, bin_proba, bin_metrics.get('roc_auc', 0.0)),
        'Autoencoder (Recon Error)': (y_bin, ae_err, ae_metrics.get('roc_auc', 0.0)),
        'Hybrid Ensemble': (y_bin, ens_proba, ens_metrics.get('roc_auc', 0.0)),
    }
    _plot_model_comparison(
        binary_summary,
        roc_data,
        mc_metrics['per_class'],
        reports_dir / 'model_comparison.png',
    )

    # 5. SHAP Explainability on held-out test samples
    print(f"Generating SHAP explanations on {shap_samples} stratified test samples...")
    rng = np.random.default_rng(SEED)
    sample_indices: List[int] = []
    for cls_idx in range(len(class_names)):
        cls_locs = np.where(y_mc == cls_idx)[0]
        if len(cls_locs) == 0:
            continue
        quota = max(1, int(round(shap_samples * len(cls_locs) / len(y_mc))))
        take = min(len(cls_locs), quota)
        sample_indices.extend(rng.choice(cls_locs, size=take, replace=False).tolist())
    sample_indices = sample_indices[:shap_samples]
    X_shap = X_test[sample_indices]
    y_shap = y_mc[sample_indices]

    explainer = SHAPExplainer(
        model=xgb_mc,
        model_type='tree',
        feature_names=selected_features,
    )
    explainer.fit(X_shap)
    explainer.plot_summary(X_shap, max_display=15, save_path=str(reports_dir / 'shap_summary.png'))

    imp_df = explainer.global_importance(X_shap, return_df=True)
    global_imp = list(zip(imp_df['feature'].tolist(), imp_df['importance'].tolist()))[:15]
    fig, ax = plt.subplots(figsize=(10, 6))
    top_feats = [item[0] for item in global_imp][::-1]
    top_vals = [item[1] for item in global_imp][::-1]
    ax.barh(top_feats, top_vals, color='teal')
    ax.set_xlabel('Mean |SHAP value| (Feature Contribution)')
    ax.set_title('Top 15 Features by Mean |SHAP| (Multiclass XGBoost on Test Sample)')
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    fig.savefig(reports_dir / 'shap_feature_importance.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

    # Individual explanations: 1 BENIGN + up to 2 distinct attack classes
    individual_cases: List[Dict[str, Any]] = []
    target_classes = [benign_idx]
    for candidate_name in ('DDoS', 'PortScan', 'DoS Hulk', 'Bot'):
        if candidate_name in class_names:
            target_classes.append(class_names.index(candidate_name))
        if len(target_classes) >= 3:
            break

    for c_idx in target_classes:
        locs = np.where(y_shap == c_idx)[0]
        if len(locs) == 0:
            continue
        row_idx = int(locs[0])
        single_exp = explainer.explain_single(X_shap[row_idx], class_idx=c_idx)
        single_exp['true_class_index'] = int(c_idx)
        single_exp['true_class_name'] = class_names[c_idx]
        individual_cases.append(single_exp)

    shap_report = {
        'generated_at': datetime.now().isoformat(),
        'seed': SEED,
        'n_test_samples_explained': int(len(X_shap)),
        'interpretation_note': (
            'SHAP values quantify local and global feature contributions to the XGBoost model output '
            'relative to the expected value; they represent statistical model attributions rather than '
            'causal network root-cause explanations.'
        ),
        'global_top_15_features': [
            {'feature': feat, 'mean_abs_shap': float(val)} for feat, val in global_imp
        ],
        'individual_explanations': individual_cases,
    }
    with open(reports_dir / 'shap_explanations.json', 'w') as f:
        json.dump(shap_report, f, indent=2)

    # Package versions & report assembly
    import sklearn
    import torch
    import xgboost
    import shap

    eval_report: Dict[str, Any] = {
        'generated_at': datetime.now().isoformat(),
        'seed': SEED,
        'dataset': {
            'source': str(data_path),
            'n_test_rows': int(len(X_test)),
            'n_features': int(X_test.shape[1]),
            'n_classes': int(len(class_names)),
            'class_names': class_names,
            'benign_index': int(benign_idx),
            'n_benign_test': int((y_bin == 0).sum()),
            'n_attack_test': int((y_bin == 1).sum()),
        },
        'environment': {
            'python': platform.python_version(),
            'numpy': np.__version__,
            'pandas': pd.__version__,
            'scikit_learn': sklearn.__version__,
            'xgboost': xgboost.__version__,
            'torch': torch.__version__,
            'shap': shap.__version__,
        },
        'models': {
            'xgboost_multiclass': mc_metrics,
            'xgboost_binary': bin_metrics,
            'autoencoder': ae_metrics,
            'hybrid_ensemble': ens_metrics,
        },
        'binary_comparison': binary_summary,
        'artifacts': {
            'confusion_matrix_multiclass': str(reports_dir / 'confusion_matrix_multiclass.png'),
            'confusion_matrix_binary': str(reports_dir / 'confusion_matrix_binary.png'),
            'confusion_matrix_autoencoder': str(reports_dir / 'confusion_matrix_autoencoder.png'),
            'confusion_matrix_ensemble': str(reports_dir / 'confusion_matrix_ensemble.png'),
            'model_comparison': str(reports_dir / 'model_comparison.png'),
            'shap_summary': str(reports_dir / 'shap_summary.png'),
            'shap_feature_importance': str(reports_dir / 'shap_feature_importance.png'),
            'shap_explanations': str(reports_dir / 'shap_explanations.json'),
        },
    }

    with open(reports_dir / 'evaluation_report.json', 'w') as f:
        json.dump(eval_report, f, indent=2)

    # Write Markdown report
    md_lines = [
        '# Phase 3 Model Evaluation Report',
        '',
        f'- **Generated**: {eval_report["generated_at"]}',
        f'- **Dataset**: `{data_path}` ({len(X_test):,} rows, {X_test.shape[1]} features, {len(class_names)} classes)',
        f'- **Class Balance (Test)**: {eval_report["dataset"]["n_benign_test"]:,} BENIGN / {eval_report["dataset"]["n_attack_test"]:,} ATTACK',
        f'- **Seed**: {SEED}',
        f'- **Packages**: Python {platform.python_version()}, xgboost {xgboost.__version__}, torch {torch.__version__}, shap {shap.__version__}, scikit-learn {sklearn.__version__}',
        '',
        '## Binary Detection Comparison (BENIGN vs ATTACK)',
        '',
        '| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for name, m in binary_summary.items():
        auc_str = f"{m['roc_auc']:.4f}" if 'roc_auc' in m else 'N/A'
        md_lines.append(
            f"| {name} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {auc_str} | {m['fpr']:.4f} |"
        )

    md_lines.extend([
        '',
        '> **Autoencoder Note**: The Anomaly Autoencoder is an unsupervised binary anomaly detector trained on BENIGN traffic only. Its reconstruction error is not a calibrated probability and it does not perform multiclass attack classification.',
        '',
        '## Multiclass XGBoost Per-Class Performance',
        '',
        f"- **Accuracy**: {mc_metrics['accuracy']:.4f} | **Macro F1**: {mc_metrics['macro_f1']:.4f} | **Weighted F1**: {mc_metrics['weighted_f1']:.4f}",
        '',
        '| Class | Precision | Recall | F1 | OvR FPR | Support |',
        '|---|---:|---:|---:|---:|---:|',
    ])
    for cname, cm_vals in mc_metrics['per_class'].items():
        md_lines.append(
            f"| {cname} | {cm_vals['precision']:.4f} | {cm_vals['recall']:.4f} | {cm_vals['f1']:.4f} | {cm_vals['ovr_fpr']:.5f} | {cm_vals['support']:,} |"
        )

    md_lines.extend([
        '',
        '## Top 10 Global SHAP Feature Contributions (Held-Out Test Sample)',
        '',
        '> **Explainability Note**: SHAP values measure feature contribution to the model prediction, not causal root-cause proof.',
        '',
        '| Rank | Feature | Mean \\|SHAP\\| |',
        '|---:|---|---:|',
    ])
    for idx, (feat, val) in enumerate(global_imp[:10], start=1):
        md_lines.append(f'| {idx} | `{feat}` | {val:.5f} |')

    with open(reports_dir / 'evaluation_report.md', 'w') as f:
        f.write('\n'.join(md_lines) + '\n')

    print(f"Evaluation complete. Reports saved to {reports_dir}/")
    return eval_report


def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate Phase 3 NIDS models on test.csv')
    parser.add_argument('--model-dir', type=Path, default=PROJECT_ROOT / 'models')
    parser.add_argument('--data-path', type=Path, default=PROJECT_ROOT / 'data' / 'processed' / 'test.csv')
    parser.add_argument('--reports-dir', type=Path, default=PROJECT_ROOT / 'reports')
    parser.add_argument('--shap-samples', type=int, default=1000)
    args = parser.parse_args()
    run_evaluation(args.model_dir, args.data_path, args.reports_dir, shap_samples=args.shap_samples)


if __name__ == '__main__':
    main()
