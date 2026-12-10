#!/usr/bin/env python3
"""
AI-NIDS Phase 3 Training CLI
============================
Trains and tunes Multiclass XGBoost, Binary XGBoost, Benign-only Autoencoder,
and Hybrid Ensemble on `data/processed/train.csv` and `validation.csv`.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.training.trainer import ModelTrainer


def main() -> int:
    parser = argparse.ArgumentParser(description="Train AI-NIDS ML models on preprocessed CICIDS2017 splits.")
    parser.add_argument("--model-dir", default="models", help="Directory for model artifacts (default: models)")
    parser.add_argument("--data-dir", default="data", help="Data directory containing processed/ (default: data)")
    parser.add_argument("--reports-dir", default="reports", help="Directory for training report (default: reports)")
    parser.add_argument("--no-tune", action="store_true", help="Disable hyperparameter grid tuning")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse existing trained base models in model-dir")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    t0 = time.perf_counter()
    trainer = ModelTrainer(
        model_dir=args.model_dir,
        data_dir=args.data_dir,
        random_state=args.seed,
        reports_dir=args.reports_dir,
    )
    results = trainer.train_all(tune=not args.no_tune, skip_existing=args.skip_existing)
    elapsed = time.perf_counter() - t0

    print("\n" + "=" * 70)
    print("AI-NIDS PHASE 3 TRAINING COMPLETE")
    print("=" * 70)
    print(f"Elapsed: {elapsed:.2f}s")
    for name, info in results.get("models", {}).items():
        metrics = info.get("metrics", {})
        if name == "xgboost_multiclass":
            print(
                f"  {name}: acc={metrics.get('accuracy', 0):.5f}, "
                f"weighted_f1={metrics.get('f1_weighted', 0):.5f}, "
                f"macro_f1={metrics.get('val_macro_f1', metrics.get('f1_macro', 0)):.5f}"
            )
        elif name == "xgboost_binary":
            print(
                f"  {name}: acc={metrics.get('accuracy', 0):.5f}, "
                f"f1_binary={metrics.get('f1_binary', 0):.5f}, "
                f"roc_auc={metrics.get('roc_auc', 0):.5f}"
            )
        elif name == "autoencoder":
            print(
                f"  {name}: acc={metrics.get('accuracy', 0):.5f}, "
                f"f1_binary={metrics.get('f1_binary', 0):.5f}, "
                f"threshold={metrics.get('threshold', 0):.6f}, "
                f"val_benign_fpr={metrics.get('val_benign_fpr', 0):.5f}"
            )
        elif name == "ensemble":
            print(
                f"  {name}: best_weights={metrics.get('best_weights')}, "
                f"best_threshold={metrics.get('best_threshold')}, "
                f"val_f1_binary={metrics.get('val_f1_binary', 0):.5f}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
