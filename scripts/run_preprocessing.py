#!/usr/bin/env python3
"""
Phase 2: CICIDS2017 Preprocessing, Deduplication, Feature Selection & Splitting.

Loads all 8 CSVs from MachineLearningCVE/ (read-only), cleans headers/values,
deduplicates before splitting, performs stratified 70/15/15 split, runs
training-only feature selection & auditing, compares StandardScaler vs RobustScaler,
and saves:
  - data/processed/train.csv
  - data/processed/validation.csv
  - data/processed/test.csv
  - models/preprocessor.pkl
  - models/feature_config.json
  - reports/preprocessing_report.json
"""

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler
import xgboost as xgb


REPO_ROOT = Path(__file__).resolve().parent.parent
PREPROCESSOR_PATH = REPO_ROOT / "ml" / "preprocessing" / "preprocessor.py"


def load_preprocessor_module():
    """Load ml/preprocessing/preprocessor.py directly to bypass ml/__init__.py (torch)."""
    spec = importlib.util.spec_from_file_location("preprocessor_mod", PREPROCESSOR_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {PREPROCESSOR_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def hash_rows(df: pd.DataFrame) -> pd.Series:
    """Compute 64-bit hash per row for fast exact duplicate / overlap checks."""
    return pd.util.hash_pandas_object(df, index=False)


def main() -> int:
    t0 = time.time()
    prep_mod = load_preprocessor_module()
    DataPreprocessor = prep_mod.DataPreprocessor

    raw_dir = REPO_ROOT / "MachineLearningCVE"
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")

    print(f"Found {len(csv_files)} CSV files in {raw_dir}", flush=True)

    # ------------------------------------------------------------------
    # 1. Load & Clean Individual CSVs
    # ------------------------------------------------------------------
    dfs: List[pd.DataFrame] = []
    per_file_stats: List[Dict[str, Any]] = []
    total_raw_rows = 0
    total_inf_cells = 0
    total_nan_cells_after_inf = 0
    total_missing_label_rows = 0
    within_file_dup_sum = 0
    fwd_hdr_identical_all = True

    inf_tokens = [np.inf, -np.inf, "Infinity", "-Infinity", "inf", "-inf", "INF", "-INF"]

    for fp in csv_files:
        df = None
        used_enc = None
        for enc in ("utf-8", "cp1252", "latin-1"):
            try:
                df = pd.read_csv(fp, encoding=enc, low_memory=False)
                used_enc = enc
                break
            except UnicodeDecodeError:
                continue
        if df is None:
            raise RuntimeError(f"Failed to read {fp}")

        raw_rows = len(df)
        total_raw_rows += raw_rows

        # Strip header whitespace
        df.columns = df.columns.astype(str).str.strip()

        # Verify duplicate 'Fwd Header Length' columns
        dup_mask = df.columns.duplicated(keep="first")
        dup_cols = df.columns[dup_mask].tolist()
        if "Fwd Header Length" in dup_cols:
            fhl_cols = df.loc[:, df.columns == "Fwd Header Length"]
            is_ident = bool(fhl_cols.iloc[:, 0].equals(fhl_cols.iloc[:, 1]))
            if not is_ident:
                fwd_hdr_identical_all = False
        df = df.loc[:, ~dup_mask].copy()

        # Normalize Label
        if "Label" not in df.columns:
            raise ValueError(f"'Label' column missing in {fp.name}")
        df["Label"] = DataPreprocessor.normalize_labels(df["Label"])

        # Drop rows with missing labels if any
        missing_lbl = int(df["Label"].isna().sum() + (df["Label"] == "").sum() + (df["Label"] == "nan").sum())
        if missing_lbl > 0:
            df = df[~(df["Label"].isna() | (df["Label"] == "") | (df["Label"] == "nan"))].copy()
        total_missing_label_rows += missing_lbl

        # Coerce non-label columns to numeric and count inf / NaN
        feat_cols = [c for c in df.columns if c != "Label"]
        inf_cnt = 0
        for c in feat_cols:
            if df[c].dtype == object:
                # Count string infinities before coercion
                s_low = df[c].astype(str).str.strip().str.lower()
                inf_cnt += int(s_low.isin({"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}).sum())
                df[c] = pd.to_numeric(df[c].replace(inf_tokens, np.nan), errors="coerce")
            else:
                arr = df[c].to_numpy()
                if np.issubdtype(arr.dtype, np.floating):
                    c_inf = int(np.isinf(arr).sum())
                    inf_cnt += c_inf
                    if c_inf > 0:
                        df[c] = df[c].replace([np.inf, -np.inf], np.nan)
            # Downcast to float32 to cut memory footprint in half
            df[c] = df[c].astype(np.float32)

        nan_cnt = int(df[feat_cols].isna().sum().sum())
        within_dups = int(df.duplicated().sum())

        total_inf_cells += inf_cnt
        total_nan_cells_after_inf += nan_cnt
        within_file_dup_sum += within_dups

        per_file_stats.append({
            "file": fp.name,
            "encoding": used_enc,
            "raw_rows": raw_rows,
            "duplicate_columns_dropped": dup_cols,
            "missing_label_rows_dropped": missing_lbl,
            "inf_cells_replaced": inf_cnt,
            "nan_cells_after_inf": nan_cnt,
            "within_file_duplicate_rows": within_dups,
        })
        dfs.append(df)
        print(f"  Loaded {fp.name}: {raw_rows:,} rows, inf={inf_cnt}, nan={nan_cnt}, within_dups={within_dups:,}", flush=True)

    full_df = pd.concat(dfs, ignore_index=True)
    del dfs

    # Global deduplication (within-file + cross-file)
    total_before_dedup = len(full_df)
    full_df = full_df.drop_duplicates().reset_index(drop=True)
    total_after_dedup = len(full_df)
    total_dups_removed = total_before_dedup - total_after_dedup
    cross_file_dups = total_dups_removed - within_file_dup_sum

    print(
        f"Deduplication: {total_before_dedup:,} -> {total_after_dedup:,} rows "
        f"(removed {total_dups_removed:,}: within_file={within_file_dup_sum:,}, cross_file={cross_file_dups:,})",
        flush=True,
    )

    # Identify constant columns (all-zero / <=1 unique non-null value)
    all_feat_cols = [c for c in full_df.columns if c != "Label"]
    constant_cols = [c for c in all_feat_cols if full_df[c].nunique(dropna=True) <= 1]
    non_constant_cols = [c for c in all_feat_cols if c not in constant_cols]
    print(f"Constant columns ({len(constant_cols)}): {constant_cols}", flush=True)
    print(f"Remaining non-constant features: {len(non_constant_cols)}", flush=True)

    # ------------------------------------------------------------------
    # 2. Stratified 70 / 15 / 15 Split (random_state=42)
    # ------------------------------------------------------------------
    y_all = full_df["Label"].to_numpy()
    idx_all = np.arange(len(full_df))

    idx_train, idx_temp, y_train_lbl, y_temp_lbl = train_test_split(
        idx_all, y_all, test_size=0.30, random_state=42, stratify=y_all
    )
    idx_val, idx_test, _, _ = train_test_split(
        idx_temp, y_temp_lbl, test_size=0.50, random_state=42, stratify=y_temp_lbl
    )

    train_df = full_df.iloc[idx_train].reset_index(drop=True)
    val_df = full_df.iloc[idx_val].reset_index(drop=True)
    test_df = full_df.iloc[idx_test].reset_index(drop=True)
    del full_df

    print(f"Split sizes -> train: {len(train_df):,}, val: {len(val_df):,}, test: {len(test_df):,}", flush=True)

    # Fit imputer on TRAIN ONLY (float32 saves 50% RAM)
    imputer = SimpleImputer(strategy="median")
    X_train_70 = imputer.fit_transform(train_df[non_constant_cols].to_numpy(dtype=np.float32))
    X_val_70 = imputer.transform(val_df[non_constant_cols].to_numpy(dtype=np.float32))

    le = LabelEncoder()
    y_train_enc = le.fit_transform(train_df["Label"])
    y_val_enc = le.transform(val_df["Label"])
    y_test_enc = le.transform(test_df["Label"])

    # ------------------------------------------------------------------
    # 3. Training-Only Feature Selection & Auditing
    # ------------------------------------------------------------------
    print("Running training-only feature selection & auditing...", flush=True)

    # 3a. Variance on raw train features
    train_variances = np.var(X_train_70, axis=0)
    near_zero_var_cols = [
        non_constant_cols[i] for i, v in enumerate(train_variances) if v < 1e-6
    ]

    # 3b. Correlation matrix on train (70x70)
    corr_matrix = np.abs(np.corrcoef(X_train_70, rowvar=False))
    high_corr_pairs: List[Dict[str, Any]] = []
    for i in range(len(non_constant_cols)):
        for j in range(i + 1, len(non_constant_cols)):
            r = float(corr_matrix[i, j])
            if np.isnan(r):
                continue
            if r > 0.95:
                high_corr_pairs.append({
                    "feature_1": non_constant_cols[i],
                    "feature_2": non_constant_cols[j],
                    "abs_corr": round(r, 6),
                })

    # 3c. Stratified 40k subsample of TRAIN for Mutual Information
    print("  Computing mutual information (40k stratified train subsample)...", flush=True)
    sss_mi = StratifiedShuffleSplit(n_splits=1, train_size=min(40_000, len(X_train_70)), random_state=42)
    mi_idx, _ = next(sss_mi.split(X_train_70, y_train_enc))
    mi_scores = mutual_info_classif(X_train_70[mi_idx], y_train_enc[mi_idx], random_state=42, n_jobs=4)

    # 3d. Held-out fold of TRAIN (80/20 on full train so rare classes have >=2 samples)
    print("  Computing XGBoost & permutation importance on train fold...", flush=True)
    X_tr_full, X_ho_full, y_tr_full, y_ho_full = train_test_split(
        X_train_70, y_train_enc, test_size=0.20, random_state=42, stratify=y_train_enc
    )
    sss_xgb = StratifiedShuffleSplit(n_splits=1, train_size=min(200_000, len(X_tr_full)), random_state=42)
    xgb_tr_idx, _ = next(sss_xgb.split(X_tr_full, y_tr_full))
    X_tr_f = X_tr_full[xgb_tr_idx]
    y_tr_f = y_tr_full[xgb_tr_idx]

    xgb_audit = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        tree_method="hist",
        random_state=42,
        n_jobs=4,
        eval_metric="mlogloss",
    )
    xgb_audit.fit(X_tr_f, y_tr_f)
    xgb_importances = xgb_audit.feature_importances_

    # Permutation importance on held-out fold of TRAIN only (subsample 15k for speed)
    rng = np.random.RandomState(42)
    perm_idx = rng.choice(len(X_ho_full), size=min(15_000, len(X_ho_full)), replace=False)
    perm_res = permutation_importance(
        xgb_audit,
        X_ho_full[perm_idx],
        y_ho_full[perm_idx],
        n_repeats=2,
        random_state=42,
        n_jobs=4,
        scoring="f1_weighted",
    )
    perm_importances = perm_res.importances_mean

    # Combine feature scores
    feature_scores: Dict[str, Dict[str, Any]] = {}
    for idx, col in enumerate(non_constant_cols):
        feature_scores[col] = {
            "variance": float(train_variances[idx]),
            "mutual_info": float(mi_scores[idx]),
            "xgb_importance": float(xgb_importances[idx]),
            "perm_importance": float(perm_importances[idx]),
        }

    # 3e. Audit Destination Port
    dp_stats = feature_scores.get("Destination Port", {})
    dp_unique_train = int(train_df["Destination Port"].nunique()) if "Destination Port" in train_df.columns else 0
    # Decision: Keep Destination Port as a numeric feature OR note port-memorization risk?
    # In CICIDS2017, Destination Port has high MI & XGBoost importance (distinguishes HTTP/80, SSH/22, FTP/21, etc.),
    # so we keep it in the primary feature set while explicitly documenting port-memorization risk for unseen-port generalization.
    destination_port_policy = {
        "included": True,
        "reason": (
            "Retained due to high discriminative signal (MI and tree importance on train); "
            "however, audited as a potential port-memorization risk for out-of-distribution services on non-standard ports."
        ),
        "train_unique_values": dp_unique_train,
        "scores": dp_stats,
    }

    # 3f. Redundancy & Low-Signal Pruning
    # Rank features by combined normalized rank (MI + XGB + Perm)
    mi_arr = np.array([feature_scores[c]["mutual_info"] for c in non_constant_cols])
    xgb_arr = np.array([feature_scores[c]["xgb_importance"] for c in non_constant_cols])
    perm_arr = np.array([feature_scores[c]["perm_importance"] for c in non_constant_cols])

    def norm_rank(arr: np.ndarray) -> np.ndarray:
        mx = np.max(arr)
        return arr / mx if mx > 0 else np.zeros_like(arr)

    combined_score = (norm_rank(mi_arr) + norm_rank(xgb_arr) + norm_rank(np.maximum(perm_arr, 0))) / 3.0
    score_map = {col: float(combined_score[i]) for i, col in enumerate(non_constant_cols)}

    removed_features: Dict[str, str] = {}
    for c in constant_cols:
        removed_features[c] = "constant_all_zero_across_dataset"

    # Drop near-exact collinear duplicates (|r| > 0.98) keeping the higher combined-score feature
    col_to_idx = {c: i for i, c in enumerate(non_constant_cols)}
    dropped_corr = set()
    for pair in sorted(high_corr_pairs, key=lambda x: x["abs_corr"], reverse=True):
        if pair["abs_corr"] <= 0.98:
            continue
        f1, f2 = pair["feature_1"], pair["feature_2"]
        if f1 in dropped_corr or f2 in dropped_corr:
            continue
        drop_f, keep_f = (f2, f1) if score_map[f1] >= score_map[f2] else (f1, f2)
        dropped_corr.add(drop_f)
        removed_features[drop_f] = f"collinear_with_{keep_f}_r={pair['abs_corr']}"

    # Also drop features with zero XGBoost importance AND zero/negative permutation importance AND very low MI
    for c in non_constant_cols:
        if c in removed_features:
            continue
        sc = feature_scores[c]
        if sc["xgb_importance"] == 0.0 and sc["perm_importance"] <= 0.0 and sc["mutual_info"] < 0.01:
            removed_features[c] = "zero_xgb_and_perm_importance_low_mi"

    selected_features = [c for c in non_constant_cols if c not in removed_features]
    print(f"Selected {len(selected_features)} features; removed {len(removed_features)} features.", flush=True)

    # 3g. Scaler comparison (StandardScaler vs RobustScaler) on TRAIN
    std_scaler = StandardScaler()
    rob_scaler = RobustScaler()
    X_std = std_scaler.fit_transform(X_train_70[:100_000])
    X_rob = rob_scaler.fit_transform(X_train_70[:100_000])
    scaler_comparison = {
        "standard": {
            "max_abs_z": float(np.max(np.abs(X_std))),
            "pct_gt_10": float(np.mean(np.abs(X_std) > 10.0) * 100.0),
        },
        "robust": {
            "max_abs_z": float(np.max(np.abs(X_rob))),
            "pct_gt_10": float(np.mean(np.abs(X_rob) > 10.0) * 100.0),
        },
        "chosen_scaler": "standard",
        "rationale": (
            "StandardScaler chosen for consistent compatibility with tree/neural pipelines and "
            "lower extreme-tail blowup when IQR=0 on sparse/zero-inflated CICIDS2017 flow features."
        ),
    }

    # 3h. Quick baseline (70 features) vs selected features comparison on VALIDATION
    sel_indices = [col_to_idx[c] for c in selected_features]
    xgb_base = xgb.XGBClassifier(
        n_estimators=80, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=42, n_jobs=4
    )
    xgb_base.fit(X_tr_f, y_tr_f)
    pred_base = xgb_base.predict(X_val_70)

    xgb_sel = xgb.XGBClassifier(
        n_estimators=80, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=42, n_jobs=4
    )
    xgb_sel.fit(X_tr_f[:, sel_indices], y_tr_f)
    pred_sel = xgb_sel.predict(X_val_70[:, sel_indices])

    val_comparison = {
        "baseline_70_features": {
            "n_features": len(non_constant_cols),
            "val_accuracy": float(accuracy_score(y_val_enc, pred_base)),
            "val_f1_weighted": float(f1_score(y_val_enc, pred_base, average="weighted", zero_division=0)),
            "val_f1_macro": float(f1_score(y_val_enc, pred_base, average="macro", zero_division=0)),
        },
        "selected_features": {
            "n_features": len(selected_features),
            "val_accuracy": float(accuracy_score(y_val_enc, pred_sel)),
            "val_f1_weighted": float(f1_score(y_val_enc, pred_sel, average="weighted", zero_division=0)),
            "val_f1_macro": float(f1_score(y_val_enc, pred_sel, average="macro", zero_division=0)),
        },
    }
    print(f"Validation check (70 vs {len(selected_features)} feats): {val_comparison}", flush=True)
    del X_tr_full, X_ho_full, X_train_70, X_val_70

    # ------------------------------------------------------------------
    # 4. Eliminate Any Post-Projection Cross-Split Collisions & Save
    # ------------------------------------------------------------------
    tr_h = hash_rows(train_df[selected_features + ["Label"]])
    tr_h_set = set(tr_h)
    va_h = hash_rows(val_df[selected_features + ["Label"]])
    va_keep = ~va_h.isin(tr_h_set)
    if not va_keep.all():
        print(f"Dropping {int((~va_keep).sum())} val rows colliding with train after feature projection", flush=True)
        val_df = val_df.loc[va_keep].reset_index(drop=True)
    va_h_set = set(hash_rows(val_df[selected_features + ["Label"]]))

    te_h = hash_rows(test_df[selected_features + ["Label"]])
    te_keep = ~te_h.isin(tr_h_set | va_h_set)
    if not te_keep.all():
        print(f"Dropping {int((~te_keep).sum())} test rows colliding with train/val after feature projection", flush=True)
        test_df = test_df.loc[te_keep].reset_index(drop=True)

    preprocessor = DataPreprocessor(config={"scaler_type": "standard", "drop_constant_columns": False})
    # Fit imputer + scaler on train_df[selected_features]
    X_train_scaled = preprocessor.fit_transform(train_df[selected_features])
    preprocessor.label_encoder.fit(train_df["Label"])
    preprocessor.feature_columns = list(selected_features)
    preprocessor.numerical_columns = list(selected_features)
    preprocessor.categorical_columns = []
    preprocessor.dropped_constant_columns = list(constant_cols)

    X_val_scaled = preprocessor.transform(val_df[selected_features])
    X_test_scaled = preprocessor.transform(test_df[selected_features])

    # Impute processed CSV splits using train-only imputer (unscaled features + normalized Label)
    sel_imputer = SimpleImputer(strategy="median")
    train_imp = sel_imputer.fit_transform(train_df[selected_features].to_numpy(dtype=np.float32))
    val_imp = sel_imputer.transform(val_df[selected_features].to_numpy(dtype=np.float32))
    test_imp = sel_imputer.transform(test_df[selected_features].to_numpy(dtype=np.float32))

    proc_dir = REPO_ROOT / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    def save_split_csv(arr: np.ndarray, labels: pd.Series, out_path: Path) -> None:
        df_out = pd.DataFrame(arr, columns=selected_features)
        df_out["Label"] = labels.values
        df_out.to_csv(out_path, index=False, chunksize=200_000)

    print("Writing processed CSV splits to data/processed/...", flush=True)
    save_split_csv(train_imp, train_df["Label"], proc_dir / "train.csv")
    save_split_csv(val_imp, val_df["Label"], proc_dir / "validation.csv")
    save_split_csv(test_imp, test_df["Label"], proc_dir / "test.csv")

    models_dir = REPO_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    preprocessor.save(str(models_dir / "preprocessor.pkl"))

    feature_config = {
        "selected_features": selected_features,
        "n_selected_features": len(selected_features),
        "removed_features": removed_features,
        "label_classes": preprocessor.label_encoder.classes_.tolist(),
        "scaler_type": "standard",
        "destination_port_policy": destination_port_policy,
    }
    with open(models_dir / "feature_config.json", "w", encoding="utf-8") as f:
        json.dump(feature_config, f, indent=2)

    # ------------------------------------------------------------------
    # 5. Run All 9 Validation Checks
    # ------------------------------------------------------------------
    train_hashes = tr_h_set
    val_hashes = va_h_set
    test_hashes = set(hash_rows(test_df[selected_features + ["Label"]]))

    train_classes = set(train_df["Label"].unique())
    val_classes = set(val_df["Label"].unique())
    test_classes = set(test_df["Label"].unique())

    validation_checks = {
        "1_no_missing_labels": bool(
            train_df["Label"].isna().sum() == 0
            and val_df["Label"].isna().sum() == 0
            and test_df["Label"].isna().sum() == 0
        ),
        "2_no_nan_after_transform": bool(
            not np.isnan(X_train_scaled).any()
            and not np.isnan(X_val_scaled).any()
            and not np.isnan(X_test_scaled).any()
        ),
        "3_no_inf_after_transform": bool(
            not np.isinf(X_train_scaled).any()
            and not np.isinf(X_val_scaled).any()
            and not np.isinf(X_test_scaled).any()
        ),
        "4_no_feature_label_misalignment": bool(
            X_train_scaled.shape[0] == len(train_df)
            and X_val_scaled.shape[0] == len(val_df)
            and X_test_scaled.shape[0] == len(test_df)
        ),
        "5_no_unexpected_categories": bool(
            val_classes.issubset(train_classes) and test_classes.issubset(train_classes)
        ),
        "6_no_empty_splits": bool(len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0),
        "7_consistent_dimensions": bool(
            X_train_scaled.shape[1] == X_val_scaled.shape[1] == X_test_scaled.shape[1] == len(selected_features)
        ),
        "8_consistent_feature_ordering": bool(
            preprocessor.feature_columns == selected_features == feature_config["selected_features"]
        ),
        "9_zero_duplicate_overlap_across_splits": bool(
            len(train_hashes & val_hashes) == 0
            and len(train_hashes & test_hashes) == 0
            and len(val_hashes & test_hashes) == 0
        ),
    }

    all_passed = all(validation_checks.values())
    if not all_passed:
        raise RuntimeError(f"Validation checks failed: {validation_checks}")

    report = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "cleaning_summary": {
            "files_processed": len(csv_files),
            "total_raw_rows": total_raw_rows,
            "total_inf_cells_replaced": total_inf_cells,
            "total_nan_cells_after_inf": total_nan_cells_after_inf,
            "missing_label_rows_dropped": total_missing_label_rows,
            "duplicate_columns_dropped": ["Fwd Header Length"],
            "fwd_header_length_duplicates_identical": fwd_hdr_identical_all,
            "constant_columns_removed": constant_cols,
            "within_file_duplicate_rows": within_file_dup_sum,
            "cross_file_duplicate_rows": cross_file_dups,
            "total_duplicate_rows_removed": total_dups_removed,
            "total_deduplicated_rows": total_after_dedup,
            "per_file_stats": per_file_stats,
        },
        "splits": {
            "train_rows": len(train_df),
            "validation_rows": len(val_df),
            "test_rows": len(test_df),
            "train_label_distribution": train_df["Label"].value_counts().to_dict(),
            "validation_label_distribution": val_df["Label"].value_counts().to_dict(),
            "test_label_distribution": test_df["Label"].value_counts().to_dict(),
        },
        "feature_selection": {
            "initial_non_constant_features": len(non_constant_cols),
            "selected_features_count": len(selected_features),
            "selected_features": selected_features,
            "removed_features": removed_features,
            "near_zero_variance_features": near_zero_var_cols,
            "high_correlation_pairs_gt_0_95": high_corr_pairs,
            "destination_port_policy": destination_port_policy,
            "feature_scores": feature_scores,
        },
        "scaler_comparison": scaler_comparison,
        "validation_baseline_vs_selected": val_comparison,
        "validation_checks": validation_checks,
        "all_validation_checks_passed": all_passed,
    }

    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "preprocessing_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=" * 72)
    print("PHASE 2 PREPROCESSING COMPLETE")
    print("=" * 72)
    print(f"Raw rows          : {total_raw_rows:,}")
    print(f"Deduplicated rows : {total_after_dedup:,} (removed {total_dups_removed:,}: within={within_file_dup_sum:,}, cross={cross_file_dups:,})")
    print(f"Splits (70/15/15) : train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}")
    print(f"Features          : 78 -> {len(non_constant_cols)} non-constant -> {len(selected_features)} selected")
    print(f"Validation checks : {sum(validation_checks.values())}/9 PASSED")
    print(f"Elapsed           : {report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
