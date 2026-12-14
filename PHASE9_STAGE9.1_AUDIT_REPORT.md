# Phase 9 — Stage 9.1: Dataset & Model Generalization Audit Report

**Audit Mode:** Strictly Read-Only (zero source files, model artifacts, datasets, configurations, or databases modified).  
**Project:** AI-Powered Network Intrusion Detection System (AI-NIDS)  
**Scope:** Establish an evidence-backed technical baseline covering existing datasets, trained models, 48-feature pipeline, data leakage, temporal evaluation feasibility, independent-dataset compatibility, destination-port dependence, rare attack coverage, and evaluation infrastructure prior to Stage 9.2.

---

## 1. Executive Summary

- **Verified Pipeline:** AI-NIDS has a complete, reproducible Phase 2–8 pipeline trained on **CICIDS2017** (`1,749,680` train / `374,915` validation / `374,910` test rows; **48** selected features; **15** classes) with frozen artifacts in `models/` (`xgboost_binary_model.pkl`, `xgboost_model.pkl`, `autoencoder_model.pt`, `ensemble_config.json`, `preprocessor.pkl`, `feature_config.json`).
- **Key Generalization Risks Identified:**
  1. **Severe Destination-Port Concentration (`High`):** `Destination Port` is the **#2 global SHAP feature** (`1.29342`), and **12 of 14 attack classes** in `data/processed/train.csv` are **100.0% concentrated on a single destination port** (e.g., `DoS Hulk`, `DoS GoldenEye`, `DoS Slowhttptest`, `DoS slowloris`, `Web Attack *` on port `80`; `FTP-Patator` on `21`; `SSH-Patator` on `22`; `Heartbleed` and `Infiltration` on `444`).
  2. **Temporal & Session Generalization Unverified (`High`):** Raw daily CSVs (`MachineLearningCVE/`) are no longer present on disk, and `data/processed/{train,validation,test}.csv` contain **no timestamps or source-day metadata** (`48` features + `Label`). The 70/15/15 split was a **global stratified random split** across all 8 days pooled together, distributing same-day/same-session attack flows across train, validation, and test.
  3. **Rare Attack Statistical Fragility (`High`):** Test support for `Heartbleed` (`1`), `Web Attack - Sql Injection` (`3`), `Infiltration` (`5`), and `Web Attack - XSS` (`97`, F1 `0.3834`) is too small for statistically reliable generalization claims.
  4. **Autoencoder Ensemble Non-Contribution (`Medium`):** Validation tuning assigned `autoencoder: 0.0` weight in `models/ensemble_config.json`; the autoencoder (test F1 `0.5714`, FPR `0.0498`) does not contribute to final ensemble decisions.
- **Recommended Independent Dataset for Stage 9.2:** **CSE-CIC-IDS2018** (`Adaptable` — shares the CICFlowMeter feature family, unlike UNSW-NB15 and CICIoT2023 which are `Not directly comparable`).

---

## 2. Repository Architecture Findings

```text
[CICIDS2017 Raw 8 CSVs (deleted post-Phase 2)]
        │  scripts/run_preprocessing.py (dedup -> 70/15/15 stratified split -> train-only MI/XGB/perm selection)
        ▼
[data/processed/{train,validation,test}.csv (48 features + Label)] + [models/preprocessor.pkl]
        │  scripts/train.py -> ml/training/trainer.py (ModelTrainer)
        ▼
[models/{xgboost_binary_model.pkl, xgboost_model.pkl, autoencoder_model.pt, ensemble_config.json}]
        │  scripts/evaluate.py -> reports/evaluation_report.{json,md}
        ▼
[ml/inference/model_manager.py (ModelManager)] -> [detection/detector.py (DetectionEngine)]
        │                                                   ▲
        ▼                                                   │
[app/routes/api.py (/api/v1/detect*, /api/v1/live/ingest)] ◄┴─ [collectors/nfstream_collector.py + feature_extractor.py]
```

- **Verified Production Core:** `ml/preprocessing/preprocessor.py`, `ml/models/{xgboost_classifier,autoencoder,ensemble}.py`, `ml/explainability/shap_explainer.py`, `ml/inference/{model_manager,predictor,profiles}.py`, `detection/{detector,live_ingestion}.py`, `collectors/{nfstream_collector,feature_extractor,flow_buffer,config,models}.py`, `app/` routes & SQLAlchemy models (`164 passed` in `pytest`).
- **Experimental / Unintegrated Modules:** `ml/models/{lstm_detector,gnn_detector}.py`, `federated/`, `response/`, `intelligence/` (not part of the evaluated Phase 3–8 detection pipeline).

---

## 3. Dataset Inventory

| Dataset / File | Format | Rows | Columns | Labels / Classes | Timestamps? | Status on Disk |
|---|---|---:|---:|---|---|---|
| `data/processed/train.csv` | CSV (471 MB) | 1,749,680 | 49 (48 + `Label`) | 15 CICIDS2017 classes (`BENIGN` + 14 attacks) | **No** | Present |
| `data/processed/validation.csv` | CSV (101 MB) | 374,915 | 49 (48 + `Label`) | 15 CICIDS2017 classes | **No** | Present |
| `data/processed/test.csv` | CSV (101 MB) | 374,910 | 49 (48 + `Label`) | 15 CICIDS2017 classes | **No** | Present |
| `data/datasets/sample_traffic.csv` | CSV (2.1 KB) | 20 data rows | 10 (`timestamp,src_ip,...,label`) | `BENIGN`, `DDoS`, `Brute_Force`, `Port_Scan`, `Data_Exfiltration`, `C2_Beacon` | Yes (toy) | Present (demo only; incompatible schema) |
| `MachineLearningCVE/*.csv` (8 daily CICIDS2017 CSVs) | CSV (843.66 MB) | 2,830,743 raw | 79 (78 + `Label`) | 15 classes | **No** (`reports/dataset_analysis.txt`: 78 numeric features + `Label`) | **Absent** (removed after Phase 2; metadata preserved in `reports/dataset_analysis.txt` & `preprocessing_report.json`) |

- **CICIDS2017 Quality Summary (from `reports/preprocessing_report.json`):** `2,830,743` raw rows -> `4,376` Inf cells replaced (`5,734` NaNs imputed on train-only medians) -> `331,200` exact duplicates removed (`256,684` within-file + `74,516` cross-file) -> `2,499,543` deduplicated rows (`2,499,505` across splits).

---

## 4. Existing Model Inventory

Verified directly by loading `models/` artifacts in read-only mode (`python -B`):

| Artifact | Type | Task | Input Dim | Preprocessing | Output / Threshold | Independent Eval? |
|---|---|---|---:|---|---|---|
| `models/xgboost_binary_model.pkl` | `XGBoostClassifier` | Binary (`BENIGN=0`, `ATTACK=1`) | 48 | `preprocessor.pkl` (`SimpleImputer` + `StandardScaler`) | Probabilities `(N, 2)` | Yes |
| `models/xgboost_model.pkl` | `XGBoostClassifier` | 15-class (`BENIGN` + 14 attacks) | 48 | `preprocessor.pkl` | Probabilities `(N, 15)` | Yes |
| `models/autoencoder_model.pt` | `AnomalyAutoencoder` (`48->32->16->8->16->32->48`) | Unsupervised Benign-only anomaly | 48 | `preprocessor.pkl` | MSE reconstruction error (`threshold = 1.040058` @ 95th val benign pct). **Not a calibrated probability.** | Yes |
| `models/ensemble_config.json` | `EnsembleDetector` (`hybrid_ids`) | Hybrid binary + multiclass | 48 | Combines loaded models | `xgboost_binary=0.6`, `xgboost=0.4`, **`autoencoder=0.0`**, `threshold=0.7`. Autoencoder does **not** contribute to ensemble prediction. | Yes |
| `models/preprocessor.pkl` | `DataPreprocessor` | Imputation + scaling | 48 | `SimpleImputer(median)` + `StandardScaler` fitted on `train.csv` | `(N, 48)` `float64` | Required by all models |

---

## 5. Exact 48-Feature Schema

Verified 100% identical ordering between `models/feature_config.json` (`selected_features`) and `models/preprocessor.pkl` (`feature_columns`):

1. `Destination Port`, 2. `Total Length of Fwd Packets`, 3. `Total Length of Bwd Packets`, 4. `Fwd Packet Length Max`, 5. `Fwd Packet Length Min`, 6. `Fwd Packet Length Mean`, 7. `Fwd Packet Length Std`, 8. `Bwd Packet Length Min`, 9. `Bwd Packet Length Mean`, 10. `Bwd Packet Length Std`, 11. `Flow Bytes/s`, 12. `Flow IAT Mean`, 13. `Flow IAT Std`, 14. `Flow IAT Min`, 15. `Fwd IAT Total`, 16. `Fwd IAT Mean`, 17. `Fwd IAT Std`, 18. `Fwd IAT Max`, 19. `Fwd IAT Min`, 20. `Bwd IAT Total`, 21. `Bwd IAT Mean`, 22. `Bwd IAT Std`, 23. `Bwd IAT Max`, 24. `Bwd IAT Min`, 25. `Fwd PSH Flags`, 26. `Fwd Header Length`, 27. `Bwd Header Length`, 28. `Fwd Packets/s`, 29. `Bwd Packets/s`, 30. `Min Packet Length`, 31. `Packet Length Std`, 32. `Packet Length Variance`, 33. `FIN Flag Count`, 34. `PSH Flag Count`, 35. `ACK Flag Count`, 36. `URG Flag Count`, 37. `Down/Up Ratio`, 38. `Average Packet Size`, 39. `Init_Win_bytes_forward`, 40. `Init_Win_bytes_backward`, 41. `act_data_pkt_fwd`, 42. `min_seg_size_forward`, 43. `Active Mean`, 44. `Active Std`, 45. `Active Max`, 46. `Active Min`, 47. `Idle Mean`, 48. `Idle Std`.

---

## 6. Feature Pipeline Audit

1. **Uniform 48-Feature Usage:** All 3 trained models (`xgboost_binary`, `xgboost_multiclass`, `autoencoder`) consume the exact same 48 features in identical order.
2. **No Label-Derived Features:** All 48 features are flow-level network statistics; none are derived from target labels.
3. **Indirect Category Disclosure & Capture Environment Dependence:**
   - `Destination Port` directly correlates with specific attack scenarios (`444` -> `Heartbleed`/`Infiltration`; `21` -> `FTP-Patator`; `22` -> `SSH-Patator`; `80` -> `DoS`/`DDoS`/`Web Attack`).
   - `Init_Win_bytes_forward`, `Init_Win_bytes_backward`, and `min_seg_size_forward` reflect OS/tool TCP stack fingerprints in the UNB CIC testbed.
   - Live collector parity (`collectors/feature_extractor.py`): `20 Exact`, `3 Equivalent`, `25 Approximate` (1 ms timestamp quantization + unique-packet dispersion), `0 Unavailable`.
4. **No Preprocessing Leakage:** `SimpleImputer` and `StandardScaler` were fitted exclusively on `train.csv` (`1,749,680` rows), and `DetectionEngine._dict_to_array()` enforces strict 48-feature presence and finiteness without refitting.

---

## 7. Training & Evaluation Methodology

- **Splitting (`scripts/run_preprocessing.py`):** Global deduplication (`2,830,743` -> `2,499,543` rows) followed by two-stage `train_test_split(..., stratify=y, random_state=42)` into **70% train / 15% validation / 15% test**.
- **Feature Selection (`scripts/run_preprocessing.py`):** Variance, correlation, 40k stratified Mutual Information, 200k XGBoost importance, and 15k permutation importance executed **strictly on `train_df`**.
- **Model Selection & Tuning (`ml/training/trainer.py`):** Hyperparameters, autoencoder threshold (`1.040058`), and ensemble weights (`0.6 / 0.4 / 0.0`) were tuned on `validation.csv`; `test.csv` was evaluated once in `scripts/evaluate.py`.

---

## 8. Data Leakage Assessment

| Leakage Vector | Classification | Evidence |
|---|---|---|
| Exact duplicate rows across splits | **No evidence found** | Global deduplication removed `331,200` duplicates *before* splitting; `preprocessing_report.json` check `9_zero_duplicate_overlap_across_splits: true`. |
| Train/test preprocessing or feature-selection leakage | **No evidence found** | `SimpleImputer`, `StandardScaler`, MI, XGBoost, and permutation importance all ran on `train_df` only (`scripts/run_preprocessing.py`). |
| Test-set hyperparameter / threshold tuning | **No evidence found** | `scripts/train.py` only reads `train.csv` and `validation.csv`; `test.csv` is used only in `scripts/evaluate.py`. |
| **Same-session / same-day correlated flows across splits** | **Potential leakage (`High`)** | Random stratified splitting pooled all 8 daily CSVs (`Monday`–`Friday`), so near-duplicate flows from the **same attack burst / capture session** (differing slightly in IAT/bytes) appear in both `train.csv` and `test.csv`. |
| **Port-to-attack memorization** | **Potential leakage (`High`)** | 12/14 attack classes are 100% bound to a single port (`80`, `21`, `22`, `444`) in `train.csv` and `test.csv`. |

---

## 9. Temporal Generalization Feasibility

- **Available Temporal Information:** **None** in `data/processed/{train,validation,test}.csv` (48 flow features + `Label` only; no timestamps, no source-day IDs, no flow IDs). Furthermore, `MachineLearningCVE/` is absent on disk, and `reports/dataset_analysis.txt` confirms the original 8 `MachineLearningCVE` CSVs also had 78 numeric features + `Label` without a `Timestamp` column (only filename-level day/session grouping).
- **Feasibility:** **Not feasible** on the current processed artifacts without re-acquiring the original daily CSVs (or timestamped CICIDS2017/TrafficLabelling CSVs) and preserving day/session identifiers. Even then, CICIDS2017 attack categories are **disjoint across days** (e.g., `Patator` only on Tuesday; `DoS` only on Wednesday; `Web Attacks` & `Infiltration` only on Thursday; `DDoS`, `PortScan`, `Bot` only on Friday), meaning a train-Mon–Thu / test-Fri split would test **unseen attack families** (zero-day binary detection) rather than same-class multiclass accuracy!

---

## 10. Independent Dataset Compatibility Matrix

| Dataset | Feature compatibility | Label compatibility | Mapping required | Evaluation feasibility | Recommendation |
|---|---|---|---|---|---|
| **CSE-CIC-IDS2018** | **B. Adaptable** (~48/48 CICFlowMeter features present under abbreviated column names) | **Adaptable** (`Benign`, `DoS attacks-*`, `DDOS attack-*`, `FTP/SSH-BruteForce`, `Brute Force -Web/XSS`, `SQL Injection`, `Infilteration`, `Bot`) | Documented column-rename map + label taxonomy map + unit/sentinel verification (`Init_Win`, binary flag `{0,1}` vs counts) | **High** — evaluates real cross-environment & cross-year generalization without retraining | **Recommended for Stage 9.2** |
| **UNSW-NB15** | **C. Not directly comparable** (Argus/Zeek features; lacks ~35+ CICFlowMeter directional length/IAT/Active-Idle/flag features; different units) | Different taxonomy (`Fuzzers`, `Exploits`, `Generic`, `Reconnaissance`, `Shellcode`, `Worms`, `Backdoors`, `Analysis`) | Would require fabricating missing columns or retraining | **Not valid** for evaluating the frozen 48-feature CICIDS2017 models | **Do not use** for frozen-model eval |
| **CICIoT2023** | **C. Not directly comparable** (packet-window features, lacks directional Fwd/Bwd splits, IAT stats, TCP windows, Active/Idle) | IoT-specific taxonomy (Mirai, DDoS/DoS variants, Spoofing, Recon) | Would require fabricating ~30+ missing features | **Not valid** for evaluating the frozen 48-feature CICIDS2017 models | **Do not use** for frozen-model eval |

---

## 11. Destination-Port Dependence Assessment

Measured directly on `data/processed/train.csv` (`1,749,680` rows):

- **Global Importance:** `Destination Port` is **Rank #2** in `reports/evaluation_report.md` (`Mean |SHAP| = 1.29342`).
- **Observed Port Concentration:**
  - `BENIGN` (`n=1,451,576`): `49,727` unique ports (`53: 41.4%`, `443: 22.6%`, `80: 10.4%`).
  - `PortScan` (`n=63,573`): `1,000` unique ports (`80: 0.4%`, `21: 0.3%`, `22: 0.3%`).
  - `Bot` (`n=1,367`): `497` unique ports (`8080: 63.7%`).
  - **100% single-port classes (`12/14` attacks):** `DDoS` (`89,611`, `100.0%` port `80` across 4 ports), `DoS Hulk` (`120,994`, port `80`), `DoS GoldenEye` (`7,197`, port `80`), `DoS Slowhttptest` (`3,660`, port `80`), `DoS slowloris` (`3,762`, port `80`), `Web Attack - Brute Force` (`1,029`, port `80`), `Web Attack - XSS` (`457`, port `80`), `Web Attack - Sql Injection` (`15`, port `80`), `SSH-Patator` (`2,253`, port `22`), `FTP-Patator` (`4,153`, `100.0%` port `21`), `Infiltration` (`25`, port `444`), `Heartbleed` (`8`, port `444`).
- **Recommended Stage 9.2+ Experiments:** (1) Destination-port ablation (masking/imputing `Destination Port` at inference or retraining without it), (2) Port-group evaluation (port `80` vs non-`80`, unseen ports), (3) Cross-dataset port-shift evaluation on CSE-CIC-IDS2018.

---

## 12. Rare Attack Category Assessment

From `reports/evaluation_report.md` (`test.csv`, `374,910` rows; overall accuracy `0.9986`, Macro F1 `0.8760`):

| Rare Class | Train Support | Test Support | Test Precision | Test Recall | Test F1 | Reliability Assessment |
|---|---:|---:|---:|---:|---:|---|
| `Heartbleed` | 8 | 1 | 1.0000 | 1.0000 | 1.0000 | **Insufficient** (1 test sample; cannot support generalization claims) |
| `Web Attack - Sql Injection` | 15 | 3 | 0.3333 | 0.3333 | **0.3333** | **Insufficient & Weak** (3 test samples; 1/3 correct) |
| `Infiltration` | 25 | 5 | 0.8333 | 1.0000 | 0.9091 | **Insufficient** (5 test samples) |
| `Web Attack - XSS` | 457 | 97 | 0.3854 | 0.3814 | **0.3834** | **Weak** (severe confusion with `Web Attack - Brute Force` / `BENIGN`) |
| `Web Attack - Brute Force` | 1,029 | 221 | 0.7277 | 0.7738 | 0.7500 | **Moderate-Low** |
| `Bot` | 1,367 | 293 | 0.6651 | 0.9966 | 0.7978 | **Moderate** (high recall, lower precision) |

---

## 13. Existing Evaluation Infrastructure

- **Reusable (`scripts/evaluate.py`):** `_binary_metrics()` (accuracy, precision, recall, F1, FPR, TN/FP/FN/TP, ROC-AUC, PR-AUC), `_multiclass_metrics()` (accuracy, macro/weighted F1, per-class P/R/F1/support/OvR FPR, confusion matrix), JSON/MD report generation.
- **Missing Capabilities for Stage 9.2:**
  1. Independent external dataset loader & schema validator.
  2. Documented feature-name & label-taxonomy mapping adapter (e.g. CSE-CIC-IDS2018 -> CICIDS2017 48-feature schema).
  3. Port-ablation / port-group slicing evaluation harness.
  4. Cross-dataset comparison reporting without retraining.

---

## 14. Identified Limitations & Risks

| Finding | Severity | Rationale |
|---|---|---|
| 12/14 attack classes 100% bound to single `Destination Port` (#2 SHAP feature) | **High** | Model may fail when attacks occur on non-standard ports or benign services run on `80`/`444`/`8080`. |
| Random stratified split across pooled 8-day CICIDS2017 flows; no timestamps/days in processed CSVs | **High** | Same-session near-duplicate flows inflate test metrics (`0.9991` binary acc); temporal generalization cannot be measured on current files. |
| Rare attack classes (`Heartbleed` n=1, `Sql Injection` n=3, `Infiltration` n=5, `XSS` F1=0.3834) | **High** | Cannot claim reliable multiclass detection on rare web/infiltration attacks. |
| `MachineLearningCVE/` raw CSVs absent on disk | **Medium** | Re-running `scripts/run_preprocessing.py` requires re-downloading CICIDS2017 CSVs. |
| Autoencoder tuned weight = `0.0` in ensemble; F1 = `0.5714` | **Medium** | Unsupervised anomaly branch adds no gain to the hybrid decision rule. |
| `sample_traffic.csv` is a 20-row toy file with 10 columns | **Low** | Cannot be used for ML evaluation (documentation/demo artifact only). |

---

## 15. Recommendations for Stage 9.2

1. **Select CSE-CIC-IDS2018** as the primary independent evaluation dataset (`Adaptable`, same CICFlowMeter feature family, includes `Timestamp` and distinct capture environment).
2. **Build a dedicated read-only evaluation adapter (`scripts/evaluate_external.py`)** that maps CSE-CIC-IDS2018 column names and attack labels to the frozen 48-feature schema without modifying `models/*.pkl` or `preprocessor.pkl`.
3. **Verify semantic parity** on CSE-CIC-IDS2018 before scoring (specifically checking `{FIN,PSH,ACK,URG} Flag Count` binary `{0,1}` vs integer count encoding, `Init_Win_bytes_*` `-1` sentinels, and `Inf`/`NaN` handling).
4. **Include Destination-Port ablation & port-group evaluation** alongside cross-dataset evaluation to separate true behavioral flow generalization from port memorization.

---

## 16. Files and Artifacts Inspected

- `models/`: `feature_config.json`, `preprocessor.pkl`, `xgboost_binary_model.pkl`, `xgboost_model.pkl`, `autoencoder_model.pt`, `autoencoder_config.json`, `autoencoder_threshold.json`, `ensemble_config.json`, `training_report.json`
- `reports/`: `dataset_analysis.txt`, `preprocessing_report.json`, `evaluation_report.md`
- `data/`: `data/processed/{train,validation,test}.csv`, `data/datasets/sample_traffic.csv`
- `scripts/`: `run_preprocessing.py`, `train.py`, `evaluate.py`

## 17. Commands Executed (All Read-Only)

- `ls -lh MachineLearningCVE/ data/datasets/ data/processed/ models/ reports/`
- `.venv/bin/python -B -c '...'` (inspect `sample_traffic.csv` and `data/processed/*.csv` headers/timestamps)
- `.venv/bin/python -B -c '...'` (measure `Destination Port` distribution per class in `data/processed/train.csv`)
- `.venv/bin/python -B -c '...'` (load `preprocessor.pkl`, `xgboost_binary_model.pkl`, `xgboost_model.pkl`, `autoencoder_model.pt` to verify shapes/classes)

## 18. Inspection Limitations and Unresolved Questions

- **Raw `MachineLearningCVE/` Absence:** The 8 original daily CSV files are no longer present on disk; all raw-data statistics in this report are verified from `reports/dataset_analysis.txt` and `reports/preprocessing_report.json`.
- **External Datasets Not Downloaded:** Per Stage 9.1 read-only rules, CSE-CIC-IDS2018, UNSW-NB15, and CICIoT2023 were assessed from documented schemas/tools without downloading external files.
