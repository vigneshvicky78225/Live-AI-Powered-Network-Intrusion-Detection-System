# Machine Learning Pipeline & Evaluation Guide

This document explains the machine learning pipeline behind the **AI-Powered Network Intrusion Detection System (AI-NIDS)** in a clear, accessible way while preserving exact, verified numbers from our training and evaluation artifacts (`reports/dataset_analysis.json`, `reports/preprocessing_report.json`, `models/feature_config.json`, `models/autoencoder_threshold.json`, `models/ensemble_config.json`, `reports/evaluation_report.json`, and `reports/shap_explanations.json`).

---

## 1. Dataset: CICIDS2017

The system is trained and evaluated on the **CICIDS2017** benchmark dataset (Canadian Institute for Cybersecurity, UNB), stored as 8 CSV files in `MachineLearningCVE/`:

- **Total raw size**: 843.66 MB (884,645,759 bytes)
- **Total raw rows**: 2,830,743 network flows
- **Raw columns**: 79 (78 numerical flow features + 1 `Label` target column)
- **Classes**: 15 traffic categories (1 `BENIGN` + 14 attack types)

### Key Data Quality Challenges in Raw CICIDS2017

1. **Severe Class Imbalance**: `BENIGN` accounts for **80.300%** (2,273,097 rows), while some attacks are extremely rare:
   - `Heartbleed`: 11 rows (0.0004%)
   - `Web Attack - Sql Injection`: 21 rows (0.0007%)
   - `Infiltration`: 36 rows (0.0013%)
   - `Web Attack - XSS`: 652 rows (0.023%)
2. **Header Whitespace & Duplicate Column**: 65 of 79 headers contain leading/trailing spaces (including `' Label'`), and `Fwd Header Length` appears twice (at column indices 34 and 55).
3. **Corrupted Characters in Web Attack Labels**: Three Web Attack labels in the source CSVs contain the UTF-8 replacement character `\ufffd` (`Web Attack \ufffd Brute Force`, `Web Attack \ufffd XSS`, `Web Attack \ufffd Sql Injection`).
4. **Missing & Infinite Values**: 1,358 missing (`NaN`/empty) cells and 4,376 infinite (`Infinity`/`inf`) cells across the raw files.
5. **Exact Duplicate Flows**: 256,479 within-file exact duplicate rows (notably 25.26% in `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`).

---

## 2. Preprocessing & Feature Selection (`scripts/run_preprocessing.py`)

To prevent **data leakage** (information from validation/test sets influencing training decisions), all imputation, scaling, and feature selection steps were fitted **strictly on the training split**.

### Step-by-Step Cleaning & Splitting

1. **Header & Label Normalization**: Stripped whitespace from all headers, verified and dropped the duplicate `Fwd Header Length` column, and normalized `\ufffd` in Web Attack labels to `-` while preserving all 15 individual attack classes.
2. **Infinity & Numeric Coercion**: Replaced `±inf` / `'Infinity'` strings with `NaN` and coerced all 78 feature columns to numeric `float32`.
3. **Deduplication Before Splitting**: Removed **331,200** exact duplicate rows (`256,684` within-file + `74,516` cross-file), reducing `2,830,743` -> `2,499,543` unique flows.
4. **Constant Column Removal**: Dropped **8** all-zero constant columns (`Bwd PSH Flags`, `Bwd URG Flags`, `Fwd Avg Bytes/Bulk`, `Fwd Avg Packets/Bulk`, `Fwd Avg Bulk Rate`, `Bwd Avg Bytes/Bulk`, `Bwd Avg Packets/Bulk`, `Bwd Avg Bulk Rate`), leaving **70** non-constant features.
5. **Stratified 70 / 15 / 15 Split (`random_state=42`)**:
   - After feature selection (below), **38** post-projection cross-split hash collisions (16 validation, 22 test) were also removed so zero identical rows cross splits:
   - **Train**: `1,749,680` rows (`data/processed/train.csv`)
   - **Validation**: `374,915` rows (`data/processed/validation.csv`)
   - **Test (held-out)**: `374,910` rows (`data/processed/test.csv`)
6. **Imputation & Scaling (Train-Only)**:
   - Fitted `SimpleImputer(strategy='median')` and `StandardScaler` (`DataPreprocessor` in `models/preprocessor.pkl`) on `train` only.
   - `StandardScaler` was chosen over `RobustScaler` because many sparse/zero-inflated CICIDS2017 features have `IQR = 0`, causing `RobustScaler` to blow up extreme tails (`6.83%` of values `> 10` vs `0.066%` for `StandardScaler`).

### Training-Only Feature Selection (`70 -> 48` Features)

Using **only** `train` data, we evaluated:
- **Variance** and **Collinearity** (`|r| > 0.98` Pearson pairs)
- **Mutual Information** (`mutual_info_classif` on a 40k stratified train subsample)
- **XGBoost Feature Importance** and **Permutation Importance** (on an 80/20 held-out fold of `train`)

This removed **22** collinear or near-zero-signal features (total **30** removed including the 8 constant columns), yielding **48 ordered features** saved in `models/feature_config.json`.

> **`Destination Port` Audit**: `Destination Port` was retained because it carries strong discriminative signal for service-specific attacks (e.g., HTTP port 80, SSH port 22, FTP port 21). However, it is explicitly documented as a **port-memorization risk** if an attacker operates on non-standard ports.

---

## 3. Models, Training & Validation Tuning (`scripts/train.py`)

No test data (`test.csv`) was ever touched during training, hyperparameter tuning, or threshold selection.

### 1. Binary XGBoost (`models/xgboost_binary_model.pkl`)
- **Task**: Binary classification (`BENIGN = 0` vs `ATTACK = 1`).
- **Why**: High-accuracy first-stage gatekeeper that does not suffer from rare-class fragmentation.
- **Training**: `XGBClassifier` (`tree_method='hist'`, `eval_metric='logloss'`) with `scale_pos_weight` balancing and early stopping on `validation.csv`.

### 2. Multiclass XGBoost (`models/xgboost_model.pkl`)
- **Task**: 15-class classification (`BENIGN` + 14 specific attack families).
- **Class Imbalance Handling**: Uses `compute_sample_weight('balanced', y_train)` passed via `sample_weight` so rare attacks (e.g., `Bot`, `Infiltration`, `Web Attack`) receive higher training weight, with early stopping (`mlogloss`) on `validation.csv`.

### 3. Benign-Only Anomaly Autoencoder (`models/autoencoder_model.pt`)
- **Task**: Unsupervised anomaly detection (binary: normal vs anomalous).
- **Architecture**: Symmetric MLP encoder `[48 -> 32 -> 16 -> 8]` and decoder `[8 -> 16 -> 32 -> 48]` with `BatchNorm1d`, `ReLU`, and `Dropout(0.2)`.
- **Training**: Trained **only** on `1,451,576` `BENIGN` rows from `train.csv` and early-stopped on `311,037` `BENIGN` rows from `validation.csv` (best `val_loss = 0.3844` at epoch 18/20).
- **Threshold Tuning**: Tested candidate percentiles on `validation.csv` (`models/autoencoder_threshold.json`) and selected the **95th percentile** (`threshold = 1.040058`, `val_benign_fpr = 5.00%`, `val_f1_binary = 0.5677`).
- **Important Caveat**: `AnomalyAutoencoder.predict_proba()` applies a monotonic sigmoid around `threshold` to produce a `[0, 1]` `anomaly_score`. This is a **heuristic score, NOT a calibrated probability**, and the Autoencoder cannot classify specific attack families.

### 4. Hybrid Ensemble (`models/ensemble_config.json`)
- **Strategy (`hybrid_ids`)**: Combines Binary XGBoost `P(attack)`, Multiclass XGBoost `1 - P(BENIGN)`, and Autoencoder `anomaly_score` using validation-tuned weights:
  - `xgboost_binary`: **0.6**
  - `xgboost` (multiclass): **0.4**
  - `autoencoder`: **0.0**
  - Decision `threshold`: **0.7**
- **Honest Assessment**: Validation tuning assigned `0.0` weight to the Autoencoder because supervised XGBoost achieved far higher F1 (`0.9974` vs `0.5677`). Furthermore, on the test set, the Hybrid Ensemble achieves the **same** F1 (`0.9974`) as standalone Binary XGBoost—it does **not** outperform Binary XGBoost, though it unifies binary detection and multiclass labeling in one interface while keeping Autoencoder anomaly details visible.

---

## 4. Evaluation Metrics Explained (Beginner-Friendly)

Suppose we test 100 network flows: 90 are `BENIGN` and 10 are `ATTACK`.

- **Confusion Matrix**: A table counting **TP** (True Positive: attack caught), **TN** (True Negative: benign cleared), **FP** (False Positive: benign falsely flagged), and **FN** (False Negative: attack missed).
- **Accuracy**: `(TP + TN) / Total`. *Warning*: If 99% of traffic is benign, predicting "always benign" gives 99% accuracy while missing 100% of attacks!
- **Precision**: `TP / (TP + FP)` — *"When the IDS raises an alert, how often is it actually an attack?"* High precision = fewer false alarms.
- **Recall (Detection Rate)**: `TP / (TP + FN)` — *"Out of all real attacks, how many did the IDS catch?"* High recall = fewer missed intrusions.
- **F1-Score**: Harmonic mean of Precision and Recall (`2 * P * R / (P + R)`). Balances false alarms and missed attacks.
- **Macro F1 vs. Weighted F1**:
  - **Macro F1** averages F1 equally across all 15 classes (treating `Heartbleed` with 1 test sample the same as `DoS Hulk` with 25,928 samples). Great for spotting weak rare classes!
  - **Weighted F1** weights each class by its sample count (dominated by `BENIGN` and large DoS classes).
- **False Positive Rate (FPR)**: `FP / (FP + TN)` — percentage of normal traffic falsely flagged as an attack.
- **ROC-AUC**: Area under the Receiver Operating Characteristic curve (`1.0` = perfect ranking across all thresholds, `0.5` = random guessing).

---

## 5. Held-Out Test Set Results (`data/processed/test.csv`)

Evaluated once on **374,910** untouched test flows (`311,036` `BENIGN`, `63,874` `ATTACK`, `seed=42`).

### Binary Detection Comparison (`BENIGN` vs `ATTACK`)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|
| **Binary XGBoost** | **0.9991** | 0.9967 | **0.9981** | **0.9974** | **1.0000** | 0.0007 |
| Multiclass XGB (Benign vs Attack) | 0.9989 | 0.9937 | 0.9999 | 0.9968 | 1.0000 | 0.0013 |
| Autoencoder (Anomaly) | 0.8730 | 0.6720 | 0.4969 | 0.5714 | 0.8227 | 0.0498 |
| Hybrid Ensemble (`0.6/0.4/0.0`, `t=0.7`) | **0.9991** | **0.9968** | 0.9979 | **0.9974** | **1.0000** | **0.0007** |

### Multiclass XGBoost Per-Class Performance (15 Classes)

- **Overall Accuracy**: `0.9986` | **Macro F1**: `0.8760` | **Weighted F1**: `0.9986`

| Class | Precision | Recall | F1 | OvR FPR | Test Support |
|---|---:|---:|---:|---:|---:|
| `BENIGN` | 1.0000 | 0.9987 | 0.9993 | 0.00013 | 311,036 |
| `Bot` | 0.6651 | 0.9966 | **0.7978** | 0.00039 | 293 |
| `DDoS` | 0.9995 | 1.0000 | 0.9997 | 0.00003 | 19,203 |
| `DoS GoldenEye` | 0.9897 | 1.0000 | 0.9948 | 0.00004 | 1,539 |
| `DoS Hulk` | 0.9983 | 0.9996 | 0.9990 | 0.00012 | 25,928 |
| `DoS Slowhttptest` | 0.9762 | 0.9962 | 0.9861 | 0.00005 | 784 |
| `DoS slowloris` | 0.9926 | 0.9975 | 0.9950 | 0.00002 | 804 |
| `FTP-Patator` | 0.9989 | 1.0000 | 0.9994 | 0.00000 | 890 |
| `Heartbleed` | 1.0000 | 1.0000 | 1.0000 | 0.00000 | 1 |
| `Infiltration` | 0.8333 | 1.0000 | 0.9091 | 0.00000 | 5 |
| `PortScan` | 0.9883 | 0.9995 | 0.9939 | 0.00045 | 13,623 |
| `SSH-Patator` | 0.9979 | 1.0000 | 0.9990 | 0.00000 | 483 |
| `Web Attack - Brute Force` | 0.7277 | 0.7738 | 0.7500 | 0.00017 | 221 |
| `Web Attack - Sql Injection` | 0.3333 | 0.3333 | **0.3333** | 0.00001 | 3 |
| `Web Attack - XSS` | 0.3854 | 0.3814 | **0.3834** | 0.00016 | 97 |

### Honest Analysis of Weak & Rare Classes

- **`Web Attack - XSS` (F1 = `0.3834`, support = 97)** and **`Web Attack - Brute Force` (F1 = `0.7500`, support = 221)**: Look at the confusion matrix—58 of 97 `XSS` flows are misclassified as `Brute Force`, and 48 of 221 `Brute Force` flows are misclassified as `XSS`. Because CICIDS2017 only provides flow-level packet/timing statistics (not HTTP payloads), different web attacks over port 80/443 look very similar.
- **`Web Attack - Sql Injection` (F1 = `0.3333`, support = 3)** and **`Heartbleed` (F1 = `1.0000`, support = 1)**: With only 1–3 test samples, per-class metrics have very high statistical variance and should not be over-interpreted.
- **`Bot` (F1 = `0.7978`, precision = `0.6651`, recall = `0.9966`)**: Catches nearly all botnet flows (292/293), but 147 `BENIGN` flows are misclassified as `Bot`, lowering precision.

---

## 6. SHAP Explainability (`ml/explainability/shap_explainer.py`)

We use **`shap.TreeExplainer`** on the multiclass XGBoost model (`reports/shap_explanations.json`, computed on 1,000 stratified test samples):

- **How it works**: For a given flow and predicted class, SHAP computes how much each of the 48 features pushed the model's log-odds prediction **higher** (positive contributor) or **lower** (negative contributor) relative to a baseline expectation.
- **Top Global Features (Mean |SHAP|)**:
  1. `Init_Win_bytes_forward`: `1.50288`
  2. `Destination Port`: `1.29342`
  3. `Init_Win_bytes_backward`: `0.71638`
  4. `Bwd Packet Length Min`: `0.55538`
  5. `Bwd Packet Length Std`: `0.36010`
- **Non-Causality Warning**: SHAP values measure **statistical feature contribution to the model's output**, not causal proof of why an attack occurred.
- **Concurrency Limitation**: In `SHAPExplainer`, `self._lock` (`threading.Lock`) serializes `shap_values()` calls and `metadata['last_explanation']` updates to keep multi-threaded WSGI requests thread-safe, which caps single-worker SHAP throughput at ~40–45 req/s.

---

## 7. Live Flow Feature Extraction Compatibility (Phase 8)

- Live and PCAP-replayed flows collected by `NFStreamCollector` (`nfstream==6.6.0`) are mapped by `CICIDS2017FeatureExtractor` (`collectors/feature_extractor.py`) into the exact 48 `selected_features` schema and passed through the saved `DataPreprocessor.transform()` without refitting.
- Compatibility classification: **20 Exact**, **3 Equivalent** (`Fwd/Bwd Header Length`, `min_seg_size_forward`), **25 Approximate** (1 ms timestamp quantization on IAT/rates/Active-Idle + unique-packet dispersion without CICFlowMeter's packet-0 double-count), and **0 Unavailable** (see [FLOW_FEATURE_MAPPING.md](file:///home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main/docs/FLOW_FEATURE_MAPPING.md)).
- Controlled synthetic PCAP validation (`scripts/validate_stage8_7.py`) verifies end-to-end pipeline execution and remains strictly separate from formal offline CICIDS2017 test evaluation (`374,910` rows).
