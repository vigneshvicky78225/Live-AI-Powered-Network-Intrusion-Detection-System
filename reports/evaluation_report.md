# Phase 3 Model Evaluation Report

- **Generated**: 2026-12-10T00:04:33.463144
- **Dataset**: `/home/vicky/Downloads/Final_Year_Project/AI-Powered-Network-Intrusion-Detection-System-main/data/processed/test.csv` (374,910 rows, 48 features, 15 classes)
- **Class Balance (Test)**: 311,036 BENIGN / 63,874 ATTACK
- **Seed**: 42
- **Packages**: Python 3.12.16, xgboost 2.1.4, torch 2.15.0+cu132, shap 0.49.1, scikit-learn 1.9.1

## Binary Detection Comparison (BENIGN vs ATTACK)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Binary XGBoost | 0.9991 | 0.9967 | 0.9981 | 0.9974 | 1.0000 | 0.0007 |
| Multiclass XGB (Benign vs Attack) | 0.9989 | 0.9937 | 0.9999 | 0.9968 | 1.0000 | 0.0013 |
| Autoencoder (Anomaly) | 0.8730 | 0.6720 | 0.4969 | 0.5714 | 0.8227 | 0.0498 |
| Hybrid Ensemble | 0.9991 | 0.9968 | 0.9979 | 0.9974 | 1.0000 | 0.0007 |

> **Autoencoder Note**: The Anomaly Autoencoder is an unsupervised binary anomaly detector trained on BENIGN traffic only. Its reconstruction error is not a calibrated probability and it does not perform multiclass attack classification.

## Multiclass XGBoost Per-Class Performance

- **Accuracy**: 0.9986 | **Macro F1**: 0.8760 | **Weighted F1**: 0.9986

| Class | Precision | Recall | F1 | OvR FPR | Support |
|---|---:|---:|---:|---:|---:|
| BENIGN | 1.0000 | 0.9987 | 0.9993 | 0.00013 | 311,036 |
| Bot | 0.6651 | 0.9966 | 0.7978 | 0.00039 | 293 |
| DDoS | 0.9995 | 1.0000 | 0.9997 | 0.00003 | 19,203 |
| DoS GoldenEye | 0.9897 | 1.0000 | 0.9948 | 0.00004 | 1,539 |
| DoS Hulk | 0.9983 | 0.9996 | 0.9990 | 0.00012 | 25,928 |
| DoS Slowhttptest | 0.9762 | 0.9962 | 0.9861 | 0.00005 | 784 |
| DoS slowloris | 0.9926 | 0.9975 | 0.9950 | 0.00002 | 804 |
| FTP-Patator | 0.9989 | 1.0000 | 0.9994 | 0.00000 | 890 |
| Heartbleed | 1.0000 | 1.0000 | 1.0000 | 0.00000 | 1 |
| Infiltration | 0.8333 | 1.0000 | 0.9091 | 0.00000 | 5 |
| PortScan | 0.9883 | 0.9995 | 0.9939 | 0.00045 | 13,623 |
| SSH-Patator | 0.9979 | 1.0000 | 0.9990 | 0.00000 | 483 |
| Web Attack - Brute Force | 0.7277 | 0.7738 | 0.7500 | 0.00017 | 221 |
| Web Attack - Sql Injection | 0.3333 | 0.3333 | 0.3333 | 0.00001 | 3 |
| Web Attack - XSS | 0.3854 | 0.3814 | 0.3834 | 0.00016 | 97 |

## Top 10 Global SHAP Feature Contributions (Held-Out Test Sample)

> **Explainability Note**: SHAP values measure feature contribution to the model prediction, not causal root-cause proof.

| Rank | Feature | Mean \|SHAP\| |
|---:|---|---:|
| 1 | `Init_Win_bytes_forward` | 1.50288 |
| 2 | `Destination Port` | 1.29342 |
| 3 | `Init_Win_bytes_backward` | 0.71638 |
| 4 | `Bwd Packet Length Min` | 0.55538 |
| 5 | `Bwd Packet Length Std` | 0.36010 |
| 6 | `Bwd Packet Length Mean` | 0.31920 |
| 7 | `min_seg_size_forward` | 0.30673 |
| 8 | `Fwd IAT Total` | 0.26301 |
| 9 | `Active Min` | 0.22567 |
| 10 | `Flow IAT Min` | 0.20588 |
