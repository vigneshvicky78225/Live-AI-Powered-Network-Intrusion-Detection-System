"""
AI-NIDS ML Preprocessing Pipeline
Data preprocessing and feature engineering for network intrusion detection
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler, RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from typing import Tuple, List, Dict, Optional, Union
import pickle
import os
import logging

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Comprehensive data preprocessing pipeline for network traffic data.
    Handles CICIDS2017 and UNSW-NB15 datasets.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.scaler_type: str = self.config.get('scaler_type', 'standard').lower()
        self.scaler = self._create_scaler(self.scaler_type)
        self.label_encoder = LabelEncoder()
        self.imputer = SimpleImputer(strategy='median')
        self.feature_columns: List[str] = []
        self.categorical_columns: List[str] = []
        self.numerical_columns: List[str] = []
        self.dropped_constant_columns: List[str] = []
        self.cleaning_stats: Dict = {}
        self.fitted = False
        
        # Default feature columns (CICIDS2017 compatible)
        self.default_features = [
            'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
            'Total Length of Fwd Packets', 'Total Length of Bwd Packets',
            'Fwd Packet Length Max', 'Fwd Packet Length Min', 'Fwd Packet Length Mean',
            'Bwd Packet Length Max', 'Bwd Packet Length Min', 'Bwd Packet Length Mean',
            'Flow Bytes/s', 'Flow Packets/s', 'Flow IAT Mean', 'Flow IAT Std',
            'Flow IAT Max', 'Flow IAT Min', 'Fwd IAT Total', 'Fwd IAT Mean',
            'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min', 'Bwd IAT Total',
            'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min',
            'Fwd PSH Flags', 'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags',
            'Fwd Header Length', 'Bwd Header Length', 'Fwd Packets/s', 'Bwd Packets/s',
            'Min Packet Length', 'Max Packet Length', 'Packet Length Mean',
            'Packet Length Std', 'Packet Length Variance', 'FIN Flag Count',
            'SYN Flag Count', 'RST Flag Count', 'PSH Flag Count', 'ACK Flag Count',
            'URG Flag Count', 'CWE Flag Count', 'ECE Flag Count', 'Down/Up Ratio',
            'Average Packet Size', 'Avg Fwd Segment Size', 'Avg Bwd Segment Size',
            'Fwd Avg Bytes/Bulk', 'Fwd Avg Packets/Bulk', 'Fwd Avg Bulk Rate',
            'Bwd Avg Bytes/Bulk', 'Bwd Avg Packets/Bulk', 'Bwd Avg Bulk Rate',
            'Subflow Fwd Packets', 'Subflow Fwd Bytes', 'Subflow Bwd Packets',
            'Subflow Bwd Bytes', 'Init_Win_bytes_forward', 'Init_Win_bytes_backward',
            'act_data_pkt_fwd', 'min_seg_size_forward', 'Active Mean', 'Active Std',
            'Active Max', 'Active Min', 'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min'
        ]
        
    def load_dataset(self, file_path: str, dataset_type: str = 'cicids') -> pd.DataFrame:
        """
        Load dataset from CSV file.
        
        Args:
            file_path: Path to the CSV file
            dataset_type: Type of dataset ('cicids' or 'unsw')
            
        Returns:
            Loaded DataFrame
        """
        logger.info(f"Loading dataset from {file_path}")
        
        try:
            # Try different encodings
            for encoding in ['utf-8', 'latin-1', 'iso-8859-1']:
                try:
                    df = pd.read_csv(file_path, encoding=encoding, low_memory=False)
                    break
                except UnicodeDecodeError:
                    continue
            
            # Clean column names
            df.columns = df.columns.str.strip()
            
            logger.info(f"Loaded {len(df)} samples with {len(df.columns)} features")
            return df
            
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            raise
    
    @staticmethod
    def _create_scaler(scaler_type: str):
        """Create scaler instance from scaler_type ('standard', 'robust', 'minmax')."""
        scaler_map = {
            'standard': StandardScaler,
            'robust': RobustScaler,
            'minmax': MinMaxScaler,
        }
        if scaler_type not in scaler_map:
            raise ValueError(
                f"Unsupported scaler_type '{scaler_type}'. Choose from {list(scaler_map.keys())}."
            )
        return scaler_map[scaler_type]()

    def _deduplicate_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Strip column whitespace and deterministically drop duplicate columns."""
        df = df.copy()
        df.columns = df.columns.astype(str).str.strip()

        duplicated_mask = df.columns.duplicated(keep='first')
        if duplicated_mask.any():
            dup_names = df.columns[duplicated_mask].tolist()
            # Check if duplicates are identical for logging
            for name in dict.fromkeys(dup_names):
                cols = df.loc[:, df.columns == name]
                if cols.shape[1] > 1:
                    is_identical = cols.iloc[:, 0].equals(cols.iloc[:, 1])
                    logger.info(
                        f"Dropping duplicate column '{name}' (identical={is_identical})"
                    )
            df = df.loc[:, ~duplicated_mask]
            self.cleaning_stats['duplicate_columns_dropped'] = dup_names
        else:
            self.cleaning_stats['duplicate_columns_dropped'] = []

        return df

    @staticmethod
    def normalize_labels(labels: Union[pd.Series, np.ndarray, List[str]]) -> Union[pd.Series, np.ndarray]:
        """
        Normalize label strings while preserving all individual attack categories.
        Strips whitespace and fixes UTF-8 replacement characters in Web Attack labels.
        """
        is_series = isinstance(labels, pd.Series)
        series = labels.copy() if is_series else pd.Series(labels)

        normalized = series.astype(str).str.strip()
        # Normalize Web Attack replacement / dash characters
        normalized = normalized.str.replace('\ufffd', '-', regex=False)
        normalized = normalized.str.replace('–', '-', regex=False)
        normalized = normalized.str.replace('—', '-', regex=False)
        normalized = normalized.str.replace(r'\s+-\s+', ' - ', regex=True)
        normalized = normalized.str.replace(r'\s+', ' ', regex=True).str.strip()

        # Explicit canonical mappings for Web Attack variants
        web_attack_map = {
            'Web Attack - Brute Force': 'Web Attack - Brute Force',
            'Web Attack Brute Force': 'Web Attack - Brute Force',
            'Web Attack - XSS': 'Web Attack - XSS',
            'Web Attack XSS': 'Web Attack - XSS',
            'Web Attack - Sql Injection': 'Web Attack - Sql Injection',
            'Web Attack Sql Injection': 'Web Attack - Sql Injection',
        }
        normalized = normalized.replace(web_attack_map)

        return normalized if is_series else normalized.to_numpy()

    def clean_data(
        self,
        df: pd.DataFrame,
        drop_constant: Optional[bool] = None,
        drop_duplicates: bool = True
    ) -> pd.DataFrame:
        """
        Clean the dataset by handling whitespace/duplicate headers, missing values,
        infinite values, numeric coercion, and optional constant column removal.
        
        Args:
            df: Input DataFrame
            drop_constant: Whether to drop constant/empty feature columns (defaults to config)
            drop_duplicates: Whether to drop duplicate rows
            
        Returns:
            Cleaned DataFrame
        """
        logger.info("Cleaning data...")
        self.cleaning_stats = {
            'initial_rows': int(len(df)),
            'initial_cols': int(df.shape[1]),
        }

        # Strip whitespace and deduplicate headers (e.g., Fwd Header Length)
        df = self._deduplicate_columns(df)

        # Replace infinite values (numeric and string representations) with NaN
        inf_values = [np.inf, -np.inf, 'Infinity', '-Infinity', 'inf', '-inf', 'INF', '-INF']
        inf_count = int(df.isin(inf_values).sum().sum())
        df = df.replace(inf_values, np.nan)
        self.cleaning_stats['inf_replaced'] = inf_count

        # Coerce non-label object columns to numeric when possible
        label_candidates = {'Label', 'label', 'attack_cat', 'Attack', 'class'}
        for col in df.columns:
            if col in label_candidates:
                df[col] = self.normalize_labels(df[col])
            elif df[col].dtype == object:
                coerced = pd.to_numeric(df[col], errors='coerce')
                # Apply coercion if column is mostly numeric or empty
                non_null = df[col].notna().sum()
                if non_null == 0 or coerced.notna().sum() >= non_null * 0.5:
                    df[col] = coerced

        # Remove duplicate rows
        if drop_duplicates:
            initial_rows = len(df)
            df = df.drop_duplicates()
            dups_removed = int(initial_rows - len(df))
            self.cleaning_stats['duplicates_removed'] = dups_removed
            logger.info(f"Removed {dups_removed} duplicate rows")
        else:
            self.cleaning_stats['duplicates_removed'] = 0

        # Handle missing values for numerical columns
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        missing_before = int(df[numerical_cols].isna().sum().sum())
        if len(numerical_cols) > 0:
            medians = df[numerical_cols].median().fillna(0.0)
            df[numerical_cols] = df[numerical_cols].fillna(medians)
        self.cleaning_stats['missing_imputed'] = missing_before

        # Optionally drop constant/empty columns (excluding label columns)
        if drop_constant is None:
            drop_constant = bool(self.config.get('drop_constant_columns', False))
        if drop_constant:
            const_cols = [
                col for col in df.columns
                if col not in label_candidates and df[col].nunique(dropna=True) <= 1
            ]
            if const_cols:
                df = df.drop(columns=const_cols)
                logger.info(f"Dropped {len(const_cols)} constant columns: {const_cols}")
            self.dropped_constant_columns = const_cols
            self.cleaning_stats['constant_columns_dropped'] = const_cols
        else:
            self.cleaning_stats['constant_columns_dropped'] = []

        self.cleaning_stats['final_rows'] = int(len(df))
        self.cleaning_stats['final_cols'] = int(df.shape[1])

        return df
    
    def identify_columns(self, df: pd.DataFrame) -> None:
        """
        Identify numerical and categorical columns.
        
        Args:
            df: Input DataFrame
        """
        self.numerical_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
        
        # Remove label column from features if present
        label_candidates = ['Label', 'label', 'attack_cat', 'Attack', 'class']
        for col in label_candidates:
            if col in self.numerical_columns:
                self.numerical_columns.remove(col)
            if col in self.categorical_columns:
                self.categorical_columns.remove(col)
        
        logger.info(f"Identified {len(self.numerical_columns)} numerical, {len(self.categorical_columns)} categorical columns")
    
    def extract_features(self, df: pd.DataFrame, features: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Extract specified features from the dataset.
        
        Args:
            df: Input DataFrame
            features: List of feature column names (uses defaults if None)
            
        Returns:
            DataFrame with selected features
        """
        if features is None:
            features = self.default_features
        
        # Find available features
        available_features = [f for f in features if f in df.columns]
        missing_features = [f for f in features if f not in df.columns]
        
        if missing_features:
            logger.warning(f"Missing features: {missing_features[:5]}...")
        
        self.feature_columns = available_features
        return df[available_features].copy()
    
    def extract_labels(self, df: pd.DataFrame, label_column: str = 'Label') -> np.ndarray:
        """
        Extract and encode labels.
        
        Args:
            df: Input DataFrame
            label_column: Name of the label column
            
        Returns:
            Encoded labels array
        """
        if label_column not in df.columns:
            # Try alternative names
            alternatives = ['label', 'attack_cat', 'Attack', 'class']
            for alt in alternatives:
                if alt in df.columns:
                    label_column = alt
                    break
            else:
                raise ValueError(f"Label column not found. Available: {df.columns.tolist()}")
        
        labels = self.normalize_labels(df[label_column])
        
        # Encode labels
        if not self.fitted:
            self.label_encoder.fit(labels)
        
        encoded_labels = self.label_encoder.transform(labels)
        
        # Log label distribution
        unique, counts = np.unique(labels, return_counts=True)
        logger.info(f"Label distribution: {dict(zip(unique, counts))}")
        
        return encoded_labels
    
    def create_binary_labels(self, df: pd.DataFrame, label_column: str = 'Label') -> np.ndarray:
        """
        Create binary labels (normal vs attack).
        
        Args:
            df: Input DataFrame
            label_column: Name of the label column
            
        Returns:
            Binary labels (0: normal, 1: attack)
        """
        if label_column not in df.columns:
            alternatives = ['label', 'attack_cat', 'Attack', 'class']
            for alt in alternatives:
                if alt in df.columns:
                    label_column = alt
                    break
        
        labels = df[label_column].astype(str).str.strip().str.lower()
        binary_labels = (~labels.isin(['benign', 'normal', 'legitimate', '0'])).astype(int)
        
        logger.info(f"Binary labels: {sum(binary_labels == 0)} normal, {sum(binary_labels == 1)} attack")
        return binary_labels.values
    
    def fit_transform(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Fit the preprocessor and transform the data.
        
        Args:
            X: Input features
            
        Returns:
            Scaled features
        """
        logger.info("Fitting and transforming data...")
        
        if isinstance(X, pd.DataFrame):
            X_df = self._deduplicate_columns(X)
            numeric_df = X_df.select_dtypes(include=[np.number])
            if numeric_df.shape[1] == 0:
                # Fallback: factorize non-numeric columns if no numeric columns exist
                numeric_df = X_df.apply(lambda col: pd.factorize(col)[0]).astype(float)
            self.feature_columns = numeric_df.columns.tolist()
            X_arr = numeric_df.to_numpy(dtype=float)
        else:
            X_arr = np.asarray(X, dtype=float)
            if X_arr.ndim == 1:
                X_arr = X_arr.reshape(1, -1)
            if not self.feature_columns:
                self.feature_columns = [f'feature_{i}' for i in range(X_arr.shape[1])]
        
        # Replace infinite values with NaN so imputer handles them cleanly
        X_arr = np.where(np.isinf(X_arr), np.nan, X_arr)
        
        # Impute missing values and scale features
        X_arr = self.imputer.fit_transform(X_arr)
        X_scaled = self.scaler.fit_transform(X_arr)
        
        self.fitted = True
        logger.info(f"Transformed data shape: {X_scaled.shape}")
        
        return X_scaled
    
    def transform(self, X: Union[pd.DataFrame, np.ndarray, Dict, List[Dict]]) -> np.ndarray:
        """
        Transform data using fitted preprocessor.
        
        Args:
            X: Input features (DataFrame, ndarray, dict, or list of dicts)
            
        Returns:
            Scaled features
        """
        if not self.fitted:
            raise ValueError("Preprocessor not fitted. Call fit_transform first.")
        
        if isinstance(X, np.ndarray) and X.ndim == 2 and self.feature_columns and X.shape[1] == len(self.feature_columns) and np.issubdtype(X.dtype, np.number):
            # Fast-path for already-aligned 2D numeric arrays (avoids DataFrame overhead)
            X_arr = X if X.dtype in (np.float64, np.float32) else X.astype(np.float64, copy=False)
            if np.isinf(X_arr).any():
                X_arr = np.nan_to_num(X_arr, copy=True, nan=np.nan, posinf=np.nan, neginf=np.nan)
            X_arr = self.imputer.transform(X_arr)
            return self.scaler.transform(X_arr)

        if isinstance(X, dict) or (isinstance(X, list) and len(X) > 0 and isinstance(X[0], dict)):
            return self.transform_dict(X)
        
        if isinstance(X, pd.DataFrame):
            X_df = self._deduplicate_columns(X)
            if self.feature_columns:
                aligned = pd.DataFrame(index=X_df.index)
                for col in self.feature_columns:
                    if col in X_df.columns:
                        aligned[col] = pd.to_numeric(X_df[col], errors='coerce')
                    else:
                        aligned[col] = 0.0
                X_arr = aligned.to_numpy(dtype=float)
            else:
                numeric_df = X_df.select_dtypes(include=[np.number])
                X_arr = numeric_df.to_numpy(dtype=float)
        else:
            X_arr = np.asarray(X, dtype=float)
            if X_arr.ndim == 1:
                X_arr = X_arr.reshape(1, -1)
        
        # Replace infinite values with NaN so imputer handles them cleanly
        X_arr = np.where(np.isinf(X_arr), np.nan, X_arr)
        
        # Impute and scale
        X_arr = self.imputer.transform(X_arr)
        X_scaled = self.scaler.transform(X_arr)
        
        return X_scaled

    def transform_dict(self, flow: Union[Dict, List[Dict]], fill_value: float = 0.0) -> np.ndarray:
        """
        Align a flow dict (or list of flow dicts) to exact `feature_columns` order and transform.
        Missing features are filled with `fill_value` rather than returning (N, 0).
        """
        if not self.fitted:
            raise ValueError("Preprocessor not fitted. Call fit_transform first.")

        flows = [flow] if isinstance(flow, dict) else list(flow)
        cols = self.feature_columns or self.default_features

        rows = []
        for item in flows:
            stripped_item = {str(k).strip(): v for k, v in item.items()}
            row = []
            for col in cols:
                val = stripped_item.get(col, fill_value)
                try:
                    fval = float(val)
                    if np.isinf(fval):
                        fval = np.nan
                except (TypeError, ValueError):
                    fval = fill_value
                row.append(fval)
            rows.append(row)

        X_arr = np.array(rows, dtype=float)
        return self.transform(X_arr)
    
    def prepare_data(
        self,
        df: pd.DataFrame,
        label_column: str = 'Label',
        binary: bool = True,
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Complete data preparation pipeline.
        
        Args:
            df: Input DataFrame
            label_column: Name of the label column
            binary: Whether to use binary classification
            test_size: Proportion for test set
            val_size: Proportion for validation set
            random_state: Random seed
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        logger.info("Preparing data pipeline...")
        
        # Clean data
        df = self.clean_data(df)
        
        # Identify columns
        self.identify_columns(df)
        
        # Extract features
        X = self.extract_features(df)
        
        # Extract labels
        if binary:
            y = self.create_binary_labels(df, label_column)
        else:
            y = self.extract_labels(df, label_column)
        
        # Split data
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Further split for validation
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio, random_state=random_state, stratify=y_temp
        )
        
        # Scale features
        X_train = self.fit_transform(X_train)
        X_val = self.transform(X_val)
        X_test = self.transform(X_test)
        
        logger.info(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def prepare_sequence_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sequence_length: int = 10
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare sequential data for LSTM model.
        
        Args:
            X: Input features
            y: Labels
            sequence_length: Length of sequences
            
        Returns:
            Tuple of (X_sequences, y_sequences)
        """
        X_sequences = []
        y_sequences = []
        
        for i in range(len(X) - sequence_length + 1):
            X_sequences.append(X[i:i + sequence_length])
            y_sequences.append(y[i + sequence_length - 1])
        
        return np.array(X_sequences), np.array(y_sequences)
    
    def save(self, path: str) -> None:
        """Save preprocessor state to disk."""
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        
        state = {
            'scaler': self.scaler,
            'scaler_type': self.scaler_type,
            'label_encoder': self.label_encoder,
            'imputer': self.imputer,
            'feature_columns': self.feature_columns,
            'numerical_columns': self.numerical_columns,
            'categorical_columns': self.categorical_columns,
            'dropped_constant_columns': self.dropped_constant_columns,
            'cleaning_stats': self.cleaning_stats,
            'fitted': self.fitted,
            'config': self.config
        }
        
        with open(path, 'wb') as f:
            pickle.dump(state, f)
        
        logger.info(f"Saved preprocessor to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'DataPreprocessor':
        """Load preprocessor from disk."""
        with open(path, 'rb') as f:
            state = pickle.load(f)
        
        preprocessor = cls(config=state.get('config'))
        preprocessor.scaler = state['scaler']
        preprocessor.scaler_type = state.get('scaler_type', 'standard')
        preprocessor.label_encoder = state['label_encoder']
        preprocessor.imputer = state['imputer']
        preprocessor.feature_columns = state['feature_columns']
        preprocessor.numerical_columns = state['numerical_columns']
        preprocessor.categorical_columns = state['categorical_columns']
        preprocessor.dropped_constant_columns = state.get('dropped_constant_columns', [])
        preprocessor.cleaning_stats = state.get('cleaning_stats', {})
        preprocessor.fitted = state['fitted']
        
        logger.info(f"Loaded preprocessor from {path}")
        return preprocessor


class FeatureEngineer:
    """
    Feature engineering for network traffic data.
    Creates derived features for improved detection.
    """
    
    @classmethod
    def create_features(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all feature engineering transformations to a copy of df."""
        result = df.copy()
        result = cls.add_statistical_features(result)
        result = cls.add_time_features(result)
        result = cls.add_flag_features(result)
        return result

    @staticmethod
    def add_statistical_features(df: pd.DataFrame) -> pd.DataFrame:
        """Add statistical features."""
        
        # Packet ratio features
        if 'Total Fwd Packets' in df.columns and 'Total Backward Packets' in df.columns:
            total = df['Total Fwd Packets'] + df['Total Backward Packets']
            df['Fwd_Packet_Ratio'] = df['Total Fwd Packets'] / (total + 1e-7)
            df['Bwd_Packet_Ratio'] = df['Total Backward Packets'] / (total + 1e-7)
        
        # Byte features
        if 'Total Length of Fwd Packets' in df.columns and 'Total Length of Bwd Packets' in df.columns:
            total_bytes = df['Total Length of Fwd Packets'] + df['Total Length of Bwd Packets']
            df['Bytes_Per_Packet'] = total_bytes / (df.get('Total Fwd Packets', 1) + df.get('Total Backward Packets', 1) + 1e-7)
        
        return df
    
    @staticmethod
    def add_time_features(df: pd.DataFrame, timestamp_col: str = 'Timestamp') -> pd.DataFrame:
        """Add time-based features."""
        
        if timestamp_col in df.columns:
            df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors='coerce')
            df['Hour'] = df[timestamp_col].dt.hour
            df['DayOfWeek'] = df[timestamp_col].dt.dayofweek
            df['IsWeekend'] = (df['DayOfWeek'] >= 5).astype(int)
            df['IsBusinessHours'] = ((df['Hour'] >= 9) & (df['Hour'] <= 17)).astype(int)
        
        return df
    
    @staticmethod
    def add_flag_features(df: pd.DataFrame) -> pd.DataFrame:
        """Add flag-based features."""
        
        flag_cols = ['FIN Flag Count', 'SYN Flag Count', 'RST Flag Count', 
                     'PSH Flag Count', 'ACK Flag Count', 'URG Flag Count']
        
        available_flags = [c for c in flag_cols if c in df.columns]
        
        if available_flags:
            df['Total_Flags'] = df[available_flags].sum(axis=1)
            df['Flag_Diversity'] = (df[available_flags] > 0).sum(axis=1)
        
        return df


def create_preprocessor(config: Optional[Dict] = None) -> DataPreprocessor:
    """Factory function to create a DataPreprocessor instance."""
    return DataPreprocessor(config)
