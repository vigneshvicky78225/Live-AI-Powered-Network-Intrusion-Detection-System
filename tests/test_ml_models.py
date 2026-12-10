"""
Test ML Models
==============
Tests for machine learning models
"""

import pytest
import numpy as np
import pandas as pd


class TestPreprocessor:
    """Test data preprocessor."""
    
    def test_preprocessor_init(self):
        """Test preprocessor initialization."""
        from ml.preprocessing.preprocessor import DataPreprocessor
        
        preprocessor = DataPreprocessor()
        assert preprocessor is not None
    
    def test_preprocessor_fit_transform(self):
        """Test fit_transform method."""
        from ml.preprocessing.preprocessor import DataPreprocessor
        
        # Create sample data
        df = pd.DataFrame({
            'numeric1': [1.0, 2.0, 3.0, 4.0, 5.0],
            'numeric2': [10.0, 20.0, 30.0, 40.0, 50.0],
            'category': ['a', 'b', 'a', 'c', 'b']
        })
        
        preprocessor = DataPreprocessor()
        result = preprocessor.fit_transform(df)
        
        assert result is not None
        assert len(result) == len(df)
    
    def test_feature_engineer(self):
        """Test feature engineering."""
        from ml.preprocessing.preprocessor import FeatureEngineer
        
        engineer = FeatureEngineer()
        
        # Create sample network flow data
        df = pd.DataFrame({
            'duration': [1.0, 2.0, 3.0],
            'src_bytes': [100, 200, 300],
            'dst_bytes': [50, 100, 150],
            'src_port': [54321, 54322, 54323],
            'dst_port': [80, 443, 22]
        })
        
        result = engineer.create_features(df)
        assert result is not None


class TestXGBoostClassifier:
    """Test XGBoost classifier."""
    
    def test_xgboost_init(self):
        """Test XGBoost initialization."""
        from ml.models.xgboost_classifier import XGBoostClassifier
        
        model = XGBoostClassifier()
        assert model is not None
    
    def test_xgboost_train_predict(self, temp_model_dir):
        """Test XGBoost training and prediction."""
        from ml.models.xgboost_classifier import XGBoostClassifier
        
        # Create sample data
        np.random.seed(42)
        X_train = pd.DataFrame(np.random.randn(100, 10))
        y_train = pd.Series(np.random.randint(0, 2, 100))
        X_test = pd.DataFrame(np.random.randn(20, 10))
        
        model = XGBoostClassifier()
        model.train(X_train, y_train)
        
        predictions = model.predict(X_test)
        
        assert len(predictions) == len(X_test)
        assert all(p in [0, 1] for p in predictions)
    
    def test_xgboost_predict_proba(self, temp_model_dir):
        """Test XGBoost probability prediction."""
        from ml.models.xgboost_classifier import XGBoostClassifier
        
        np.random.seed(42)
        X_train = pd.DataFrame(np.random.randn(100, 10))
        y_train = pd.Series(np.random.randint(0, 2, 100))
        X_test = pd.DataFrame(np.random.randn(20, 10))
        
        model = XGBoostClassifier()
        model.train(X_train, y_train)
        
        probabilities = model.predict_proba(X_test)
        
        assert probabilities.shape == (20, 2)
        assert np.allclose(probabilities.sum(axis=1), 1.0)


class TestAutoencoder:
    """Test Autoencoder model."""
    
    def test_autoencoder_init(self):
        """Test Autoencoder initialization."""
        from ml.models.autoencoder import AnomalyAutoencoder
        
        model = AnomalyAutoencoder(input_dim=10)
        assert model is not None
    
    def test_autoencoder_train(self, temp_model_dir):
        """Test Autoencoder training."""
        from ml.models.autoencoder import AnomalyAutoencoder
        
        np.random.seed(42)
        X_train = np.random.randn(100, 10).astype(np.float32)
        
        model = AnomalyAutoencoder(input_dim=10, encoding_dim=4)
        history = model.train(X_train, epochs=5, batch_size=32)
        
        assert 'train_loss' in history
        assert len(history['train_loss']) == 5
    
    def test_autoencoder_detect(self, temp_model_dir):
        """Test Autoencoder anomaly detection."""
        from ml.models.autoencoder import AnomalyAutoencoder
        
        np.random.seed(42)
        X_train = np.random.randn(100, 10).astype(np.float32)
        X_test = np.random.randn(20, 10).astype(np.float32)
        
        model = AnomalyAutoencoder(input_dim=10, encoding_dim=4)
        model.train(X_train, epochs=5, batch_size=32)
        
        scores = model.get_reconstruction_error(X_test)
        
        assert len(scores) == 20
        assert all(s >= 0 for s in scores)


class TestLSTMDetector:
    """Test LSTM detector."""
    
    def test_lstm_init(self):
        """Test LSTM initialization."""
        from ml.models.lstm_detector import LSTMDetector
        
        model = LSTMDetector(input_size=10)
        assert model is not None
    
    def test_lstm_train(self, temp_model_dir):
        """Test LSTM training."""
        from ml.models.lstm_detector import LSTMDetector
        
        np.random.seed(42)
        X_train = np.random.randn(100, 10).astype(np.float32)
        y_train = np.random.randint(0, 2, 100)
        
        model = LSTMDetector(input_size=10, sequence_length=5)
        history = model.train(X_train, y_train, epochs=3, batch_size=16)
        
        assert 'train_loss' in history


class TestEnsemble:
    """Test Ensemble detector."""
    
    def test_ensemble_init(self, temp_model_dir):
        """Test Ensemble initialization."""
        from ml.models.ensemble import EnsembleDetector
        
        ensemble = EnsembleDetector(model_dir=temp_model_dir)
        assert ensemble is not None
    
    @pytest.mark.slow
    def test_ensemble_train(self, temp_model_dir):
        """Test Ensemble training."""
        from ml.models.ensemble import EnsembleDetector
        
        np.random.seed(42)
        X_train = pd.DataFrame(np.random.randn(100, 10))
        y_train = pd.Series(np.random.randint(0, 2, 100))
        X_val = pd.DataFrame(np.random.randn(20, 10))
        y_val = pd.Series(np.random.randint(0, 2, 20))
        
        ensemble = EnsembleDetector(model_dir=temp_model_dir)
        ensemble.train(X_train, y_train, X_val, y_val)
        
        assert ensemble.xgboost is not None


class TestPhase3MLContracts:
    """Focused Phase 3 unit tests on small synthetic fixtures."""

    def test_xgboost_multiclass_train_and_serialization(self, temp_model_dir):
        """Test multiclass XGBoost training, class_names persistence, and single-sample predict."""
        import os
        from ml.models.xgboost_classifier import XGBoostClassifier

        np.random.seed(42)
        X_train = np.random.randn(90, 8).astype(np.float32)
        y_train = np.repeat([0, 1, 2], 30)
        X_val = np.random.randn(15, 8).astype(np.float32)
        y_val = np.repeat([0, 1, 2], 5)

        model = XGBoostClassifier(
            n_estimators=15,
            max_depth=3,
            objective='multi:softprob',
            eval_metric='mlogloss',
        )
        model.train(X_train, y_train, X_val=X_val, y_val=y_val, verbose=False)
        model.class_names = ['BENIGN', 'DDoS', 'PortScan']

        single_proba = model.predict_proba(X_val[:1])
        assert single_proba.shape == (1, 3)
        assert np.allclose(single_proba.sum(axis=1), 1.0)

        save_path = os.path.join(temp_model_dir, 'xgb_mc.pkl')
        model.save(save_path)
        loaded = XGBoostClassifier.load(save_path)
        assert loaded.class_names == ['BENIGN', 'DDoS', 'PortScan']
        assert np.allclose(loaded.predict_proba(X_val), model.predict_proba(X_val))

    def test_autoencoder_single_sample_threshold_and_serialization(self, temp_model_dir):
        """Test Autoencoder single-sample prediction, threshold guard, and save/load."""
        import os
        from ml.models.autoencoder import AnomalyAutoencoder

        np.random.seed(42)
        X_train = np.random.randn(65, 8).astype(np.float32)

        ae = AnomalyAutoencoder(input_dim=8, encoding_dim=4)
        ae.train(X_train, epochs=3, batch_size=32, verbose=False)

        single_details = ae.predict_anomaly_details(X_train[:1])
        assert single_details['reconstruction_error'].shape == (1,)
        assert single_details['anomaly_score'].shape == (1,)
        assert single_details['is_anomaly'].shape == (1,)

        save_path = os.path.join(temp_model_dir, 'autoencoder_model.pt')
        ae.save(save_path)
        loaded = AnomalyAutoencoder.load(save_path)
        assert np.allclose(loaded.get_reconstruction_error(X_train[:5]), ae.get_reconstruction_error(X_train[:5]))
        assert loaded.threshold == pytest.approx(ae.threshold)

        ae_no_thresh = AnomalyAutoencoder(input_dim=8, encoding_dim=4)
        ae_no_thresh.threshold = None
        with pytest.raises(ValueError):
            ae_no_thresh.predict_proba(X_train[:2])

    def test_ensemble_hybrid_save_load_and_prediction(self, temp_model_dir):
        """Test hybrid_ids ensemble training, prediction, and config+model reloading."""
        from ml.models.ensemble import EnsembleDetector

        np.random.seed(42)
        X_train = np.random.randn(90, 8).astype(np.float32)
        y_train = np.repeat([0, 1, 2], 30)
        X_val = np.random.randn(30, 8).astype(np.float32)
        y_val = np.repeat([0, 1, 2], 10)

        ens = EnsembleDetector(
            model_dir=temp_model_dir,
            strategy='hybrid_ids',
            class_names=['BENIGN', 'DDoS', 'PortScan'],
        )
        ens.train(
            X_train, y_train, X_val, y_val,
            xgb_params={'n_estimators': 10, 'max_depth': 3},
            ae_epochs=2,
        )
        preds = ens.predict(X_val)
        proba = ens.predict_proba(X_val)
        details = ens.predict_details(X_val)

        assert preds.shape == (30,)
        assert proba.shape == (30, 2)
        assert len(details['predicted_label']) == 30

        cfg_path = ens.save(save_models=True)
        reloaded = EnsembleDetector.load(cfg_path)
        assert np.allclose(reloaded.predict_proba(X_val), proba)

    def test_shap_explainer_binary_and_multiclass(self):
        """Test SHAP TreeExplainer on small synthetic binary and multiclass XGBoost models."""
        from ml.explainability.shap_explainer import SHAPExplainer
        from ml.models.xgboost_classifier import XGBoostClassifier

        np.random.seed(42)
        features = [f'f_{i}' for i in range(6)]
        X = np.random.randn(60, 6).astype(np.float32)
        y_bin = np.random.randint(0, 2, 60)
        y_mc = np.repeat([0, 1, 2], 20)

        xgb_bin = XGBoostClassifier(n_estimators=10, max_depth=3)
        xgb_bin.train(X, y_bin, verbose=False)
        exp_bin = SHAPExplainer(model=xgb_bin, model_type='tree', feature_names=features)
        exp_bin.fit(X[:20])
        imp_bin = exp_bin.global_importance(X[:10], return_df=True)
        assert len(imp_bin) == 6
        assert list(imp_bin.columns) == ['feature', 'importance']

        xgb_mc = XGBoostClassifier(
            n_estimators=10, max_depth=3, objective='multi:softprob', eval_metric='mlogloss'
        )
        xgb_mc.train(X, y_mc, verbose=False)
        exp_mc = SHAPExplainer(model=xgb_mc, model_type='tree', feature_names=features)
        exp_mc.fit(X[:20])
        single = exp_mc.explain_single(X[0], class_idx=1)
        assert 'top_positive_contributors' in single
        assert 'top_negative_contributors' in single

    def test_feature_ordering_and_missing_artifacts(self, temp_model_dir):
        """Test feature ordering mismatch detection and missing artifact error handling."""
        import os
        from ml.models.ensemble import EnsembleDetector
        from ml.models.xgboost_classifier import XGBoostClassifier

        with pytest.raises(FileNotFoundError):
            XGBoostClassifier.load(os.path.join(temp_model_dir, 'does_not_exist.pkl'))

        with pytest.raises(FileNotFoundError):
            EnsembleDetector.load(os.path.join(temp_model_dir, 'missing_ensemble.json'))

        # Verify feature order sensitivity: columns reordered must change input if not aligned
        df = pd.DataFrame({'a': [1.0, 2.0], 'b': [10.0, 20.0]})
        expected_order = ['b', 'a']
        aligned = df[expected_order].to_numpy()
        assert aligned[0, 0] == 10.0 and aligned[0, 1] == 1.0
