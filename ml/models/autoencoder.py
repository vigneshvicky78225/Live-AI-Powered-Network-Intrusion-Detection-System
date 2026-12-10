"""
Autoencoder-based Anomaly Detection Model
Deep learning approach for detecting network anomalies through reconstruction error
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, List, Optional, Tuple, Union
import copy
import json
import pickle
import os
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class AutoencoderNetwork(nn.Module):
    """
    Deep Autoencoder neural network architecture.
    """
    
    def __init__(
        self,
        input_dim: int,
        encoding_dims: List[int] = [64, 32, 16],
        dropout_rate: float = 0.2,
        use_batch_norm: bool = True
    ):
        """
        Initialize the autoencoder network.
        
        Args:
            input_dim: Number of input features
            encoding_dims: List of hidden layer dimensions
            dropout_rate: Dropout probability
            use_batch_norm: Whether to use batch normalization
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.encoding_dims = encoding_dims
        self.latent_dim = encoding_dims[-1]
        
        # Build encoder
        encoder_layers = []
        prev_dim = input_dim
        
        for dim in encoding_dims:
            encoder_layers.append(nn.Linear(prev_dim, dim))
            if use_batch_norm:
                encoder_layers.append(nn.BatchNorm1d(dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(dropout_rate))
            prev_dim = dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Build decoder (mirror of encoder)
        decoder_layers = []
        prev_dim = encoding_dims[-1]
        
        for dim in reversed(encoding_dims[:-1]):
            decoder_layers.append(nn.Linear(prev_dim, dim))
            if use_batch_norm:
                decoder_layers.append(nn.BatchNorm1d(dim))
            decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.Dropout(dropout_rate))
            prev_dim = dim
        
        # Output layer
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        
        self.decoder = nn.Sequential(*decoder_layers)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through autoencoder.
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple of (reconstructed output, latent encoding)
        """
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded, encoded
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to latent space."""
        return self.encoder(x)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent representation."""
        return self.decoder(z)


class AnomalyAutoencoder:
    """
    Autoencoder-based anomaly detection for network intrusion detection.
    Detects anomalies based on reconstruction error.
    """
    
    def __init__(
        self,
        input_dim: int,
        encoding_dims: Optional[List[int]] = None,
        encoding_dim: Optional[int] = None,
        dropout_rate: float = 0.2,
        use_batch_norm: bool = True,
        learning_rate: float = 0.001,
        batch_size: int = 256,
        epochs: int = 100,
        threshold_percentile: float = 95.0,
        device: str = 'auto'
    ):
        """
        Initialize the anomaly autoencoder.
        
        Args:
            input_dim: Number of input features
            encoding_dims: Hidden layer dimensions
            encoding_dim: Convenience latent dimension (used if encoding_dims is None)
            dropout_rate: Dropout probability
            use_batch_norm: Whether to use BatchNorm1d layers
            learning_rate: Learning rate for optimizer
            batch_size: Training batch size
            epochs: Number of training epochs
            threshold_percentile: Percentile for anomaly threshold
            device: Device to use ('cpu', 'cuda', or 'auto')
        """
        if encoding_dims is None:
            if encoding_dim is not None:
                encoding_dims = [max(int(encoding_dim) * 2, 8), int(encoding_dim)]
            else:
                encoding_dims = [64, 32, 16]

        self.input_dim = input_dim
        self.encoding_dims = list(encoding_dims)
        self.encoding_dim = self.encoding_dims[-1]
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.threshold_percentile = threshold_percentile
        
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Build model
        self.model = AutoencoderNetwork(
            input_dim=input_dim,
            encoding_dims=self.encoding_dims,
            dropout_rate=dropout_rate,
            use_batch_norm=use_batch_norm
        ).to(self.device)
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        
        # Threshold for anomaly detection
        self.threshold: Optional[float] = None
        
        # Training history
        self.history: Dict = {'train_loss': [], 'val_loss': []}
        
        # Metadata
        self.metadata: Dict = {
            'created_at': datetime.now().isoformat(),
            'trained_at': None,
            'version': '1.0.0',
            'model_type': 'autoencoder_anomaly_detector'
        }
        
        logger.info(f"Initialized Autoencoder on {self.device}")
    
    def _create_dataloader(
        self,
        X: np.ndarray,
        shuffle: bool = True,
        batch_size: Optional[int] = None
    ) -> DataLoader:
        """Create PyTorch DataLoader from numpy array, guarding trailing 1-sample BatchNorm1d batches."""
        bs = batch_size or self.batch_size
        tensor = torch.FloatTensor(X).to(self.device)
        dataset = TensorDataset(tensor, tensor)
        drop_last = bool(shuffle and len(X) > bs and (len(X) % bs == 1))
        return DataLoader(dataset, batch_size=bs, shuffle=shuffle, drop_last=drop_last)
    
    def train(
        self,
        X_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        early_stopping_patience: int = 10,
        verbose: bool = True
    ) -> Dict:
        """
        Train the autoencoder on normal traffic data.
        
        Args:
            X_train: Training data (should be normal/benign traffic only)
            X_val: Validation data
            epochs: Optional override for number of training epochs
            batch_size: Optional override for batch size
            early_stopping_patience: Epochs without val_loss improvement before stopping
            verbose: Whether to print training progress
            
        Returns:
            Training history
        """
        num_epochs = epochs if epochs is not None else self.epochs
        bs = batch_size if batch_size is not None else self.batch_size
        logger.info(f"Training Autoencoder on {X_train.shape[0]} samples (epochs={num_epochs}, batch_size={bs})...")
        
        train_loader = self._create_dataloader(X_train, shuffle=True, batch_size=bs)
        val_loader = self._create_dataloader(X_val, shuffle=False, batch_size=bs) if X_val is not None else None
        
        self.history = {'train_loss': [], 'val_loss': []}
        best_val_loss = float('inf')
        best_state_dict = None
        patience_counter = 0
        single_sample = len(X_train) < 2
        
        for epoch in range(num_epochs):
            self.model.train()
            if single_sample:
                for m in self.model.modules():
                    if isinstance(m, nn.BatchNorm1d):
                        m.eval()
            train_loss = 0.0
            
            for batch_x, _ in train_loader:
                self.optimizer.zero_grad()
                
                reconstructed, _ = self.model(batch_x)
                loss = self.criterion(reconstructed, batch_x)
                
                loss.backward()
                self.optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= max(len(train_loader), 1)
            self.history['train_loss'].append(train_loss)
            
            # Validation & early stopping
            if val_loader is not None:
                val_loss = self._evaluate_loss(val_loader)
                self.history['val_loss'].append(val_loss)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state_dict = copy.deepcopy(self.model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if early_stopping_patience > 0 and patience_counter >= early_stopping_patience:
                        logger.info(f"Early stopping at epoch {epoch + 1} (best val_loss={best_val_loss:.6f})")
                        break
            
            if verbose and (epoch + 1) % 10 == 0:
                msg = f"Epoch {epoch + 1}/{num_epochs} - Loss: {train_loss:.6f}"
                if val_loader is not None:
                    msg += f" - Val Loss: {val_loss:.6f}"
                logger.info(msg)
        
        if best_state_dict is not None:
            self.model.load_state_dict(best_state_dict)
            self.metadata['best_val_loss'] = float(best_val_loss)
        
        # Set anomaly threshold based on training data
        self._set_threshold(X_train)
        
        self.metadata['trained_at'] = datetime.now().isoformat()
        
        logger.info(f"Training complete. Threshold: {self.threshold:.6f}")
        
        return self.history
    
    def _evaluate_loss(self, dataloader: DataLoader) -> float:
        """Evaluate loss on a dataloader."""
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for batch_x, _ in dataloader:
                reconstructed, _ = self.model(batch_x)
                loss = self.criterion(reconstructed, batch_x)
                total_loss += loss.item()
        
        self.model.train()
        return total_loss / len(dataloader)
    
    def _set_threshold(self, X: np.ndarray) -> None:
        """Set anomaly detection threshold based on training data."""
        errors = self.get_reconstruction_error(X)
        self.threshold = float(np.percentile(errors, self.threshold_percentile))
    
    def get_reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """
        Calculate reconstruction error for input data.
        
        Args:
            X: Input data
            
        Returns:
            Array of reconstruction errors
        """
        self.model.eval()
        
        with torch.no_grad():
            tensor = torch.FloatTensor(X).to(self.device)
            reconstructed, _ = self.model(tensor)
            errors = torch.mean((tensor - reconstructed) ** 2, dim=1)
            
        return errors.cpu().numpy()
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomalies (1 for anomaly, 0 for normal).
        
        Args:
            X: Input data
            
        Returns:
            Binary predictions
        """
        if self.threshold is None:
            raise ValueError("Model not trained. Call train() first.")
        
        errors = self.get_reconstruction_error(X)
        return (errors > self.threshold).astype(int)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get heuristic anomaly scores in [0, 1] (higher = more likely anomaly).

        Note:
            This score is a monotonic heuristic transformation of reconstruction
            error around ``self.threshold`` and is NOT a calibrated probability.
        
        Args:
            X: Input data
            
        Returns:
            Anomaly scores in [0, 1]
        """
        if self.threshold is None:
            raise ValueError("Model not trained. Call train() first.")

        errors = self.get_reconstruction_error(X)
        denom = max(float(self.threshold) / 4.0, 1e-8)
        scaled = np.clip(-(errors - float(self.threshold)) / denom, -60.0, 60.0)
        scores = 1.0 / (1.0 + np.exp(scaled))
        return scores

    def predict_anomaly_details(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Return reconstruction errors, heuristic anomaly scores, and binary flags.

        Args:
            X: Input data

        Returns:
            Dictionary with 'reconstruction_error', 'anomaly_score', and 'is_anomaly'
        """
        if self.threshold is None:
            raise ValueError("Model not trained. Call train() first.")

        errors = self.get_reconstruction_error(X)
        denom = max(float(self.threshold) / 4.0, 1e-8)
        scaled = np.clip(-(errors - float(self.threshold)) / denom, -60.0, 60.0)
        scores = 1.0 / (1.0 + np.exp(scaled))
        is_anomaly = (errors > float(self.threshold)).astype(int)

        return {
            'reconstruction_error': errors,
            'anomaly_score': scores,
            'is_anomaly': is_anomaly,
        }
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """
        Evaluate model on labeled data.
        
        Args:
            X: Input features
            y: True labels (0: normal, 1: anomaly)
            
        Returns:
            Dictionary of metrics
        """
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        predictions = self.predict(X)
        
        metrics = {
            'accuracy': float(accuracy_score(y, predictions)),
            'precision': float(precision_score(y, predictions, zero_division=0)),
            'recall': float(recall_score(y, predictions, zero_division=0)),
            'f1': float(f1_score(y, predictions, zero_division=0)),
            'threshold': float(self.threshold)
        }
        
        # Calculate optimal threshold
        errors = self.get_reconstruction_error(X)
        best_f1 = 0
        best_threshold = self.threshold
        
        for percentile in np.arange(90, 99.5, 0.5):
            thresh = np.percentile(errors, percentile)
            preds = (errors > thresh).astype(int)
            f1 = f1_score(y, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = thresh
        
        metrics['optimal_threshold'] = float(best_threshold)
        metrics['optimal_f1'] = float(best_f1)
        
        return metrics
    
    def get_latent_representation(self, X: np.ndarray) -> np.ndarray:
        """
        Get latent space representation.
        
        Args:
            X: Input data
            
        Returns:
            Latent representations
        """
        self.model.eval()
        
        with torch.no_grad():
            tensor = torch.FloatTensor(X).to(self.device)
            encoded = self.model.encode(tensor)
            
        return encoded.cpu().numpy()
    
    @staticmethod
    def _companion_paths(path: str) -> Tuple[str, str]:
        """Return (config_json_path, threshold_json_path) alongside a .pt model path."""
        out_dir = os.path.dirname(path) or '.'
        base = os.path.basename(path)
        if base == 'autoencoder_model.pt':
            return (
                os.path.join(out_dir, 'autoencoder_config.json'),
                os.path.join(out_dir, 'autoencoder_threshold.json'),
            )
        stem = os.path.splitext(base)[0]
        return (
            os.path.join(out_dir, f'{stem}_config.json'),
            os.path.join(out_dir, f'{stem}_threshold.json'),
        )

    def save(self, path: str) -> None:
        """
        Save model weights cleanly (weights_only=True compatible) plus JSON config/threshold.
        """
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save(self.model.state_dict(), path)

        config_path, thresh_path = self._companion_paths(path)
        config_data = {
            'input_dim': int(self.input_dim),
            'encoding_dims': [int(d) for d in self.encoding_dims],
            'dropout_rate': float(self.dropout_rate),
            'use_batch_norm': bool(self.use_batch_norm),
            'learning_rate': float(self.learning_rate),
            'batch_size': int(self.batch_size),
            'epochs': int(self.epochs),
            'threshold_percentile': float(self.threshold_percentile),
            'history': self.history,
            'metadata': self.metadata,
        }
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, indent=2)

        if self.threshold is not None:
            thresh_data = {
                'threshold': float(self.threshold),
                'threshold_percentile': float(self.threshold_percentile),
            }
            with open(thresh_path, 'w', encoding='utf-8') as f:
                json.dump(thresh_data, f, indent=2)

        logger.info(f"Saved Autoencoder weights to {path} and config to {config_path}")
    
    @classmethod
    def load(cls, path: str, device: str = 'auto') -> 'AnomalyAutoencoder':
        """
        Load model from disk. Uses weights_only=True when companion JSON config exists;
        falls back to weights_only=False only for legacy full-dict checkpoints.
        """
        config_path, thresh_path = cls._companion_paths(path)
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                cfg = json.load(f)

            model = cls(
                input_dim=cfg['input_dim'],
                encoding_dims=cfg['encoding_dims'],
                dropout_rate=cfg.get('dropout_rate', 0.2),
                use_batch_norm=cfg.get('use_batch_norm', True),
                learning_rate=cfg.get('learning_rate', 0.001),
                batch_size=cfg.get('batch_size', 256),
                epochs=cfg.get('epochs', 100),
                threshold_percentile=cfg.get('threshold_percentile', 95.0),
                device=device,
            )
            state_dict = torch.load(path, map_location='cpu', weights_only=True)
            model.model.load_state_dict(state_dict)
            model.history = cfg.get('history', {'train_loss': [], 'val_loss': []})
            model.metadata = cfg.get('metadata', model.metadata)

            if os.path.exists(thresh_path):
                with open(thresh_path, 'r', encoding='utf-8') as f:
                    tdata = json.load(f)
                model.threshold = float(tdata['threshold'])

            logger.info(f"Loaded Autoencoder model (weights_only=True) from {path}")
            return model

        # Legacy full-checkpoint fallback
        state = torch.load(path, map_location='cpu', weights_only=False)
        model = cls(
            input_dim=state['input_dim'],
            encoding_dims=state['encoding_dims'],
            dropout_rate=state['dropout_rate'],
            learning_rate=state['learning_rate'],
            batch_size=state['batch_size'],
            epochs=state['epochs'],
            threshold_percentile=state['threshold_percentile'],
            device=device
        )
        model.model.load_state_dict(state['model_state_dict'])
        model.optimizer.load_state_dict(state['optimizer_state_dict'])
        model.threshold = state['threshold']
        model.history = state['history']
        model.metadata = state['metadata']
        logger.info(f"Loaded legacy Autoencoder model from {path}")
        return model


def create_autoencoder(input_dim: int, **kwargs) -> AnomalyAutoencoder:
    """Factory function to create AnomalyAutoencoder."""
    return AnomalyAutoencoder(input_dim=input_dim, **kwargs)
