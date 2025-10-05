"""
Model training orchestrator.
"""

import os
import time
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple
import matplotlib.pyplot as plt

from ..data.preprocessor import DataPreprocessor
from ..data.dataset_loader import NABDatasetLoader
from ..models.anomaly_detector import AnomalyDetector


class ModelTrainer:
    """
    Comprehensive model training pipeline.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the trainer.
        
        Args:
            config: Training configuration
        """
        self.config = config
        self.preprocessor = DataPreprocessor(
            window_size=config.get('window_size', 10),
            overlap=config.get('overlap', 0.5)
        )
        self.dataset_loader = NABDatasetLoader()
        self.training_history = None
        self.model = None
        
    def train_single_dataset(self, dataset_name: str, category: str = "realAWSCloudwatch") -> Dict[str, Any]:
        """
        Train model on a single dataset.
        
        Args:
            dataset_name: Name of the dataset
            category: Dataset category
            
        Returns:
            Training results
        """
        print(f"Training on dataset: {dataset_name}")
        print("-" * 50)
        
        # Load and preprocess data
        start_time = time.time()
        windows, original_data = self.preprocessor.preprocess_pipeline(dataset_name, category)
        preprocessing_time = time.time() - start_time
        
        print(f"Data preprocessing completed in {preprocessing_time:.2f}s")
        print(f"Training windows: {windows.shape}")
        
        # Initialize model
        self.model = AnomalyDetector(
            input_dim=self.config.get('window_size', 10),
            latent_dim=self.config.get('latent_dim', 5)
        )
        
        # Train model
        start_time = time.time()
        self.training_history = self.model.train(
            windows,
            epochs=self.config.get('epochs', 50),
            batch_size=self.config.get('batch_size', 32)
        )
        training_time = time.time() - start_time
        
        print(f"Model training completed in {training_time:.2f}s")
        
        # Get training statistics
        final_loss = self.training_history.history['loss'][-1]
        val_loss = self.training_history.history.get('val_loss', [None])[-1]
        
        results = {
            'dataset_name': dataset_name,
            'category': category,
            'preprocessing_time': preprocessing_time,
            'training_time': training_time,
            'total_time': preprocessing_time + training_time,
            'final_loss': final_loss,
            'val_loss': val_loss,
            'training_windows': len(windows),
            'model': self.model,
            'history': self.training_history
        }
        
        return results
    
    def train_multiple_datasets(self, datasets: list) -> Dict[str, Dict[str, Any]]:
        """
        Train models on multiple datasets.
        
        Args:
            datasets: List of (dataset_name, category) tuples
            
        Returns:
            Results for all datasets
        """
        all_results = {}
        
        for dataset_name, category in datasets:
            try:
                results = self.train_single_dataset(dataset_name, category)
                all_results[dataset_name] = results
            except Exception as e:
                print(f"Error training {dataset_name}: {e}")
                all_results[dataset_name] = {'error': str(e)}
        
        return all_results
    
    def save_model(self, filepath: str) -> None:
        """
        Save trained model.
        
        Args:
            filepath: Path to save model
        """
        if self.model is None:
            raise ValueError("No model to save. Train a model first.")
        
        # Create results directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        self.model.save_model(filepath)
        print(f"Model saved to: {filepath}")
    
    def plot_training_history(self, save_path: Optional[str] = None) -> None:
        """
        Plot training history.
        
        Args:
            save_path: Path to save plot
        """
        if self.training_history is None:
            print("No training history available")
            return
        
        plt.figure(figsize=(12, 4))
        
        # Loss plot
        plt.subplot(1, 2, 1)
        plt.plot(self.training_history.history['loss'], label='Training Loss')
        if 'val_loss' in self.training_history.history:
            plt.plot(self.training_history.history['val_loss'], label='Validation Loss')
        plt.title('Training History')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Learning curve
        plt.subplot(1, 2, 2)
        epochs = range(1, len(self.training_history.history['loss']) + 1)
        plt.plot(epochs, self.training_history.history['loss'], 'b-', label='Training Loss')
        if 'val_loss' in self.training_history.history:
            plt.plot(epochs, self.training_history.history['val_loss'], 'r-', label='Validation Loss')
        plt.title('Learning Curve')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to: {save_path}")
        
        plt.show()
    
    def get_training_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive training summary.
        
        Returns:
            Training summary
        """
        if self.training_history is None:
            return {"error": "No training history available"}
        
        history = self.training_history.history
        
        summary = {
            'total_epochs': len(history['loss']),
            'final_training_loss': history['loss'][-1],
            'best_training_loss': min(history['loss']),
            'training_loss_improvement': history['loss'][0] - history['loss'][-1],
            'convergence_epoch': self._find_convergence_epoch(history['loss']),
            'overfitting_detected': self._detect_overfitting(history)
        }
        
        if 'val_loss' in history:
            summary.update({
                'final_validation_loss': history['val_loss'][-1],
                'best_validation_loss': min(history['val_loss']),
                'validation_loss_improvement': history['val_loss'][0] - history['val_loss'][-1]
            })
        
        return summary
    
    def _find_convergence_epoch(self, losses: list, patience: int = 5) -> int:
        """Find epoch where training converged."""
        best_loss = float('inf')
        best_epoch = 0
        
        for epoch, loss in enumerate(losses):
            if loss < best_loss:
                best_loss = loss
                best_epoch = epoch
        
        return best_epoch
    
    def _detect_overfitting(self, history: Dict[str, list]) -> bool:
        """Detect if model is overfitting."""
        if 'val_loss' not in history:
            return False
        
        train_losses = history['loss']
        val_losses = history['val_loss']
        
        # Check if validation loss starts increasing while training loss decreases
        if len(val_losses) > 10:
            recent_train = train_losses[-5:]
            recent_val = val_losses[-5:]
            
            train_trend = np.mean(np.diff(recent_train))
            val_trend = np.mean(np.diff(recent_val))
            
            return val_trend > 0 and train_trend < 0
        
        return False
