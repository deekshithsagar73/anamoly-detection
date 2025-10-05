"""
Data preprocessing pipeline for anomaly detection.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from typing import Tuple, List, Optional
import os


class DataPreprocessor:
    """
    Comprehensive data preprocessing pipeline for time series anomaly detection.
    
    Features:
    - Time series windowing
    - Data normalization
    - Feature engineering
    - Data validation
    """
    
    def __init__(self, window_size: int = 10, overlap: float = 0.5):
        """
        Initialize the preprocessor.
        
        Args:
            window_size: Size of sliding windows
            overlap: Overlap ratio between consecutive windows
        """
        self.window_size = window_size
        self.overlap = overlap
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def load_nab_dataset(self, dataset_name: str, category: str = "realAWSCloudwatch") -> pd.DataFrame:
        """
        Load a NAB dataset.
        
        Args:
            dataset_name: Name of the dataset
            category: Dataset category
            
        Returns:
            Loaded dataset as DataFrame
        """
        data_path = f"NAB-master/data/{category}/{dataset_name}.csv"
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Dataset not found: {data_path}")
        
        data = pd.read_csv(data_path)
        data['timestamp'] = pd.to_datetime(data['timestamp'])
        data = data.sort_values('timestamp').reset_index(drop=True)
        
        return data
    
    def create_windows(self, data: pd.DataFrame, target_column: str = 'value') -> np.ndarray:
        """
        Create sliding windows from time series data.
        
        Args:
            data: Time series DataFrame
            target_column: Column to use for windowing
            
        Returns:
            Array of windows
        """
        values = data[target_column].values
        windows = []
        step_size = int(self.window_size * (1 - self.overlap))
        
        for i in range(0, len(values) - self.window_size + 1, step_size):
            window = values[i:i + self.window_size]
            windows.append(window)
        
        return np.array(windows)
    
    def normalize_data(self, data: np.ndarray, fit: bool = True) -> np.ndarray:
        """
        Normalize data using StandardScaler.
        
        Args:
            data: Input data
            fit: Whether to fit the scaler
            
        Returns:
            Normalized data
        """
        if fit:
            normalized_data = self.scaler.fit_transform(data)
            self.is_fitted = True
        else:
            if not self.is_fitted:
                raise ValueError("Scaler must be fitted before transforming")
            normalized_data = self.scaler.transform(data)
        
        return normalized_data
    
    def denormalize_data(self, data: np.ndarray) -> np.ndarray:
        """
        Denormalize data using fitted scaler.
        
        Args:
            data: Normalized data
            
        Returns:
            Denormalized data
        """
        if not self.is_fitted:
            raise ValueError("Scaler must be fitted before denormalizing")
        
        return self.scaler.inverse_transform(data)
    
    def validate_data(self, data: np.ndarray) -> bool:
        """
        Validate data quality.
        
        Args:
            data: Input data
            
        Returns:
            True if data is valid
        """
        if data.size == 0:
            return False
        
        if np.any(np.isnan(data)) or np.any(np.isinf(data)):
            return False
        
        return True
    
    def preprocess_pipeline(self, dataset_name: str, category: str = "realAWSCloudwatch") -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Complete preprocessing pipeline.
        
        Args:
            dataset_name: Name of the dataset
            category: Dataset category
            
        Returns:
            Tuple of (processed_windows, original_data)
        """
        # Load data
        data = self.load_nab_dataset(dataset_name, category)
        
        # Create windows
        windows = self.create_windows(data)
        
        # Validate data
        if not self.validate_data(windows):
            raise ValueError("Data validation failed")
        
        # Normalize data
        normalized_windows = self.normalize_data(windows, fit=True)
        
        return normalized_windows, data
    
    def get_data_statistics(self, data: pd.DataFrame) -> dict:
        """
        Get comprehensive data statistics.
        
        Args:
            data: Input DataFrame
            
        Returns:
            Dictionary of statistics
        """
        stats = {
            'total_points': len(data),
            'date_range': {
                'start': data['timestamp'].min(),
                'end': data['timestamp'].max()
            },
            'value_stats': {
                'mean': data['value'].mean(),
                'std': data['value'].std(),
                'min': data['value'].min(),
                'max': data['value'].max(),
                'median': data['value'].median()
            },
            'missing_values': data['value'].isnull().sum(),
            'duplicate_timestamps': data['timestamp'].duplicated().sum()
        }
        
        return stats
