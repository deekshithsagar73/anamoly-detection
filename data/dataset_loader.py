"""
NAB dataset loader and utilities.
"""

import os
import json
import pandas as pd
from typing import Dict, List, Optional, Tuple
import numpy as np


class NABDatasetLoader:
    """
    Loader for Numenta Anomaly Benchmark datasets.
    """
    
    def __init__(self, nab_path: str = "NAB-master"):
        """
        Initialize the dataset loader.
        
        Args:
            nab_path: Path to NAB dataset
        """
        self.nab_path = nab_path
        self.data_path = os.path.join(nab_path, "data")
        self.labels_path = os.path.join(nab_path, "labels", "combined_labels.json")
        self.labels = self._load_labels()
        
    def _load_labels(self) -> Dict:
        """Load anomaly labels."""
        try:
            with open(self.labels_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Warning: Labels file not found at {self.labels_path}")
            return {}
    
    def list_datasets(self) -> Dict[str, List[str]]:
        """
        List all available datasets by category.
        
        Returns:
            Dictionary of categories and datasets
        """
        categories = {
            'AWS CloudWatch': 'realAWSCloudwatch',
            'Known Cause': 'realKnownCause',
            'Traffic': 'realTraffic',
            'Tweets': 'realTweets',
            'Ad Exchange': 'realAdExchange',
            'Artificial': 'artificialWithAnomaly'
        }
        
        available_datasets = {}
        
        for category, folder in categories.items():
            folder_path = os.path.join(self.data_path, folder)
            if os.path.exists(folder_path):
                files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
                available_datasets[category] = files
        
        return available_datasets
    
    def get_dataset_info(self, dataset_name: str, category: str = "realAWSCloudwatch") -> Dict:
        """
        Get comprehensive information about a dataset.
        
        Args:
            dataset_name: Name of the dataset
            category: Dataset category
            
        Returns:
            Dictionary with dataset information
        """
        file_path = os.path.join(self.data_path, category, f"{dataset_name}.csv")
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Dataset not found: {file_path}")
        
        # Load data
        data = pd.read_csv(file_path)
        data['timestamp'] = pd.to_datetime(data['timestamp'])
        
        # Get labels
        label_key = f"{category}/{dataset_name}.csv"
        labels = self.labels.get(label_key, [])
        
        info = {
            'name': dataset_name,
            'category': category,
            'file_path': file_path,
            'total_points': len(data),
            'date_range': {
                'start': data['timestamp'].min(),
                'end': data['timestamp'].max()
            },
            'value_stats': {
                'mean': data['value'].mean(),
                'std': data['value'].std(),
                'min': data['value'].min(),
                'max': data['value'].max()
            },
            'anomaly_labels': labels,
            'num_anomalies': len(labels)
        }
        
        return info
    
    def load_dataset_with_labels(self, dataset_name: str, category: str = "realAWSCloudwatch") -> Tuple[pd.DataFrame, List[str]]:
        """
        Load dataset with anomaly labels.
        
        Args:
            dataset_name: Name of the dataset
            category: Dataset category
            
        Returns:
            Tuple of (data, labels)
        """
        file_path = os.path.join(self.data_path, category, f"{dataset_name}.csv")
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Dataset not found: {file_path}")
        
        data = pd.read_csv(file_path)
        data['timestamp'] = pd.to_datetime(data['timestamp'])
        data = data.sort_values('timestamp').reset_index(drop=True)
        
        # Get labels
        label_key = f"{category}/{dataset_name}.csv"
        labels = self.labels.get(label_key, [])
        
        return data, labels
    
    def get_benchmark_datasets(self) -> List[Tuple[str, str]]:
        """
        Get recommended datasets for benchmarking.
        
        Returns:
            List of (dataset_name, category) tuples
        """
        return [
            ("ec2_cpu_utilization_24ae8d", "realAWSCloudwatch"),
            ("machine_temperature_system_failure", "realKnownCause"),
            ("nyc_taxi", "realKnownCause"),
            ("Twitter_volume_AAPL", "realTweets"),
            ("occupancy_6005", "realTraffic")
        ]
