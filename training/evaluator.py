"""
Model evaluation and metrics calculation.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix, classification_report

from ..models.anomaly_detector import AnomalyDetector
from ..data.preprocessor import DataPreprocessor


class ModelEvaluator:
    """
    Comprehensive model evaluation pipeline.
    """
    
    def __init__(self, model: AnomalyDetector):
        """
        Initialize the evaluator.
        
        Args:
            model: Trained anomaly detection model
        """
        self.model = model
        self.evaluation_results = {}
        
    def evaluate_on_dataset(self, dataset_name: str, category: str = "realAWSCloudwatch") -> Dict[str, Any]:
        """
        Evaluate model on a specific dataset.
        
        Args:
            dataset_name: Name of the dataset
            category: Dataset category
            
        Returns:
            Evaluation results
        """
        print(f"Evaluating on dataset: {dataset_name}")
        print("-" * 50)
        
        # Load and preprocess data
        preprocessor = DataPreprocessor(
            window_size=self.model.input_dim,
            overlap=0.5
        )
        
        windows, original_data = preprocessor.preprocess_pipeline(dataset_name, category)
        
        # Detect anomalies
        detection_results = self.model.detect_anomaly(windows)
        
        # Calculate metrics
        metrics = self._calculate_metrics(detection_results, dataset_name, category)
        
        # Store results
        self.evaluation_results[dataset_name] = {
            'dataset_name': dataset_name,
            'category': category,
            'total_windows': len(windows),
            'anomalies_detected': np.sum(detection_results['is_anomaly']),
            'detection_rate': np.sum(detection_results['is_anomaly']) / len(windows),
            'metrics': metrics,
            'detection_results': detection_results
        }
        
        return self.evaluation_results[dataset_name]
    
    def _calculate_metrics(self, detection_results: Dict, dataset_name: str, category: str) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            detection_results: Model detection results
            dataset_name: Name of the dataset
            category: Dataset category
            
        Returns:
            Dictionary of metrics
        """
        is_anomaly = detection_results['is_anomaly']
        anomaly_scores = detection_results['anomaly_score']
        
        # Basic metrics
        total_windows = len(is_anomaly)
        anomalies_detected = np.sum(is_anomaly)
        detection_rate = anomalies_detected / total_windows
        
        # Score statistics
        score_mean = np.mean(anomaly_scores)
        score_std = np.std(anomaly_scores)
        score_max = np.max(anomaly_scores)
        score_min = np.min(anomaly_scores)
        
        # Threshold analysis
        threshold = self.model.threshold
        high_confidence_anomalies = np.sum(anomaly_scores > threshold * 2)
        
        metrics = {
            'total_windows': total_windows,
            'anomalies_detected': anomalies_detected,
            'detection_rate': detection_rate,
            'score_mean': score_mean,
            'score_std': score_std,
            'score_max': score_max,
            'score_min': score_min,
            'threshold': threshold,
            'high_confidence_anomalies': high_confidence_anomalies,
            'confidence_ratio': high_confidence_anomalies / max(anomalies_detected, 1)
        }
        
        return metrics
    
    def benchmark_multiple_datasets(self, datasets: List[Tuple[str, str]]) -> Dict[str, Dict[str, Any]]:
        """
        Benchmark model on multiple datasets.
        
        Args:
            datasets: List of (dataset_name, category) tuples
            
        Returns:
            Benchmark results
        """
        benchmark_results = {}
        
        for dataset_name, category in datasets:
            try:
                results = self.evaluate_on_dataset(dataset_name, category)
                benchmark_results[dataset_name] = results
            except Exception as e:
                print(f"Error evaluating {dataset_name}: {e}")
                benchmark_results[dataset_name] = {'error': str(e)}
        
        return benchmark_results
    
    def plot_anomaly_scores(self, dataset_name: str, save_path: Optional[str] = None) -> None:
        """
        Plot anomaly scores over time.
        
        Args:
            dataset_name: Name of the dataset
            save_path: Path to save plot
        """
        if dataset_name not in self.evaluation_results:
            print(f"No evaluation results for {dataset_name}")
            return
        
        results = self.evaluation_results[dataset_name]
        detection_results = results['detection_results']
        
        plt.figure(figsize=(15, 8))
        
        # Plot anomaly scores
        plt.subplot(2, 1, 1)
        scores = detection_results['anomaly_score']
        plt.plot(scores, 'b-', alpha=0.7, linewidth=1)
        plt.axhline(y=self.model.threshold, color='r', linestyle='--', label='Threshold')
        plt.axhline(y=self.model.threshold * 2, color='orange', linestyle='--', label='High Confidence')
        plt.title(f'Anomaly Scores - {dataset_name}')
        plt.xlabel('Window Index')
        plt.ylabel('Anomaly Score')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot detection flags
        plt.subplot(2, 1, 2)
        is_anomaly = detection_results['is_anomaly']
        plt.plot(is_anomaly.astype(int), 'r-', alpha=0.8, linewidth=2)
        plt.title(f'Anomaly Detections - {dataset_name}')
        plt.xlabel('Window Index')
        plt.ylabel('Anomaly Detected')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Anomaly scores plot saved to: {save_path}")
        
        plt.show()
    
    def generate_evaluation_report(self) -> str:
        """
        Generate comprehensive evaluation report.
        
        Returns:
            Formatted report string
        """
        if not self.evaluation_results:
            return "No evaluation results available"
        
        report = []
        report.append("=" * 60)
        report.append("VAE ANOMALY DETECTION - EVALUATION REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Summary statistics
        total_datasets = len(self.evaluation_results)
        successful_evaluations = sum(1 for r in self.evaluation_results.values() if 'error' not in r)
        
        report.append(f"Total Datasets Evaluated: {total_datasets}")
        report.append(f"Successful Evaluations: {successful_evaluations}")
        report.append("")
        
        # Individual dataset results
        for dataset_name, results in self.evaluation_results.items():
            if 'error' in results:
                report.append(f"❌ {dataset_name}: {results['error']}")
                continue
            
            metrics = results['metrics']
            report.append(f"📊 {dataset_name}:")
            report.append(f"   Detection Rate: {metrics['detection_rate']:.2%}")
            report.append(f"   Anomalies Detected: {metrics['anomalies_detected']}/{metrics['total_windows']}")
            report.append(f"   Average Score: {metrics['score_mean']:.4f}")
            report.append(f"   High Confidence: {metrics['high_confidence_anomalies']}")
            report.append("")
        
        # Overall performance
        if successful_evaluations > 0:
            avg_detection_rate = np.mean([
                r['metrics']['detection_rate'] 
                for r in self.evaluation_results.values() 
                if 'error' not in r
            ])
            
            report.append("📈 OVERALL PERFORMANCE:")
            report.append(f"   Average Detection Rate: {avg_detection_rate:.2%}")
            report.append("")
        
        report.append("=" * 60)
        
        return "\n".join(report)
    
    def save_evaluation_results(self, filepath: str) -> None:
        """
        Save evaluation results to file.
        
        Args:
            filepath: Path to save results
        """
        import json
        
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for dataset_name, results in self.evaluation_results.items():
            if 'error' in results:
                serializable_results[dataset_name] = results
            else:
                serializable_results[dataset_name] = {
                    'dataset_name': results['dataset_name'],
                    'category': results['category'],
                    'total_windows': int(results['total_windows']),
                    'anomalies_detected': int(results['anomalies_detected']),
                    'detection_rate': float(results['detection_rate']),
                    'metrics': {k: float(v) if isinstance(v, (int, float, np.number)) else v 
                               for k, v in results['metrics'].items()}
                }
        
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"Evaluation results saved to: {filepath}")
