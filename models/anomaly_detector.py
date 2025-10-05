import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import json
from datetime import datetime

class VariationalAutoencoder(keras.Model):
    def __init__(self, input_dim, latent_dim, hidden_dims=[64, 32]):
        super(VariationalAutoencoder, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Encoder
        self.encoder = keras.Sequential([
            layers.Dense(hidden_dims[0], activation='relu'),
            layers.Dense(hidden_dims[1], activation='relu'),
            layers.Dense(latent_dim * 2)  # mean and log_var
        ])
        
        # Decoder
        self.decoder = keras.Sequential([
            layers.Dense(hidden_dims[1], activation='relu'),
            layers.Dense(hidden_dims[0], activation='relu'),
            layers.Dense(input_dim, activation='sigmoid')
        ])
        
    def encode(self, x):
        encoded = self.encoder(x)
        mean, log_var = tf.split(encoded, 2, axis=1)
        return mean, log_var
    
    def reparameterize(self, mean, log_var):
        eps = tf.random.normal(shape=tf.shape(mean))
        return mean + tf.exp(0.5 * log_var) * eps
    
    def decode(self, z):
        return self.decoder(z)
    
    def call(self, x):
        mean, log_var = self.encode(x)
        z = self.reparameterize(mean, log_var)
        reconstructed = self.decode(z)
        return reconstructed, mean, log_var

class AnomalyDetector:
    def __init__(self, input_dim=10, latent_dim=5):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.vae = VariationalAutoencoder(input_dim, latent_dim)
        self.scaler = StandardScaler()
        self.threshold = 0.1
        self.is_trained = False
        
    def compile_model(self):
        """Compile the VAE model with custom loss"""
        self.vae.compile(optimizer='adam', loss=self.vae_loss)
        
    def vae_loss(self, y_true, y_pred):
        """Custom VAE loss function"""
        # For VAE, we need to handle the model output differently
        # y_pred should be (reconstructed, mean, log_var)
        if isinstance(y_pred, (list, tuple)) and len(y_pred) == 3:
            x_reconstructed, mean, log_var = y_pred
        else:
            # Fallback for simple reconstruction
            x_reconstructed = y_pred
            mean = tf.zeros_like(y_true)
            log_var = tf.zeros_like(y_true)
        
        reconstruction_loss = tf.reduce_mean(tf.square(y_true - x_reconstructed))
        kl_loss = -0.5 * tf.reduce_mean(1 + log_var - tf.square(mean) - tf.exp(log_var))
        return reconstruction_loss + kl_loss
    
    def train(self, data, epochs=100, batch_size=32):
        """Train the VAE model"""
        # Preprocess data
        data_scaled = self.scaler.fit_transform(data)
        
        # Compile model with simple loss for now
        self.vae.compile(optimizer='adam', loss='mse')
        
        # Train model
        history = self.vae.fit(
            data_scaled, data_scaled,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            verbose=0
        )
        
        self.is_trained = True
        return history
    
    def detect_anomaly(self, data):
        """Detect anomalies in the data"""
        if not self.is_trained:
            raise ValueError("Model must be trained before detection")
        
        # Preprocess data
        data_scaled = self.scaler.transform(data)
        
        # Get reconstruction
        reconstructed, mean, log_var = self.vae(data_scaled)
        
        # Calculate reconstruction error
        reconstruction_error = tf.reduce_mean(tf.square(data_scaled - reconstructed), axis=1)
        
        # Determine if anomaly
        is_anomaly = reconstruction_error > self.threshold
        anomaly_score = reconstruction_error.numpy()
        
        return {
            'is_anomaly': is_anomaly.numpy(),
            'anomaly_score': anomaly_score,
            'reconstruction_error': reconstruction_error.numpy()
        }
    
    def set_threshold(self, threshold):
        """Set the anomaly detection threshold"""
        self.threshold = threshold
    
    def save_model(self, filepath):
        """Save the trained model"""
        # Get weights as a list of numpy arrays
        weights = self.vae.get_weights()
        
        model_data = {
            'scaler_mean': self.scaler.mean_,
            'scaler_scale': self.scaler.scale_,
            'threshold': self.threshold,
            'input_dim': self.input_dim,
            'latent_dim': self.latent_dim
        }
        
        # Save weights separately
        np.savez(filepath, **model_data)
        
        # Save weights to a separate file
        weights_file = filepath.replace('.npz', '_weights.npz')
        np.savez(weights_file, *weights)
    
    def load_model(self, filepath):
        """Load a trained model"""
        model_data = np.load(filepath)
        self.vae.set_weights(model_data['weights'])
        self.scaler.mean_ = model_data['scaler_mean']
        self.scaler.scale_ = model_data['scaler_scale']
        self.threshold = model_data['threshold']
        self.is_trained = True

class IoTIntegration:
    def __init__(self, detector):
        self.detector = detector
        self.sensor_data = []
        self.alert_history = []
    
    def collect_sensor_data(self, sensor_id, data):
        """Collect data from IoT sensors"""
        timestamp = datetime.now()
        sensor_record = {
            'sensor_id': sensor_id,
            'timestamp': timestamp,
            'data': data
        }
        self.sensor_data.append(sensor_record)
        
        # Analyze for anomalies
        result = self.detector.detect_anomaly([data])
        
        if result['is_anomaly'][0]:
            self.send_alert(sensor_id, result['anomaly_score'][0])
        
        return result
    
    def send_alert(self, sensor_id, anomaly_score):
        """Send alert for detected anomaly"""
        alert = {
            'sensor_id': sensor_id,
            'timestamp': datetime.now(),
            'anomaly_score': float(anomaly_score),
            'severity': 'HIGH' if anomaly_score > 0.5 else 'MEDIUM'
        }
        self.alert_history.append(alert)
        
        # In real implementation, this would send to monitoring system
        print(f"ALERT: Anomaly detected in sensor {sensor_id}")
        print(f"Score: {anomaly_score:.4f}, Severity: {alert['severity']}")
    
    def get_alert_history(self):
        """Get history of all alerts"""
        return self.alert_history

# Example usage
if __name__ == "__main__":
    # Initialize detector
    detector = AnomalyDetector(input_dim=10, latent_dim=5)
    
    # Generate sample training data (normal manufacturing data)
    np.random.seed(42)
    normal_data = np.random.normal(0, 1, (1000, 10))
    
    # Train the model
    print("Training anomaly detection model...")
    history = detector.train(normal_data, epochs=50)
    
    # Test with normal data
    test_normal = np.random.normal(0, 1, (10, 10))
    result_normal = detector.detect_anomaly(test_normal)
    print(f"Normal data anomalies: {np.sum(result_normal['is_anomaly'])}")
    
    # Test with anomalous data
    test_anomalous = np.random.normal(0, 3, (10, 10))  # Higher variance
    result_anomalous = detector.detect_anomaly(test_anomalous)
    print(f"Anomalous data anomalies: {np.sum(result_anomalous['is_anomaly'])}")
    
    # IoT Integration example
    iot = IoTIntegration(detector)
    
    # Simulate sensor data
    for i in range(5):
        sensor_data = np.random.normal(0, 1, 10)
        iot.collect_sensor_data(f"sensor_{i}", sensor_data)
    
    print(f"Total alerts generated: {len(iot.get_alert_history())}")
