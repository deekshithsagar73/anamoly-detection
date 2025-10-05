"""
Variational Autoencoder implementation for anomaly detection.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
from typing import List, Tuple


class VariationalAutoencoder(keras.Model):
    """
    Variational Autoencoder for anomaly detection.
    
    Architecture:
    - Encoder: Input -> Hidden -> Latent (mean, log_var)
    - Decoder: Latent -> Hidden -> Output
    - Loss: Reconstruction + KL Divergence
    """
    
    def __init__(self, input_dim: int, latent_dim: int, hidden_dims: List[int] = [64, 32]):
        """
        Initialize the VAE.
        
        Args:
            input_dim: Input dimension
            latent_dim: Latent space dimension
            hidden_dims: Hidden layer dimensions
        """
        super(VariationalAutoencoder, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        
        # Build encoder
        self.encoder = self._build_encoder()
        
        # Build decoder
        self.decoder = self._build_decoder()
        
    def _build_encoder(self) -> keras.Sequential:
        """Build encoder network."""
        encoder_layers = []
        
        # Hidden layers
        for dim in self.hidden_dims:
            encoder_layers.append(layers.Dense(dim, activation='relu'))
        
        # Output layer (mean and log_var)
        encoder_layers.append(layers.Dense(self.latent_dim * 2))
        
        return keras.Sequential(encoder_layers, name='encoder')
    
    def _build_decoder(self) -> keras.Sequential:
        """Build decoder network."""
        decoder_layers = []
        
        # Hidden layers (reverse order)
        for dim in reversed(self.hidden_dims):
            decoder_layers.append(layers.Dense(dim, activation='relu'))
        
        # Output layer
        decoder_layers.append(layers.Dense(self.input_dim, activation='sigmoid'))
        
        return keras.Sequential(decoder_layers, name='decoder')
    
    def encode(self, x: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Encode input to latent space.
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple of (mean, log_var)
        """
        encoded = self.encoder(x)
        mean, log_var = tf.split(encoded, 2, axis=1)
        return mean, log_var
    
    def reparameterize(self, mean: tf.Tensor, log_var: tf.Tensor) -> tf.Tensor:
        """
        Reparameterization trick for VAE.
        
        Args:
            mean: Latent mean
            log_var: Latent log variance
            
        Returns:
            Sampled latent vector
        """
        eps = tf.random.normal(shape=tf.shape(mean))
        return mean + tf.exp(0.5 * log_var) * eps
    
    def decode(self, z: tf.Tensor) -> tf.Tensor:
        """
        Decode latent vector to reconstruction.
        
        Args:
            z: Latent vector
            
        Returns:
            Reconstructed input
        """
        return self.decoder(z)
    
    def call(self, x: tf.Tensor, training: bool = None) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """
        Forward pass through VAE.
        
        Args:
            x: Input tensor
            training: Training mode flag
            
        Returns:
            Tuple of (reconstruction, mean, log_var)
        """
        mean, log_var = self.encode(x)
        z = self.reparameterize(mean, log_var)
        reconstruction = self.decode(z)
        return reconstruction, mean, log_var
    
    def get_latent_representation(self, x: tf.Tensor) -> tf.Tensor:
        """
        Get latent representation without sampling.
        
        Args:
            x: Input tensor
            
        Returns:
            Latent mean
        """
        mean, _ = self.encode(x)
        return mean
    
    def generate(self, num_samples: int) -> tf.Tensor:
        """
        Generate samples from the model.
        
        Args:
            num_samples: Number of samples to generate
            
        Returns:
            Generated samples
        """
        z = tf.random.normal(shape=(num_samples, self.latent_dim))
        return self.decode(z)
    
    def compute_loss(self, x: tf.Tensor) -> tf.Tensor:
        """
        Compute VAE loss.
        
        Args:
            x: Input tensor
            
        Returns:
            Total loss
        """
        reconstruction, mean, log_var = self(x)
        
        # Reconstruction loss
        reconstruction_loss = tf.reduce_mean(tf.square(x - reconstruction))
        
        # KL divergence loss
        kl_loss = -0.5 * tf.reduce_mean(1 + log_var - tf.square(mean) - tf.exp(log_var))
        
        return reconstruction_loss + kl_loss
