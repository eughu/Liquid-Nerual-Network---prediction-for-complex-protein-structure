"""
Liquid Neural Network Implementation

This module implements a Liquid Neural Network (LNN) for processing sequential data.
LNNs are particularly well-suited for modeling temporal dynamics in complex systems.
"""

import torch
import torch.nn as nn
import numpy as np
import sys
import os

# Add the project root to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class LiquidNeuralNetwork(nn.Module):
    """
    Liquid Neural Network implementation using PyTorch.
    
    The LNN consists of a reservoir of randomly connected neurons with dynamic behavior.
    The output layer is trained to read out the desired signal from the reservoir states.
    """
    
    def __init__(self, input_size, reservoir_size, output_size, spectral_radius=0.85, leak_rate=0.7):
        """
        Initialize the Liquid Neural Network.
        
        Args:
            input_size (int): Dimension of input features
            reservoir_size (int): Number of neurons in the reservoir
            output_size (int): Dimension of output
            spectral_radius (float): Scaling factor for reservoir weights
            leak_rate (float): Leak rate for updating reservoir state
        """
        super(LiquidNeuralNetwork, self).__init__()
        
        self.input_size = input_size
        self.reservoir_size = reservoir_size
        self.output_size = output_size
        self.leak_rate = leak_rate
        
        # Initialize reservoir weights (sparse random connections with 20% connectivity)
        self.W_res = torch.randn(reservoir_size, reservoir_size) * 0.1
        # Make sparse (only 20% connections)
        mask = (torch.rand(reservoir_size, reservoir_size) < 0.2).float()
        self.W_res = self.W_res * mask
        # Scale to desired spectral radius
        eigenvalues = torch.linalg.eigvals(self.W_res)
        self.W_res = self.W_res * (spectral_radius / torch.max(torch.abs(eigenvalues)))
        
        # Input weights (sparse random connections)
        self.W_in = torch.randn(reservoir_size, input_size) * 0.1
        
        # Output weights (trained during learning)
        self.W_out = nn.Linear(reservoir_size, output_size)
        
        # Reservoir state
        self.reservoir_state = torch.zeros(reservoir_size)
        
    def forward(self, input_seq):
        """
        Forward pass through the LNN.
        
        Args:
            input_seq (torch.Tensor): Input sequence of shape (seq_len, input_size)
            
        Returns:
            torch.Tensor: Output of shape (seq_len, output_size)
        """
        seq_len = input_seq.shape[0]
        outputs = []
        
        # Process each time step
        for t in range(seq_len):
            # Update reservoir state with leaky integration
            input_effect = torch.matmul(self.W_in, input_seq[t])
            reservoir_effect = torch.matmul(self.W_res, self.reservoir_state)
            new_state = torch.tanh(input_effect + reservoir_effect)
            self.reservoir_state = (1 - self.leak_rate) * self.reservoir_state + self.leak_rate * new_state
            
            # Compute output
            output = self.W_out(self.reservoir_state)
            outputs.append(output)
        
        return torch.stack(outputs)

class SupercomplexEnergyPredictor(nn.Module):
    """
    Supercomplex Assembly Energy Predictor using LNN.
    
    This model adapts the LNN for predicting assembly energies of supercomplex structures.
    It processes structural features as sequential data to capture spatial relationships.
    """
    
    def __init__(self, feature_size, reservoir_size=256, spectral_radius=0.85, leak_rate=0.7):
        """
        Initialize the Supercomplex Energy Predictor.
        
        Args:
            feature_size (int): Dimension of structural features
            reservoir_size (int): Number of neurons in the LNN reservoir
            spectral_radius (float): Scaling factor for reservoir weights
            leak_rate (float): Leak rate for updating reservoir state
        """
        super(SupercomplexEnergyPredictor, self).__init__()
        
        self.lnn = LiquidNeuralNetwork(
            input_size=feature_size,
            reservoir_size=reservoir_size,
            output_size=1,  # Single energy output
            spectral_radius=spectral_radius,
            leak_rate=leak_rate
        )
        
        # Add a dropout layer for regularization
        self.dropout = nn.Dropout(p=0.3)
        
        # Add a dense layer to refine the output
        self.fc = nn.Linear(1, 1)
        
    def forward(self, features):
        """
        Predict assembly energy from structural features.
        
        Args:
            features (torch.Tensor): Structural features of shape (batch_size, seq_len, feature_size) or (seq_len, feature_size)
            
        Returns:
            torch.Tensor: Predicted assembly energy
        """
        # Handle batch dimension if present
        if len(features.shape) == 3:
            batch_size = features.shape[0]
            energies = []
            for i in range(batch_size):
                # Process each sample in the batch
                lnn_output = self.lnn(features[i])
                # Apply dropout
                lnn_output = self.dropout(lnn_output)
                # Aggregate over sequence to get energy prediction
                energy = torch.mean(lnn_output)
                energies.append(energy)
            return torch.stack(energies).unsqueeze(1)
        else:
            # Process single sample
            lnn_output = self.lnn(features)
            # Apply dropout
            lnn_output = self.dropout(lnn_output)
            # Aggregate over sequence to get energy prediction
            energy = torch.mean(lnn_output)
            # Refine with dense layer
            energy = self.fc(energy.unsqueeze(0))
            return energy