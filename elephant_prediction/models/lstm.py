"""
LSTM model for region prediction.
"""

import torch
import torch.nn as nn


class LSTMRegionPredictor(nn.Module):
    """LSTM model for predicting next coordinate (Lat/Lon)."""
    
    def __init__(self, input_size: int, hidden_size: int, output_size: int = 2,
                 num_layers: int = 2, dropout: float = 0.3):
        """
        Initialize LSTM predictor (Regression).
        
        Args:
            input_size: Number of movement features
            hidden_size: LSTM hidden state size
            output_size: Output dimension (2 for Lat/Lon)
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super(LSTMRegionPredictor, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size)
        )
    
    def forward(self, features):
        """
        Forward pass.
        
        Args:
            features: Movement features (batch_size, seq_len, input_size)
            
        Returns:
            Predicted coordinates (batch_size, 2)
        """
        # LSTM output
        lstm_out, _ = self.lstm(features)
        
        # Take the output from the last time step
        last_output = lstm_out[:, -1, :]
        
        # Fully connected layers
        output = self.fc(last_output)
        
        return output
