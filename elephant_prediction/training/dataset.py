"""
PyTorch dataset and sequence creation.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from typing import Tuple, List


class ElephantMovementDataset(Dataset):
    """PyTorch dataset for elephant movement sequences."""
    
    def __init__(self, X_features, X_regions, y):
        """
        Initialize dataset.
        
        Args:
            X_features: Movement features (n_sequences, window_size, n_features)
            X_regions: Sequence of region IDs (n_sequences, window_size)
            y: Target region ID (n_sequences,)
        """
        self.X_features = torch.FloatTensor(X_features)
        self.X_regions = torch.LongTensor(X_regions)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X_features[idx], self.X_regions[idx], self.y[idx]


def create_sequences(df: pd.DataFrame, window_size: int = 10,
                     feature_cols: List[str] = None,
                     verbose: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List]:
    """
    Create sliding window sequences for training.
    
    Args:
        df: GPS data with features and region_id
        window_size: Number of time steps to use as input
        feature_cols: List of feature column names to use
        verbose: Print statistics
        
    Returns:
        - X_features: Input feature sequences (n_sequences, window_size, n_features)
        - X_regions: Input region ID sequences (n_sequences, window_size)
        - y: Target region IDs (n_sequences,)
        - metadata: List of dictionaries with sequence metadata
    """
    if verbose:
        print(f"\n{'='*80}")
        print(f"SEQUENCE CONSTRUCTION (window_size={window_size})")
        print("=" * 80)
    
    if feature_cols is None:
        feature_cols = [
            'step_length', 'speed', 'bearing', 'turning_angle',
            'hour_sin', 'hour_cos', 'day_sin', 'day_cos'
        ]
    
    if verbose:
        print(f"\nFeatures used: {feature_cols}")
    
    X_f_list = []
    X_r_list = []
    y_list = []
    metadata_list = []
    
    # Process each trajectory segment separately
    for seg_id in df['trajectory_segment'].unique():
        mask = df['trajectory_segment'] == seg_id
        seg_df = df[mask].reset_index(drop=True)
        
        if len(seg_df) < window_size + 1:
            continue
        
        # Extract features and regions
        features = seg_df[feature_cols].values
        regions = seg_df['region_id'].values
        coords = seg_df[['lat', 'lon']].values
        individual = seg_df['individual_id'].iloc[0]
        
        # Create sliding windows
        for i in range(len(seg_df) - window_size):
            # Check for NaN values in the window features
            window_f = features[i:i+window_size]
            if np.isnan(window_f).any():
                continue
            
            X_f_list.append(window_f)
            X_r_list.append(regions[i:i+window_size])
            
            # Displacement Target: next_coord - last_coord_in_window
            # Scale by TARGET_SCALE for numerical stability in MSE
            from elephant_prediction import config
            displacement = (coords[i + window_size] - coords[i + window_size - 1]) * getattr(config, 'TARGET_SCALE', 1.0)
            y_list.append(displacement)
            
            metadata_list.append({
                'trajectory_segment': seg_id,
                'individual_id': individual,
                'start_idx': i,
                'end_idx': i + window_size
            })
    
    X_features = np.array(X_f_list)
    X_regions = np.array(X_r_list)
    y = np.array(y_list)
    
    if verbose:
        print(f"\nSequence statistics:")
        print(f"  Total sequences: {len(y):,}")
        print(f"  Features shape: {X_features.shape}")
        print(f"  Regions shape: {X_regions.shape}")
        print(f"  Target shape: {y.shape} (Lat, Lon)")
        
    return X_features, X_regions, y, metadata_list
