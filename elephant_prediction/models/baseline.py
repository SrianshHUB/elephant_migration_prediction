"""
Baseline persistence model.
"""

import numpy as np
import pandas as pd
from typing import Dict


class PersistenceBaseline:
    """Baseline model: predict elephant stays in same region."""
    
    def predict(self, X, y, df, metadata, grid_metadata) -> Dict:
        """
        Make predictions using persistence baseline.
        
        Args:
            X: Input sequences
            y: True target regions
            df: Original dataframe
            metadata: Sequence metadata
            grid_metadata: Grid information
            
        Returns:
            Dictionary with predictions and metrics
        """
        predictions = []
        
        for i, meta in enumerate(metadata):
            seg_id = meta['trajectory_segment']
            end_idx = meta['end_idx']
            
            # Get the region at the last time step of the input
            seg_df = df[df['trajectory_segment'] == seg_id].reset_index(drop=True)
            last_region = seg_df.iloc[end_idx - 1]['region_id']
            predictions.append(last_region)
        
        return np.array(predictions)
