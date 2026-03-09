
import sys
import os
import numpy as np
import pandas as pd

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elephant_prediction import config
from elephant_prediction.data import load_elephant_data, segment_trajectories
from elephant_prediction.features import compute_movement_features, encode_cyclical_time
from elephant_prediction.spatial import create_grid
from elephant_prediction.training import create_sequences

def check_overlap():
    print("Loading data...")
    df = load_elephant_data(config.DATA_CSV, verbose=False)
    df = segment_trajectories(df, config.MAX_TIME_GAP_HOURS, verbose=False)
    df = compute_movement_features(df, verbose=False)
    df = encode_cyclical_time(df)
    df, grid_metadata = create_grid(df, config.GRID_SIZE_KM, verbose=False)
    
    # Create sequences
    X_f, X_r, y, metadata = create_sequences(
        df, 
        window_size=config.WINDOW_SIZE,
        feature_cols=config.FEATURE_COLUMNS,
        verbose=False
    )
    
    # Temporal Split
    n_train_val = int(0.8 * len(y))
    y_train_val = y[:n_train_val]
    y_test = y[n_train_val:]
    
    train_regions = set(np.unique(y_train_val))
    test_regions = set(np.unique(y_test))
    
    print(f"Unique Train Regions: {len(train_regions)}")
    print(f"Unique Test Regions: {len(test_regions)}")
    
    overlap = train_regions.intersection(test_regions)
    unseen = test_regions - train_regions
    
    print(f"Overlapping Regions: {len(overlap)}")
    print(f"Unseen Regions in Test: {len(unseen)}")
    print(f"Percentage of Test Regions Unseen: {len(unseen) / len(test_regions) * 100:.2f}%")
    
    # Check how many samples in test set belong to unseen regions
    unseen_samples = np.sum([1 for r in y_test if r in unseen])
    print(f"Test Samples in Unseen Regions: {unseen_samples} out of {len(y_test)}")
    print(f"Percentage of Test Samples Unseen: {unseen_samples / len(y_test) * 100:.2f}%")

if __name__ == "__main__":
    check_overlap()
