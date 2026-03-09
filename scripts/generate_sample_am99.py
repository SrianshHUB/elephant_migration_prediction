import sys
import os
import torch
import numpy as np
import pandas as pd
import geopandas as gpd

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elephant_prediction import config
from elephant_prediction.data import load_elephant_data, segment_trajectories
from elephant_prediction.features import compute_movement_features, encode_cyclical_time
from elephant_prediction.spatial import create_grid
from elephant_prediction.training import create_sequences
from elephant_prediction.models import LSTMRegionPredictor
from elephant_prediction.evaluation import evaluate_model
from elephant_prediction.visualization import plot_sample_prediction

def generate_am99_sample():
    print("Loading and preparing data for AM99 sample...")
    df = load_elephant_data(config.DATA_CSV, verbose=False)
    df = segment_trajectories(df, config.MAX_TIME_GAP_HOURS, verbose=False)
    df = compute_movement_features(df, verbose=False)
    df = encode_cyclical_time(df)
    df, grid_metadata = create_grid(df, config.GRID_SIZE_KM, verbose=False)
    
    X_f, X_r, y, metadata = create_sequences(
        df, 
        window_size=config.WINDOW_SIZE,
        feature_cols=config.FEATURE_COLUMNS,
        verbose=False
    )
    
    # Temporal split
    n_train_val = int(0.8 * len(y))
    X_f_test = X_f[n_train_val:]
    X_r_test = X_r[n_train_val:]
    y_test = y[n_train_val:]
    metadata_test = metadata[n_train_val:]
    
    # 1. Identify which elephant is in the standard sample_prediction.png (index 0 of test)
    original_elephant = metadata_test[0]['individual_id']
    print(f"Original sample_prediction.png features elephant: {original_elephant}")
    
    # 2. Find first sample of AM99 in test set
    am99_idx = -1
    for i, meta in enumerate(metadata_test):
        if meta['individual_id'] == 'AM99':
            am99_idx = i
            break
            
    if am99_idx == -1:
        print("Error: Could not find AM99 in test set!")
        return

    # 3. Load Model
    model_path = os.path.join(config.MODELS_DIR, 'lstm_model.pth')
    checkpoint = torch.load(model_path)
    model_config = checkpoint['config']
    scaler = checkpoint['scaler']
    
    model = LSTMRegionPredictor(
        input_size=model_config['input_size'],
        hidden_size=model_config['hidden_size'],
        output_size=2,
        num_layers=model_config['num_layers'],
        dropout=0
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 4. Predict
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X_f_test[am99_idx:am99_idx+1]).to(next(model.parameters()).device)
        pred_offset = model(X_tensor).cpu().numpy()[0] / config.TARGET_SCALE
        true_offset = y_test[am99_idx] / config.TARGET_SCALE
        
        # Get absolute coordinates (last known + offset)
        last_known = X_f_test[am99_idx, -1, -2:]
        pred_coord = last_known + pred_offset
        true_coord = last_known + true_offset
        history_coords = X_f_test[am99_idx, :, -2:]

    # 5. Plot
    try:
        kruger_gdf = gpd.read_file(config.WDPA_SHAPEFILE)
    except:
        kruger_gdf = None
        
    output_path = os.path.join(config.FIGURES_DIR, 'sample_prediction_AM99.png')
    plot_sample_prediction(
        history_coords,
        true_coord,
        pred_coord,
        grid_metadata=grid_metadata,
        kruger_gdf=kruger_gdf,
        sample_idx=am99_idx,
        output_path=output_path,
        dpi=200
    )
    print(f"Created AM99 sample prediction map at: {output_path}")

if __name__ == "__main__":
    generate_am99_sample()
