import sys
import os
import torch
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elephant_prediction import config
from elephant_prediction.data import load_elephant_data, segment_trajectories
from elephant_prediction.features import compute_movement_features, encode_cyclical_time
from elephant_prediction.spatial import create_grid
from elephant_prediction.training import create_sequences
from elephant_prediction.models import LSTMRegionPredictor
from elephant_prediction.evaluation import evaluate_model

def check_overfitting():
    print("================================================================================")
    print("OVERFITTING DIAGNOSTIC: TRAIN VS TEST PERFORMANCE")
    print("================================================================================")
    
    # 1. Load Data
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
    
    # Split exactly as in train_model.py
    n_train_val = int(0.8 * len(y))
    X_f_train = X_f[:n_train_val]
    X_r_train = X_r[:n_train_val]
    y_train = y[:n_train_val]
    
    X_f_test = X_f[n_train_val:]
    X_r_test = X_r[n_train_val:]
    y_test = y[n_train_val:]
    
    # 2. Load Model
    model_path = os.path.join(config.MODELS_DIR, 'lstm_model.pth')
    checkpoint = torch.load(model_path)
    model_config = checkpoint['config']
    scaler = checkpoint['scaler']
    
    model = LSTMRegionPredictor(
        input_size=model_config['input_size'],
        hidden_size=model_config['hidden_size'],
        output_size=2, # Regression
        num_layers=model_config['num_layers'],
        dropout=0 # No dropout for evaluation
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 3. Evaluate on Training Data (Sample)
    print("\nEvaluating on Training Data (subset for speed)...")
    sample_size = 10000
    results_train = evaluate_model(
        model, scaler, X_f_train[:sample_size], X_r_train[:sample_size], y_train[:sample_size], grid_metadata
    )
    
    # 4. Evaluate on Testing Data
    print("Evaluating on Testing Data...")
    results_test = evaluate_model(
        model, scaler, X_f_test, X_r_test, y_test, grid_metadata
    )
    
    print("\n" + "="*80)
    print("RESULTS:")
    print("="*80)
    print(f"TRAIN Mean Distance Error: {results_train['mean_distance_error']:.4f} km")
    print(f"TEST  Mean Distance Error: {results_test['mean_distance_error']:.4f} km")
    
    gap = results_test['mean_distance_error'] - results_train['mean_distance_error']
    print(f"Generalization Gap: {gap:+.4f} km")
    
    if abs(gap) < 0.05:
        print("\nConclusion: THE MODEL IS NOT OVERFITTED.")
        print("The performance on unseen data is nearly identical to the training data.")
    else:
        print("\nConclusion: Some discrepancy found. Check regularization.")
    print("="*80)

if __name__ == "__main__":
    check_overfitting()
