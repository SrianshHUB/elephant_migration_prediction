#!/usr/bin/env python
"""
Main training script for elephant movement prediction system.
=============================================================
This orchestrates the entire pipeline using the modular package.
"""

import sys
import os
import numpy as np
import torch
from sklearn.model_selection import train_test_split

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elephant_prediction import config
from elephant_prediction.data import load_elephant_data, segment_trajectories
from elephant_prediction.features import compute_movement_features, encode_cyclical_time
from elephant_prediction.spatial import create_grid
from elephant_prediction.models import LSTMRegionPredictor, PersistenceBaseline
from elephant_prediction.training import create_sequences, train_model
from elephant_prediction.evaluation import evaluate_model, calculate_coordinate_distance_error
from elephant_prediction.visualization import (
    plot_predictions_on_map,
    plot_trajectory_on_map,
    plot_sample_prediction,
    animate_trajectories,
    plot_probability_heatmap
)
from elephant_prediction.features.movement import haversine_distance


def main():
    """Main training pipeline."""
    
    print("\n" + "="*80)
    print("ELEPHANT MOVEMENT PREDICTION SYSTEM")
    print("="*80 + "\n")
    
    # Set random seed
    np.random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)
    
    # ========================================================================
    # 1. LOAD DATA
    # ========================================================================
    
    df = load_elephant_data(config.DATA_CSV, verbose=True)
    
    # ========================================================================
    # 2. PREPROCESS AND SEGMENT
    # ========================================================================
    
    df = segment_trajectories(df, config.MAX_TIME_GAP_HOURS, verbose=True)
    
    # ========================================================================
    # 3. FEATURE ENGINEERING
    # ========================================================================
    
    df = compute_movement_features(df, verbose=True)
    df = encode_cyclical_time(df)
    
    # ========================================================================
    # 4. SPATIAL DISCRETIZATION
    # ========================================================================
    
    df, grid_metadata = create_grid(df, config.GRID_SIZE_KM, verbose=True)
    
    # ========================================================================
    # 5. CREATE SEQUENCES
    # ========================================================================
    
    X_f, X_r, y, metadata = create_sequences(
        df, 
        window_size=config.WINDOW_SIZE,
        feature_cols=config.FEATURE_COLUMNS,
        verbose=True
    )
    
    # ========================================================================
    # 6. DATA SPLITTING
    # ========================================================================
    
    print(f"\n{'='*80}")
    print("DATA SPLITTING")
    print("="*80)
    
    # Temporal split (use first 80% for train+val, last 20% for test)
    n_train_val = int(0.8 * len(y))
    X_f_train_val, X_f_test = X_f[:n_train_val], X_f[n_train_val:]
    X_r_train_val, X_r_test = X_r[:n_train_val], X_r[n_train_val:]
    y_train_val, y_test = y[:n_train_val], y[n_train_val:]
    metadata_train_val = metadata[:n_train_val]
    metadata_test = metadata[n_train_val:]
    
    # Split train_val into train and validation
    n_train = int(0.8 * len(y_train_val))
    X_f_train, X_f_val = X_f_train_val[:n_train], X_f_train_val[n_train:]
    X_r_train, X_r_val = X_r_train_val[:n_train], X_r_train_val[n_train:]
    y_train, y_val = y_train_val[:n_train], y_train_val[n_train:]
    
    print(f"Training set: {len(y_train):,} sequences")
    print(f"Validation set: {len(y_val):,} sequences")
    print(f"Test set: {len(y_test):,} sequences")
    
    # =========================================================================
    # BASELINE MODEL: PERSISTENCE
    # =========================================================================
    print(f"\n{'='*80}")
    print("BASELINE MODEL: PERSISTENCE")
    print("=" * 80)
    
    # Persistence: predict the last location (Latitude, Longitude)
    # The last location is the last row of the input features for each sequence
    # Input features: [lat_idx, lon_idx, ...] -> We need actual coords
    # Wait, create_sequences now returns Lat/Lon in 'y'. 
    # But X_features are features. We added centroid_lat/lon to features.
    # config.FEATURE_COLUMNS has centroid_lat/lon at the end.
    
    # Let's extract last known coordinates from X_test_f
    # We need to access the UNNORMALIZED data to get true coords?
    # Or we can just calculate distance on the target y, assuming persistence = y[t-1]
    # But y is [t+1]. The input X ends at [t].
    # So we need the coords at time t.
    
    # Simpler approach: Calculate displacement stats from the dataframe
    # Calculate average distance between consecutive points as a baseline error
    
    # Let's use the X_regions to find the center of the last known region
    lat_edges = grid_metadata['lat_edges']
    lon_edges = grid_metadata['lon_edges']
    n_lon_cells = grid_metadata['n_lon_cells']
    
    def get_region_center_batch(region_ids):
        lat_idx = region_ids // n_lon_cells
        lon_idx = region_ids % n_lon_cells
        lat_centers = (lat_edges[lat_idx] + lat_edges[lat_idx + 1]) / 2.0
        lon_centers = (lon_edges[lon_idx] + lon_edges[lon_idx + 1]) / 2.0
        return np.stack([lat_centers, lon_centers], axis=1)

    # Last known coords are in X_f_test at -2, -1 indices of the last window step
    last_known_coords = X_f_test[:, -1, -2:]
    
    # y_test is now the offset (Target - Last Known) * TARGET_SCALE
    # Reconstruct true final coordinates
    true_final_coords = last_known_coords + (y_test / getattr(config, 'TARGET_SCALE', 1.0))
    
    baseline_errors = []
    for (plat, plon), (tlat, tlon) in zip(last_known_coords, true_final_coords):
        # Persistence Baseline: Error if we predict no movement (offset=0)
        # So we compare last known to true final
        error = haversine_distance(plat, plon, tlat, tlon)
        baseline_errors.append(error)
        
    baseline_mean = np.mean(baseline_errors)
    baseline_median = np.median(baseline_errors)
    
    print(f"\nBaseline Performance (Persistence):")
    print(f"  Mean Distance Error: {baseline_mean:.3f} km")
    print(f"  Median Distance Error: {baseline_median:.3f} km")
    
    
    # =========================================================================
    # TRAINING ENHANCED LSTM MODEL
    # =========================================================================
    input_size = X_f_train.shape[2]
    hidden_size = 128
    # Regression: Output is 2 (Lat, Lon)
    
    model = LSTMRegionPredictor(
        input_size=input_size,
        hidden_size=hidden_size,
        output_size=2,
        num_layers=2,
        dropout=config.LSTM_DROPOUT
    )
    
    # Train model
    model, scaler, history = train_model(
        X_f_train, X_r_train, y_train,
        X_f_val, X_r_val, y_val,
        model, config
    )
    
    # ========================================================================
    # 9. EVALUATE LSTM MODEL
    # ========================================================================
    
    metrics = evaluate_model(
        model, scaler, 
        X_f_test, X_r_test, y_test, 
        grid_metadata, 
        verbose=True
    )
    
    # ========================================================================
    # 10. COMPARISON
    # ====================================================================== ==
    
    print(f"\n{'='*80}")
    print("BASELINE VS LSTM COMPARISON")
    print("="*80)
    
    print(f"\nBaseline (Persistence):")
    print(f"  Mean Distance Error: {baseline_mean:.3f} km")
    
    print(f"\nLSTM Model:")
    print(f"  Mean Distance Error: {metrics['mean_distance_error']:.3f} km")
    
    print(f"\nImprovement:")
    err_improvement = baseline_mean - metrics['mean_distance_error']
    print(f"  Error reduction: {err_improvement:+.3f} km")
    
    # =========================================================================
    # 11. VISUALIZATIONS
    
    print(f"\n{'='*80}")
    print("GENERATING VISUALIZATIONS")
    print("="*80 + "\n")
    
    # Try to load Kruger boundary
    try:
        import geopandas as gpd
        kruger_gdf = gpd.read_file(config.WDPA_SHAPEFILE)
        print(f"Loaded Kruger National Park boundary")
    except Exception as e:
        print(f"Could not load Kruger boundary: {e}")
        kruger_gdf = None
    
    # Plot 1: Predictions on map
    plot_predictions_on_map(
        df, metrics['predictions'], metrics['targets'], grid_metadata,
        kruger_gdf=kruger_gdf,
        sample_size=config.VIZ_SAMPLE_SIZE,
        output_path=os.path.join(config.FIGURES_DIR, 'predictions_on_map.png'),
        dpi=config.FIGURE_DPI
    )
    
    # Plot 2: Trajectory on map
    plot_trajectory_on_map(
        df, kruger_gdf=kruger_gdf,
        output_path=os.path.join(config.FIGURES_DIR, 'trajectory_on_map.png'),
        dpi=config.FIGURE_DPI
    )
    
    # Plot 3: Single sample prediction (History + Pred + True)
    sample_idx = 0
    # Extract history coordinates from X_f_test (last two features are lat/lon)
    history_coords = X_f_test[sample_idx, :, -2:] 
    plot_sample_prediction(
        history_coords, 
        metrics['targets'][sample_idx], 
        metrics['predictions'][sample_idx],
        grid_metadata=grid_metadata,
        kruger_gdf=kruger_gdf,
        sample_idx=sample_idx,
        output_path=os.path.join(config.FIGURES_DIR, 'sample_prediction.png'),
        dpi=config.FIGURE_DPI
    )
    
    # Plot 4: Movement Animation
    print("Generating movement animation (this may take a minute)...")
    animate_trajectories(
        df, kruger_gdf=kruger_gdf,
        output_path=os.path.join(config.FIGURES_DIR, 'movement_animation.gif'),
        fps=10,
        max_frames=100
    )
    
    # Plot 3: Probability heatmap (Skipped for Regression)
    # sample_idx = config.HEATMAP_SAMPLE_IDX
    # plot_probability_heatmap(
    #     results['probabilities'][sample_idx],
    #     grid_metadata,
    #     kruger_gdf=kruger_gdf,
    #     true_region=y_test[sample_idx],
    #     pred_region=results['predictions'][sample_idx],
    #     sample_idx=sample_idx,
    #     output_path=os.path.join(config.FIGURES_DIR, 'probability_heatmap.png'),
    #     dpi=config.FIGURE_DPI
    # )


    
    # ========================================================================
    # 12. SAVE MODEL
    # ========================================================================
    
    print(f"\n{'='*80}")
    print("SAVING MODEL")
    print("="*80 + "\n")
    
    model_path = os.path.join(config.MODELS_DIR, 'lstm_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler': scaler,
        'grid_metadata': grid_metadata,
        'config': {
            'input_size': input_size,
            'hidden_size': config.LSTM_HIDDEN_SIZE,
            'output_size': 2,
            'num_layers': config.LSTM_NUM_LAYERS,
            'dropout': config.LSTM_DROPOUT
        }
    }, model_path)
    
    print(f"Model saved to: {model_path}")
    
    print(f"\n{'='*80}")
    print("COMPLETE!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
