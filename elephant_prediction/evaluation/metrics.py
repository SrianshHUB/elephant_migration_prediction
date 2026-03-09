"""
Evaluation metrics for movement prediction.
"""

import numpy as np
import torch
from typing import Dict
from ..features.movement import haversine_distance


def calculate_coordinate_distance_error(predictions, targets):
    """
    Calculate mean distance error between predicted and true coordinates.
    
    Args:
        predictions: Predicted coordinates (Lat, Lon)
        targets: True coordinates (Lat, Lon)
        
    Returns:
        Tuple of (mean_error, median_error, errors) in km
    """
    errors = []
    for (pred_lat, pred_lon), (true_lat, true_lon) in zip(predictions, targets):
        error = haversine_distance(pred_lat, pred_lon, true_lat, true_lon)
        errors.append(error)
    
    mean_error = np.mean(errors)
    median_error = np.median(errors)
    
    return mean_error, median_error, errors


def evaluate_model(model, scaler, X_test_f, X_test_r, y_test, grid_metadata, verbose=True) -> Dict:
    """
    Evaluate trained regression model on test data.
    """
    if verbose:
        print(f"\n{'='*80}")
        print("MODEL EVALUATION (REGRESSION)")
        print("=" * 80)
    
    model.eval()
    
    # Scale movement features
    X_test_f_scaled = scaler.transform(X_test_f.reshape(-1, X_test_f.shape[-1])).reshape(X_test_f.shape)
    X_test_f_tensor = torch.FloatTensor(X_test_f_scaled)
    # Note: Regression model doesn't use X_test_r (region IDs), but keeping signature similar
    
    # Get predictions (offsets)
    with torch.no_grad():
        # Model returns (Batch, 2) -> Scaled Delta Lat, Scaled Delta Lon
        outputs = model(X_test_f_tensor)
        from elephant_prediction import config
        target_scale = getattr(config, 'TARGET_SCALE', 1.0)
        predicted_offsets = outputs.numpy() / target_scale
    
    # Reconstruct absolute coordinates
    # FEATURES end with ['centroid_lat', 'centroid_lon'] at indices -2 and -1
    last_known_coords = X_test_f[:, -1, -2:]
    
    # Absolute Predictions = Last Known + Predicted Delta
    predictions_abs = last_known_coords + predicted_offsets
    
    # Absolute Targets = Last Known + True Delta (which is y_test / scale)
    true_offsets = y_test / target_scale
    targets_abs = last_known_coords + true_offsets
    
    # Calculate distance errors
    mean_error, median_error, errors = calculate_coordinate_distance_error(
        predictions_abs, targets_abs
    )
    
    if verbose:
        print(f"\nTest Set Performance:")
        print(f"  Mean Distance Error: {mean_error:.3f} km")
        print(f"  Median Distance Error: {median_error:.3f} km")
        print(f"  Max Distance Error: {np.max(errors):.3f} km")
        
        # Calculate Percentage within thresholds
        within_1km = np.mean(np.array(errors) <= 1.0) * 100
        within_5km = np.mean(np.array(errors) <= 5.0) * 100
        print(f"  Predictions within 1km: {within_1km:.1f}%")
        print(f"  Predictions within 5km: {within_5km:.1f}%")
    
    return {
        'mean_distance_error': mean_error,
        'median_distance_error': median_error,
        'predictions': predictions_abs,
        'targets': targets_abs,
        'distance_errors': errors,
        'within_1km': within_1km
    }
