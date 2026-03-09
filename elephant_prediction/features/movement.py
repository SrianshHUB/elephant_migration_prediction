"""
Movement-based feature engineering.
"""

import numpy as np
import pandas as pd


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate great circle distance between two points on Earth.
    
    Args:
        lat1, lon1: Coordinates of first point (degrees)
        lat2, lon2: Coordinates of second point (degrees)
        
    Returns:
        Distance in kilometers
    """
    # Earth radius in kilometers
    R = 6371.0
    
    # Convert to radians
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)
    
    # Haversine formula
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    
    a = np.sin(dlat/2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    
    return R * c


def calculate_bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate bearing (direction) from point 1 to point 2.
    
    Args:
        lat1, lon1: Coordinates of first point (degrees)
        lat2, lon2: Coordinates of second point (degrees)
        
    Returns:
        Bearing in degrees (0-360, where 0 is North)
    """
    lat1_rad = np.radians(lat1)
    lat2_rad = np.radians(lat2)
    dlon = np.radians(lon2 - lon1)
    
    x = np.sin(dlon) * np.cos(lat2_rad)
    y = np.cos(lat1_rad) * np.sin(lat2_rad) - np.sin(lat1_rad) * np.cos(lat2_rad) * np.cos(dlon)
    
    bearing = np.degrees(np.arctan2(x, y))
    # Normalize to 0-360
    bearing = (bearing + 360) % 360
    
    return bearing


def compute_movement_features(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Compute movement features from GPS data.
    
    Features computed:
    - step_length: Distance to next point (km)
    - speed: Movement speed (km/h)
    - bearing: Direction of movement (degrees)
    - turning_angle: Change in direction (degrees)
    
    Args:
        df: GPS data with trajectory segments
        verbose: Print statistics
        
    Returns:
        DataFrame with movement features
    """
    if verbose:
        print(f"\n{'='*80}")
        print("FEATURE ENGINEERING")
        print("=" * 80)
    
    df = df.copy()
    
    # Initialize feature columns
    df['step_length'] = np.nan
    df['speed'] = np.nan
    df['bearing'] = np.nan
    df['turning_angle'] = np.nan
    
    # Process each trajectory segment separately
    for seg_id in df['trajectory_segment'].unique():
        mask = df['trajectory_segment'] == seg_id
        indices = df[mask].index
        
        if len(indices) < 2:
            continue
        
        # Get coordinates
        lats = df.loc[indices, 'lat'].values
        lons = df.loc[indices, 'lon'].values
        times = df.loc[indices, 'timestamp'].values
        
        # Calculate step lengths and bearings
        for i in range(len(indices) - 1):
            idx_current = indices[i]
            idx_next = indices[i + 1]
            
            # Step length
            dist = haversine_distance(lats[i], lons[i], lats[i+1], lons[i+1])
            df.loc[idx_current, 'step_length'] = dist
            
            # Bearing
            bearing = calculate_bearing(lats[i], lons[i], lats[i+1], lons[i+1])
            df.loc[idx_current, 'bearing'] = bearing
            
            # Speed (km/h)
            time_diff_seconds = (times[i+1] - times[i]).astype('timedelta64[s]').astype(float)
            if time_diff_seconds > 0:
                speed = (dist / time_diff_seconds) * 3600.0
                df.loc[idx_current, 'speed'] = speed
        
        # Calculate turning angles
        bearings = df.loc[indices[:-1], 'bearing'].values
        for i in range(len(bearings) - 1):
            idx = indices[i + 1]
            # Turning angle (change in direction)
            angle_diff = bearings[i+1] - bearings[i]
            # Normalize to -180 to 180
            angle_diff = (angle_diff + 180) % 360 - 180
            df.loc[idx, 'turning_angle'] = abs(angle_diff)
    
    if verbose:
        # Print feature statistics
        print(f"\nFeature statistics:")
        feature_cols = ['step_length', 'speed', 'bearing', 'turning_angle']
        for col in feature_cols:
            valid_data = df[col].dropna()
            if len(valid_data) > 0:
                print(f"\n{col}:")
                print(f"  Mean: {valid_data.mean():.3f}")
                print(f"  Median: {valid_data.median():.3f}")
                print(f"  Std: {valid_data.std():.3f}")
                print(f"  Min: {valid_data.min():.3f}, Max: {valid_data.max():.3f}")
    
    return df
