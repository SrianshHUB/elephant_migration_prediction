"""
Data preprocessing and trajectory segmentation.
"""

import numpy as np
import pandas as pd


def clean_gps_data(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Remove invalid GPS points.
    
    Args:
        df: Raw GPS data
        verbose: Print statistics
        
    Returns:
        Cleaned DataFrame
    """
    initial_count = len(df)
    
    # Remove invalid GPS points (outside reasonable bounds)
    df = df[
        (df['lat'].between(-90, 90)) & 
        (df['lon'].between(-180, 180)) &
        (df['lat'].notna()) &
        (df['lon'].notna())
    ].copy()
    
    final_count = len(df)
    
    if verbose:
        if initial_count > final_count:
            print(f"Removed {initial_count - final_count} invalid GPS points")
        else:
            print("No invalid GPS points found")
    
    return df


def segment_trajectories(df: pd.DataFrame, max_time_gap_hours: float = 4.0,
                         verbose: bool = True) -> pd.DataFrame:
    """
    Segment trajectories based on time gaps.
    
    Args:
        df: GPS data sorted by individual and timestamp
        max_time_gap_hours: Maximum time gap before creating new segment
        verbose: Print statistics
        
    Returns:
        DataFrame with trajectory_segment column
    """
    if verbose:
        print(f"\n{'='*80}")
        print("DATA CLEANING AND SEGMENTATION")
        print("=" * 80)
    
    # Sort by individual and timestamp
    df = df.sort_values(['individual_id', 'timestamp']).reset_index(drop=True)
    
    # Clean data
    df = clean_gps_data(df, verbose=verbose)
    
    # Initialize columns
    df['time_diff_hours'] = 0.0
    df['trajectory_segment'] = 0
    
    segment_id = 0
    
    for individual in df['individual_id'].unique():
        mask = df['individual_id'] == individual
        indices = df[mask].index
        
        # Calculate time differences
        timestamps = df.loc[mask, 'timestamp'].values
        time_diffs = np.diff(timestamps).astype('timedelta64[s]').astype(float) / 3600.0
        
        df.loc[indices[1:], 'time_diff_hours'] = time_diffs
        
        # Assign trajectory segments
        current_segment_indices = [indices[0]]
        
        for i, idx in enumerate(indices[1:], start=1):
            if time_diffs[i-1] > max_time_gap_hours:
                # Gap detected - finalize current segment
                df.loc[current_segment_indices, 'trajectory_segment'] = segment_id
                segment_id += 1
                current_segment_indices = [idx]
            else:
                current_segment_indices.append(idx)
        
        # Finalize last segment for this individual
        df.loc[current_segment_indices, 'trajectory_segment'] = segment_id
        segment_id += 1
    
    if verbose:
        n_segments = df['trajectory_segment'].nunique()
        print(f"Created {n_segments} trajectory segments")
        print(f"Average segment length: {len(df) / n_segments:.0f} fixes")
        
        # Show gaps statistics
        gaps = df[df['time_diff_hours'] > 0]['time_diff_hours']
        print(f"\nTime gap statistics (hours):")
        print(f"  Mean: {gaps.mean():.2f}")
        print(f"  Median: {gaps.median():.2f}")
        print(f"  Max: {gaps.max():.2f}")
        print(f"  Number of gaps > {max_time_gap_hours}h: {(gaps > max_time_gap_hours).sum()}")
    
    return df


def calculate_time_differences(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate time differences between consecutive GPS fixes.
    
    Args:
        df: GPS data with individual_id and timestamp
        
    Returns:
        DataFrame with time_diff_hours column
    """
    df['time_diff_hours'] = 0.0
    
    for individual in df['individual_id'].unique():
        mask = df['individual_id'] == individual
        indices = df[mask].index
        
        timestamps = df.loc[mask, 'timestamp'].values
        time_diffs = np.diff(timestamps).astype('timedelta64[s]').astype(float) / 3600.0
        
        df.loc[indices[1:], 'time_diff_hours'] = time_diffs
    
    return df
