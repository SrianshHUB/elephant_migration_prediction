"""
Temporal feature encoding.
"""

import numpy as np
import pandas as pd


def encode_cyclical_time(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode time features cyclically using sine/cosine.
    
    Creates:
    - hour_sin, hour_cos: Hour of day (0-24)
    - day_sin, day_cos: Day of year (0-365)
    
    Args:
        df: DataFrame with timestamp column
        
    Returns:
        DataFrame with cyclical time features
    """
    df = df.copy()
    
    # Extract time components
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_year'] = df['timestamp'].dt.dayofyear
    
    # Sine and cosine encoding for cyclical features
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24.0)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24.0)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365.0)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365.0)
    
    return df
