"""
Data loader for elephant GPS telemetry.
"""

import pandas as pd


def load_elephant_data(filepath: str, verbose: bool = True) -> pd.DataFrame:
    """
    Load elephant GPS telemetry CSV and perform initial processing.
    
    Args:
        filepath: Path to the CSV file
        verbose: Print summary statistics
        
    Returns:
        DataFrame with GPS telemetry data
    """
    if verbose:
        print("=" * 80)
        print("LOADING ELEPHANT GPS TELEMETRY DATA")
        print("=" * 80)
    
    # Load data
    df = pd.read_csv(filepath)
    
    if verbose:
        print(f"\nDataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
    
    # Rename columns for easier access
    df = df.rename(columns={
        'timestamp': 'timestamp',
        'location-long': 'lon',
        'location-lat': 'lat',
        'individual-local-identifier': 'individual_id',
        'external-temperature': 'temperature'
    })
    
    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    if verbose:
        # Basic statistics
        n_individuals = df['individual_id'].nunique()
        date_range = (df['timestamp'].min(), df['timestamp'].max())
        n_fixes = len(df)
        
        print(f"\n{'='*80}")
        print("DATASET SUMMARY")
        print("=" * 80)
        print(f"Number of elephants: {n_individuals}")
        print(f"Date range: {date_range[0]} to {date_range[1]}")
        print(f"Total GPS fixes: {n_fixes:,}")
        print(f"Average fixes per elephant: {n_fixes / n_individuals:.0f}")
        
        # Show individual elephant data
        print(f"\nIndividual elephant IDs and fix counts:")
        individual_counts = df['individual_id'].value_counts().sort_index()
        for ind_id, count in individual_counts.items():
            print(f"  {ind_id}: {count:,} fixes")
    
    return df
