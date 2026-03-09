"""
Spatial grid creation and region assignment.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict


def create_grid(df: pd.DataFrame, grid_size_km: float = 5.0,
                verbose: bool = True) -> Tuple[pd.DataFrame, Dict]:
    """
    Create spatial grid and assign region IDs to GPS fixes.
    
    Args:
        df: GPS data with features
        grid_size_km: Size of grid cells in kilometers
        verbose: Print statistics
        
    Returns:
        - DataFrame with region_id column
        - Dictionary with grid metadata
    """
    if verbose:
        print(f"\n{'='*80}")
        print(f"SPATIAL DISCRETIZATION ({grid_size_km}km × {grid_size_km}km GRID)")
        print("=" * 80)
    
    # Calculate bounding box
    lat_min, lat_max = df['lat'].min(), df['lat'].max()
    lon_min, lon_max = df['lon'].min(), df['lon'].max()
    
    if verbose:
        print(f"\nStudy area bounds:")
        print(f"  Latitude: {lat_min:.4f} to {lat_max:.4f}")
        print(f"  Longitude: {lon_min:.4f} to {lon_max:.4f}")
    
    # Approximate degrees per km
    lat_mid = (lat_min + lat_max) / 2.0
    km_per_deg_lat = 111.0
    km_per_deg_lon = 111.0 * np.cos(np.radians(lat_mid))
    
    deg_per_km_lat = 1.0 / km_per_deg_lat
    deg_per_km_lon = 1.0 / km_per_deg_lon
    
    # Grid cell size in degrees
    cell_size_lat = grid_size_km * deg_per_km_lat
    cell_size_lon = grid_size_km * deg_per_km_lon
    
    # Create grid boundaries
    lat_edges = np.arange(lat_min, lat_max + cell_size_lat, cell_size_lat)
    lon_edges = np.arange(lon_min, lon_max + cell_size_lon, cell_size_lon)
    
    n_lat_cells = len(lat_edges) - 1
    n_lon_cells = len(lon_edges) - 1
    n_total_cells = n_lat_cells * n_lon_cells
    
    if verbose:
        print(f"\nGrid structure:")
        print(f"  Latitude cells: {n_lat_cells}")
        print(f"  Longitude cells: {n_lon_cells}")
        print(f"  Total cells: {n_total_cells}")
    
    # Grid metadata
    grid_metadata = {
        'lat_edges': lat_edges,
        'lon_edges': lon_edges,
        'n_lat_cells': n_lat_cells,
        'n_lon_cells': n_lon_cells,
        'n_total_cells': n_total_cells,
        'grid_size_km': grid_size_km
    }
    
    # Assign regions
    df = assign_regions(df, grid_metadata, verbose=verbose)
    
    return df, grid_metadata


def assign_regions(df: pd.DataFrame, grid_metadata: Dict,
                   verbose: bool = True) -> pd.DataFrame:
    """
    Assign region IDs to GPS fixes.
    
    Args:
        df: GPS data
        grid_metadata: Grid information
        verbose: Print statistics
        
    Returns:
        DataFrame with region_id column
    """
    df = df.copy()
    
    lat_edges = grid_metadata['lat_edges']
    lon_edges = grid_metadata['lon_edges']
    n_lat_cells = grid_metadata['n_lat_cells']
    n_lon_cells = grid_metadata['n_lon_cells']
    n_total_cells = grid_metadata['n_total_cells']
    
    lat_indices = np.digitize(df['lat'], lat_edges) - 1
    lon_indices = np.digitize(df['lon'], lon_edges) - 1
    
    # Handle edge cases
    lat_indices = np.clip(lat_indices, 0, n_lat_cells - 1)
    lon_indices = np.clip(lon_indices, 0, n_lon_cells - 1)
    
    # Create unique region ID
    df['region_id'] = lat_indices * n_lon_cells + lon_indices
    
    # ADDED: Calculate region centroids (lat/lon) for feature input
    # accurate vectorised calculation of cell centers
    df['centroid_lat'] = (lat_edges[lat_indices] + lat_edges[lat_indices+1]) / 2.0
    df['centroid_lon'] = (lon_edges[lon_indices] + lon_edges[lon_indices+1]) / 2.0
    
    if verbose:
        # Print region statistics
        occupied_regions = df['region_id'].nunique()
        print(f"\nRegion usage:")
        print(f"  Occupied regions: {occupied_regions} out of {n_total_cells}")
        print(f"  Occupation rate: {100.0 * occupied_regions / n_total_cells:.1f}%")
        
        # Most visited regions
        top_regions = df['region_id'].value_counts().head(10)
        print(f"\nTop 10 most visited regions:")
        for region_id, count in top_regions.items():
            print(f"  Region {region_id}: {count:,} fixes")
    
    return df


def region_to_latlon(region_ids, grid_metadata: Dict) -> Tuple[list, list]:
    """
    Convert region IDs to lat/lon coordinates (region centers).
    
    Args:
        region_ids: Single region ID or array of region IDs
        grid_metadata: Grid information
        
    Returns:
        Tuple of (latitudes, longitudes)
    """
    lat_edges = grid_metadata['lat_edges']
    lon_edges = grid_metadata['lon_edges']
    n_lon_cells = grid_metadata['n_lon_cells']
    
    # Handle single value or array
    if not hasattr(region_ids, '__iter__'):
        region_ids = [region_ids]
    
    lats = []
    lons = []
    
    for rid in region_ids:
        lat_idx = rid // n_lon_cells
        lon_idx = rid % n_lon_cells
        lat = (lat_edges[lat_idx] + lat_edges[lat_idx + 1]) / 2.0
        lon = (lon_edges[lon_idx] + lon_edges[lon_idx + 1]) / 2.0
        lats.append(lat)
        lons.append(lon)
    
    return lats, lons
