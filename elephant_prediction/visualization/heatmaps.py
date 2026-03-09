"""
Heatmap visualization functions.
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_probability_heatmap(probabilities, grid_metadata, kruger_gdf=None,
                             true_region=None, pred_region=None,
                             sample_idx=0, output_path='heatmap.png',
                             dpi=200):
    """
    Create probability heatmap for next region prediction.
    
    Args:
        probabilities: Probability distribution over regions
        grid_metadata: Grid information
        kruger_gdf: GeoDataFrame with park boundary (optional)
        true_region: True region ID
        pred_region: Predicted region ID
        sample_idx: Sample index for title
        output_path: Where to save figure
        dpi: Figure resolution
    """
    fig, ax = plt.subplots(figsize=(14, 12))
    
    lat_edges = grid_metadata['lat_edges']
    lon_edges = grid_metadata['lon_edges']
    n_lat = grid_metadata['n_lat_cells']
    n_lon = grid_metadata['n_lon_cells']
    n_lon_cells = grid_metadata['n_lon_cells']
    
    # Create 2D grid of probabilities
    prob_grid = np.zeros((n_lat, n_lon))
    
    for region_id, prob in enumerate(probabilities):
        lat_idx = region_id // n_lon_cells
        lon_idx = region_id % n_lon_cells
        if lat_idx < n_lat and lon_idx < n_lon:
            prob_grid[lat_idx, lon_idx] = prob
    
    # Plot heatmap
    extent = [lon_edges[0], lon_edges[-1], lat_edges[0], lat_edges[-1]]
    im = ax.imshow(prob_grid, cmap='YlOrRd', aspect='equal', origin='lower',
                   extent=extent, alpha=0.8, vmin=0, vmax=prob_grid.max())
    
    # Overlay Kruger boundary
    if kruger_gdf is not None:
        kruger_gdf.plot(ax=ax, facecolor='none', edgecolor='darkgreen',
                       linewidth=3, linestyle='--', label='Park Boundary')
    
    # Mark true and predicted regions
    if true_region is not None and pred_region is not None:
        true_lat_idx = true_region // n_lon_cells
        true_lon_idx = true_region % n_lon_cells
        pred_lat_idx = pred_region // n_lon_cells
        pred_lon_idx = pred_region % n_lon_cells
        
        true_lat = (lat_edges[true_lat_idx] + lat_edges[true_lat_idx + 1]) / 2
        true_lon = (lon_edges[true_lon_idx] + lon_edges[true_lon_idx + 1]) / 2
        pred_lat = (lat_edges[pred_lat_idx] + lat_edges[pred_lat_idx + 1]) / 2
        pred_lon = (lon_edges[pred_lon_idx] + lon_edges[pred_lon_idx + 1]) / 2
        
        ax.plot(true_lon, true_lat, 'bo', markersize=15, label='True',
               markerfacecolor='none', markeredgewidth=3)
        ax.plot(pred_lon, pred_lat, 'rx', markersize=20, label='Predicted',
               markeredgewidth=3)
    
    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.set_title(f'Next Region Probability Distribution (Sample #{sample_idx})',
                fontsize=14, fontweight='bold')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Probability', fontsize=12)
    
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()
