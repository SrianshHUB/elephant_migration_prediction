"""
Map-based visualization functions.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def plot_predictions_on_map(df, predictions, true_regions, grid_metadata,
                            kruger_gdf=None, sample_size=2000,
                            output_path='predictions_map.png', dpi=200):
    """
    Plot predictions overlaid on Kruger map.
    
    Args:
        df: Original dataframe
        predictions: Predicted region IDs
        true_regions: True region IDs
        grid_metadata: Grid information
        kruger_gdf: GeoDataFrame with park boundary
        sample_size: Number of samples to plot
        output_path: Where to save figure
        dpi: Figure resolution
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 14))
    
    lat_edges = grid_metadata['lat_edges']
    lon_edges = grid_metadata['lon_edges']
    n_lon_cells = grid_metadata['n_lon_cells']
    
    # Plot Kruger boundary
    if kruger_gdf is not None:
        kruger_gdf.plot(ax=ax, facecolor='lightgreen', edgecolor='darkgreen',
                       linewidth=2, alpha=0.3, label='Kruger National Park')
    
    # Sample predictions
    sample_size = min(sample_size, len(predictions))
    sample_indices = np.random.choice(len(predictions), sample_size, replace=False)
    
    pred_sample = predictions[sample_indices]
    true_sample = true_regions[sample_indices]
    
    # Check if inputs are already coordinates (N, 2)
    if pred_sample.ndim == 2 and pred_sample.shape[1] == 2:
        pred_lats, pred_lons = pred_sample[:, 0], pred_sample[:, 1]
        true_lats, true_lons = true_sample[:, 0], true_sample[:, 1]
    else:
        # Convert region IDs to lat/lon
        def region_to_latlon(region_ids):
            lats, lons = [], []
            for rid in region_ids:
                lat_idx = rid // n_lon_cells
                lon_idx = rid % n_lon_cells
                lat = (lat_edges[lat_idx] + lat_edges[lat_idx + 1]) / 2.0
                lon = (lon_edges[lon_idx] + lon_edges[lon_idx + 1]) / 2.0
                lats.append(lat)
                lons.append(lon)
            return lats, lons
        
        true_lats, true_lons = region_to_latlon(true_sample)
        pred_lats, pred_lons = region_to_latlon(pred_sample)
    
    # Plot
    ax.scatter(pred_lons, pred_lats, c='red', alpha=0.4, s=20,
              label=f'Predicted (n={sample_size})', marker='x')
    ax.scatter(true_lons, true_lats, c='blue', alpha=0.4, s=20,
              label=f'True (n={sample_size})', marker='o')
    
    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.set_title('Elephant Movement Predictions on Kruger Map',
                fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_sample_prediction(history_coords, true_coord, pred_coord, 
                           grid_metadata=None, kruger_gdf=None, 
                           sample_idx=0, output_path='sample_prediction.png', dpi=200):
    """
    Plot a single prediction sample with its input history.
    
    Args:
        history_coords: Array of (window_size, 2) coords
        true_coord: Array of (2,) true next coord
        pred_coord: Array of (2,) predicted next coord
        grid_metadata: Optional grid info
        kruger_gdf: Optional park boundary
        sample_idx: Index of the sample
        output_path: Path to save
        dpi: Resolution
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 12))
    
    # Plot Kruger boundary
    if kruger_gdf is not None:
        kruger_gdf.plot(ax=ax, facecolor='lightgreen', edgecolor='darkgreen',
                       linewidth=1.5, alpha=0.2)
    
    # Plot History
    h_lats, h_lons = history_coords[:, 0], history_coords[:, 1]
    ax.plot(h_lons, h_lats, 'grey', linestyle='--', alpha=0.6, label='Input path (window)')
    ax.scatter(h_lons, h_lats, c='grey', alpha=0.4, s=30)
    
    # Plot True
    ax.scatter(true_coord[1], true_coord[0], c='blue', s=200, 
              marker='o', facecolors='none', edgecolors='blue', 
              linewidth=3, label='True Location', zorder=10)
    
    # Plot Predicted
    ax.scatter(pred_coord[1], pred_coord[0], c='red', s=200, 
              marker='x', linewidth=3, label='Predicted Location', zorder=11)
    
    # Add an arrow from last known to prediction
    last_known = history_coords[-1]
    ax.annotate("", xy=(pred_coord[1], pred_coord[0]), 
                xytext=(last_known[1], last_known[0]),
                arrowprops=dict(arrowstyle="->", color="red", lw=2, alpha=0.6))
    
    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.set_title(f'Sample Prediction #{sample_idx}\n(Regression-based GPS Prediction)',
                fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_trajectory_on_map(df, kruger_gdf=None,
                           output_path='trajectory_map.png', dpi=200):
    """
    Plot complete elephant trajectory on Kruger map.
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 14))
    
    # Plot Kruger boundary
    if kruger_gdf is not None:
        kruger_gdf.plot(ax=ax, facecolor='wheat', edgecolor='darkgreen',
                       linewidth=2.5, alpha=0.4)
    
    # Plot trajectory
    ax.plot(df['lon'], df['lat'], 'b-', alpha=0.3, linewidth=0.5, label='GPS Track')
    ax.scatter(df['lon'], df['lat'], c=df['region_id'], cmap='viridis',
              s=5, alpha=0.6, label='GPS Fixes')
    
    # Highlight start and end
    ax.scatter(df['lon'].iloc[0], df['lat'].iloc[0], c='green', s=200,
              marker='*', edgecolor='black', linewidth=2, label='Start', zorder=5)
    ax.scatter(df['lon'].iloc[-1], df['lat'].iloc[-1], c='red', s=200,
              marker='*', edgecolor='black', linewidth=2, label='End', zorder=5)
    
    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.set_title('Elephant Movement Trajectory in Kruger National Park',
                fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def animate_trajectories(df, kruger_gdf=None, output_path='movement_animation.gif', 
                        fps=10, max_frames=100):
    """
    Create an animated GIF of elephant movement.
    """
    from matplotlib.animation import FuncAnimation
    
    # Filter to one segment for clearer animation
    temp_df = df.iloc[:max_frames].copy()
    
    fig, ax = plt.subplots(figsize=(10, 12))
    
    # Plot static background once
    if kruger_gdf is not None:
        kruger_gdf.plot(ax=ax, facecolor='lightgreen', edgecolor='black',
                       linewidth=2.5, alpha=0.15)
        # Set limits to the park boundary or slightly padded trajectory
        bounds = kruger_gdf.total_bounds # [minx, miny, maxx, maxy]
        ax.set_xlim(bounds[0] - 0.1, bounds[2] + 0.1)
        ax.set_ylim(bounds[1] - 0.1, bounds[3] + 0.1)
    else:
        ax.set_xlim(temp_df['lon'].min() - 0.1, temp_df['lon'].max() + 0.1)
        ax.set_ylim(temp_df['lat'].min() - 0.1, temp_df['lat'].max() + 0.1)
    
    # Initialize handles
    track_line, = ax.plot([], [], 'b-', alpha=0.6, linewidth=2, label='Elephant Path')
    current_pos = ax.scatter([], [], c='blue', s=100, marker='o', 
                           edgecolor='black', linewidth=1, label='Current Location')
    
    # Text overlay for metrics
    stats_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, fontsize=12,
                        bbox=dict(facecolor='white', alpha=0.7, edgecolor='grey'))
    
    ax.set_title("Elephant Movement Trajectory\nKruger National Park", 
                fontsize=14, fontweight='bold')
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.grid(True, alpha=0.2)
    ax.legend(loc='upper right')
    
    # Pre-calculate distances and times
    from elephant_prediction.features.movement import haversine_distance
    
    lats = temp_df['lat'].values
    lons = temp_df['lon'].values
    times = pd.to_datetime(temp_df['timestamp']).values
    
    cum_dists = [0.0]
    for i in range(1, len(temp_df)):
        d = haversine_distance(lats[i-1], lons[i-1], lats[i], lons[i])
        cum_dists.append(cum_dists[-1] + d)
    
    start_time = times[0]
    elapsed_hours = [(t - start_time).astype('timedelta64[h]').item().total_seconds() / 3600 for t in times]
    
    def init():
        track_line.set_data([], [])
        current_pos.set_offsets(np.empty((0, 2)))
        stats_text.set_text('')
        return track_line, current_pos, stats_text
    
    def update(frame):
        subset = temp_df.iloc[:frame+1]
        track_line.set_data(subset['lon'], subset['lat'])
        current_pos.set_offsets(np.c_[subset['lon'].iloc[-1], subset['lat'].iloc[-1]])
        
        # Update text
        dist = cum_dists[frame]
        hours = elapsed_hours[frame]
        stats_text.set_text(f"Distance: {dist:.2f} km\nTime: {hours:.1f} hrs")
        
        return track_line, current_pos, stats_text
        
    ani = FuncAnimation(fig, update, frames=len(temp_df), 
                        init_func=init, blit=True, interval=1000/fps)
    
    try:
        print(f"Rendering {len(temp_df)} frames...")
        ani.save(output_path, writer='pillow', fps=fps)
        print(f"Animation saved to: {output_path}")
    except Exception as e:
        print(f"Could not save animation: {e}")
    finally:
        plt.close()
