import sys
import os
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elephant_prediction import config
from elephant_prediction.data import load_elephant_data

def main():
    print("Loading data for test elephant mapping...")
    df = load_elephant_data(config.DATA_CSV, verbose=False)
    
    # Filter for the two test elephants
    test_ids = ['AM93', 'AM99']
    test_df = df[df['individual_id'].isin(test_ids)].copy()
    
    print("Loading Kruger boundary...")
    try:
        kruger_gdf = gpd.read_file(config.WDPA_SHAPEFILE)
    except:
        kruger_gdf = None
        
    output_path = os.path.join(config.FIGURES_DIR, 'test_elephants_territories.png')
    
    fig, ax = plt.subplots(figsize=(12, 14))
    
    # 1. Plot Park Boundary
    if kruger_gdf is not None:
        kruger_gdf.plot(ax=ax, facecolor='lightgreen', edgecolor='darkgreen',
                       linewidth=1.5, alpha=0.1, label='Kruger Park')
    
    # 2. Plot Trajectories for both
    colors = {'AM93': 'darkorange', 'AM99': 'royalblue'}
    
    for eid in test_ids:
        subset = test_df[test_df['individual_id'] == eid]
        ax.plot(subset['lon'], subset['lat'], color=colors[eid], 
               alpha=0.4, linewidth=0.8, label=f'Trajectory: {eid}')
        ax.scatter(subset['lon'], subset['lat'], color=colors[eid], 
                  s=2, alpha=0.5)
        
        # Highlight current/latest position
        latest = subset.iloc[-1]
        ax.scatter(latest['lon'], latest['lat'], color=colors[eid], 
                  s=150, marker='*', edgecolor='black', linewidth=1,
                  label=f'Latest Fix: {eid}', zorder=10)

    ax.set_title("Test Elephant Territories: AM93 & AM99\nKruger National Park (Unseen Data)", 
                fontsize=16, fontweight='bold')
    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.legend(loc='upper right', frameon=True, shadow=True)
    ax.grid(True, alpha=0.2)
    
    plt.tight_layout()
    print(f"Saving map to {output_path}...")
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print("Done!")

if __name__ == "__main__":
    main()
