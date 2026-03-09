import sys
import os
import geopandas as gpd
import pandas as pd
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elephant_prediction import config
from elephant_prediction.data import load_elephant_data, segment_trajectories
from elephant_prediction.visualization import animate_trajectories

def main():
    print("Loading data for AM99 animation...")
    df = load_elephant_data(config.DATA_CSV, verbose=False)
    
    # Filter for AM99 specifically
    am99_df = df[df['individual_id'] == 'AM99'].copy()
    print(f"Total fixes for AM99: {len(am99_df)}")
    
    # Needs segmentation and features for consistency, though animation mostly needs lat/lon
    # But let's just use the raw coordinates for a smooth 300-frame window
    # Let's take a 300-frame window where there's interesting movement
    
    print("Loading Kruger boundary...")
    try:
        kruger_gdf = gpd.read_file(config.WDPA_SHAPEFILE)
    except:
        kruger_gdf = None
        
    output_path = os.path.join(config.FIGURES_DIR, 'movement_animation_AM99_test.gif')
    
    # Use 300 frames from the middle of AM99's data for diversity
    start_frame = len(am99_df) // 2
    temp_df = am99_df.iloc[start_frame : start_frame + 300]
    
    print(f"Creating test-set animation for AM99 at {output_path}...")
    animate_trajectories(
        temp_df, 
        kruger_gdf=kruger_gdf,
        output_path=output_path,
        fps=12,
        max_frames=300
    )
    print("Done!")

if __name__ == "__main__":
    main()
