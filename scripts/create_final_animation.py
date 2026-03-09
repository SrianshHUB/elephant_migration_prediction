import sys
import os
import geopandas as gpd
import pandas as pd

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elephant_prediction import config
from elephant_prediction.data import load_elephant_data, segment_trajectories
from elephant_prediction.visualization import animate_trajectories

def main():
    print("Loading and segmenting data for final animation...")
    df = load_elephant_data(config.DATA_CSV, verbose=False)
    df = segment_trajectories(df, config.MAX_TIME_GAP_HOURS, verbose=False)
    
    # Select the longest segment for the most impressive animation
    longest_seg_id = df['trajectory_segment'].value_counts().index[0]
    df = df[df['trajectory_segment'] == longest_seg_id].copy()
    print(f"Selected continuous segment {longest_seg_id} with {len(df)} fixes.")
    try:
        kruger_gdf = gpd.read_file(config.WDPA_SHAPEFILE)
    except:
        kruger_gdf = None
        print("Warning: Could not load park boundary!")
        
    output_path = os.path.join(config.FIGURES_DIR, 'movement_animation_kruger.gif')
    
    # Generate 300 frames for a more complete experience
    print(f"Creating animation at {output_path}...")
    animate_trajectories(
        df, 
        kruger_gdf=kruger_gdf,
        output_path=output_path,
        fps=12,
        max_frames=300
    )
    print("Done!")

if __name__ == "__main__":
    main()
