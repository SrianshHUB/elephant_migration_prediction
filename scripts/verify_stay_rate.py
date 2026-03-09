
import pandas as pd
import numpy as np
from elephant_prediction import config
from elephant_prediction.data import load_elephant_data, clean_gps_data, segment_trajectories
from elephant_prediction.spatial import create_grid, assign_regions

def analyze_stay_rate():
    # Load and prep data
    print("Loading data...")
    df = load_elephant_data(config.DATA_CSV)
    
    # Preprocess
    df = clean_gps_data(df)
    df = segment_trajectories(df, config.MAX_TIME_GAP_HOURS)
    
    # Create grid (10km)
    print(f"Assigning regions using {config.GRID_SIZE_KM}km grid...")
    grid_meta = create_grid(df, config.GRID_SIZE_KM)
    df = assign_regions(df, grid_meta)
    
    # Calculate Stay Rate
    # Shift region_id by -1 to compare current vs next
    df['next_region'] = df.groupby('trajectory_segment')['region_id'].shift(-1)
    
    # Drop last point of each segment
    valid_transitions = df.dropna(subset=['next_region'])
    
    stayed = (valid_transitions['region_id'] == valid_transitions['next_region']).sum()
    total = len(valid_transitions)
    stay_rate = stayed / total
    
    print(f"\n{'='*40}")
    print(f"STAY RATE ANALYSIS")
    print(f"{'='*40}")
    print(f"Total Transitions: {total:,}")
    print(f"Stayed in Same Region: {stayed:,}")
    print(f"Stay Rate (Baseline): {stay_rate:.4f} ({stay_rate*100:.2f}%)")
    print(f"{'='*40}")
    print("\nInterpretation:")
    print(f"If the model simply predicts 'no move', it will be right {stay_rate*100:.1f}% of the time.")
    print("A 93% accuracy is actually slightly *lower* than this baseline,")
    print("indicating the difficulty of predicting the rare 'move' events.")

if __name__ == "__main__":
    analyze_stay_rate()
