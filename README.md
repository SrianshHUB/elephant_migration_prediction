# Modular Elephant Movement Prediction System

## Project Structure

```
animal_dataset/
├── elephant_prediction/          # Main package
│   ├── __init__.py              # Package initialization
│   ├── config.py                # Configuration parameters
│   ├── data/                    # Data loading and preprocessing
│   │   ├── __init__.py
│   │   ├── loader.py           # Load CSV data
│   │   └── preprocessor.py     # Clean, segment trajectories
│   ├── features/                # Feature engineering
│   │   ├── __init__.py
│   │   ├── movement.py         # Step length, speed, bearing
│   │   └── temporal.py         # Cyclical time encoding
│   ├── spatial/                 # Spatial discretization
│   │   ├── __init__.py
│   │   └── grid.py             # Create grid, assign regions
│   ├── models/                  # Model architectures
│   │   ├── __init__.py
│   │   ├── lstm.py             # LSTM model definition
│   │   └── baseline.py         # Baseline persistence model
│   ├── training/                # Training logic
│   │   ├── __init__.py
│   │   ├── dataset.py          # PyTorch Dataset class
│   │   └── trainer.py          # Training loop
│   ├── evaluation/              # Evaluation metrics
│   │   ├── __init__.py
│   │   └── metrics.py          # Accuracy, distance error
│   └── visualization/           # Plotting functions
│       ├── __init__.py
│       ├── maps.py             # Map-based visualizations
│       └── heatmaps.py         # Probability heatmaps
├── scripts/                     # Executable scripts
│   └── train_model.py          # Main training script
├── outputs/                     # Results directory
│   ├── models/                 # Trained models
│   ├── figures/                # Plots
│   └── results/                # Metrics, logs
└── README_MODULAR.md           # This file
```

## Quick Start

### Run Training

```bash
cd animal_dataset
python scripts/train_model.py
```

This will:
1. Load GPS telemetry data
2. Preprocess and segment trajectories
3. Engineer movement features
4. Create spatial grid
5. Build sequences
6. Train LSTM model
7. Generate visualizations
8. Save trained model

### Output Locations

- **Trained model**: `outputs/models/lstm_model.pth`
- **Visualizations**: `outputs/figures/`
  - `predictions_on_map.png`
  - `trajectory_on_map.png`
  - `probability_heatmap.png`
- **Metrics**: Printed to console

## Module Documentation

### `config.py`
Central configuration file with all hyperparameters:
- Paths (data, outputs)
- Grid size (5 km)
- Window size (10 steps)
- LSTM architecture (hidden_size=128, layers=2)
- Training parameters (epochs=50, batch_size=128)

**To modify settings**: Edit `elephant_prediction/config.py`

### `data/` Package

**loader.py**:
- `load_elephant_data(filepath)` → Load GPS CSV

**preprocessor.py**:
- `segment_trajectories(df, max_gap_hours)` → Split at time gaps
- `clean_gps_data(df)` → Remove invalid points

### `features/` Package

**movement.py**:
- `haversine_distance()` → Great circle distance
- `calculate_bearing()` → Direction of movement
- `compute_movement_features()` → Step length, speed, turning angle

**temporal.py**:
- `encode_cyclical_time()` → Hour/day sine/cosine encoding

### `spatial/` Package

**grid.py**:
- `create_grid(df, grid_size_km)` → Create spatial grid
- `assign_regions(df, grid_metadata)` → Assign region IDs
- `region_to_latlon()` → Convert regions to coordinates

### `models/` Package

**lstm.py**:
- `LSTMRegionPredictor` → LSTM classifier for regions

**baseline.py**:
- `PersistenceBaseline` → Stay-in-same-region baseline

### `training/` Package

**dataset.py**:
- `ElephantMovementDataset` → PyTorch Dataset
- `create_sequences()` → Sliding window sequences

**trainer.py**:
- `train_model()` → Training loop with validation

### `evaluation/` Package

**metrics.py**:
- `calculate_accuracy()` → Top-k accuracy
- `calculate_distance_error()` → Mean/median distance error
- `evaluate_model()` → Full evaluation pipeline

### `visualization/` Package

**maps.py**:
- `plot_predictions_on_map()` → Predictions on Kruger map
- `plot_trajectory_on_map()` → Full GPS trajectory

**heatmaps.py**:
- `plot_probability_heatmap()` → Next-region probability distribution

## Key Features

✅ **Modular**: Each component has single responsibility  
✅ **Configurable**: All parameters in `config.py`  
✅ **Importable**: Use modules in other scripts  
✅ **Testable**: Easy to write unit tests  
✅ **Maintainable**: Changes isolated to relevant modules  
✅ **Extensible**: Add new features/models easily  

## Example: Using Modules Independently

```python
from elephant_prediction.data import load_elephant_data
from elephant_prediction.features import compute_movement_features
from elephant_prediction import config

# Load data
df = load_elephant_data(config.DATA_CSV)

# Compute features
df = compute_movement_features(df, verbose=True)

# Now use df for custom analysis...
```

## Migration from Original Script

The original `elephant_movement_prediction.py` (1,124 lines) has been refactoredinto this modular structure:

| Original Section | New Location |
|-----------------|--------------|
| Config parameters | `config.py` |
| Data loading | `data/loader.py` |
| Preprocessing | `data/preprocessor.py` |
| Movement features | `features/movement.py` |
| Time features | `features/temporal.py` |
| Spatial grid | `spatial/grid.py` |
| LSTM model | `models/lstm.py` |
| Baseline | `models/baseline.py` |
| Sequences | `training/dataset.py` |
| Training loop | `training/trainer.py` |
| Metrics | `evaluation/metrics.py` |
| Visualizations | `visualization/maps.py`, `heatmaps.py` |
| Main script | `scripts/train_model.py` |

**Original file preserved** as `elephant_movement_prediction.py` for reference.

## Customization Examples

### Change Grid Size

```python
# In config.py
GRID_SIZE_KM = 10.0  # Change from 5km to 10km
```

### Add New Feature

```python
# In features/movement.py
def compute_acceleration(df):
    # Compute rate of speed change
    ...
    return df

# Update FEATURE_COLUMNS in config.py
FEATURE_COLUMNS = [..., 'acceleration']
```

### Try Different Model

```python
# Create models/gru.py
class GRURegionPredictor(nn.Module):
    ...

# Modify scripts/train_model.py
from elephant_prediction.models import GRURegionPredictor
model = GRURegionPredictor(...)
```

## Benefits of This Structure

1. **Readability**: Navigate to specific functionality quickly
2. **Reusability**: Import modules in Jupyter notebooks, other projects
3. **Testing**: Write unit tests for each module
4. **Collaboration**: Multiple people can work on different modules
5. **Documentation**: Each module has focused docstrings
6. **Version Control**: Git diffs show precise changes per module

## Next Steps

- Add unit tests in `tests/` directory
- Create Jupyter notebooks in `notebooks/` for exploration
- Add CLI arguments to `train_model.py` for overriding config
- Implement model checkpointing during training
- Add TensorBoard logging
- Create inference script for new data

## Support

For questions or issues with this modular structure, refer to:
- Individual module docstrings
- Original `elephant_movement_prediction.py` for comparison
- `README.md` for scientific background
