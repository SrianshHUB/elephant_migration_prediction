"""
Configuration file for Elephant Movement Prediction System
============================================================
Central location for all hyperparameters, paths, and settings.
"""

import os

# ============================================================================
# PATHS
# ============================================================================

# Project root
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.dirname(PROJECT_ROOT)

# Data files
DATA_CSV = os.path.join(DATASET_DIR, "ThermochronTracking Elephants Kruger 2007.csv")
WDPA_SHAPEFILE = os.path.join(DATASET_DIR, "WDPA_shapefiles", 
                               "WDPA_WDOECM_Jan2026_Public_873_shp-polygons.shp")

# Output directories
OUTPUTS_DIR = os.path.join(DATASET_DIR, "outputs")
MODELS_DIR = os.path.join(OUTPUTS_DIR, "models")
FIGURES_DIR = os.path.join(OUTPUTS_DIR, "figures")
RESULTS_DIR = os.path.join(OUTPUTS_DIR, "results")

# ============================================================================
# DATA PROCESSING
# ============================================================================

# Maximum time gap before splitting trajectory (hours)
MAX_TIME_GAP_HOURS = 4.0

# Random seed for reproducibility
RANDOM_SEED = 42

# ============================================================================
# SPATIAL DISCRETIZATION
# ============================================================================

# Grid cell size (kilometers)
GRID_SIZE_KM = 1.0

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

# Features to use for model input
FEATURE_COLUMNS = [
    'step_length',
    'speed',
    'bearing',
    'turning_angle',
    'hour_sin',
    'hour_cos',
    'day_sin',
    'day_cos',
    'centroid_lat',
    'centroid_lon'
]

# ============================================================================
# SEQUENCE CONSTRUCTION
# ============================================================================

# Number of time steps in input window
WINDOW_SIZE = 10
TARGET_SCALE = 100.0  # Scale coordinate deltas for numerical stability

# ============================================================================
# DATA SPLITTING
# ============================================================================

# Fraction of individuals to hold out for testing
TEST_INDIVIDUAL_FRACTION = 0.2

# Fraction of training data to use for validation (temporal split)
VALIDATION_FRACTION = 0.2

# ============================================================================
# MODEL HYPERPARAMETERS
# ============================================================================

# LSTM architecture
LSTM_HIDDEN_SIZE = 128
LSTM_NUM_LAYERS = 2
LSTM_DROPOUT = 0.5
EMBEDDING_DIM = 128

# Training
BATCH_SIZE = 128
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 1e-3
NUM_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10

# Training device
DEVICE = 'cpu'  # Change to 'cuda' if GPU available

# ============================================================================
# EVALUATION
# ============================================================================

# Top-k for accuracy calculation
TOP_K = 3

# ============================================================================
# VISUALIZATION
# ============================================================================

# Number of samples to plot in scatter visualizations
VIZ_SAMPLE_SIZE = 2000

# Heatmap sample index
HEATMAP_SAMPLE_IDX = 0

# Figure DPI
FIGURE_DPI = 200
