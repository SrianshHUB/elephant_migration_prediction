"""
Elephant Movement Prediction Package
=====================================
Modular system for region-based elephant movement prediction.
"""

__version__ = "1.0.0"
__author__ = "Movement Ecology Analysis"

from . import config
from . import data
from . import features
from . import spatial
from . import models
from . import training
from . import evaluation
from . import visualization

__all__ = [
    'config',
    'data',
    'features',
    'spatial',
    'models',
    'training',
    'evaluation',
    'visualization'
]
