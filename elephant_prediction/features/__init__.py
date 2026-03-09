"""
Feature engineering module.
"""

from .movement import (
    haversine_distance,
    calculate_bearing,
    compute_movement_features
)
from .temporal import encode_cyclical_time

__all__ = [
    'haversine_distance',
    'calculate_bearing',
    'compute_movement_features',
    'encode_cyclical_time'
]
