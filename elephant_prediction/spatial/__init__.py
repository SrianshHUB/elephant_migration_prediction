"""
Spatial discretization module.
"""

from .grid import (
    create_grid,
    assign_regions,
    region_to_latlon
)

__all__ = [
    'create_grid',
    'assign_regions',
    'region_to_latlon'
]
