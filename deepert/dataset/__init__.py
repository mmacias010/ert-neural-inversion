"""Synthetic dataset for the supervised ERT inversion comparison.

Design: ``docs/group3_dataset_spec.md``. ``geology`` draws the subsurface
models (levels A and B of the specification).
"""

from deepert.dataset.geology import (
    ANOMALY_CLASSES,
    BACKGROUNDS,
    SHAPES,
    Anomaly,
    Fault,
    FaultedBlocks,
    GeologyConfig,
    Layered,
    LayeredFaulted,
    SubsurfaceModel,
    Texture,
    normalize_points,
    regular_grid,
    sample_model,
)

__all__ = [
    "ANOMALY_CLASSES",
    "BACKGROUNDS",
    "SHAPES",
    "Anomaly",
    "Fault",
    "FaultedBlocks",
    "GeologyConfig",
    "Layered",
    "LayeredFaulted",
    "SubsurfaceModel",
    "Texture",
    "normalize_points",
    "regular_grid",
    "sample_model",
]
