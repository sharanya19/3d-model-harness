"""Modular SigLIP2-Large-512 visual QA decision layer and compiler."""

from .model import (
    CANONICAL_VIEWS,
    VISUAL_DEFECT_CLASSES,
    ModularDefectHead,
    Siglip2DecisionHead,
    ViewGemPooler,
    VisualDecisionCompiler,
)

__all__ = [
    "CANONICAL_VIEWS",
    "VISUAL_DEFECT_CLASSES",
    "ModularDefectHead",
    "Siglip2DecisionHead",
    "ViewGemPooler",
    "VisualDecisionCompiler",
]
