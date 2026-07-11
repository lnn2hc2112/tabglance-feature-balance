"""Constraint- and feature-type-aware TabGLANCE utilities.

This package adds actionability-aware and feature-type-bias-aware final action
selection on top of the existing TabGLANCE pipeline. Optional seeded latent
jitter diversifies TABCF restarts without changing the pretrained VAE.
"""

from .actionability import (
    ADULT_FEATURE_ACTIONABILITY,
    actionability_violation,
    extract_changed_features,
    normalize_feature_name,
)
from .selection import (
    canonicalize_action,
    compare_selection_strategies,
    feature_type_statistics,
)

__all__ = [
    "ADULT_FEATURE_ACTIONABILITY",
    "actionability_violation",
    "canonicalize_action",
    "compare_selection_strategies",
    "extract_changed_features",
    "feature_type_statistics",
    "normalize_feature_name",
]
