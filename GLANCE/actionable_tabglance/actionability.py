from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd


ADULT_FEATURE_ACTIONABILITY: Dict[str, List[str]] = {
    "immutable_or_restricted": [
        "age",
        "sex",
        "race",
        "native.country",
        "native-country",
        "native_country",
    ],
    "sensitive": [
        "sex",
        "race",
        "native.country",
        "native-country",
        "native_country",
    ],
    "non_actionable": [
        "relationship",
        "marital.status",
        "marital-status",
        "marital_status",
    ],
    "dataset_specific_non_actionable": ["fnlwgt"],
    "semi_actionable": ["education", "occupation", "workclass"],
    "weakly_actionable": [
        "capital.gain",
        "capital-gain",
        "capital_gain",
        "capital.loss",
        "capital-loss",
        "capital_loss",
    ],
    "actionable": ["hours.per.week", "hours-per-week", "hours_per_week"],
}


_CANONICAL_FEATURE_NAMES = {
    "native-country": "native.country",
    "native_country": "native.country",
    "native.country": "native.country",
    "marital-status": "marital.status",
    "marital_status": "marital.status",
    "marital.status": "marital.status",
    "hours-per-week": "hours.per.week",
    "hours_per_week": "hours.per.week",
    "hours.per.week": "hours.per.week",
    "capital-gain": "capital.gain",
    "capital_gain": "capital.gain",
    "capital.gain": "capital.gain",
    "capital-loss": "capital.loss",
    "capital_loss": "capital.loss",
    "capital.loss": "capital.loss",
}

_KNOWN_PREFIX_FEATURES = [
    "education",
    "occupation",
    "workclass",
    "sex",
    "race",
    "relationship",
    "marital.status",
    "native.country",
]


def normalize_feature_name(feature_name: str) -> str:
    """Normalize raw, one-hot, or assignment-like feature names.

    Examples:
        education_Bachelors -> education
        occupation=Prof-specialty -> occupation
        native-country -> native.country
    """
    if feature_name is None:
        return ""
    name = str(feature_name).strip()
    if not name:
        return ""

    for sep in ("=", ":"):
        if sep in name:
            name = name.split(sep, 1)[0].strip()
            break

    raw = name
    lowered = raw.lower()
    lowered = _CANONICAL_FEATURE_NAMES.get(lowered, lowered)

    for prefix in _KNOWN_PREFIX_FEATURES:
        if lowered == prefix:
            return prefix
        if lowered.startswith(prefix + "_"):
            return prefix
        if lowered.startswith(prefix + "-"):
            return prefix

    if "_" in lowered:
        maybe_prefix = lowered.split("_", 1)[0]
        if maybe_prefix in _KNOWN_PREFIX_FEATURES:
            return maybe_prefix

    return _CANONICAL_FEATURE_NAMES.get(lowered, lowered)


def _metadata_sets(feature_actionability: Dict[str, Iterable[str]]) -> Dict[str, set]:
    return {
        key: {normalize_feature_name(v) for v in values}
        for key, values in feature_actionability.items()
    }


def _is_no_action_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() in {"", "-"}
    if isinstance(value, float) and np.isnan(value):
        return True
    return False


def _is_numeric_like(value: Any) -> bool:
    if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
        return True
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _as_series_or_dict(action: Any, feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
    if isinstance(action, pd.DataFrame):
        if action.empty:
            return {}
        return action.iloc[0].to_dict()
    if isinstance(action, pd.Series):
        return action.to_dict()
    if isinstance(action, dict):
        return dict(action)
    if isinstance(action, np.ndarray):
        if feature_names is None:
            raise ValueError("feature_names is required for numpy action vectors.")
        arr = action.reshape(-1)
        if len(arr) != len(feature_names):
            raise ValueError("action vector length must match feature_names length.")
        return dict(zip(feature_names, arr.tolist()))
    if isinstance(action, (list, tuple)) and feature_names is not None:
        arr = np.asarray(action).reshape(-1)
        if len(arr) != len(feature_names):
            raise ValueError("action vector length must match feature_names length.")
        return dict(zip(feature_names, arr.tolist()))
    raise TypeError(f"Unsupported action type: {type(action)!r}")


def extract_changed_features(
    action: Any = None,
    feature_names: Optional[List[str]] = None,
    original: Any = None,
    counterfactual: Any = None,
    tolerance: float = 1e-6,
) -> Dict[str, Any]:
    """Extract readable changed features from an action or original/counterfactual pair."""
    changes: Dict[str, Dict[str, Any]] = {}

    if original is not None and counterfactual is not None:
        orig = _as_series_or_dict(original, feature_names)
        cf = _as_series_or_dict(counterfactual, feature_names)
        for raw_name, cf_value in cf.items():
            base = normalize_feature_name(raw_name)
            orig_value = orig.get(raw_name, orig.get(base))
            if _is_numeric_like(cf_value) and _is_numeric_like(orig_value):
                delta = float(cf_value) - float(orig_value)
                if abs(delta) >= tolerance:
                    changes[base] = {"type": "numerical", "value": delta}
            else:
                if cf_value != orig_value and not _is_no_action_value(cf_value):
                    changes[base] = {"type": "categorical", "value": cf_value}
    else:
        if action is None:
            raise ValueError("Either action or original/counterfactual must be provided.")
        action_values = _as_series_or_dict(action, feature_names)
        for raw_name, value in action_values.items():
            base = normalize_feature_name(raw_name)
            if _is_no_action_value(value):
                continue
            if _is_numeric_like(value):
                numeric_value = float(value)
                if abs(numeric_value) < tolerance:
                    continue
                changes[base] = {"type": "numerical", "value": numeric_value}
            else:
                changes[base] = {"type": "categorical", "value": value}

    return {
        "changed_features": list(changes.keys()),
        "changes": changes,
    }


def actionability_violation(
    action: Any,
    feature_actionability: Dict[str, Iterable[str]],
    feature_names: Optional[List[str]] = None,
    original: Any = None,
    counterfactual: Any = None,
) -> Dict[str, Any]:
    extracted = extract_changed_features(
        action=action,
        feature_names=feature_names,
        original=original,
        counterfactual=counterfactual,
    )
    changed = set(extracted["changed_features"])
    meta = _metadata_sets(feature_actionability)

    immutable = changed & meta.get("immutable_or_restricted", set())
    sensitive = changed & meta.get("sensitive", set())
    non_actionable = changed & meta.get("non_actionable", set())
    dataset_non_actionable = changed & meta.get("dataset_specific_non_actionable", set())
    hard_violations = immutable | sensitive | non_actionable | dataset_non_actionable

    semi = changed & meta.get("semi_actionable", set())
    weak = changed & meta.get("weakly_actionable", set())
    actionable = changed & meta.get("actionable", set())

    soft_warnings: List[str] = []
    changes = extracted["changes"]
    hours = changes.get("hours.per.week")
    if hours and hours["type"] == "numerical" and abs(float(hours["value"])) > 40:
        soft_warnings.append("hours.per.week change greater than 40")

    for feature in ("capital.gain", "capital.loss"):
        change = changes.get(feature)
        if change and change["type"] == "numerical" and abs(float(change["value"])) > 1000:
            soft_warnings.append(f"very large {feature} change")

    education = changes.get("education")
    if education and str(education.get("value")) == "Doctorate":
        soft_warnings.append("education -> Doctorate is high-effort semi-actionable")

    return {
        "violation_count": len(hard_violations),
        "violation_features": sorted(hard_violations),
        "changed_features": sorted(changed),
        "semi_actionable_features": sorted(semi),
        "weakly_actionable_features": sorted(weak),
        "actionable_features": sorted(actionable),
        "non_actionable_features": sorted(non_actionable),
        "sensitive_features": sorted(sensitive),
        "immutable_or_restricted_features": sorted(immutable),
        "dataset_specific_non_actionable_features": sorted(dataset_non_actionable),
        "soft_warnings": soft_warnings,
    }
