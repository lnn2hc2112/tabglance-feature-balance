from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from actionable_tabglance.actionability import (  # noqa: E402
    ADULT_FEATURE_ACTIONABILITY,
    actionability_violation,
    normalize_feature_name,
)
from actionable_tabglance.selection import (  # noqa: E402
    canonicalize_action,
    feature_type_statistics,
    normalize_costs,
    select_from_pool,
)
import pandas as pd  # noqa: E402


def assert_equal(actual, expected, message):
    if actual != expected:
        raise AssertionError(f"{message}: expected {expected!r}, got {actual!r}")


def main():
    assert_equal(normalize_feature_name("native-country"), "native.country", "native-country")
    assert_equal(normalize_feature_name("native_country"), "native.country", "native_country")
    assert_equal(normalize_feature_name("education_Bachelors"), "education", "education one-hot")
    assert_equal(normalize_feature_name("occupation=Prof-specialty"), "occupation", "occupation assignment")
    assert_equal(normalize_feature_name("sex_Male"), "sex", "sex one-hot")

    action = {"age": 3, "native.country": "Other", "education": "Bachelors"}
    violation = actionability_violation(action, ADULT_FEATURE_ACTIONABILITY)
    assert_equal(violation["violation_count"], 2, "age/native.country violations")
    assert_equal(violation["violation_features"], ["age", "native.country"], "violation features")

    duplicate_group_action = {"sex": "Male"}
    violation = actionability_violation(duplicate_group_action, ADULT_FEATURE_ACTIONABILITY)
    assert_equal(violation["violation_count"], 1, "sex counted once across hard groups")

    assert_equal(normalize_costs([5, 5, 5]), [0.0, 0.0, 0.0], "equal cost normalization")

    score_pool = [
        {"score": 0.8, "violation_count": 1, "effectiveness": 1.0, "cost": 1.0},
        {"score": 0.7, "violation_count": 0, "effectiveness": 0.9, "cost": 1.0},
    ]
    selected = select_from_pool("actionable-cost-aware", score_pool)
    assert_equal(selected["violation_count"], 1, "score strategy respects score first")

    fallback_pool = [
        {"violation_count": 2, "effectiveness": 0.9, "cost": 1.0},
        {"violation_count": 1, "effectiveness": 0.5, "cost": 0.5},
    ]
    selected = select_from_pool("actionable-filter-cost-threshold", fallback_pool, tau=0.95)
    assert_equal(selected["violation_count"], 1, "filter fallback lowest violation")

    noisy_action = pd.Series({
        "age": 0.001,
        "capital.gain": 5.0,
        "hours.per.week": 2.0,
        "education": "Bachelors",
        "occupation": "-",
    })
    cleaned = canonicalize_action(
        noisy_action,
        numerical_features_names=["age", "capital.gain", "hours.per.week"],
        numerical_feature_ranges={"age": 80, "capital.gain": 100000, "hours.per.week": 100},
        numerical_change_tolerance_ratio=1e-4,
    )
    assert_equal(float(cleaned["age"]), 0.0, "age reconstruction noise removed")
    assert_equal(float(cleaned["capital.gain"]), 0.0, "scaled capital.gain noise removed")
    assert_equal(float(cleaned["hours.per.week"]), 2.0, "meaningful numerical change retained")

    type_stats = feature_type_statistics(
        cleaned,
        numerical_features_names=["age", "capital.gain", "hours.per.week"],
        categorical_features_names=["education", "occupation"],
    )
    assert_equal(type_stats["numerical_changed_count"], 1, "numerical change count")
    assert_equal(type_stats["categorical_changed_count"], 1, "categorical change count")

    ftb_pool = [
        {
            "ftb_score": 0.8,
            "ftb_eligible": False,
            "feature_type_bias": 0.0,
            "effectiveness": 0.7,
            "cost": 1.0,
        },
        {
            "ftb_score": 0.6,
            "ftb_eligible": True,
            "feature_type_bias": 0.2,
            "effectiveness": 0.95,
            "cost": 2.0,
        },
    ]
    selected = select_from_pool("feature-type-bias-aware", ftb_pool)
    assert_equal(selected["effectiveness"], 0.95, "FTB relative-effectiveness gate")
    assert_equal(selected["ftb_gate_fallback"], False, "FTB gate did not fall back")

    print("Actionable and feature-type selection sanity checks passed.")


if __name__ == "__main__":
    main()
