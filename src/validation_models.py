"""Model-output and data-leakage checks for NCVM validation."""

import numpy as np

from config import SENSING_MODES
from train_models import make_models
from validation_common import make_check


def add_model_output_checks(performance, performance_by_mode, checks):
    """Check model performance files if they are available."""
    if performance is not None:
        missing_values = int(performance.isna().sum().sum())
        required_columns = {"model", "MAE", "RMSE", "MAPE", "R2"}
        columns_ok = required_columns.issubset(performance.columns)
        checks.append(
            make_check(
                "Model outputs",
                "overall model performance table is complete",
                "PASS" if missing_values == 0 and columns_ok else "FAIL",
                metric=f"missing_values={missing_values}",
                details=f"Columns present: {list(performance.columns)}",
            )
        )

    if performance_by_mode is not None:
        missing_values = int(performance_by_mode.isna().sum().sum())
        mode_set = set(performance_by_mode["sensing_mode"].unique())
        modes_ok = set(SENSING_MODES).issubset(mode_set)
        checks.append(
            make_check(
                "Model outputs",
                "per-mode model performance table covers all sensing modes",
                "PASS" if missing_values == 0 and modes_ok else "FAIL",
                metric=f"missing_values={missing_values}",
                details=f"Modes present: {sorted(mode_set)}",
            )
        )


def add_data_leakage_checks(features, checks):
    """Inspect training features for target leakage or unrealistic exact variables."""
    model_features = get_training_feature_columns()
    all_training_features = sorted(
        {column for columns in model_features.values() for column in columns}
    )

    add_training_column_existence_check(features, checks, all_training_features)
    add_target_column_leakage_check(checks, all_training_features)
    add_hidden_coupling_leakage_check(checks, all_training_features)
    add_physics_estimate_source_check(features, checks)

    checks.append(
        make_check(
            "Data leakage",
            "exact model input feature columns",
            "PASS",
            details=format_feature_columns_for_report(model_features),
        )
    )


def add_training_column_existence_check(features, checks, all_training_features):
    """Check that declared model inputs are present in the feature table."""
    missing_training_columns = [
        column for column in all_training_features if column not in features.columns
    ]
    checks.append(
        make_check(
            "Data leakage",
            "all declared training feature columns exist",
            "PASS" if not missing_training_columns else "FAIL",
            details=(
                "Missing: " + ", ".join(missing_training_columns)
                if missing_training_columns
                else f"{len(all_training_features)} unique training input columns found."
            ),
        )
    )


def add_target_column_leakage_check(checks, all_training_features):
    """Warn if model input columns look like target labels."""
    leakage_terms = [
        "true_vrms",
        "target",
        "v_line",
        "actual_voltage",
        "actual_v",
        "true_voltage",
        "label",
    ]
    suspicious_columns = [
        column
        for column in all_training_features
        if any(term in column.lower() for term in leakage_terms)
    ]
    checks.append(
        make_check(
            "Data leakage",
            "training features do not include obvious target columns",
            "PASS" if not suspicious_columns else "FAIL",
            details=(
                "Suspicious columns: " + ", ".join(suspicious_columns)
                if suspicious_columns
                else "No obvious target or label columns were used as model inputs."
            ),
        )
    )


def add_hidden_coupling_leakage_check(checks, all_training_features):
    """Warn if exact hidden simulation variables are used as model inputs."""
    exact_unavailable_columns = {
        "coupling_factor",
        "channel1_coupling_factor",
        "channel2_coupling_factor",
        "edge_distortion_factor",
    }
    exact_columns_used = sorted(exact_unavailable_columns.intersection(all_training_features))
    checks.append(
        make_check(
            "Data leakage",
            "training features avoid exact simulated coupling variables",
            "PASS" if not exact_columns_used else "WARNING",
            details=(
                "Exact simulated variables used: " + ", ".join(exact_columns_used)
                if exact_columns_used
                else "Uses estimated_coupling_factor, not the hidden actual coupling_factor."
            ),
        )
    )


def add_physics_estimate_source_check(features, checks):
    """Check whether physics estimates use estimated, not hidden actual, coupling."""
    required_columns = {
        "physics_estimate_vrms",
        "raw_rms",
        "estimated_coupling_factor",
    }
    if not required_columns.issubset(features.columns):
        return

    estimated_reconstruction = (
        features["raw_rms"] / features["estimated_coupling_factor"].clip(lower=1e-12)
    )
    estimated_error = float(
        np.median(np.abs(features["physics_estimate_vrms"] - estimated_reconstruction))
    )

    if "coupling_factor" in features.columns:
        actual_reconstruction = (
            features["raw_rms"] / features["coupling_factor"].abs().clip(lower=1e-12)
        )
        actual_error = float(
            np.median(np.abs(features["physics_estimate_vrms"] - actual_reconstruction))
        )
    else:
        actual_error = np.nan

    uses_estimated = estimated_error < 1e-8
    uses_exact_actual = actual_error < 1e-8
    if uses_exact_actual and not uses_estimated:
        status = "WARNING"
        details = "physics_estimate_vrms appears to use hidden actual coupling_factor."
    elif uses_estimated:
        status = "PASS"
        details = "physics_estimate_vrms reconstructs from raw_rms / estimated_coupling_factor."
    else:
        status = "WARNING"
        details = "Could not clearly reconstruct physics_estimate_vrms."

    checks.append(
        make_check(
            "Data leakage",
            "physics-guided estimate uses estimated coupling",
            status,
            metric=(
                f"median_error_estimated={estimated_error:.3e}, "
                f"median_error_actual={actual_error:.3e}"
            ),
            details=details,
        )
    )


def get_training_feature_columns():
    """Return the exact feature columns declared by train_models.py."""
    feature_columns = {}
    for model_name, model_info in make_models().items():
        if "features" in model_info:
            feature_columns[model_name] = list(model_info["features"])
    return feature_columns


def format_feature_columns_for_report(model_features):
    """Create a compact readable list of model feature columns."""
    lines = []
    for model_name, columns in model_features.items():
        lines.append(f"{model_name}: {columns}")
    return "\n".join(lines)
