"""Shared helpers for simulation validation."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import (
    FEATURE_FILE,
    MODEL_PERFORMANCE_BY_MODE_FILE,
    MODEL_PERFORMANCE_FILE,
    RAW_METADATA_FILE,
    RAW_WAVEFORM_FILE,
    RESULTS_DIR,
)
from train_models import make_models
from utils import ensure_project_directories, safe_model_name


VALIDATION_SUMMARY_FILE = RESULTS_DIR / "validation_summary.csv"
VALIDATION_REPORT_FILE = RESULTS_DIR / "validation_report.txt"
RMS_COLUMN = "filtered_rms"


def make_check(category, name, status, metric="", details=""):
    """Create one validation result row."""
    return {
        "category": category,
        "check": name,
        "status": status,
        "metric": metric,
        "details": details,
    }


def status_from_positive_rho(rho, strong_threshold=0.80, weak_threshold=0.50):
    """Classify a positive Spearman trend."""
    if np.isnan(rho):
        return "FAIL"
    if rho >= strong_threshold:
        return "PASS"
    if rho >= weak_threshold:
        return "WARNING"
    return "FAIL"


def status_from_negative_rho(rho, strong_threshold=-0.80, weak_threshold=-0.50):
    """Classify a negative Spearman trend."""
    if np.isnan(rho):
        return "FAIL"
    if rho <= strong_threshold:
        return "PASS"
    if rho <= weak_threshold:
        return "WARNING"
    return "FAIL"


def spearman_value(x_values, y_values):
    """Return Spearman rho while handling constant or invalid inputs."""
    result = spearmanr(x_values, y_values)
    if hasattr(result, "statistic"):
        return float(result.statistic)
    return float(result[0])


def format_float(value):
    """Format numeric metrics for readable reports."""
    if value is None or pd.isna(value):
        return "nan"
    return f"{value:.4f}"


def load_artifacts(checks):
    """Load validation inputs and record missing-file failures."""
    artifacts = {
        "raw": None,
        "metadata": None,
        "features": None,
        "performance": None,
        "performance_by_mode": None,
        "prediction_tables": {},
    }

    required_files = [
        ("raw waveform file", RAW_WAVEFORM_FILE),
        ("metadata file", RAW_METADATA_FILE),
        ("feature file", FEATURE_FILE),
    ]

    for label, file_path in required_files:
        if file_path.exists():
            checks.append(
                make_check("Artifact loading", label, "PASS", details=str(file_path))
            )
        else:
            checks.append(
                make_check(
                    "Artifact loading",
                    label,
                    "FAIL",
                    details=f"Missing: {file_path}",
                )
            )

    if RAW_WAVEFORM_FILE.exists():
        artifacts["raw"] = np.load(RAW_WAVEFORM_FILE)
    if RAW_METADATA_FILE.exists():
        artifacts["metadata"] = pd.read_csv(RAW_METADATA_FILE)
    if FEATURE_FILE.exists():
        artifacts["features"] = pd.read_csv(FEATURE_FILE)

    if MODEL_PERFORMANCE_FILE.exists():
        artifacts["performance"] = pd.read_csv(MODEL_PERFORMANCE_FILE)
        checks.append(
            make_check(
                "Artifact loading",
                "model performance file",
                "PASS",
                details=str(MODEL_PERFORMANCE_FILE),
            )
        )
    else:
        checks.append(
            make_check(
                "Artifact loading",
                "model performance file",
                "WARNING",
                details="Model metrics are not available yet.",
            )
        )

    if MODEL_PERFORMANCE_BY_MODE_FILE.exists():
        artifacts["performance_by_mode"] = pd.read_csv(MODEL_PERFORMANCE_BY_MODE_FILE)
        checks.append(
            make_check(
                "Artifact loading",
                "model performance by sensing mode file",
                "PASS",
                details=str(MODEL_PERFORMANCE_BY_MODE_FILE),
            )
        )
    else:
        checks.append(
            make_check(
                "Artifact loading",
                "model performance by sensing mode file",
                "WARNING",
                details="Per-mode model metrics are not available yet.",
            )
        )

    artifacts["prediction_tables"] = load_prediction_tables(checks)
    return artifacts


def load_prediction_tables(checks):
    """Load prediction files created by the current training model definitions."""
    prediction_tables = {}
    missing_prediction_files = []

    for model_name in make_models():
        prediction_file = RESULTS_DIR / f"predictions_{safe_model_name(model_name)}.csv"
        if not prediction_file.exists():
            missing_prediction_files.append(prediction_file.name)
            continue

        prediction_table = pd.read_csv(prediction_file)
        required_columns = {
            "sensing_mode",
            "snr_db",
            "true_vrms",
            "predicted_vrms",
            "absolute_error",
        }
        if required_columns.issubset(prediction_table.columns):
            prediction_tables[model_name] = prediction_table
        else:
            checks.append(
                make_check(
                    "Artifact loading",
                    f"prediction file: {prediction_file.name}",
                    "WARNING",
                    details="File exists but lacks columns needed for validation plots.",
                )
            )

    if prediction_tables:
        checks.append(
            make_check(
                "Artifact loading",
                "compatible prediction files",
                "PASS",
                metric=str(len(prediction_tables)),
                details=", ".join(prediction_tables.keys()),
            )
        )
    else:
        checks.append(
            make_check(
                "Artifact loading",
                "compatible prediction files",
                "WARNING",
                details="Run train_models.py before validating prediction error trends.",
            )
        )

    if missing_prediction_files:
        checks.append(
            make_check(
                "Artifact loading",
                "missing prediction files",
                "WARNING",
                metric=str(len(missing_prediction_files)),
                details=", ".join(missing_prediction_files),
            )
        )

    return prediction_tables


def choose_best_prediction_table(prediction_tables):
    """Choose the best model prediction table if model metrics are available."""
    if not prediction_tables:
        return None, None

    if MODEL_PERFORMANCE_FILE.exists():
        performance = pd.read_csv(MODEL_PERFORMANCE_FILE)
        for model_name in performance.sort_values("RMSE")["model"]:
            if model_name in prediction_tables:
                return model_name, prediction_tables[model_name]

    first_model_name = sorted(prediction_tables.keys())[0]
    return first_model_name, prediction_tables[first_model_name]


def save_validation_outputs(checks):
    """Save validation CSV and text report."""
    ensure_project_directories()
    summary = pd.DataFrame(checks)
    summary.to_csv(VALIDATION_SUMMARY_FILE, index=False)

    status_counts = summary["status"].value_counts().to_dict()
    lines = [
        "NCVM Simulation Validation Report",
        "",
        f"PASS: {status_counts.get('PASS', 0)}",
        f"WARNING: {status_counts.get('WARNING', 0)}",
        f"FAIL: {status_counts.get('FAIL', 0)}",
        "",
        "Validation Checks",
    ]

    for _, row in summary.iterrows():
        metric_text = f" | {row['metric']}" if str(row["metric"]) else ""
        lines.append(
            f"[{row['status']}] {row['category']} - {row['check']}{metric_text}"
        )
        if str(row["details"]):
            lines.append(f"    {row['details']}")

    VALIDATION_REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")
    return summary
