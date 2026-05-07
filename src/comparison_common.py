"""Shared helpers for paper-ready comparison tables."""

import numpy as np
import pandas as pd

from config import (
    FEATURE_FILE,
    MODEL_PERFORMANCE_BY_MODE_FILE,
    MODEL_PERFORMANCE_FILE,
    RESULTS_DIR,
)
from utils import safe_model_name


COMPARISON_XLSX_FILE = RESULTS_DIR / "comparison_tables.xlsx"
COMPARISON_MD_FILE = RESULTS_DIR / "comparison_tables.md"
VALIDATION_SUMMARY_FILE = RESULTS_DIR / "validation_summary.csv"
VALIDATION_REPORT_FILE = RESULTS_DIR / "validation_report.txt"


def load_required_csv(file_path):
    """Load a required CSV file with a clear error if it is missing."""
    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing required file: {file_path}\n"
            "Run the full pipeline before creating comparison tables."
        )
    return pd.read_csv(file_path)


def load_optional_text(file_path):
    """Read an optional text file. Return an empty string if it is unavailable."""
    if not file_path.exists():
        return ""
    return file_path.read_text(encoding="utf-8")


def load_project_outputs():
    """Load the project outputs needed by the comparison-table script."""
    return {
        "features": load_required_csv(FEATURE_FILE),
        "performance": load_required_csv(MODEL_PERFORMANCE_FILE),
        "performance_by_mode": load_required_csv(MODEL_PERFORMANCE_BY_MODE_FILE),
        "validation_summary": load_required_csv(VALIDATION_SUMMARY_FILE),
        "validation_report": load_optional_text(VALIDATION_REPORT_FILE),
    }


def format_levels(values):
    """Format a list of condition levels for display in tables."""
    return ", ".join(str(value) for value in sorted(values))


def round_metric(value, digits=4):
    """Round numeric metrics while leaving text values unchanged."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return round(float(value), digits)
    return value


def round_numeric_columns(table):
    """Round numeric columns for paper-friendly display."""
    output = table.copy()
    for column in output.columns:
        if pd.api.types.is_numeric_dtype(output[column]):
            output[column] = output[column].map(lambda value: round_metric(value))
    return output


def compute_error_metrics(group):
    """Compute MAE, RMSE, and MAPE for one prediction group."""
    errors = group["predicted_vrms"] - group["true_vrms"]
    absolute_errors = errors.abs()
    return {
        "MAE": float(absolute_errors.mean()),
        "RMSE": float(np.sqrt(np.mean(errors**2))),
        "MAPE": float((absolute_errors / group["true_vrms"]).mean() * 100.0),
    }


def interpret_error(mape):
    """Create a short paper-friendly interpretation from MAPE."""
    if pd.isna(mape):
        return "No error value available."
    if mape < 10:
        return "Low average percent error for this synthetic dataset."
    if mape < 20:
        return "Moderate error; useful trend learning but still limited."
    return "High error; this method is weak under the simulated conditions."


def choose_best_prediction_file(performance):
    """Choose the best prediction file using the lowest MAPE model."""
    for _, row in performance.sort_values(["MAPE", "RMSE"]).iterrows():
        prediction_file = RESULTS_DIR / f"predictions_{safe_model_name(row['model'])}.csv"
        if prediction_file.exists():
            predictions = pd.read_csv(prediction_file)
            required_columns = {"true_vrms", "predicted_vrms", "sensing_mode"}
            if required_columns.issubset(predictions.columns):
                return row["model"], predictions

    prediction_files = sorted(RESULTS_DIR.glob("predictions_*.csv"))
    for prediction_file in prediction_files:
        predictions = pd.read_csv(prediction_file)
        required_columns = {"true_vrms", "predicted_vrms", "sensing_mode"}
        if required_columns.issubset(predictions.columns):
            return prediction_file.stem.replace("predictions_", ""), predictions

    return None, None
