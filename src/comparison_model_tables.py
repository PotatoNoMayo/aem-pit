"""Model, validation, and error-trend tables for comparison reports."""

import numpy as np
import pandas as pd

from comparison_common import compute_error_metrics, interpret_error, round_numeric_columns


def create_overall_model_performance_table(performance):
    """Prepare the overall model performance table with interpretations."""
    table = performance.copy()
    table = table.sort_values(["MAPE", "RMSE"]).reset_index(drop=True)
    table = table.rename(columns={"model": "model name"})
    table["short interpretation"] = [
        interpret_model_row(index, row) for index, row in table.iterrows()
    ]
    return round_numeric_columns(table)


def interpret_model_row(index, row):
    """Create a short interpretation for one model result."""
    if index == 0:
        return "Best overall result in this table based on MAPE."
    if "Physics" in row["model name"]:
        return "Physics-guided baseline; useful comparison but sensitive to coupling error."
    if "Raw RMS" in row["model name"]:
        return "Simple baseline using only waveform RMS."
    if "Linear" in row["model name"]:
        return "Linear DSP model; may miss nonlinear coupling effects."
    return interpret_error(row["MAPE"])


def create_model_performance_by_mode_table(performance_by_mode):
    """Prepare model performance grouped by sensing mode."""
    table = performance_by_mode.copy()
    table = table.rename(columns={"model": "model name"})
    table = table.sort_values(["sensing_mode", "MAPE", "RMSE"]).reset_index(drop=True)
    return round_numeric_columns(table)


def create_best_model_per_mode_table(performance_by_mode):
    """Find the lowest-MAPE model for each sensing mode."""
    rows = []
    for sensing_mode, group in performance_by_mode.groupby("sensing_mode"):
        best = group.sort_values(["MAPE", "RMSE"]).iloc[0]
        rows.append(
            {
                "sensing_mode": sensing_mode,
                "best_model": best["model"],
                "MAE": best["MAE"],
                "RMSE": best["RMSE"],
                "MAPE": best["MAPE"],
                "R2": best["R2"],
                "interpretation": (
                    f"{best['model']} gives the lowest MAPE for {sensing_mode}; "
                    f"{interpret_error(best['MAPE'])}"
                ),
            }
        )
    return round_numeric_columns(pd.DataFrame(rows).sort_values("sensing_mode"))


def create_validation_summary_tables(validation_summary):
    """Create validation detail and status-count tables."""
    detail = validation_summary.copy()
    detail["check/category"] = detail["category"] + " - " + detail["check"]
    detail["message/description"] = (
        detail["metric"].fillna("").astype(str)
        + " "
        + detail["details"].fillna("").astype(str)
    ).str.strip()
    detail["interpretation"] = detail["status"].map(
        {
            "PASS": "Expected behavior was observed.",
            "WARNING": "Trend is weak or not strictly monotonic; discuss if relevant.",
            "FAIL": "Expected behavior was not observed and should be investigated.",
        }
    )
    detail = detail[
        ["check/category", "status", "message/description", "interpretation"]
    ]

    counts = (
        validation_summary["status"]
        .value_counts()
        .reindex(["PASS", "WARNING", "FAIL"], fill_value=0)
        .reset_index()
    )
    counts.columns = ["status", "count"]
    return detail, counts


def create_error_trend_table(predictions, group_column):
    """Compute error trends grouped by sensing mode and a condition variable."""
    if predictions is None:
        return pd.DataFrame(
            [
                {
                    "sensing_mode": "not available",
                    group_column: "not available",
                    "MAE": np.nan,
                    "RMSE": np.nan,
                    "MAPE": np.nan,
                    "interpretation": "No compatible prediction files were available.",
                }
            ]
        )

    rows = []
    for group_values, group in predictions.groupby(["sensing_mode", group_column]):
        sensing_mode, condition_value = group_values
        metrics = compute_error_metrics(group)
        rows.append(
            {
                "sensing_mode": sensing_mode,
                group_column: condition_value,
                **metrics,
                "interpretation": interpret_error(metrics["MAPE"]),
            }
        )
    return round_numeric_columns(
        pd.DataFrame(rows).sort_values(["sensing_mode", group_column])
    )
