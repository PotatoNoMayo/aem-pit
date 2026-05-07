"""Validate the synthetic NCVM dataset and model outputs.

This command script is intentionally small. The validation logic is organized
in focused modules so each file has one clear responsibility.
"""

from config import FIGURES_DIR
from validation_common import (
    VALIDATION_REPORT_FILE,
    VALIDATION_SUMMARY_FILE,
    load_artifacts,
    save_validation_outputs,
)
from validation_integrity import add_dataset_integrity_checks
from validation_models import add_data_leakage_checks, add_model_output_checks
from validation_physics import (
    add_distance_trend_checks,
    add_noise_checks,
    add_offset_trend_checks,
    add_sensing_mode_checks,
    add_voltage_trend_checks,
)
from validation_plots import create_validation_plots
from utils import ensure_project_directories


def run_validation():
    """Run all validation checks and create the report."""
    ensure_project_directories()
    checks = []
    artifacts = load_artifacts(checks)

    raw_data = artifacts["raw"]
    metadata = artifacts["metadata"]
    features = artifacts["features"]

    if raw_data is None or metadata is None or features is None:
        return save_validation_outputs(checks)

    add_dataset_integrity_checks(raw_data, metadata, features, checks)
    add_voltage_trend_checks(features, checks)
    add_distance_trend_checks(features, checks)
    add_offset_trend_checks(features, checks)
    add_noise_checks(features, artifacts["prediction_tables"], checks)
    add_sensing_mode_checks(features, checks)
    add_model_output_checks(
        artifacts["performance"], artifacts["performance_by_mode"], checks
    )
    add_data_leakage_checks(features, checks)
    create_validation_plots(features, artifacts["prediction_tables"])

    return save_validation_outputs(checks)


def main():
    """Run validation from the command line."""
    summary = run_validation()
    status_counts = summary["status"].value_counts().to_dict()

    print("Simulation validation completed.")
    print(f"PASS: {status_counts.get('PASS', 0)}")
    print(f"WARNING: {status_counts.get('WARNING', 0)}")
    print(f"FAIL: {status_counts.get('FAIL', 0)}")
    print(f"Validation summary saved to: {VALIDATION_SUMMARY_FILE}")
    print(f"Validation report saved to: {VALIDATION_REPORT_FILE}")
    print(f"Validation figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
