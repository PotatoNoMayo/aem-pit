"""Create paper-friendly comparison tables from NCVM project outputs.

This command script stays small and delegates table construction and file
writing to focused modules.
"""

import pandas as pd

from comparison_common import (
    COMPARISON_MD_FILE,
    COMPARISON_XLSX_FILE,
    choose_best_prediction_file,
    load_project_outputs,
)
from comparison_descriptive_tables import (
    create_dataset_summary_table,
    create_literature_comparison_table,
    create_paper_ready_summary_table,
    create_sensing_mode_description_table,
    create_simulation_condition_table,
)
from comparison_feature_tables import create_dsp_feature_table
from comparison_model_tables import (
    create_best_model_per_mode_table,
    create_error_trend_table,
    create_model_performance_by_mode_table,
    create_overall_model_performance_table,
    create_validation_summary_tables,
)
from comparison_writers import write_excel, write_markdown


def build_all_tables():
    """Load project outputs and build all comparison tables."""
    outputs = load_project_outputs()
    features = outputs["features"]
    performance = outputs["performance"]
    performance_by_mode = outputs["performance_by_mode"]
    validation_summary = outputs["validation_summary"]
    validation_report = outputs["validation_report"]

    best_prediction_model, predictions = choose_best_prediction_file(performance)

    overall_models = create_overall_model_performance_table(performance)
    models_by_mode = create_model_performance_by_mode_table(performance_by_mode)
    best_by_mode = create_best_model_per_mode_table(performance_by_mode)
    validation_detail, validation_counts = create_validation_summary_tables(
        validation_summary
    )

    tables = {
        "Dataset Summary": create_dataset_summary_table(features),
        "Sensing Modes": create_sensing_mode_description_table(),
        "Simulation Conditions": create_simulation_condition_table(features),
        "DSP Features": create_dsp_feature_table(features),
        "Overall Models": overall_models,
        "Models by Mode": models_by_mode,
        "Best by Mode": best_by_mode,
        "Validation Summary": validation_detail,
        "Validation Counts": validation_counts,
        "Error by Distance": create_error_trend_table(predictions, "distance_mm"),
        "Error by Offset": create_error_trend_table(predictions, "offset_mm"),
        "Error by SNR": create_error_trend_table(predictions, "snr_db"),
        "Literature Compare": create_literature_comparison_table(),
        "Paper Summary": create_paper_ready_summary_table(best_by_mode),
    }

    if validation_report:
        report_lines = validation_report.splitlines()
        tables["Validation Report Text"] = pd.DataFrame(
            {"line": range(1, len(report_lines) + 1), "text": report_lines}
        )

    return tables, best_prediction_model


def main():
    """Create the Excel and Markdown comparison table files."""
    tables, best_prediction_model = build_all_tables()
    write_excel(tables)
    write_markdown(tables, best_prediction_model)

    print("Comparison tables generated.")
    print(f"Excel workbook saved to: {COMPARISON_XLSX_FILE}")
    print(f"Markdown tables saved to: {COMPARISON_MD_FILE}")
    if best_prediction_model:
        print(f"Error trend tables used predictions from: {best_prediction_model}")


if __name__ == "__main__":
    main()
