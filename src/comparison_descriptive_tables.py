"""Descriptive tables for NCVM comparison reports."""

import pandas as pd

from comparison_common import format_levels, round_numeric_columns
from comparison_feature_tables import is_dsp_feature_column
from config import DSP_FEATURE_COLUMNS, SENSING_MODES


def create_dataset_summary_table(features):
    """Create the dataset summary table."""
    samples_per_mode = features.groupby("sensing_mode").size().sort_index().to_dict()
    core_dsp_count = sum(column in features.columns for column in DSP_FEATURE_COLUMNS)
    total_dsp_columns = sum(
        column in features.columns
        for column in features.columns
        if is_dsp_feature_column(column)
    )

    rows = [
        ["total number of samples", len(features)],
        ["number of sensing modes", features["sensing_mode"].nunique()],
        ["samples per sensing mode", samples_per_mode],
        ["voltage levels used", format_levels(features["true_vrms"].unique())],
        ["distance levels used", format_levels(features["distance_mm"].unique())],
        ["offset levels used", format_levels(features["offset_mm"].unique())],
        ["SNR levels used", format_levels(features["snr_db"].unique())],
        [
            "number of DSP features",
            f"{core_dsp_count} core DSP features; {total_dsp_columns} DSP columns including prefixed baseline/differential features",
        ],
        ["target variable", "true_vrms"],
    ]
    return pd.DataFrame(rows, columns=["item", "value"])


def create_sensing_mode_description_table():
    """Describe each literature-inspired sensing mode."""
    rows = [
        {
            "sensing_mode": "baseline",
            "literature-inspired solution": "single-electrode capacitive sensing",
            "purpose": "Represent a simple non-contact voltage sensor.",
            "simulated behavior": "One coupled sensor waveform affected by distance, offset, noise, and interference.",
            "expected benefit": "Provides the basic reference case for comparison.",
        },
        {
            "sensing_mode": "differential",
            "literature-inspired solution": "differential electrode structures for common-mode interference reduction",
            "purpose": "Reduce shared interference using two nearby electrodes.",
            "simulated behavior": "Two channels are generated and subtracted using x_diff = x1 - alpha*x2.",
            "expected benefit": "Lower common-mode interference in the differential output.",
        },
        {
            "sensing_mode": "shielded",
            "literature-inspired solution": "equipotential shielding / edge-effect reduction",
            "purpose": "Represent improved field uniformity near the sensor.",
            "simulated behavior": "Random coupling distortion is reduced compared with baseline.",
            "expected benefit": "More stable coupling and lower feature variability.",
        },
        {
            "sensing_mode": "adaptive",
            "literature-inspired solution": "adaptive capacitive compensation / gain stabilization",
            "purpose": "Represent improved sensitivity and stabilized coupling.",
            "simulated behavior": "Effective signal gain is increased and coupling variation is reduced.",
            "expected benefit": "Stronger sensor signal and improved voltage estimation.",
        },
        {
            "sensing_mode": "differential_shielded",
            "literature-inspired solution": "combined differential sensing and shielding",
            "purpose": "Combine common-mode rejection with reduced edge-effect distortion.",
            "simulated behavior": "Differential subtraction is applied with lower coupling distortion.",
            "expected benefit": "Reduced interference and improved stability.",
        },
    ]
    return pd.DataFrame(rows)


def create_simulation_condition_table(features):
    """Summarize the experimental variables used by the virtual experiment."""
    rows = [
        {
            "variable": "true_vrms",
            "values": format_levels(features["true_vrms"].unique()),
            "role in the simulation": "True conductor RMS voltage used as the target label.",
            "expected effect on sensor signal": "Higher voltage should generally increase sensor RMS.",
        },
        {
            "variable": "distance_mm",
            "values": format_levels(features["distance_mm"].unique()),
            "role in the simulation": "Sensor distance from the energized conductor.",
            "expected effect on sensor signal": "Larger distance should weaken capacitive coupling.",
        },
        {
            "variable": "offset_mm",
            "values": format_levels(features["offset_mm"].unique()),
            "role in the simulation": "Lateral misalignment between sensor and conductor.",
            "expected effect on sensor signal": "Larger absolute offset should weaken or destabilize the signal.",
        },
        {
            "variable": "snr_db",
            "values": format_levels(features["snr_db"].unique()),
            "role in the simulation": "Noise level applied to the synthetic sensor waveform.",
            "expected effect on sensor signal": "Lower SNR should produce worse signal quality.",
        },
        {
            "variable": "sensing_mode",
            "values": ", ".join(SENSING_MODES),
            "role in the simulation": "Virtual NCVM method inspired by literature-review solutions.",
            "expected effect on sensor signal": "Changes interference rejection, edge distortion, or effective sensitivity.",
        },
        {
            "variable": "repeat",
            "values": format_levels(features["repeat"].unique()),
            "role in the simulation": "Repeated randomized trials for each condition.",
            "expected effect on sensor signal": "Adds variation through random phase, distortion, interference, and noise.",
        },
    ]
    return pd.DataFrame(rows)


def create_literature_comparison_table():
    """Connect reviewed literature concepts to this simulation."""
    rows = [
        {
            "reviewed solution": "Differential electrode structures",
            "related literature concept": "Use two electrodes to suppress common-mode interference.",
            "simulation equivalent": "differential and differential_shielded sensing modes",
            "what the simulation tests": "Whether subtracting a reference channel reduces interference-related features and improves estimation.",
            "limitation": "Electrode geometry is simplified and not modeled with full field simulation.",
        },
        {
            "reviewed solution": "Equipotential shielding rings",
            "related literature concept": "Use shielding to reduce edge effects and improve field uniformity.",
            "simulation equivalent": "shielded and differential_shielded sensing modes",
            "what the simulation tests": "Whether reduced coupling distortion improves feature stability and model error.",
            "limitation": "Shield geometry is represented as reduced random distortion, not a physical shield model.",
        },
        {
            "reviewed solution": "Adaptive capacitive networks",
            "related literature concept": "Adjust capacitance or gain to stabilize sensitivity.",
            "simulation equivalent": "adaptive sensing mode",
            "what the simulation tests": "Whether increased effective gain and reduced coupling variation help voltage estimation.",
            "limitation": "No detailed circuit response, switching behavior, or component parasitics are modeled.",
        },
        {
            "reviewed solution": "MEMS dynamic modulation",
            "related literature concept": "Use mechanical modulation to improve electric-field measurement.",
            "simulation equivalent": "Discussed as related work but not directly simulated.",
            "what the simulation tests": "Not directly tested because it requires device-level electromechanical modeling.",
            "limitation": "MEMS motion, resonance, and transduction physics are outside this project scope.",
        },
        {
            "reviewed solution": "Mathematical inversion using vector calculus",
            "related literature concept": "Estimate voltage from field/coupling equations.",
            "simulation equivalent": "Physics-Guided RMS Inversion model",
            "what the simulation tests": "Whether sensor RMS divided by estimated coupling can estimate true voltage.",
            "limitation": "Sensitive to coupling estimation error and simplified geometry assumptions.",
        },
        {
            "reviewed solution": "Signal processing algorithms such as Kalman filtering",
            "related literature concept": "Use filtering and estimation algorithms to improve noisy measurements.",
            "simulation equivalent": "Bandpass filtering, moving average smoothing, FFT features, and DSP + ML regression",
            "what the simulation tests": "Whether DSP features and ML calibration improve voltage estimation under noise and interference.",
            "limitation": "A full Kalman filter is not implemented; moving average smoothing is a simplified compensation feature.",
        },
    ]
    return pd.DataFrame(rows)


def create_paper_ready_summary_table(best_by_mode):
    """Create a concise table suitable for adaptation into an IEEE paper."""
    approach_map = {
        "baseline": (
            "Baseline single-electrode sensing",
            "Mode-specific DSP features with regression calibration",
            "Reference method; performance is affected by distance, offset, and coupling variation.",
        ),
        "differential": (
            "Differential electrode sensing",
            "Differential output plus DSP/ML calibration",
            "Targets common-mode interference but may have lower useful signal amplitude.",
        ),
        "shielded": (
            "Shielded/equipotential sensing",
            "Reduced edge distortion plus DSP/ML calibration",
            "Improves coupling stability compared with the baseline mode.",
        ),
        "adaptive": (
            "Adaptive capacitive compensation",
            "Increased effective gain plus DSP/ML calibration",
            "Improves sensitivity while still requiring calibration.",
        ),
        "differential_shielded": (
            "Differential sensing with shielding",
            "Common-mode subtraction plus reduced edge distortion",
            "Combines interference reduction and improved coupling stability.",
        ),
    }

    rows = []
    for _, row in best_by_mode.iterrows():
        method, approach, observation = approach_map.get(
            row["sensing_mode"],
            ("DSP + ML calibration", "Regression on DSP features", "Mode-specific result."),
        )
        rows.append(
            {
                "method": method,
                "sensing mode": row["sensing_mode"],
                "main processing approach": approach,
                "best/representative MAPE": row["MAPE"],
                "best/representative RMSE": row["RMSE"],
                "main observation": observation,
            }
        )
    return round_numeric_columns(pd.DataFrame(rows))
