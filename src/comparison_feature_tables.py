"""DSP feature description tables for the comparison workbook."""

import pandas as pd

from config import DSP_FEATURE_COLUMNS


def create_dsp_feature_table(features):
    """List feature columns and explain how each supports voltage estimation."""
    rows = []
    for column in features.columns:
        feature_type = classify_feature(column)
        rows.append(
            {
                "feature name": column,
                "feature type": feature_type,
                "meaning": describe_feature(column),
                "why it is useful for voltage estimation": explain_feature_usefulness(
                    column, feature_type
                ),
            }
        )
    return pd.DataFrame(rows)


def strip_feature_prefix(column):
    """Remove baseline_ or differential_ prefix when classifying feature columns."""
    if column.startswith("baseline_"):
        return column.replace("baseline_", "", 1)
    if column.startswith("differential_"):
        return column.replace("differential_", "", 1)
    return column


def is_dsp_feature_column(column):
    """Return True if a column is one of the DSP feature columns."""
    return strip_feature_prefix(column) in DSP_FEATURE_COLUMNS


def classify_feature(column):
    """Classify feature columns into simple research-paper categories."""
    base = strip_feature_prefix(column)
    metadata_columns = {
        "sample_id",
        "sensing_mode",
        "true_vrms",
        "frequency",
        "distance_mm",
        "offset_mm",
        "snr_db",
        "repeat",
        "phase",
        "coupling_factor",
        "estimated_coupling_factor",
        "channel1_coupling_factor",
        "channel2_coupling_factor",
        "edge_distortion_factor",
        "adaptive_gain",
        "differential_alpha",
    }

    time_domain = {
        "raw_rms",
        "filtered_rms",
        "moving_average_rms",
        "peak_value",
        "peak_to_peak",
        "mean_value",
        "standard_deviation",
    }
    frequency_domain = {
        "fft_60hz_magnitude",
        "fft_120hz_magnitude",
        "fft_180hz_magnitude",
    }

    if column in metadata_columns:
        return "metadata"
    if base in time_domain:
        return "time-domain"
    if base in frequency_domain:
        return "frequency-domain"
    if base == "estimated_snr_like_ratio":
        return "signal quality"
    if "physics_estimate" in column:
        return "physics-guided"
    return "metadata"


def describe_feature(column):
    """Explain each feature in plain English."""
    prefix_note = ""
    base = column
    if column.startswith("baseline_"):
        prefix_note = "Baseline-channel version of "
        base = column.replace("baseline_", "", 1)
    elif column.startswith("differential_"):
        prefix_note = "Differential-output version of "
        base = column.replace("differential_", "", 1)

    descriptions = {
        "sample_id": "Unique simulated sample identifier.",
        "sensing_mode": "Virtual NCVM method used for this sample.",
        "true_vrms": "True RMS voltage label that the models try to estimate.",
        "frequency": "AC line frequency used in the simulation.",
        "distance_mm": "Sensor distance from the conductor.",
        "offset_mm": "Lateral sensor offset from the conductor centerline.",
        "snr_db": "Target signal-to-noise ratio used when adding noise.",
        "repeat": "Repeat index for randomized trials under the same condition.",
        "phase": "Random phase of the true AC waveform.",
        "coupling_factor": "Hidden actual coupling factor used to generate the waveform.",
        "estimated_coupling_factor": "Physics-guided coupling estimate available to the model.",
        "channel1_coupling_factor": "Actual coupling for the first differential channel.",
        "channel2_coupling_factor": "Actual coupling for the second differential channel.",
        "edge_distortion_factor": "Random multiplier representing edge-effect distortion.",
        "adaptive_gain": "Effective gain used in the adaptive sensing mode.",
        "differential_alpha": "Subtraction coefficient used for differential sensing.",
        "raw_rms": "RMS value of the sensor waveform before filtering.",
        "filtered_rms": "RMS value after 50 Hz to 70 Hz bandpass filtering.",
        "moving_average_rms": "RMS value after simple moving-average smoothing.",
        "peak_value": "Largest absolute signal value in the waveform.",
        "peak_to_peak": "Difference between maximum and minimum waveform values.",
        "mean_value": "Average value of the waveform.",
        "standard_deviation": "Spread of the waveform samples.",
        "fft_60hz_magnitude": "FFT magnitude near the 60 Hz fundamental.",
        "fft_120hz_magnitude": "FFT magnitude near the 120 Hz interference or harmonic component.",
        "fft_180hz_magnitude": "FFT magnitude near the 180 Hz harmonic component.",
        "estimated_snr_like_ratio": "Ratio comparing the 60 Hz component to nearby non-60 Hz spectral content.",
        "physics_estimate_vrms": "Voltage estimate from raw RMS divided by estimated coupling.",
        "filtered_physics_estimate_vrms": "Voltage estimate from filtered RMS divided by estimated coupling.",
    }
    return prefix_note + descriptions.get(base, "Project-generated data column.")


def explain_feature_usefulness(column, feature_type):
    """Explain why the feature can help estimate voltage."""
    base = strip_feature_prefix(column)
    if column == "true_vrms":
        return "This is the target output, not a model input feature."
    if feature_type == "metadata":
        return "Describes the simulated condition or helps group results for analysis."
    if feature_type == "time-domain":
        if base in {"raw_rms", "filtered_rms", "moving_average_rms"}:
            return "Voltage amplitude is strongly related to RMS signal strength."
        return "Amplitude and variation information can help estimate signal strength."
    if feature_type == "frequency-domain":
        return "Power-line frequency components show how much useful AC content is present."
    if feature_type == "signal quality":
        return "Helps the model understand whether the waveform is clean or noisy."
    if feature_type == "physics-guided":
        return "Provides a simple model-based voltage estimate for comparison or calibration."
    return "Supports interpretation of the generated dataset."
