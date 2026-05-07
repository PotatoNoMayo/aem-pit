"""Extract DSP features from simulated NCVM sensor waveforms."""

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from config import (
    DIFFERENTIAL_SENSING_MODES,
    DSP_FEATURE_COLUMNS,
    FEATURE_FILE,
    FREQUENCY_HZ,
    RAW_METADATA_FILE,
    RAW_WAVEFORM_FILE,
    SAMPLING_FREQUENCY_HZ,
)
from utils import (
    ensure_project_directories,
    nearest_frequency_magnitude,
    rms,
    single_sided_fft,
)


def bandpass_filter(signal_values, lowcut_hz=50.0, highcut_hz=70.0, order=4):
    """Apply a Butterworth bandpass filter around the power-line fundamental."""
    nyquist_hz = 0.5 * SAMPLING_FREQUENCY_HZ
    low = lowcut_hz / nyquist_hz
    high = highcut_hz / nyquist_hz
    sos = butter(order, [low, high], btype="bandpass", output="sos")
    return sosfiltfilt(sos, signal_values)


def moving_average(signal_values, window_size=25):
    """Smooth a waveform using a simple moving-average filter."""
    kernel = np.ones(window_size) / window_size
    return np.convolve(signal_values, kernel, mode="same")


def estimate_snr_like_ratio(frequencies, magnitudes):
    """Estimate how dominant the 60 Hz component is compared with nearby bins."""
    signal_magnitude = nearest_frequency_magnitude(
        frequencies, magnitudes, FREQUENCY_HZ
    )

    nearby_mask = (frequencies >= 40.0) & (frequencies <= 90.0)
    exclude_fundamental_mask = np.abs(frequencies - FREQUENCY_HZ) > 2.0
    noise_like_values = magnitudes[nearby_mask & exclude_fundamental_mask]
    noise_like_average = np.mean(noise_like_values) + 1e-12

    return float(signal_magnitude / noise_like_average)


def extract_features_from_waveform(signal_values, prefix=""):
    """Compute time-domain and frequency-domain features for one waveform."""
    filtered_signal = bandpass_filter(signal_values)
    smoothed_signal = moving_average(signal_values)
    frequencies, magnitudes = single_sided_fft(
        signal_values, SAMPLING_FREQUENCY_HZ
    )

    features = {
        "raw_rms": rms(signal_values),
        "filtered_rms": rms(filtered_signal),
        "moving_average_rms": rms(smoothed_signal),
        "peak_value": float(np.max(np.abs(signal_values))),
        "peak_to_peak": float(np.ptp(signal_values)),
        "mean_value": float(np.mean(signal_values)),
        "standard_deviation": float(np.std(signal_values)),
        "fft_60hz_magnitude": nearest_frequency_magnitude(
            frequencies, magnitudes, 60.0
        ),
        "fft_120hz_magnitude": nearest_frequency_magnitude(
            frequencies, magnitudes, 120.0
        ),
        "fft_180hz_magnitude": nearest_frequency_magnitude(
            frequencies, magnitudes, 180.0
        ),
        "estimated_snr_like_ratio": estimate_snr_like_ratio(
            frequencies, magnitudes
        ),
    }

    if prefix:
        return {f"{prefix}{name}": value for name, value in features.items()}
    return features


def zero_feature_set(prefix):
    """Return a zero-filled feature set for modes without a differential output."""
    return {f"{prefix}{name}": 0.0 for name in DSP_FEATURE_COLUMNS}


def select_primary_features(sensing_mode, baseline_features, differential_features):
    """Select the waveform features used as the main measurement features."""
    if sensing_mode in DIFFERENTIAL_SENSING_MODES:
        return {
            name: differential_features[f"differential_{name}"]
            for name in DSP_FEATURE_COLUMNS
        }

    return {
        name: baseline_features[f"baseline_{name}"]
        for name in DSP_FEATURE_COLUMNS
    }


def add_physics_estimates(row, estimated_coupling_factor):
    """Add simple mathematical inversion estimates using the coupling model."""
    estimated_coupling = max(float(estimated_coupling_factor), 1e-12)
    row["physics_estimate_vrms"] = row["raw_rms"] / estimated_coupling
    row["filtered_physics_estimate_vrms"] = (
        row["filtered_rms"] / estimated_coupling
    )
    return row


def build_feature_table():
    """Load raw data, extract features, and save the processed feature table."""
    ensure_project_directories()
    raw_data = np.load(RAW_WAVEFORM_FILE)
    baseline_waveforms = raw_data["baseline_waveforms"]
    differential_waveforms = raw_data["differential_waveforms"]
    metadata = pd.read_csv(RAW_METADATA_FILE)

    feature_rows = []
    for sample_index, metadata_row in metadata.iterrows():
        baseline_features = extract_features_from_waveform(
            baseline_waveforms[sample_index], prefix="baseline_"
        )

        if metadata_row["sensing_mode"] in DIFFERENTIAL_SENSING_MODES:
            differential_features = extract_features_from_waveform(
                differential_waveforms[sample_index], prefix="differential_"
            )
        else:
            differential_features = zero_feature_set(prefix="differential_")

        primary_features = select_primary_features(
            metadata_row["sensing_mode"], baseline_features, differential_features
        )

        row = {
            "sample_id": int(metadata_row["sample_id"]),
            **primary_features,
            **baseline_features,
            **differential_features,
        }
        row = add_physics_estimates(row, metadata_row["estimated_coupling_factor"])
        feature_rows.append(row)

    features = pd.DataFrame(feature_rows)
    output_table = metadata.merge(features, on="sample_id", how="left")
    output_table.to_csv(FEATURE_FILE, index=False)

    return output_table


def main():
    """Run feature extraction from the command line."""
    features = build_feature_table()
    print("DSP features extracted.")
    print(f"Feature rows: {len(features)}")
    print(f"Feature table saved to: {FEATURE_FILE}")


if __name__ == "__main__":
    main()
