"""Create figures for the NCVM simulation and ML calibration results."""

import os
from pathlib import Path

# Matplotlib may try to write cache files in the user's home directory. Keeping
# those cache files inside the project makes the script easier to run in VS Code,
# notebooks, and restricted environments.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_MPL_CONFIG_DIR = _PROJECT_ROOT / ".matplotlib"
_XDG_CACHE_DIR = _PROJECT_ROOT / ".cache"
_MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
_XDG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CONFIG_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(_XDG_CACHE_DIR))

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    BEST_MODEL_NAME_FILE,
    DIFFERENTIAL_SENSING_MODES,
    FIGURES_DIR,
    MODEL_PERFORMANCE_BY_MODE_FILE,
    MODEL_PERFORMANCE_FILE,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    RAW_METADATA_FILE,
    RAW_WAVEFORM_FILE,
    RESULTS_DIR,
    SAMPLING_FREQUENCY_HZ,
)
from simulate_dataset import generate_true_voltage
from utils import ensure_project_directories, safe_model_name, single_sided_fft


def choose_example_sample(metadata):
    """Pick a differential example waveform for showing common-mode reduction."""
    preferred = metadata[
        (metadata["sensing_mode"] == "differential")
        & (metadata["true_vrms"] == 125)
        & (metadata["distance_mm"] == 10)
        & (metadata["offset_mm"] == 0)
        & (metadata["snr_db"] == 20)
        & (metadata["repeat"] == 0)
    ]
    if len(preferred) > 0:
        return int(preferred.iloc[0]["sample_id"])
    return int(metadata.iloc[0]["sample_id"])


def get_measurement_waveform(metadata_row, baseline_signal, differential_signal):
    """Return the final waveform used by the sensing mode for voltage estimation."""
    if metadata_row["sensing_mode"] in DIFFERENTIAL_SENSING_MODES:
        return differential_signal
    return baseline_signal


def plot_example_waveforms(time_seconds, baseline_signal, differential_signal, metadata_row):
    """Save a time-domain plot of true, baseline, and differential waveforms."""
    true_voltage = generate_true_voltage(
        time_seconds,
        metadata_row["true_vrms"],
        metadata_row["frequency"],
        metadata_row["phase"],
    )

    visible_window = time_seconds <= 0.08

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(
        time_seconds[visible_window],
        true_voltage[visible_window],
        color="tab:blue",
    )
    axes[0].set_ylabel("True voltage (V)")
    axes[0].set_title("True AC voltage waveform")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        time_seconds[visible_window],
        baseline_signal[visible_window],
        color="tab:orange",
    )
    axes[1].set_ylabel("Single electrode (V)")
    axes[1].set_title("Baseline single-electrode sensor signal")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(
        time_seconds[visible_window],
        differential_signal[visible_window],
        color="tab:green",
    )
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Differential (V)")
    axes[2].set_title("Differential output after common-mode subtraction")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "example_waveforms.png", dpi=200)
    plt.close(fig)


def plot_example_fft(sensor_signal):
    """Save an FFT plot showing the 60 Hz fundamental component."""
    frequencies, magnitudes = single_sided_fft(sensor_signal, SAMPLING_FREQUENCY_HZ)
    spectrum_mask = frequencies <= 250.0

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(frequencies[spectrum_mask], magnitudes[spectrum_mask], color="tab:green")
    ax.axvline(60.0, color="tab:red", linestyle="--", label="60 Hz")
    ax.axvline(120.0, color="tab:gray", linestyle="--", label="120 Hz")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.set_title("FFT spectrum of mode-specific sensor signal")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "example_fft.png", dpi=200)
    plt.close(fig)


def load_best_model_predictions():
    """Load the prediction table for the best saved ML model."""
    best_model_name = BEST_MODEL_NAME_FILE.read_text(encoding="utf-8").strip()
    prediction_file = RESULTS_DIR / f"predictions_{safe_model_name(best_model_name)}.csv"
    return best_model_name, pd.read_csv(prediction_file)


def plot_actual_vs_predicted(best_model_name, predictions):
    """Save the actual-versus-predicted scatter plot for the best ML model."""
    fig, ax = plt.subplots(figsize=(6, 6))
    for sensing_mode, group in predictions.groupby("sensing_mode"):
        ax.scatter(
            group["true_vrms"],
            group["predicted_vrms"],
            alpha=0.65,
            edgecolor="none",
            label=sensing_mode,
        )

    min_value = min(predictions["true_vrms"].min(), predictions["predicted_vrms"].min())
    max_value = max(predictions["true_vrms"].max(), predictions["predicted_vrms"].max())
    ax.plot([min_value, max_value], [min_value, max_value], color="black", linestyle="--")

    ax.set_xlabel("Actual true RMS voltage (V)")
    ax.set_ylabel("Predicted RMS voltage (V)")
    ax.set_title(f"Actual vs predicted: {best_model_name}")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "actual_vs_predicted_best_model.png", dpi=200)
    plt.close(fig)


def plot_model_error_comparison(performance):
    """Save a bar chart comparing overall model RMSE values."""
    sorted_performance = performance.sort_values("RMSE")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(sorted_performance["model"], sorted_performance["RMSE"], color="tab:purple")
    ax.set_ylabel("Overall RMSE (V)")
    ax.set_title("Overall model error comparison")
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_error_comparison.png", dpi=200)
    plt.close(fig)


def plot_model_performance_by_mode(performance_by_mode):
    """Save a grouped bar chart of model RMSE by sensing mode."""
    pivot = performance_by_mode.pivot(
        index="sensing_mode", columns="model", values="RMSE"
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    pivot.plot(kind="bar", ax=ax)
    ax.set_xlabel("Sensing mode")
    ax.set_ylabel("RMSE (V)")
    ax.set_title("Model performance by sensing mode")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    ax.tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_performance_by_sensing_mode.png", dpi=200)
    plt.close(fig)


def plot_error_by_variable(predictions, variable, filename, title, xlabel):
    """Save an error plot grouped by a condition variable and sensing mode."""
    grouped = (
        predictions.groupby([variable, "sensing_mode"])["absolute_error"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    for sensing_mode, group in grouped.groupby("sensing_mode"):
        group = group.sort_values(variable)
        ax.plot(
            group[variable],
            group["absolute_error"],
            marker="o",
            label=sensing_mode,
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean absolute error (V)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=200)
    plt.close(fig)


def create_all_figures():
    """Generate all requested figures."""
    ensure_project_directories()
    raw_data = np.load(RAW_WAVEFORM_FILE)
    time_seconds = raw_data["time_seconds"]
    baseline_waveforms = raw_data["baseline_waveforms"]
    differential_waveforms = raw_data["differential_waveforms"]
    metadata = pd.read_csv(RAW_METADATA_FILE)

    example_sample_id = choose_example_sample(metadata)
    metadata_row = metadata.loc[metadata["sample_id"] == example_sample_id].iloc[0]
    baseline_signal = baseline_waveforms[example_sample_id]
    differential_signal = differential_waveforms[example_sample_id]
    measurement_signal = get_measurement_waveform(
        metadata_row, baseline_signal, differential_signal
    )

    plot_example_waveforms(
        time_seconds, baseline_signal, differential_signal, metadata_row
    )
    plot_example_fft(measurement_signal)

    performance = pd.read_csv(MODEL_PERFORMANCE_FILE)
    performance_by_mode = pd.read_csv(MODEL_PERFORMANCE_BY_MODE_FILE)
    best_model_name, predictions = load_best_model_predictions()

    plot_actual_vs_predicted(best_model_name, predictions)
    plot_model_error_comparison(performance)
    plot_model_performance_by_mode(performance_by_mode)
    plot_error_by_variable(
        predictions,
        "distance_mm",
        "error_vs_distance.png",
        "Voltage estimation error vs sensor distance",
        "Sensor distance (mm)",
    )
    plot_error_by_variable(
        predictions,
        "offset_mm",
        "error_vs_offset.png",
        "Voltage estimation error vs lateral offset",
        "Lateral offset (mm)",
    )
    plot_error_by_variable(
        predictions,
        "snr_db",
        "error_vs_snr.png",
        "Voltage estimation error vs noise level",
        "SNR level (dB)",
    )

    return best_model_name


def main():
    """Run figure generation from the command line."""
    best_model_name = create_all_figures()
    print("Figures generated.")
    print(f"Best ML model plotted: {best_model_name}")
    print("Output summary:")
    print(f"Raw dataset saved to: {RAW_DATA_DIR}")
    print(f"Processed features saved to: {PROCESSED_DATA_DIR}")
    print(f"Model results saved to: {RESULTS_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
