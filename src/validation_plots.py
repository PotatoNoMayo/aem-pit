"""Validation plots for the NCVM simulation."""

from plotting_setup import use_non_gui_backend

use_non_gui_backend()

import matplotlib.pyplot as plt

from config import FIGURES_DIR, SENSING_MODES
from validation_common import RMS_COLUMN, choose_best_prediction_table
from utils import ensure_project_directories


def create_validation_plots(features, prediction_tables):
    """Create validation plots that visualize the main sanity checks."""
    ensure_project_directories()

    plot_voltage_vs_sensor_rms(features)
    plot_distance_vs_sensor_rms(features)
    plot_offset_vs_sensor_rms(features)
    plot_sensing_mode_boxplot(features)

    best_model_name, best_predictions = choose_best_prediction_table(prediction_tables)
    if best_predictions is not None:
        plot_snr_vs_error(best_predictions, best_model_name)


def plot_voltage_vs_sensor_rms(features):
    """Plot mean sensor RMS versus true RMS voltage for each sensing mode."""
    fig, ax = plt.subplots(figsize=(9, 5))
    grouped = (
        features.groupby(["sensing_mode", "true_vrms"])[RMS_COLUMN]
        .mean()
        .reset_index()
    )
    for sensing_mode, group in grouped.groupby("sensing_mode"):
        ax.plot(group["true_vrms"], group[RMS_COLUMN], marker="o", label=sensing_mode)

    ax.set_xlabel("True RMS voltage (V)")
    ax.set_ylabel("Mean filtered sensor RMS (V)")
    ax.set_title("Validation: voltage vs sensor RMS")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "validation_voltage_vs_sensor_rms.png", dpi=200)
    plt.close(fig)


def plot_distance_vs_sensor_rms(features):
    """Plot mean sensor RMS versus sensor distance for each sensing mode."""
    fig, ax = plt.subplots(figsize=(9, 5))
    grouped = (
        features.groupby(["sensing_mode", "distance_mm"])[RMS_COLUMN]
        .mean()
        .reset_index()
    )
    for sensing_mode, group in grouped.groupby("sensing_mode"):
        ax.plot(group["distance_mm"], group[RMS_COLUMN], marker="o", label=sensing_mode)

    ax.set_xlabel("Sensor distance (mm)")
    ax.set_ylabel("Mean filtered sensor RMS (V)")
    ax.set_title("Validation: distance vs sensor RMS")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "validation_distance_vs_sensor_rms.png", dpi=200)
    plt.close(fig)


def plot_offset_vs_sensor_rms(features):
    """Plot mean sensor RMS versus absolute lateral offset for each sensing mode."""
    features_with_offset = features.copy()
    features_with_offset["abs_offset_mm"] = features_with_offset["offset_mm"].abs()
    grouped = (
        features_with_offset.groupby(["sensing_mode", "abs_offset_mm"])[RMS_COLUMN]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    for sensing_mode, group in grouped.groupby("sensing_mode"):
        ax.plot(group["abs_offset_mm"], group[RMS_COLUMN], marker="o", label=sensing_mode)

    ax.set_xlabel("Absolute lateral offset (mm)")
    ax.set_ylabel("Mean filtered sensor RMS (V)")
    ax.set_title("Validation: offset vs sensor RMS")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "validation_offset_vs_sensor_rms.png", dpi=200)
    plt.close(fig)


def plot_snr_vs_error(predictions, model_name):
    """Plot model error versus SNR for the selected prediction table."""
    grouped = (
        predictions.groupby(["sensing_mode", "snr_db"])["absolute_error"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    for sensing_mode, group in grouped.groupby("sensing_mode"):
        ax.plot(group["snr_db"], group["absolute_error"], marker="o", label=sensing_mode)

    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Mean absolute prediction error (V)")
    ax.set_title(f"Validation: SNR vs error ({model_name})")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "validation_snr_vs_error.png", dpi=200)
    plt.close(fig)


def plot_sensing_mode_boxplot(features):
    """Create a boxplot comparing sensor RMS distributions by sensing mode."""
    mode_order = [mode for mode in SENSING_MODES if mode in set(features["sensing_mode"])]
    data = [
        features.loc[features["sensing_mode"] == mode, RMS_COLUMN].values
        for mode in mode_order
    ]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot(data, tick_labels=mode_order, showfliers=False)
    ax.set_xlabel("Sensing mode")
    ax.set_ylabel("Filtered sensor RMS (V)")
    ax.set_title("Validation: sensor RMS distribution by sensing mode")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "validation_sensing_mode_boxplot.png", dpi=200)
    plt.close(fig)
