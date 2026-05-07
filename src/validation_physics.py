"""Physical, noise, and sensing-mode checks for NCVM validation."""

import numpy as np
import pandas as pd

from validation_common import (
    RMS_COLUMN,
    choose_best_prediction_table,
    format_float,
    make_check,
    spearman_value,
    status_from_negative_rho,
    status_from_positive_rho,
)


def add_voltage_trend_checks(features, checks):
    """Check that sensor RMS increases as true RMS voltage increases."""
    for sensing_mode, group in features.groupby("sensing_mode"):
        grouped = group.groupby("true_vrms")[RMS_COLUMN].mean().reset_index()
        grouped_rho = spearman_value(grouped["true_vrms"], grouped[RMS_COLUMN])
        grouped_status = status_from_positive_rho(grouped_rho)
        checks.append(
            make_check(
                "Physics sanity",
                f"{sensing_mode}: mean sensor RMS increases with true voltage",
                grouped_status,
                metric=f"Spearman rho={format_float(grouped_rho)}",
                details="Computed on mean filtered_rms grouped by true_vrms.",
            )
        )

        sample_rho = spearman_value(group["true_vrms"], group[RMS_COLUMN])
        sample_status = status_from_positive_rho(
            sample_rho, strong_threshold=0.70, weak_threshold=0.40
        )
        checks.append(
            make_check(
                "Physics sanity",
                f"{sensing_mode}: sample-level voltage/RMS correlation",
                sample_status,
                metric=f"Spearman rho={format_float(sample_rho)}",
                details="Lower values can occur when geometry variation dominates individual samples.",
            )
        )


def add_distance_trend_checks(features, checks):
    """Check that sensor RMS decreases as sensor distance increases."""
    for sensing_mode, group in features.groupby("sensing_mode"):
        voltage_rhos = []
        for _, voltage_group in group.groupby("true_vrms"):
            grouped = voltage_group.groupby("distance_mm")[RMS_COLUMN].mean().reset_index()
            voltage_rhos.append(spearman_value(grouped["distance_mm"], grouped[RMS_COLUMN]))

        mean_rho = float(np.nanmean(voltage_rhos))
        status = status_from_negative_rho(mean_rho)
        checks.append(
            make_check(
                "Physics sanity",
                f"{sensing_mode}: sensor RMS decreases with distance",
                status,
                metric=f"mean Spearman rho={format_float(mean_rho)}",
                details="Computed within each true_vrms group, then averaged.",
            )
        )


def add_offset_trend_checks(features, checks):
    """Check that sensor RMS decreases as absolute lateral offset increases."""
    features_with_offset = features.copy()
    features_with_offset["abs_offset_mm"] = features_with_offset["offset_mm"].abs()

    for sensing_mode, group in features_with_offset.groupby("sensing_mode"):
        voltage_rhos = []
        for _, voltage_group in group.groupby("true_vrms"):
            grouped = voltage_group.groupby("abs_offset_mm")[RMS_COLUMN].mean().reset_index()
            voltage_rhos.append(
                spearman_value(grouped["abs_offset_mm"], grouped[RMS_COLUMN])
            )

        mean_rho = float(np.nanmean(voltage_rhos))
        status = status_from_negative_rho(mean_rho)
        checks.append(
            make_check(
                "Physics sanity",
                f"{sensing_mode}: sensor RMS decreases with absolute offset",
                status,
                metric=f"mean Spearman rho={format_float(mean_rho)}",
                details="Computed within each true_vrms group, then averaged.",
            )
        )


def add_noise_checks(features, prediction_tables, checks):
    """Check whether SNR changes affect signal quality and prediction error."""
    for sensing_mode, group in features.groupby("sensing_mode"):
        grouped = (
            group.groupby("snr_db")["estimated_snr_like_ratio"].mean().reset_index()
        )
        rho = spearman_value(grouped["snr_db"], grouped["estimated_snr_like_ratio"])
        status = status_from_positive_rho(rho)
        checks.append(
            make_check(
                "Noise sanity",
                f"{sensing_mode}: spectral quality improves with SNR",
                status,
                metric=f"Spearman rho={format_float(rho)}",
                details="Uses estimated_snr_like_ratio grouped by snr_db.",
            )
        )

    best_model_name, best_predictions = choose_best_prediction_table(prediction_tables)
    if best_predictions is None:
        checks.append(
            make_check(
                "Noise sanity",
                "prediction error vs SNR",
                "WARNING",
                details="No compatible prediction file was available.",
            )
        )
        return

    grouped = best_predictions.groupby("snr_db")["absolute_error"].mean().reset_index()
    rho = spearman_value(grouped["snr_db"], grouped["absolute_error"])
    status = status_from_negative_rho(rho)
    checks.append(
        make_check(
            "Noise sanity",
            f"{best_model_name}: overall prediction error decreases with SNR",
            status,
            metric=f"Spearman rho={format_float(rho)}",
            details="Uses mean absolute error grouped by snr_db.",
        )
    )

    for sensing_mode, group in best_predictions.groupby("sensing_mode"):
        grouped = group.groupby("snr_db")["absolute_error"].mean().reset_index()
        rho = spearman_value(grouped["snr_db"], grouped["absolute_error"])
        status = "PASS" if not np.isnan(rho) and rho <= -0.80 else "WARNING"
        checks.append(
            make_check(
                "Noise sanity",
                f"{best_model_name}: {sensing_mode} prediction error decreases with SNR",
                status,
                metric=f"Spearman rho={format_float(rho)}",
                details="Mode-specific prediction error may be noisier than the overall trend.",
            )
        )


def add_sensing_mode_checks(features, checks):
    """Compare literature-inspired sensing modes against the baseline."""
    features = features.copy()
    features["normalized_sensor_rms"] = (
        features[RMS_COLUMN]
        / (features["true_vrms"] * features["estimated_coupling_factor"].abs())
    )
    features["interference_ratio_120hz"] = (
        features["fft_120hz_magnitude"] / (features[RMS_COLUMN].abs() + 1e-12)
    )
    features["sensitivity"] = features[RMS_COLUMN] / features["true_vrms"]

    add_shielding_variability_checks(features, checks)
    add_interference_reduction_checks(features, checks)
    add_adaptive_sensitivity_check(features, checks)


def add_shielding_variability_checks(features, checks):
    """Check whether shielded modes reduce normalized signal variability."""
    variability = features.groupby("sensing_mode")["normalized_sensor_rms"].std()
    baseline = variability.get("baseline", np.nan)
    shielded = variability.get("shielded", np.nan)
    differential = variability.get("differential", np.nan)
    differential_shielded = variability.get("differential_shielded", np.nan)

    checks.append(
        make_check(
            "Sensing mode",
            "shielded variability is lower than baseline",
            compare_lower_is_better(shielded, baseline, strong_ratio=0.85),
            metric=f"shielded={format_float(shielded)}, baseline={format_float(baseline)}",
            details="Uses std(filtered_rms / (true_vrms * estimated_coupling_factor)).",
        )
    )
    checks.append(
        make_check(
            "Sensing mode",
            "differential_shielded variability is lower than differential",
            compare_lower_is_better(
                differential_shielded, differential, strong_ratio=0.85
            ),
            metric=(
                f"differential_shielded={format_float(differential_shielded)}, "
                f"differential={format_float(differential)}"
            ),
            details="Checks whether shielding reduces differential-mode variability.",
        )
    )


def add_interference_reduction_checks(features, checks):
    """Check whether differential modes reduce 120 Hz interference ratio."""
    interference = features.groupby("sensing_mode")["interference_ratio_120hz"].mean()
    baseline = interference.get("baseline", np.nan)
    differential = interference.get("differential", np.nan)
    differential_shielded = interference.get("differential_shielded", np.nan)

    checks.append(
        make_check(
            "Sensing mode",
            "differential mode reduces 120 Hz interference ratio",
            compare_lower_is_better(differential, baseline, strong_ratio=0.90),
            metric=f"differential={format_float(differential)}, baseline={format_float(baseline)}",
            details="Uses fft_120hz_magnitude / filtered_rms.",
        )
    )
    checks.append(
        make_check(
            "Sensing mode",
            "differential_shielded mode reduces 120 Hz interference ratio",
            compare_lower_is_better(differential_shielded, baseline, strong_ratio=0.90),
            metric=(
                f"differential_shielded={format_float(differential_shielded)}, "
                f"baseline={format_float(baseline)}"
            ),
            details="Uses fft_120hz_magnitude / filtered_rms.",
        )
    )


def add_adaptive_sensitivity_check(features, checks):
    """Check whether adaptive mode has higher mean signal sensitivity."""
    sensitivity = features.groupby("sensing_mode")["sensitivity"].mean()
    adaptive = sensitivity.get("adaptive", np.nan)
    baseline = sensitivity.get("baseline", np.nan)
    checks.append(
        make_check(
            "Sensing mode",
            "adaptive mode has higher effective sensitivity than baseline",
            compare_higher_is_better(adaptive, baseline, strong_ratio=1.15),
            metric=f"adaptive={format_float(adaptive)}, baseline={format_float(baseline)}",
            details="Uses mean filtered_rms / true_vrms.",
        )
    )


def compare_lower_is_better(value, reference, strong_ratio=0.90):
    """Classify whether value is lower than reference."""
    if pd.isna(value) or pd.isna(reference):
        return "FAIL"
    if value <= strong_ratio * reference:
        return "PASS"
    if value < reference:
        return "WARNING"
    return "FAIL"


def compare_higher_is_better(value, reference, strong_ratio=1.10):
    """Classify whether value is higher than reference."""
    if pd.isna(value) or pd.isna(reference):
        return "FAIL"
    if value >= strong_ratio * reference:
        return "PASS"
    if value > reference:
        return "WARNING"
    return "FAIL"
