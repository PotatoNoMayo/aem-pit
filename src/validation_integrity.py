"""Dataset integrity checks for the NCVM validation script."""

from config import (
    LATERAL_OFFSETS_MM,
    REPEATS_PER_CONDITION,
    SENSING_MODES,
    SENSOR_DISTANCES_MM,
    SNR_LEVELS_DB,
    VOLTAGE_LEVELS_RMS,
)
from validation_common import make_check


def add_dataset_integrity_checks(raw_data, metadata, features, checks):
    """Validate sample counts, missing values, and condition coverage."""
    expected_per_mode = (
        len(VOLTAGE_LEVELS_RMS)
        * len(SENSOR_DISTANCES_MM)
        * len(LATERAL_OFFSETS_MM)
        * len(SNR_LEVELS_DB)
        * REPEATS_PER_CONDITION
    )
    expected_total = expected_per_mode * len(SENSING_MODES)

    add_sample_count_checks(metadata, features, checks, expected_total)
    add_raw_waveform_checks(raw_data, len(metadata), checks)
    add_missing_value_checks(metadata, features, checks)
    add_mode_balance_check(metadata, checks, expected_per_mode)
    add_condition_level_checks(metadata, checks)


def add_sample_count_checks(metadata, features, checks, expected_total):
    """Check metadata and feature row counts."""
    metadata_count = len(metadata)
    features_count = len(features)
    checks.append(
        make_check(
            "Dataset integrity",
            "expected metadata sample count",
            "PASS" if metadata_count == expected_total else "FAIL",
            metric=f"{metadata_count}/{expected_total}",
        )
    )
    checks.append(
        make_check(
            "Dataset integrity",
            "expected feature sample count",
            "PASS" if features_count == expected_total else "FAIL",
            metric=f"{features_count}/{expected_total}",
        )
    )


def add_raw_waveform_checks(raw_data, metadata_count, checks):
    """Check that raw waveform arrays exist and align with metadata."""
    raw_keys = set(raw_data.files)
    required_raw_keys = {"time_seconds", "baseline_waveforms", "differential_waveforms"}
    missing_keys = sorted(required_raw_keys - raw_keys)
    checks.append(
        make_check(
            "Dataset integrity",
            "raw waveform arrays present",
            "PASS" if not missing_keys else "FAIL",
            details=(
                "Missing keys: " + ", ".join(missing_keys)
                if missing_keys
                else str(sorted(raw_keys))
            ),
        )
    )

    if not required_raw_keys.issubset(raw_keys):
        return

    baseline_shape = raw_data["baseline_waveforms"].shape
    differential_shape = raw_data["differential_waveforms"].shape
    shape_ok = (
        baseline_shape[0] == metadata_count
        and differential_shape[0] == metadata_count
        and baseline_shape == differential_shape
    )
    checks.append(
        make_check(
            "Dataset integrity",
            "raw waveform shapes match metadata",
            "PASS" if shape_ok else "FAIL",
            metric=f"baseline={baseline_shape}, differential={differential_shape}",
        )
    )


def add_missing_value_checks(metadata, features, checks):
    """Check missing values and sample ID alignment."""
    metadata_missing = int(metadata.isna().sum().sum())
    features_missing = int(features.isna().sum().sum())
    checks.append(
        make_check(
            "Dataset integrity",
            "metadata has no missing values",
            "PASS" if metadata_missing == 0 else "FAIL",
            metric=str(metadata_missing),
        )
    )
    checks.append(
        make_check(
            "Dataset integrity",
            "features have no missing values",
            "PASS" if features_missing == 0 else "FAIL",
            metric=str(features_missing),
        )
    )

    if "sample_id" in metadata.columns and "sample_id" in features.columns:
        ids_match = metadata["sample_id"].tolist() == features["sample_id"].tolist()
        checks.append(
            make_check(
                "Dataset integrity",
                "metadata and features sample_id alignment",
                "PASS" if ids_match else "FAIL",
            )
        )


def add_mode_balance_check(metadata, checks, expected_per_mode):
    """Check that every sensing mode has the same number of samples."""
    mode_counts = metadata["sensing_mode"].value_counts().sort_index()
    mode_count_ok = (
        set(mode_counts.index) == set(SENSING_MODES)
        and (mode_counts == expected_per_mode).all()
    )
    checks.append(
        make_check(
            "Dataset integrity",
            "equal sample count per sensing_mode",
            "PASS" if mode_count_ok else "FAIL",
            metric=mode_counts.to_dict(),
            details=f"Expected {expected_per_mode} samples per mode.",
        )
    )


def add_condition_level_checks(metadata, checks):
    """Check all configured experimental variable levels."""
    add_level_count_check(
        metadata,
        checks,
        "true_vrms",
        VOLTAGE_LEVELS_RMS,
        len(SENSING_MODES)
        * len(SENSOR_DISTANCES_MM)
        * len(LATERAL_OFFSETS_MM)
        * len(SNR_LEVELS_DB)
        * REPEATS_PER_CONDITION,
    )
    add_level_count_check(
        metadata,
        checks,
        "distance_mm",
        SENSOR_DISTANCES_MM,
        len(SENSING_MODES)
        * len(VOLTAGE_LEVELS_RMS)
        * len(LATERAL_OFFSETS_MM)
        * len(SNR_LEVELS_DB)
        * REPEATS_PER_CONDITION,
    )
    add_level_count_check(
        metadata,
        checks,
        "offset_mm",
        LATERAL_OFFSETS_MM,
        len(SENSING_MODES)
        * len(VOLTAGE_LEVELS_RMS)
        * len(SENSOR_DISTANCES_MM)
        * len(SNR_LEVELS_DB)
        * REPEATS_PER_CONDITION,
    )
    add_level_count_check(
        metadata,
        checks,
        "snr_db",
        SNR_LEVELS_DB,
        len(SENSING_MODES)
        * len(VOLTAGE_LEVELS_RMS)
        * len(SENSOR_DISTANCES_MM)
        * len(LATERAL_OFFSETS_MM)
        * REPEATS_PER_CONDITION,
    )


def add_level_count_check(metadata, checks, column_name, expected_levels, expected_count):
    """Check that each configured condition level appears the expected number of times."""
    counts = metadata[column_name].value_counts().sort_index()
    expected_levels = sorted(expected_levels)
    actual_levels = sorted(counts.index.tolist())
    count_ok = actual_levels == expected_levels and (counts == expected_count).all()

    checks.append(
        make_check(
            "Dataset integrity",
            f"{column_name} level counts",
            "PASS" if count_ok else "FAIL",
            metric=counts.to_dict(),
            details=f"Expected levels {expected_levels}, each with {expected_count} samples.",
        )
    )
