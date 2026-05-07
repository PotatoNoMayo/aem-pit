"""Generate a physically motivated simulated NCVM waveform dataset.

The simulation includes virtual versions of literature-review approaches:
single-electrode sensing, differential sensing, shielding, adaptive
compensation, and differential sensing with shielding.
"""

import itertools

import numpy as np
import pandas as pd

from config import (
    ADD_INTERFERENCE,
    ADAPTIVE_GAIN_BY_MODE,
    COUPLING_D0_MM,
    COUPLING_K0,
    DIFFERENTIAL_ALPHA,
    DIFFERENTIAL_REFERENCE_EXTRA_DISTANCE_MM,
    DIFFERENTIAL_REFERENCE_OFFSET_MM,
    DIFFERENTIAL_SENSING_MODES,
    EDGE_DISTORTION_STD_BY_MODE,
    FREQUENCY_HZ,
    INTERFERENCE_FREQUENCIES_HZ,
    INTERFERENCE_RELATIVE_RMS_RANGE,
    INTERFERENCE_SCALE_BY_MODE,
    LATERAL_OFFSETS_MM,
    RANDOM_SEED,
    RAW_METADATA_FILE,
    RAW_WAVEFORM_FILE,
    REPEATS_PER_CONDITION,
    SAMPLING_FREQUENCY_HZ,
    SENSING_MODES,
    SENSOR_DISTANCES_MM,
    SIGNAL_DURATION_SECONDS,
    SNR_LEVELS_DB,
    VOLTAGE_LEVELS_RMS,
)
from utils import ensure_project_directories, gaussian_noise_for_snr, rms


def make_time_vector():
    """Create the simulation time axis."""
    n_samples = int(SAMPLING_FREQUENCY_HZ * SIGNAL_DURATION_SECONDS)
    return np.arange(n_samples) / SAMPLING_FREQUENCY_HZ


def generate_true_voltage(time_seconds, v_rms, frequency_hz, phase_rad):
    """Generate the true sinusoidal conductor voltage waveform."""
    peak_voltage = np.sqrt(2.0) * v_rms
    return peak_voltage * np.sin(2.0 * np.pi * frequency_hz * time_seconds + phase_rad)


def coupling_factor(distance_mm, offset_mm):
    """Compute the simplified distance-and-offset capacitive coupling factor."""
    denominator = np.sqrt((distance_mm + COUPLING_D0_MM) ** 2 + offset_mm**2)
    return COUPLING_K0 * COUPLING_D0_MM / denominator


def nominal_mode_coupling(distance_mm, offset_mm, sensing_mode):
    """Return the expected coupling factor before random edge distortion."""
    adaptive_gain = ADAPTIVE_GAIN_BY_MODE[sensing_mode]
    return adaptive_gain * coupling_factor(distance_mm, offset_mm)


def edge_distortion_multiplier(offset_mm, sensing_mode, rng):
    """Create a random coupling multiplier representing edge-effect distortion."""
    max_offset = max(abs(value) for value in LATERAL_OFFSETS_MM)
    offset_scale = 1.0 + abs(offset_mm) / max_offset
    distortion_std = EDGE_DISTORTION_STD_BY_MODE[sensing_mode] * offset_scale

    # Clipping avoids nonphysical negative or extreme coupling values while
    # keeping enough randomness to make calibration meaningful.
    return float(np.clip(rng.normal(loc=1.0, scale=distortion_std), 0.55, 1.45))


def generate_interference(time_seconds, reference_rms, sensing_mode, rng):
    """Generate a weak common sinusoidal interference component.

    The interference may occur at either 60 Hz or 120 Hz and uses a random phase.
    Differential sensing can reduce this component by subtraction.
    """
    if not ADD_INTERFERENCE:
        return np.zeros_like(time_seconds)

    interference_frequency = rng.choice(INTERFERENCE_FREQUENCIES_HZ)
    interference_phase = rng.uniform(0.0, 2.0 * np.pi)
    relative_rms = rng.uniform(*INTERFERENCE_RELATIVE_RMS_RANGE)
    mode_scale = INTERFERENCE_SCALE_BY_MODE[sensing_mode]
    interference_rms = mode_scale * relative_rms * reference_rms
    interference_peak = np.sqrt(2.0) * interference_rms

    return interference_peak * np.sin(
        2.0 * np.pi * interference_frequency * time_seconds + interference_phase
    )


def simulate_single_electrode(
    time_seconds, true_voltage, distance_mm, offset_mm, snr_db, sensing_mode, rng
):
    """Simulate a one-electrode NCVM channel for baseline-like modes."""
    estimated_coupling = nominal_mode_coupling(distance_mm, offset_mm, sensing_mode)
    edge_multiplier = edge_distortion_multiplier(offset_mm, sensing_mode, rng)
    actual_coupling = estimated_coupling * edge_multiplier

    useful_signal = actual_coupling * true_voltage
    interference = generate_interference(time_seconds, rms(useful_signal), sensing_mode, rng)
    noise = gaussian_noise_for_snr(useful_signal, snr_db, rng)

    sensor_signal = useful_signal + interference + noise

    return {
        "baseline_signal": sensor_signal,
        "differential_signal": np.zeros_like(sensor_signal),
        "coupling_factor": actual_coupling,
        "estimated_coupling_factor": estimated_coupling,
        "channel1_coupling_factor": actual_coupling,
        "channel2_coupling_factor": 0.0,
        "edge_distortion_factor": edge_multiplier,
        "differential_alpha": 0.0,
    }


def simulate_differential_electrode(
    time_seconds, true_voltage, distance_mm, offset_mm, snr_db, sensing_mode, rng
):
    """Simulate two nearby electrode channels and subtract common interference."""
    channel1_nominal = nominal_mode_coupling(distance_mm, offset_mm, sensing_mode)
    channel2_nominal = nominal_mode_coupling(
        distance_mm + DIFFERENTIAL_REFERENCE_EXTRA_DISTANCE_MM,
        offset_mm + DIFFERENTIAL_REFERENCE_OFFSET_MM,
        sensing_mode,
    )

    channel1_edge = edge_distortion_multiplier(offset_mm, sensing_mode, rng)
    channel2_edge = edge_distortion_multiplier(
        offset_mm + DIFFERENTIAL_REFERENCE_OFFSET_MM, sensing_mode, rng
    )

    channel1_coupling = channel1_nominal * channel1_edge
    channel2_coupling = channel2_nominal * channel2_edge

    useful_signal_1 = channel1_coupling * true_voltage
    useful_signal_2 = channel2_coupling * true_voltage

    common_interference = generate_interference(
        time_seconds, rms(useful_signal_1), sensing_mode, rng
    )
    noise_1 = gaussian_noise_for_snr(useful_signal_1, snr_db, rng)
    noise_2 = gaussian_noise_for_snr(useful_signal_2, snr_db, rng)

    x1 = useful_signal_1 + common_interference + noise_1
    x2 = useful_signal_2 + common_interference + noise_2
    x_diff = x1 - DIFFERENTIAL_ALPHA * x2

    actual_differential_coupling = (
        channel1_coupling - DIFFERENTIAL_ALPHA * channel2_coupling
    )
    estimated_differential_coupling = (
        channel1_nominal - DIFFERENTIAL_ALPHA * channel2_nominal
    )

    return {
        "baseline_signal": x1,
        "differential_signal": x_diff,
        "coupling_factor": actual_differential_coupling,
        "estimated_coupling_factor": estimated_differential_coupling,
        "channel1_coupling_factor": channel1_coupling,
        "channel2_coupling_factor": channel2_coupling,
        "edge_distortion_factor": 0.5 * (channel1_edge + channel2_edge),
        "differential_alpha": DIFFERENTIAL_ALPHA,
    }


def simulate_one_waveform(
    time_seconds, v_rms, distance_mm, offset_mm, snr_db, sensing_mode, rng
):
    """Simulate one sample for a requested virtual sensing mode."""
    phase_rad = rng.uniform(0.0, 2.0 * np.pi)
    true_voltage = generate_true_voltage(time_seconds, v_rms, FREQUENCY_HZ, phase_rad)

    if sensing_mode in DIFFERENTIAL_SENSING_MODES:
        simulated = simulate_differential_electrode(
            time_seconds, true_voltage, distance_mm, offset_mm, snr_db, sensing_mode, rng
        )
    else:
        simulated = simulate_single_electrode(
            time_seconds, true_voltage, distance_mm, offset_mm, snr_db, sensing_mode, rng
        )

    simulated["phase"] = phase_rad
    return simulated


def build_dataset():
    """Generate all sensing mode, voltage, geometry, SNR, and repeat combinations."""
    ensure_project_directories()
    rng = np.random.default_rng(RANDOM_SEED)
    time_seconds = make_time_vector()

    baseline_waveforms = []
    differential_waveforms = []
    metadata_rows = []
    sample_id = 0

    conditions = itertools.product(
        SENSING_MODES,
        VOLTAGE_LEVELS_RMS,
        SENSOR_DISTANCES_MM,
        LATERAL_OFFSETS_MM,
        SNR_LEVELS_DB,
        range(REPEATS_PER_CONDITION),
    )

    for sensing_mode, v_rms, distance_mm, offset_mm, snr_db, repeat in conditions:
        simulated = simulate_one_waveform(
            time_seconds, v_rms, distance_mm, offset_mm, snr_db, sensing_mode, rng
        )

        baseline_waveforms.append(simulated["baseline_signal"].astype(np.float32))
        differential_waveforms.append(simulated["differential_signal"].astype(np.float32))

        metadata_rows.append(
            {
                "sample_id": sample_id,
                "sensing_mode": sensing_mode,
                "true_vrms": v_rms,
                "frequency": FREQUENCY_HZ,
                "distance_mm": distance_mm,
                "offset_mm": offset_mm,
                "snr_db": snr_db,
                "repeat": repeat,
                "phase": simulated["phase"],
                "coupling_factor": simulated["coupling_factor"],
                "estimated_coupling_factor": simulated["estimated_coupling_factor"],
                "channel1_coupling_factor": simulated["channel1_coupling_factor"],
                "channel2_coupling_factor": simulated["channel2_coupling_factor"],
                "edge_distortion_factor": simulated["edge_distortion_factor"],
                "adaptive_gain": ADAPTIVE_GAIN_BY_MODE[sensing_mode],
                "differential_alpha": simulated["differential_alpha"],
            }
        )
        sample_id += 1

    baseline_array = np.vstack(baseline_waveforms)
    differential_array = np.vstack(differential_waveforms)
    metadata = pd.DataFrame(metadata_rows)

    np.savez_compressed(
        RAW_WAVEFORM_FILE,
        time_seconds=time_seconds.astype(np.float32),
        baseline_waveforms=baseline_array,
        differential_waveforms=differential_array,
    )
    metadata.to_csv(RAW_METADATA_FILE, index=False)

    return baseline_array, differential_array, metadata


def main():
    """Run dataset generation from the command line."""
    baseline_waveforms, differential_waveforms, metadata = build_dataset()
    print("NCVM simulation dataset generated.")
    print(f"Waveform samples: {len(metadata)}")
    print(f"Samples per waveform: {baseline_waveforms.shape[1]}")
    print(f"Baseline waveform array shape: {baseline_waveforms.shape}")
    print(f"Differential waveform array shape: {differential_waveforms.shape}")
    print(f"Waveforms saved to: {RAW_WAVEFORM_FILE}")
    print(f"Metadata saved to: {RAW_METADATA_FILE}")


if __name__ == "__main__":
    main()
