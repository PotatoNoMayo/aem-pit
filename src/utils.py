"""Small utility functions shared by the NCVM project scripts."""

import re

import numpy as np

from config import FIGURES_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, RESULTS_DIR


def ensure_project_directories():
    """Create all output folders used by the project if they do not exist."""
    for folder in [RAW_DATA_DIR, PROCESSED_DATA_DIR, FIGURES_DIR, RESULTS_DIR]:
        folder.mkdir(parents=True, exist_ok=True)


def rms(values):
    """Return the root-mean-square value of a signal."""
    values = np.asarray(values)
    return float(np.sqrt(np.mean(values**2)))


def gaussian_noise_for_snr(reference_signal, snr_db, rng):
    """Create Gaussian noise using a target signal-to-noise ratio.

    The noise power is defined relative to the power of the reference signal.
    """
    signal_power = np.mean(np.asarray(reference_signal) ** 2)
    if signal_power <= 0.0:
        return np.zeros_like(reference_signal)

    noise_power = signal_power / (10 ** (snr_db / 10))
    return rng.normal(loc=0.0, scale=np.sqrt(noise_power), size=reference_signal.shape)


def add_gaussian_noise(clean_signal, snr_db, rng):
    """Add Gaussian noise to a signal using a target signal-to-noise ratio."""
    return clean_signal + gaussian_noise_for_snr(clean_signal, snr_db, rng)


def single_sided_fft(signal_values, sampling_frequency_hz):
    """Compute a single-sided FFT amplitude spectrum for a real-valued signal."""
    signal_values = np.asarray(signal_values)
    n_samples = signal_values.size
    fft_values = np.fft.rfft(signal_values)
    frequencies = np.fft.rfftfreq(n_samples, d=1.0 / sampling_frequency_hz)

    magnitudes = np.abs(fft_values) / n_samples
    if n_samples > 1:
        magnitudes[1:-1] *= 2.0

    return frequencies, magnitudes


def nearest_frequency_magnitude(frequencies, magnitudes, target_frequency_hz):
    """Return the magnitude of the FFT bin nearest to a requested frequency."""
    index = int(np.argmin(np.abs(frequencies - target_frequency_hz)))
    return float(magnitudes[index])


def safe_model_name(name):
    """Convert a model name into a simple file-name-safe string."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
