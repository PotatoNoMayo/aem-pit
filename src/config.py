"""Project configuration for the NCVM simulation study.

All scripts import this file so that paths, simulation settings, and feature
names stay consistent across the project.
"""

from pathlib import Path


# Paths are defined relative to the project root so the scripts can be run from
# VS Code, a terminal, or the project folder without changing file names.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"

RAW_WAVEFORM_FILE = RAW_DATA_DIR / "waveforms.npz"
RAW_METADATA_FILE = RAW_DATA_DIR / "metadata.csv"
FEATURE_FILE = PROCESSED_DATA_DIR / "features.csv"
MODEL_PERFORMANCE_FILE = RESULTS_DIR / "model_performance.csv"
MODEL_PERFORMANCE_BY_MODE_FILE = RESULTS_DIR / "model_performance_by_sensing_mode.csv"
BEST_MODEL_FILE = RESULTS_DIR / "best_model.joblib"
BEST_MODEL_NAME_FILE = RESULTS_DIR / "best_model_name.txt"


# Reproducibility
RANDOM_SEED = 42


# Signal simulation settings
FREQUENCY_HZ = 60.0
SAMPLING_FREQUENCY_HZ = 2000.0
SIGNAL_DURATION_SECONDS = 1.0

VOLTAGE_LEVELS_RMS = [50, 75, 100, 125, 150, 175, 200, 225, 250]
SENSOR_DISTANCES_MM = [5, 10, 15, 20, 30]
LATERAL_OFFSETS_MM = [-10, -5, 0, 5, 10]
SNR_LEVELS_DB = [20, 30, 40]
REPEATS_PER_CONDITION = 5


# Literature-inspired virtual sensing modes. Each mode is simulated for every
# voltage, distance, offset, SNR, and repeat condition.
SENSING_MODES = [
    "baseline",
    "differential",
    "shielded",
    "adaptive",
    "differential_shielded",
]
DIFFERENTIAL_SENSING_MODES = ["differential", "differential_shielded"]


# Simple electric-field/capacitive coupling model:
# k(d, a) = k0 * d0 / sqrt((d + d0)^2 + a^2)
#
# The chosen constants keep the sensor waveform much smaller than the true
# conductor voltage. For example, the strongest coupling is about 1%.
COUPLING_K0 = 0.02
COUPLING_D0_MM = 5.0


# Edge-effect distortion is modeled as random multiplicative variation in the
# coupling factor. Shielded modes use lower distortion to represent reduced
# edge effects and improved field uniformity.
EDGE_DISTORTION_STD_BY_MODE = {
    "baseline": 0.12,
    "differential": 0.10,
    "shielded": 0.035,
    "adaptive": 0.06,
    "differential_shielded": 0.03,
}


# Adaptive compensation is represented as a simple effective gain increase and
# improved coupling stability. This is not a circuit-level model; it is a
# simplified signal-level scenario for comparing calibration methods.
ADAPTIVE_GAIN_BY_MODE = {
    "baseline": 1.0,
    "differential": 1.0,
    "shielded": 1.0,
    "adaptive": 1.45,
    "differential_shielded": 1.0,
}


# Differential sensing uses a second nearby electrode as a reference channel.
DIFFERENTIAL_ALPHA = 0.95
DIFFERENTIAL_REFERENCE_EXTRA_DISTANCE_MM = 4.0
DIFFERENTIAL_REFERENCE_OFFSET_MM = 2.0


# Interference settings. The interference is intentionally weak compared with
# the coupled sensor signal but still visible in spectral features.
ADD_INTERFERENCE = True
INTERFERENCE_FREQUENCIES_HZ = [60.0, 120.0]
INTERFERENCE_RELATIVE_RMS_RANGE = (0.03, 0.10)
INTERFERENCE_SCALE_BY_MODE = {
    "baseline": 1.0,
    "differential": 1.0,
    "shielded": 0.75,
    "adaptive": 0.9,
    "differential_shielded": 0.7,
}


# Feature columns used by the machine-learning scripts.
DSP_FEATURE_COLUMNS = [
    "raw_rms",
    "filtered_rms",
    "moving_average_rms",
    "peak_value",
    "peak_to_peak",
    "mean_value",
    "standard_deviation",
    "fft_60hz_magnitude",
    "fft_120hz_magnitude",
    "fft_180hz_magnitude",
    "estimated_snr_like_ratio",
]

# Backward-compatible name used by the training script.
FEATURE_COLUMNS = DSP_FEATURE_COLUMNS

BASELINE_DSP_FEATURE_COLUMNS = [f"baseline_{name}" for name in DSP_FEATURE_COLUMNS]
DIFFERENTIAL_DSP_FEATURE_COLUMNS = [
    f"differential_{name}" for name in DSP_FEATURE_COLUMNS
]

PHYSICS_FEATURE_COLUMNS = [
    "estimated_coupling_factor",
    "physics_estimate_vrms",
    "filtered_physics_estimate_vrms",
    "distance_mm",
    "offset_mm",
]

# Rich ML feature set used by the nonlinear models. It includes the final
# mode-specific waveform features, supporting baseline/differential features,
# and the simple physics-guided coupling estimate.
ML_FEATURE_COLUMNS = (
    DSP_FEATURE_COLUMNS
    + BASELINE_DSP_FEATURE_COLUMNS
    + DIFFERENTIAL_DSP_FEATURE_COLUMNS
    + PHYSICS_FEATURE_COLUMNS
)
