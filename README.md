# NCVM PIT: Simulation-Based DSP and ML Calibration

This project is a beginner-friendly Python research prototype for:

**Simulation-Based DSP and Machine-Learning Calibration for Non-Contact AC Voltage Measurement Using Electric Field Coupling**

It simulates non-contact voltage measurement (NCVM), where an energized AC conductor creates an electric field and a nearby capacitive sensor receives a much weaker induced signal. The project then extracts DSP features from the simulated sensor waveform and trains machine-learning regression models to estimate the true RMS voltage.

The simulation also includes virtual versions of several literature-inspired NCVM approaches:

- `baseline`: single-electrode capacitive sensing
- `differential`: two-electrode differential sensing with common-mode subtraction
- `shielded`: reduced edge-effect distortion and coupling variation
- `adaptive`: simplified adaptive capacitive compensation with higher effective gain
- `differential_shielded`: differential sensing combined with reduced edge effects

This is a simulation study, not a hardware project.

## Project Structure

```text
ncvm_pit/
    README.md
    requirements.txt
    src/
        config.py
        simulate_dataset.py
        feature_extraction.py
        train_models.py
        plot_results.py
        validate_simulation.py
        create_comparison_tables.py
        comparison_*.py
        validation_*.py
        plotting_setup.py
        utils.py
    data/
        raw/
        processed/
    figures/
    results/
```

## Installation

From the `ncvm_pit` folder, install the required packages:

```bash
pip install -r requirements.txt
```

The project uses:

- `numpy`
- `scipy`
- `pandas`
- `matplotlib`
- `scikit-learn`
- `joblib`

## How to Run

Run the scripts in this order:

```bash
python src/simulate_dataset.py
python src/feature_extraction.py
python src/train_models.py
python src/plot_results.py
python src/validate_simulation.py
```

If your terminal does not recognize `python`, use `python3` with the same commands.

Each script creates missing folders automatically.

The command scripts are intentionally kept small where possible. Larger tasks
such as validation and comparison-table generation are split into helper modules
like `validation_*.py` and `comparison_*.py` so the project is easier to read
and maintain.

## Large Generated Artifacts

Two generated binary files are intentionally not tracked in Git because they are
large enough to hit GitHub repository limits:

- `data/raw/waveforms.npz`
- `results/model_random_forest_dsp_ml.joblib`

They can be recreated by running the pipeline commands above. If the project
later needs to share fixed binary snapshots through GitHub, use Git LFS for
those files instead of regular Git tracking.

## Manual Guide and Interpretation

For a beginner-friendly explanation of how data is generated, how to run the project, how to manually inspect the outputs, and how to interpret validation/model results, see [MANUAL_GUIDE.md](MANUAL_GUIDE.md).

## Comparison Tables

After running the full pipeline, generate consolidated paper-ready comparison tables with:

```bash
python3 src/create_comparison_tables.py
```

This creates:

- `results/comparison_tables.xlsx`
- `results/comparison_tables.md`

These files are intended to help compare sensing modes, DSP features, validation results, and ML model performance for the final IEEE paper.

## What the Scripts Do

`src/simulate_dataset.py`

Generates the simulated NCVM dataset. The true conductor voltage is:

```text
V_line(t) = sqrt(2) * V_rms * sin(2*pi*f*t + phase)
```

The simulated sensor signal is:

```text
x(t) = k(d, a) * V_line(t) + interference(t) + noise(t)
```

The coupling factor is:

```text
k(d, a) = k0 * d0 / sqrt((d + d0)^2 + a^2)
```

This makes the sensor waveform weaker as distance increases and as lateral offset moves the sensor away from the conductor centerline.

For differential modes, the simulator creates two virtual channels:

```text
x1(t) = useful_signal_1 + common_interference + noise_1
x2(t) = useful_signal_2 + common_interference + noise_2
x_diff(t) = x1(t) - alpha*x2(t)
```

This models common-mode interference reduction. Shielded modes reduce random edge-effect distortion in the coupling factor. The adaptive mode applies a simplified effective gain increase and reduced coupling variation.

`src/feature_extraction.py`

Loads the raw waveforms and extracts DSP features:

- raw RMS
- filtered RMS from a 50 Hz to 70 Hz Butterworth bandpass filter
- moving-average RMS
- peak value
- peak-to-peak value
- mean
- standard deviation
- FFT magnitudes at 60 Hz, 120 Hz, and 180 Hz
- an estimated SNR-like spectral ratio

The feature table includes mode-specific primary features plus separate `baseline_...` and `differential_...` feature columns. It also includes:

```text
V_est_physics = sensor_rms / estimated_coupling_factor
```

`src/train_models.py`

Trains regression models to estimate `true_vrms`:

- baseline Linear Regression using only `raw_rms`
- physics-guided RMS inversion
- DSP Linear Regression using all DSP features
- Random Forest DSP ML
- Support Vector DSP ML

The script evaluates each model using MAE, RMSE, MAPE, and R2 score. It saves both overall performance and performance grouped by `sensing_mode`.

`src/plot_results.py`

Creates plots for the simulation, DSP analysis, and ML results.

`src/validate_simulation.py`

Checks whether the generated synthetic dataset is physically and computationally reasonable. It validates dataset counts, missing values, sensing-mode balance, voltage/distance/offset/SNR trends, sensing-mode behavior, possible data leakage, and available model prediction files.

## Output Files

Raw dataset:

- `data/raw/waveforms.npz`: compressed NumPy file containing the time vector, baseline waveforms, and differential waveforms
- `data/raw/metadata.csv`: sample metadata including `sensing_mode`, true RMS voltage, distance, offset, SNR, phase, coupling factor, estimated coupling factor, edge distortion, adaptive gain, and differential alpha

Processed data:

- `data/processed/features.csv`: extracted DSP feature table with the target column `true_vrms`, physics inversion estimates, and baseline/differential DSP features

Model results:

- `results/model_performance.csv`: overall MAE, RMSE, MAPE, and R2 for each model
- `results/model_performance_by_sensing_mode.csv`: MAE, RMSE, MAPE, and R2 for each model grouped by sensing mode
- `results/predictions_<model_name>.csv`: actual and predicted voltage values for each model
- `results/model_<model_name>.joblib`: saved trained model files
- `results/best_model.joblib`: best ML model selected by lowest overall RMSE
- `results/best_model_name.txt`: name of the best ML model
- `results/validation_summary.csv`: PASS/WARNING/FAIL table for validation checks
- `results/validation_report.txt`: readable validation report with trend metrics and feature-column leakage checks

Figures:

- `figures/example_waveforms.png`: true AC voltage and simulated sensor waveform
- `figures/example_fft.png`: FFT spectrum showing the 60 Hz component
- `figures/actual_vs_predicted_best_model.png`: actual vs predicted plot for the best model
- `figures/model_error_comparison.png`: model RMSE comparison
- `figures/model_performance_by_sensing_mode.png`: RMSE comparison grouped by sensing mode
- `figures/error_vs_distance.png`: error versus sensor distance grouped by sensing mode
- `figures/error_vs_offset.png`: error versus lateral offset grouped by sensing mode
- `figures/error_vs_snr.png`: error versus noise level grouped by sensing mode
- `figures/validation_voltage_vs_sensor_rms.png`: validation plot for voltage monotonicity
- `figures/validation_distance_vs_sensor_rms.png`: validation plot for distance attenuation
- `figures/validation_offset_vs_sensor_rms.png`: validation plot for offset attenuation
- `figures/validation_snr_vs_error.png`: validation plot for prediction error versus SNR
- `figures/validation_sensing_mode_boxplot.png`: validation boxplot comparing sensing modes

## Research Interpretation

The simulated sensor waveform is intentionally much smaller than the true conductor voltage because the measurement is based on weak capacitive electric-field coupling. Increasing sensor distance and lateral offset reduces the coupling factor, which makes the voltage estimation problem harder. Lower SNR adds more random uncertainty to the waveform.

The DSP features summarize the waveform in both the time domain and frequency domain. RMS and peak features describe signal amplitude, while FFT features measure the power-line frequency component and possible harmonic or interference content.

The mathematical inversion baseline estimates voltage directly from the measured RMS value and the estimated coupling factor. This is useful as a physics-guided comparison, but it is sensitive to noise, interference, and coupling distortion.

The machine-learning models act as calibration functions. Instead of directly assuming that sensor RMS is equal to line voltage, the models learn a relationship between DSP features, coupling estimates, and the true RMS voltage. The results can be discussed by sensing mode to explain how differential sensing, shielding, and adaptive compensation reduce different sources of error.

## How this supports the research paper

- The simulation represents non-contact capacitive electric-field coupling.
- The DSP features represent time-domain and frequency-domain signal processing.
- The ML models perform adaptive calibration for voltage estimation.
- The mode comparison connects the simulation to literature-inspired NCVM solutions such as differential electrodes, shielding, and adaptive capacitive compensation.
- The results can be used in the Results and Discussion section of an IEEE-style paper.

## Expected Dataset Size

The default settings generate 3375 samples per sensing mode:

```text
9 voltage levels * 5 distances * 5 offsets * 3 SNR levels * 5 repeats = 3375 samples per mode
3375 samples per mode * 5 sensing modes = 16875 total samples
```

Each sample is a 1-second waveform sampled at 2000 Hz.
