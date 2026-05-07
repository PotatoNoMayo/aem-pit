# Manual Guide for the NCVM DSP + ML Simulation

## 1. What this project is doing

This project is a simulation-based study of non-contact AC voltage measurement. It does not measure real hardware voltage. Instead, it generates synthetic sensor signals using a simplified electric-field and capacitive-coupling model.

The main idea is:

```text
true AC voltage
-> simulated non-contact sensor signal
-> DSP feature extraction
-> machine-learning voltage estimation
-> validation and result plots
```

In a real non-contact voltage measurement system, an energized conductor creates an electric field. A nearby sensor receives a much weaker signal through capacitive coupling. In this project, that process is simulated in Python.

The simulation is inspired by literature-review solutions such as:

- baseline capacitive sensing
- differential electrode sensing for common-mode interference reduction
- shielded or equipotential sensing for edge-effect reduction
- adaptive capacitive compensation for improved sensitivity and stability
- physics-guided voltage estimation
- DSP/ML-based signal processing compensation

The goal is not to claim that this is a perfect hardware model. The goal is to create a controlled virtual experiment where DSP and machine learning can be tested under known conditions.

## 2. What "data collection" means in this project

Because this is a simulation-based study, "data collection" means generating synthetic waveform samples using:

```bash
python3 src/simulate_dataset.py
```

Each generated sample represents one simulated 1-second non-contact sensor reading under a specific condition.

Each sample has metadata such as:

- true RMS voltage
- sensor distance
- lateral offset
- noise SNR level
- sensing mode
- coupling factor
- repeat number

This is equivalent to a virtual experiment. Instead of physically moving a sensor and changing a voltage source in the laboratory, the script changes voltage, distance, offset, noise, and sensing mode in software. It then records the simulated sensor waveform for each condition.

## 3. What each script does

`src/simulate_dataset.py`

- Generates the true AC voltage waveform.
- Applies the distance/offset-dependent coupling model.
- Adds edge distortion, interference, and noise.
- Creates different sensing modes.
- Saves raw waveform data and metadata.

`src/feature_extraction.py`

- Loads the raw simulated sensor signals.
- Applies DSP processing.
- Computes RMS, filtered RMS, FFT magnitudes, peak-to-peak value, standard deviation, and SNR-like features.
- Saves the feature table to `data/processed/features.csv`.

`src/train_models.py`

- Loads the feature table.
- Trains regression models to estimate true RMS voltage.
- Compares baseline and ML models.
- Saves model performance and predictions.

`src/plot_results.py`

- Creates plots for the paper.
- Includes waveform examples, FFT examples, prediction plots, and error plots.

`src/validate_simulation.py`

- Checks whether the synthetic data behaves logically.
- Verifies that voltage increases sensor RMS, distance weakens the signal, offset affects coupling, noise affects signal quality, and sensing modes behave as expected.
- Saves validation reports and plots.

## 4. Correct execution order

Run the scripts in this exact order:

```bash
python3 src/simulate_dataset.py
python3 src/feature_extraction.py
python3 src/train_models.py
python3 src/plot_results.py
python3 src/validate_simulation.py
```

If the dataset is regenerated, rerun the later scripts too. The features, models, plots, and validation results all depend on the newest generated dataset.

For example, if you rerun:

```bash
python3 src/simulate_dataset.py
```

then you should also rerun:

```bash
python3 src/feature_extraction.py
python3 src/train_models.py
python3 src/plot_results.py
python3 src/validate_simulation.py
```

## 5. How to manually inspect the generated data

The most useful files to inspect are:

- `data/processed/features.csv`
- `results/model_performance.csv`
- `results/model_performance_by_sensing_mode.csv`
- `results/validation_report.txt`
- `results/validation_summary.csv`

To view the first few rows of the feature table, run:

```bash
python3 -c "import pandas as pd; df=pd.read_csv('data/processed/features.csv'); print(df.head()); print(df.shape); print(df.columns)"
```

To check how many samples exist for each sensing mode, run:

```bash
python3 -c "import pandas as pd; df=pd.read_csv('data/processed/features.csv'); print(df.groupby('sensing_mode').size())"
```

To view the model performance table, run:

```bash
python3 -c "import pandas as pd; df=pd.read_csv('results/model_performance.csv'); print(df)"
```

To view validation results in the terminal, run:

```bash
cat results/validation_report.txt
```

You can also open the CSV and TXT files directly in VS Code.

## 6. Manual sanity checks

A correct simulation should show the following behaviors.

A. Voltage check:

When `true_vrms` increases, sensor RMS should generally increase. A higher conductor voltage should create a stronger simulated sensor signal.

B. Distance check:

When `distance_mm` increases, sensor RMS should generally decrease. A farther sensor should receive weaker capacitive coupling.

C. Offset check:

When absolute offset increases, sensor RMS should generally become weaker or less stable. This represents the sensor moving away from the best alignment with the conductor.

D. Noise check:

Lower SNR, such as 20 dB, should generally produce worse signal quality than 40 dB. The waveform and spectral features should become less clean when noise is stronger.

E. Differential mode check:

Differential sensing should reduce common-mode interference compared with baseline sensing. It may not always reduce every type of error, but it should help with shared interference components.

F. Shielded mode check:

Shielded modes should reduce coupling variation or edge-effect distortion compared with baseline. This means the simulated signal should be more stable under the same voltage and geometry conditions.

G. Adaptive mode check:

Adaptive mode should improve gain or coupling stability, but it should not use the true voltage label directly. It is a simplified compensation scenario, not a shortcut to the answer.

H. Machine learning check:

ML models should perform better than a simple raw RMS baseline. If performance is unrealistically perfect, check for data leakage.

## 7. What the validation results mean

The validation script marks each check as `PASS`, `WARNING`, or `FAIL`.

`PASS` means the behavior matches the expected physical or computational trend.

`WARNING` means the behavior is not perfect or not strictly monotonic. This may still be acceptable because the simulation includes noise, offset variation, distance variation, and multiple sensing modes.

`FAIL` means the behavior contradicts the expected model and should be investigated.

Warnings are acceptable if they are explainable, but failures should not be ignored.

For example, if the validation report shows:

```text
PASS: 56
WARNING: 5
FAIL: 0
```

then the simulation is usable, but the warnings should be discussed honestly in the paper. Do not hide them. Use them to explain the limitations of the simulation.

## 8. How to interpret the model results

The model results use common regression metrics.

`MAE` means mean absolute error. It is the average voltage error in volts.

`RMSE` means root mean squared error. It penalizes larger voltage errors more strongly than MAE.

`MAPE` means mean absolute percentage error. This is often easier to discuss in a paper because it expresses error as a percentage.

`R2` means coefficient of determination. It describes how well the model explains the variation in the true RMS voltage.

The best model is not automatically "true." It only means it performed best on the synthetic dataset under the assumptions used by this project.

For example, a result like:

```text
RMSE about 17.90 V
MAPE about 8.34%
R2 about 0.923
```

means the model is learning useful voltage-estimation patterns. However, the error is still significant and should be discussed as a limitation.

## 9. How to use the results in the research paper

In the methodology section, include:

- synthetic dataset generation
- sensing modes
- coupling model
- DSP feature extraction
- ML regression training
- validation method

In the results section, include:

- validation plots
- model performance table
- performance by sensing mode
- error vs distance
- error vs offset
- error vs SNR
- actual vs predicted plot

In the discussion section, explain:

- why DSP + ML improves voltage estimation
- why differential, shielded, and adaptive modes matter
- how the simulation relates to the literature review
- why the results are not directly comparable to hardware studies
- limitations of simulation-only data

## 10. Important limitations

This is not a physical prototype.

The synthetic data depends on the assumptions of the coupling model.

The results do not prove real-world hardware performance.

Literature results should be used for contextual comparison, not as direct ground truth.

Future work should validate the simulation using real sensor hardware or finite-element simulation.

## 11. What to do if something looks wrong

If the sample count is wrong, check the voltage, distance, offset, SNR, and sensing-mode lists in `src/config.py`.

If all models perform perfectly, check for data leakage. The model should not use `true_vrms` or hidden actual voltage labels as input features.

If distance has no effect, check the coupling factor formula in `src/simulate_dataset.py`.

If SNR has no effect, check the noise function in `src/utils.py` and how noise is added in `src/simulate_dataset.py`.

If differential mode is worse than baseline, check `DIFFERENTIAL_ALPHA` and the common-mode interference model.

If plots do not appear, check whether the `figures/` folder exists and rerun:

```bash
python3 src/plot_results.py
python3 src/validate_simulation.py
```

## 12. One-paragraph explanation for the paper

This study uses a physics-guided synthetic dataset to evaluate non-contact AC voltage estimation under controlled sensing conditions. A sinusoidal conductor voltage is generated and transformed into a simulated non-contact sensor signal using a distance- and offset-dependent capacitive coupling factor. Noise, interference, edge-effect distortion, and sensing-mode compensation are added to represent practical NCVM challenges identified in the literature. The generated waveforms are processed using DSP-based time-domain and frequency-domain features, including RMS, bandpass-filtered RMS, peak-to-peak value, and FFT magnitudes. Machine-learning regression models are then trained to estimate the true RMS voltage from the extracted features. Simulation validation is performed to verify that the synthetic dataset follows expected physical trends before model performance is analyzed.
