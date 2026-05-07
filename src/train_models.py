"""Train regression models for NCVM voltage estimation."""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from config import (
    BEST_MODEL_FILE,
    BEST_MODEL_NAME_FILE,
    FEATURE_COLUMNS,
    FEATURE_FILE,
    ML_FEATURE_COLUMNS,
    MODEL_PERFORMANCE_BY_MODE_FILE,
    MODEL_PERFORMANCE_FILE,
    RANDOM_SEED,
    RESULTS_DIR,
)
from utils import ensure_project_directories, safe_model_name


def mean_absolute_percentage_error_percent(y_true, y_pred):
    """Compute MAPE as a percentage."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)


def evaluate_predictions(y_true, y_pred):
    """Return the main regression metrics used in the research prototype."""
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAPE": mean_absolute_percentage_error_percent(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def make_models():
    """Create the regression and baseline estimators used in the experiment."""
    return {
        "Baseline Linear Regression Raw RMS": {
            "features": ["raw_rms"],
            "model": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("regressor", LinearRegression()),
                ]
            ),
        },
        "Physics-Guided RMS Inversion": {
            "prediction_column": "physics_estimate_vrms",
            "model": None,
        },
        "DSP Linear Regression": {
            "features": FEATURE_COLUMNS,
            "model": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("regressor", LinearRegression()),
                ]
            ),
        },
        "Random Forest DSP ML": {
            "features": ML_FEATURE_COLUMNS,
            "model": RandomForestRegressor(
                n_estimators=200,
                random_state=RANDOM_SEED,
                min_samples_leaf=2,
                n_jobs=-1,
            ),
        },
        "Support Vector DSP ML": {
            "features": ML_FEATURE_COLUMNS,
            "model": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("regressor", SVR(kernel="rbf", C=100.0, epsilon=1.0)),
                ]
            ),
        },
    }


def add_performance_rows(performance_rows, model_name, prediction_table):
    """Add overall and sensing-mode-specific metrics for one model."""
    overall_metrics = evaluate_predictions(
        prediction_table["true_vrms"], prediction_table["predicted_vrms"]
    )
    performance_rows.append(
        {"model": model_name, "sensing_mode": "all", **overall_metrics}
    )

    for sensing_mode, group in prediction_table.groupby("sensing_mode"):
        mode_metrics = evaluate_predictions(group["true_vrms"], group["predicted_vrms"])
        performance_rows.append(
            {"model": model_name, "sensing_mode": sensing_mode, **mode_metrics}
        )

    return overall_metrics


def build_prediction_table(features, test_indices, predictions):
    """Create a prediction table with voltage errors for saved CSV output."""
    prediction_table = features.loc[test_indices].copy()
    prediction_table["predicted_vrms"] = predictions
    prediction_table["error"] = (
        prediction_table["predicted_vrms"] - prediction_table["true_vrms"]
    )
    prediction_table["absolute_error"] = np.abs(prediction_table["error"])
    prediction_table["absolute_percentage_error"] = (
        prediction_table["absolute_error"] / prediction_table["true_vrms"] * 100.0
    )
    return prediction_table


def train_and_evaluate_models():
    """Train all models, save metrics, save predictions, and persist best ML model."""
    ensure_project_directories()
    features = pd.read_csv(FEATURE_FILE)

    stratify_labels = (
        features["sensing_mode"] + "_" + features["true_vrms"].astype(str)
    )
    train_indices, test_indices = train_test_split(
        features.index,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=stratify_labels,
    )

    y_train = features.loc[train_indices, "true_vrms"]

    performance_rows = []
    best_model_name = None
    best_model = None
    best_ml_rmse = np.inf

    for model_name, model_info in make_models().items():
        if model_info["model"] is None:
            predictions = features.loc[test_indices, model_info["prediction_column"]]
        else:
            selected_features = model_info["features"]
            model = model_info["model"]

            X_train = features.loc[train_indices, selected_features]
            X_test = features.loc[test_indices, selected_features]

            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

        prediction_table = build_prediction_table(features, test_indices, predictions)
        overall_metrics = add_performance_rows(
            performance_rows, model_name, prediction_table
        )

        prediction_file = RESULTS_DIR / f"predictions_{safe_model_name(model_name)}.csv"
        prediction_table.to_csv(prediction_file, index=False)

        if model_info["model"] is not None:
            model_file = RESULTS_DIR / f"model_{safe_model_name(model_name)}.joblib"
            joblib.dump(model_info["model"], model_file)

            if overall_metrics["RMSE"] < best_ml_rmse:
                best_ml_rmse = overall_metrics["RMSE"]
                best_model_name = model_name
                best_model = model_info["model"]

    performance = pd.DataFrame(performance_rows)
    overall_performance = performance[performance["sensing_mode"] == "all"].sort_values(
        "RMSE"
    )
    by_mode_performance = performance[performance["sensing_mode"] != "all"].sort_values(
        ["sensing_mode", "RMSE"]
    )

    overall_performance.to_csv(MODEL_PERFORMANCE_FILE, index=False)
    by_mode_performance.to_csv(MODEL_PERFORMANCE_BY_MODE_FILE, index=False)

    joblib.dump(best_model, BEST_MODEL_FILE)
    BEST_MODEL_NAME_FILE.write_text(best_model_name, encoding="utf-8")

    return overall_performance, by_mode_performance, best_model_name


def main():
    """Run model training from the command line."""
    performance, by_mode_performance, best_model_name = train_and_evaluate_models()
    print("Regression models trained and evaluated.")
    print(f"Best ML model by RMSE: {best_model_name}")
    print(f"Overall performance table saved to: {MODEL_PERFORMANCE_FILE}")
    print(f"Performance by sensing mode saved to: {MODEL_PERFORMANCE_BY_MODE_FILE}")
    print(f"Prediction tables and model files saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
