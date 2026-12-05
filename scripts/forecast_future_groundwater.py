import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

ROOT = Path("datasets/processed")
MODELS = Path("models")
OUT = Path("outputs/forecasts")

OUT.mkdir(parents=True, exist_ok=True)

ORIGIN = pd.Timestamp("2026-03-01")
HORIZONS = [1, 3, 6, 12]

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)

print("=" * 75)
print("GROUNDWATER STORAGE FORECASTING")
print("=" * 75)

features = pd.read_parquet(
    ROOT / "groundwater_features.parquet"
)

features["date"] = pd.to_datetime(
    features["date"]
)

latest = features[
    features["date"].eq(ORIGIN)
].copy()

latest = latest.sort_values(
    "grid_id"
).reset_index(drop=True)

assert len(latest) == 1108
assert latest["grid_id"].is_unique
assert latest["groundwater_anomaly_cm"].notna().all()

print("Forecast origin:", ORIGIN.date())
print("Forecast grid cells:", len(latest))

# Load historical sequence data.

sequence_dir = ROOT / "sequences"

cube = np.load(
    sequence_dir / "sequence_cube.npy",
    mmap_mode="r"
)

grid_ids = np.load(
    sequence_dir / "grid_ids.npy"
)

with open(
    sequence_dir / "sequence_metadata.json"
) as f:
    metadata = json.load(f)

dates = pd.DatetimeIndex(
    pd.to_datetime(metadata["dates"])
)

time_index = dates.get_loc(ORIGIN)

grid_lookup = {
    int(grid_id): index
    for index, grid_id in enumerate(grid_ids)
}

grid_indices = latest["grid_id"].map(
    grid_lookup
).to_numpy(dtype=int)

with open(
    "outputs/uncertainty/interval_calibration.json"
) as f:
    calibration = json.load(f)

all_forecasts = []
summary = []


def predict_tree(prefix, horizon, frame):

    config = joblib.load(
        MODELS / f"{prefix}_{horizon}m.joblib"
    )

    residual = config["model"].predict(
        frame[config["features"]]
    )

    return (
        frame["reference_forecast"].to_numpy()
        + config["alpha"] * residual
    )


def predict_ann(horizon, frame):

    prefix = f"hybridann_{horizon}m"

    config = joblib.load(
        MODELS / f"{prefix}_preprocessor.joblib"
    )

    model = tf.keras.models.load_model(
        MODELS / f"{prefix}.keras",
        compile=False
    )

    X = config["preprocessor"].transform(
        frame[config["features"]]
    ).astype("float32")

    residual = model.predict(
        X,
        batch_size=256,
        verbose=0
    )

    residual = config[
        "target_scaler"
    ].inverse_transform(
        residual.reshape(-1, 1)
    ).ravel()

    prediction = (
        frame["reference_forecast"].to_numpy()
        + config["alpha"] * residual
    )

    tf.keras.backend.clear_session()

    return prediction


def predict_recurrent(prefix, horizon, frame):

    name = f"{prefix}_{horizon}m"

    config = joblib.load(
        MODELS / f"{name}_preprocessor.joblib"
    )

    model = tf.keras.models.load_model(
        MODELS / f"{name}.keras",
        compile=False
    )

    lookback = config["lookback"]

    offsets = np.arange(
        -lookback + 1, 1
    )

    sequence = np.asarray(
        cube[
            grid_indices[:, None],
            time_index + offsets[None, :],
            :
        ],
        dtype="float32"
    )

    sequence = np.where(
        np.isnan(sequence),
        np.asarray(config["sequence_median"]),
        sequence
    )

    sequence = (
        sequence - np.asarray(
            config["sequence_mean"]
        )
    ) / np.asarray(
        config["sequence_std"]
    )

    sequence = sequence.astype("float32")

    tabular = config[
        "tabular_preprocessor"
    ].transform(
        frame[config["features"]]
    ).astype("float32")

    residual = model.predict(
        [sequence, tabular],
        batch_size=256,
        verbose=0
    )

    residual = config[
        "target_scaler"
    ].inverse_transform(
        residual.reshape(-1, 1)
    ).ravel()

    prediction = (
        frame["reference_forecast"].to_numpy()
        + config["alpha"] * residual
    )

    tf.keras.backend.clear_session()

    return prediction


for horizon in HORIZONS:

    print("\n" + "=" * 75)
    print("FORECAST HORIZON:", horizon, "MONTHS")

    frame = latest.copy()

    target_date = ORIGIN + pd.DateOffset(
        months=horizon
    )

    seasonal_date = ORIGIN - pd.DateOffset(
        months=12 - horizon
    )

    seasonal = features[
        features["date"].eq(seasonal_date)
    ].set_index(
        "grid_id"
    )["groundwater_anomaly_cm"]

    frame["seasonal_baseline"] = (
        frame["grid_id"].map(seasonal)
    )

    current = frame["groundwater_anomaly_cm"]

    frame["seasonal_available"] = (
        frame["seasonal_baseline"]
        .notna()
        .astype("int8")
    )

    frame["seasonal_difference"] = (
        frame["seasonal_baseline"] - current
    )

    if horizon == 1:

        frame["reference_forecast"] = current

    else:

        frame["reference_forecast"] = (
            frame["seasonal_baseline"]
            .fillna(current)
        )

    with open(
        MODELS / f"ensemble_{horizon}m.json"
    ) as f:
        ensemble = json.load(f)

    names = ensemble["models"]

    weights = np.asarray(
        ensemble["weights"],
        dtype=float
    )

    assert len(names) == len(weights)
    assert np.isclose(weights.sum(), 1)
    assert (weights >= -1e-10).all()

    result = frame[
        [
            "grid_id",
            "lat",
            "lon",
            "groundwater_anomaly_cm",
            "seasonal_baseline",
            "reference_forecast"
        ]
    ].copy()

    result["forecast_origin"] = ORIGIN
    result["target_date"] = target_date
    result["horizon_months"] = horizon

    predictions = []

    for name, weight in zip(names, weights):

        print(
            f"Running {name}: "
            f"weight={weight:.6f}"
        )

        if name in [
            "hybridrandomforest",
            "hybridxgboost"
        ]:

            prediction = predict_tree(
                name, horizon, frame
            )

        elif name == "hybridann":

            prediction = predict_ann(
                horizon, frame
            )

        elif name in [
            "hybridlstm",
            "hybridgru"
        ]:

            prediction = predict_recurrent(
                name, horizon, frame
            )

        else:
            raise ValueError(
                f"Unknown model: {name}"
            )

        prediction = np.asarray(
            prediction
        ).ravel()

        assert len(prediction) == len(frame)
        assert np.isfinite(prediction).all()

        result[name] = prediction
        predictions.append(prediction)

    matrix = np.column_stack(predictions)

    result["predicted_gwsa_cm"] = (
        matrix @ weights
    )

    result["predicted_change_cm"] = (
        result["predicted_gwsa_cm"]
        - result["groundwater_anomaly_cm"]
    )

    # Apply existing uncertainty calibration.

    for level in [80, 90, 95]:

        half_width = float(
            calibration[str(horizon)]
            [str(level)]["half_width_cm"]
        )

        result[f"lower_{level}"] = (
            result["predicted_gwsa_cm"]
            - half_width
        )

        result[f"upper_{level}"] = (
            result["predicted_gwsa_cm"]
            + half_width
        )

    result.to_parquet(
        OUT / f"groundwater_forecast_{horizon}m.parquet",
        index=False
    )

    result.to_csv(
        OUT / f"groundwater_forecast_{horizon}m.csv",
        index=False
    )

    area_weights = np.cos(
        np.deg2rad(result["lat"])
    )

    regional_prediction = np.average(
        result["predicted_gwsa_cm"],
        weights=area_weights
    )

    regional_current = np.average(
        result["groundwater_anomaly_cm"],
        weights=area_weights
    )

    regional_change = (
        regional_prediction - regional_current
    )

    summary.append({
        "horizon_months": horizon,
        "forecast_origin": ORIGIN.date(),
        "target_date": target_date.date(),
        "grid_cells": len(result),
        "mean_current_gwsa_cm": regional_current,
        "mean_predicted_gwsa_cm": regional_prediction,
        "mean_predicted_change_cm": regional_change,
        "minimum_prediction_cm":
            result["predicted_gwsa_cm"].min(),
        "maximum_prediction_cm":
            result["predicted_gwsa_cm"].max(),
        "declining_grid_cells":
            (result["predicted_change_cm"] < 0).sum(),
        "increasing_grid_cells":
            (result["predicted_change_cm"] > 0).sum(),
        "unchanged_grid_cells":
            (result["predicted_change_cm"] == 0).sum()
    })

    all_forecasts.append(result)

    print("\nFORECAST RESULTS")
    print("Target date:", target_date.date())
    print("Grid cells:", len(result))
    print("Current area-weighted GWSA:",
          round(regional_current, 4), "cm")
    print("Predicted area-weighted GWSA:",
          round(regional_prediction, 4), "cm")
    print("Predicted change:",
          round(regional_change, 4), "cm")

    print("STATUS: FORECAST COMPLETED")


combined = pd.concat(
    all_forecasts,
    ignore_index=True
)

assert len(combined) == 4432

assert not combined.duplicated(
    ["grid_id", "horizon_months"]
).any()

combined.to_parquet(
    OUT / "all_groundwater_forecasts.parquet",
    index=False
)

combined.to_csv(
    OUT / "all_groundwater_forecasts.csv",
    index=False
)

report = pd.DataFrame(summary)

report.to_csv(
    OUT / "future_forecast_summary.csv",
    index=False
)

print("\n" + "=" * 75)
print("FINAL GROUNDWATER FORECAST SUMMARY")

print(
    report.round(4).to_string(index=False)
)

print("\nTotal forecasts:", len(combined))
print("Output directory:", OUT.resolve())

print("\nALL GROUNDWATER FORECASTS COMPLETED")
