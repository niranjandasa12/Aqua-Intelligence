import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import json
import gc
import time
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path.cwd()

SPLITS = ROOT / "datasets/processed/ml_splits"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
GRAPHS = OUTPUTS / "graphs"
PREDICTIONS = OUTPUTS / "predictions"

for folder in [MODELS, OUTPUTS, GRAPHS, PREDICTIONS]:
    folder.mkdir(parents=True, exist_ok=True)

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)

tf.keras.utils.set_random_seed(42)

with open(SPLITS / "feature_columns.json") as f:
    original_features = json.load(f)

features = original_features + [
    "reference_forecast",
    "seasonal_available",
    "seasonal_difference"
]

results = []

def evaluate(actual, prediction):

    return {
        "MAE": float(
            mean_absolute_error(actual, prediction)
        ),
        "RMSE": float(np.sqrt(
            mean_squared_error(actual, prediction)
        )),
        "R2": float(
            r2_score(actual, prediction)
        )
    }

def prepare(df, horizon):

    current = df["groundwater_anomaly_cm"]
    seasonal = df["seasonal_baseline"]

    df["seasonal_available"] = (
        seasonal.notna().astype("int8")
    )

    df["seasonal_difference"] = (
        seasonal - current
    )

    if horizon == 1:
        df["reference_forecast"] = current
    else:
        df["reference_forecast"] = (
            seasonal.fillna(current)
        )

    df["residual_target"] = (
        df["target"] - df["reference_forecast"]
    )

    return df

def build_model(input_dim):

    regularizer = tf.keras.regularizers.l2(0.0001)

    model = tf.keras.Sequential([

        tf.keras.layers.Input(
            shape=(input_dim,)
        ),

        tf.keras.layers.Dense(
            128,
            activation="relu",
            kernel_regularizer=regularizer
        ),

        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(
            64,
            activation="relu",
            kernel_regularizer=regularizer
        ),

        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(
            32,
            activation="relu"
        ),

        tf.keras.layers.Dense(1)
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="mse",
        metrics=["mae"]
    )

    return model

print("=" * 60)
print("HYBRID ANN GROUNDWATER FORECASTING")
print("=" * 60)

for horizon in [1, 3, 6, 12]:

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)

    print("\n" + "=" * 60)
    print("FORECAST HORIZON:", horizon, "MONTHS")
    print("=" * 60)

    train = prepare(
        pd.read_parquet(
            SPLITS / f"train_{horizon}m.parquet"
        ),
        horizon
    )

    val = prepare(
        pd.read_parquet(
            SPLITS / f"validation_{horizon}m.parquet"
        ),
        horizon
    )

    print("Training records:", len(train))
    print("Validation records:", len(val))
    print("Original input features:", len(features))

    # Fit preprocessing using training data only.

    preprocessor = Pipeline([

        ("imputer", SimpleImputer(
            strategy="median",
            add_indicator=True
        )),

        ("scaler", StandardScaler())
    ])

    X_train = preprocessor.fit_transform(
        train[features]
    ).astype("float32")

    X_val = preprocessor.transform(
        val[features]
    ).astype("float32")

    # Standardize residual targets.

    target_scaler = StandardScaler()

    y_train = target_scaler.fit_transform(
        train[["residual_target"]]
    ).astype("float32")

    y_val = target_scaler.transform(
        val[["residual_target"]]
    ).astype("float32")

    assert np.isfinite(X_train).all()
    assert np.isfinite(X_val).all()
    assert np.isfinite(y_train).all()
    assert np.isfinite(y_val).all()

    print("Processed input shape:", X_train.shape)
    print("Validation input shape:", X_val.shape)

    model = build_model(X_train.shape[1])

    model.summary()

    callbacks = [

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=0.00001
        ),

        tf.keras.callbacks.TerminateOnNaN()
    ]

    start = time.time()

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=256,
        callbacks=callbacks,
        shuffle=True,
        verbose=2
    )

    elapsed = time.time() - start

    # Predict residuals in original centimetre units.

    scaled_residual = model.predict(
        X_val,
        batch_size=512,
        verbose=0
    )

    residual = target_scaler.inverse_transform(
        scaled_residual
    ).ravel()

    assert np.isfinite(residual).all()

    reference = val[
        "reference_forecast"
    ].to_numpy()

    actual = val["target"].to_numpy()

    # Select correction strength using validation only.

    candidates = []

    for alpha in [0, 0.25, 0.5, 0.75, 1.0]:

        prediction = reference + alpha * residual

        metrics = evaluate(actual, prediction)

        candidates.append((
            metrics["RMSE"], alpha
        ))

    _, alpha = min(candidates)

    prediction = reference + alpha * residual

    # Save trained ANN.

    model_path = MODELS / (
        f"hybridann_{horizon}m.keras"
    )

    model.save(model_path)

    # Save preprocessing and inference configuration.

    joblib.dump({

        "preprocessor": preprocessor,
        "target_scaler": target_scaler,
        "features": features,
        "alpha": alpha,
        "horizon": horizon

    }, MODELS / (
        f"hybridann_{horizon}m_preprocessor.joblib"
    ), compress=3)

    # Save validation predictions.

    frame = val[[
        "grid_id",
        "date",
        "target_date",
        "lat",
        "lon",
        "target",
        "groundwater_anomaly_cm",
        "seasonal_baseline",
        "reference_forecast"
    ]].copy()

    frame["predicted_residual"] = residual
    frame["prediction"] = prediction

    frame["error"] = (
        frame["prediction"] - frame["target"]
    )

    frame.to_parquet(
        PREDICTIONS / (
            f"hybridann_{horizon}m_validation.parquet"
        ),
        index=False
    )

    for subset_name, subset in [

        ("all", frame),

        ("common", frame.dropna(
            subset=["seasonal_baseline"]
        ))
    ]:

        if len(subset) < 2:
            continue

        metrics = evaluate(
            subset["target"],
            subset["prediction"]
        )

        persistence_rmse = evaluate(
            subset["target"],
            subset["groundwater_anomaly_cm"]
        )["RMSE"]

        baseline_rmse = persistence_rmse

        if subset_name == "common":

            seasonal_rmse = evaluate(
                subset["target"],
                subset["seasonal_baseline"]
            )["RMSE"]

            baseline_rmse = min(
                persistence_rmse,
                seasonal_rmse
            )

        skill = 1 - (
            metrics["RMSE"] / baseline_rmse
        )

        results.append({

            "model": "HybridANN",
            "horizon": horizon,
            "split": "validation",
            "evaluation_subset": subset_name,
            "records": len(subset),
            "alpha": alpha,
            **metrics,
            "baseline_RMSE": baseline_rmse,
            "RMSE_skill": skill,
            "epochs_trained": len(
                history.history["loss"]
            ),
            "training_seconds": elapsed
        })

        print("\nVALIDATION SUBSET:", subset_name)

        print("Correction strength:", alpha)
        print("MAE:", round(metrics["MAE"], 6))
        print("RMSE:", round(metrics["RMSE"], 6))
        print("R2:", round(metrics["R2"], 6))
        print("RMSE skill:", round(skill, 6))

    # Save epoch history.

    history_df = pd.DataFrame(history.history)

    history_df.index += 1
    history_df.index.name = "epoch"

    history_df.to_csv(
        OUTPUTS / f"ann_history_{horizon}m.csv"
    )

    # Generate training curves.

    plt.figure(figsize=(10, 6))

    plt.plot(
        history_df.index,
        history_df["loss"],
        label="Training loss"
    )

    plt.plot(
        history_df.index,
        history_df["val_loss"],
        label="Validation loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss (scaled residual objective)")
    plt.title(
        f"Hybrid ANN Training - {horizon} Month Forecast"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        GRAPHS / f"ann_training_{horizon}m.png",
        dpi=200
    )

    plt.close()

    pd.DataFrame(results).to_csv(
        OUTPUTS / "ann_model_results.csv",
        index=False
    )

    print("\nEpochs trained:", len(history_df))
    print("Training time:", round(elapsed, 2), "seconds")
    print("Saved model:", model_path)

    del model, history, history_df
    del train, val, frame
    del X_train, X_val, y_train, y_val
    del preprocessor, target_scaler

    tf.keras.backend.clear_session()
    gc.collect()

report = pd.DataFrame(results)

print("\n" + "=" * 60)
print("ANN TRAINING COMPLETED")
print("=" * 60)

print(report.loc[
    report["evaluation_subset"] == "common",
    [
        "model",
        "horizon",
        "alpha",
        "MAE",
        "RMSE",
        "R2",
        "RMSE_skill",
        "epochs_trained"
    ]
].round(4).to_string(index=False))

print("\nSaved: outputs/ann_model_results.csv")

print("\nSTATUS: ALL 4 HYBRID ANN MODELS TRAINED")
