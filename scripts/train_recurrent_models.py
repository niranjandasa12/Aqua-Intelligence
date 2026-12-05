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
PROCESSED = ROOT / "datasets/processed"
SEQUENCES = PROCESSED / "sequences"
SPLITS = PROCESSED / "ml_splits"

MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
GRAPHS = OUTPUTS / "graphs"
PREDICTIONS = OUTPUTS / "predictions"

for folder in [MODELS, GRAPHS, PREDICTIONS]:
    folder.mkdir(parents=True, exist_ok=True)

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)

tf.keras.utils.set_random_seed(42)

with open(SEQUENCES / "sequence_metadata.json") as f:
    metadata = json.load(f)

with open(SPLITS / "feature_columns.json") as f:
    original_features = json.load(f)

LOOKBACK = metadata["lookback"]

sequence_features = metadata["features"]

features = original_features + [
    "reference_forecast",
    "seasonal_available",
    "seasonal_difference"
]

cube = np.load(
    SEQUENCES / "sequence_cube.npy"
).astype("float32")

dates = pd.DatetimeIndex(
    pd.to_datetime(metadata["dates"])
)

# Fit temporal preprocessing exclusively on
# historical training-period observations.

training_months = dates <= pd.Timestamp(
    "2018-12-31"
)

training_cube = cube[
    :, training_months, :
].reshape(-1, cube.shape[-1])

sequence_median = np.nanmedian(
    training_cube, axis=0
).astype("float32")

filled_training = np.where(
    np.isnan(training_cube),
    sequence_median,
    training_cube
)

sequence_mean = filled_training.mean(
    axis=0
).astype("float32")

sequence_std = filled_training.std(
    axis=0
).astype("float32")

sequence_std = np.where(
    sequence_std < 1e-6,
    1.0,
    sequence_std
)

normalized_cube = np.where(
    np.isnan(cube),
    sequence_median,
    cube
)

normalized_cube = (
    normalized_cube - sequence_mean
) / sequence_std

normalized_cube = normalized_cube.astype(
    "float32"
)

assert np.isfinite(normalized_cube).all()

del training_cube, filled_training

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

def extract_sequences(frame):

    grids = frame[
        "grid_index"
    ].to_numpy(dtype=np.int64)

    times = frame[
        "time_index"
    ].to_numpy(dtype=np.int64)

    offsets = np.arange(
        -LOOKBACK + 1, 1
    )

    indices = (
        times[:, None] + offsets[None, :]
    )

    assert indices.min() >= 0

    sequences = normalized_cube[
        grids[:, None],
        indices,
        :
    ]

    return sequences.astype(
        "float32", copy=False
    )

def build_model(
    architecture,
    sequence_shape,
    tabular_dim
):

    recurrent = (
        tf.keras.layers.LSTM
        if architecture == "LSTM"
        else tf.keras.layers.GRU
    )

    sequence_input = tf.keras.Input(
        shape=sequence_shape,
        name="sequence_input"
    )

    x = recurrent(
        64,
        return_sequences=True
    )(sequence_input)

    x = tf.keras.layers.Dropout(
        0.2
    )(x)

    x = recurrent(32)(x)

    x = tf.keras.layers.Dropout(
        0.2
    )(x)

    tabular_input = tf.keras.Input(
        shape=(tabular_dim,),
        name="tabular_input"
    )

    z = tf.keras.layers.Dense(
        32,
        activation="relu",
        kernel_regularizer=(
            tf.keras.regularizers.l2(0.0001)
        )
    )(tabular_input)

    z = tf.keras.layers.Dropout(
        0.2
    )(z)

    merged = tf.keras.layers.Concatenate()(
        [x, z]
    )

    merged = tf.keras.layers.Dense(
        32,
        activation="relu"
    )(merged)

    output = tf.keras.layers.Dense(
        1
    )(merged)

    model = tf.keras.Model(
        inputs=[
            sequence_input,
            tabular_input
        ],
        outputs=output
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="mse",
        metrics=["mae"]
    )

    return model

print("=" * 60)
print("HYBRID LSTM AND GRU FORECASTING")
print("=" * 60)

print("Temporal cube:", cube.shape)
print("Historical window:", LOOKBACK)
print("Temporal features:", sequence_features)

for horizon in [1, 3, 6, 12]:

    print("\n" + "=" * 60)
    print("FORECAST HORIZON:", horizon, "MONTHS")
    print("=" * 60)

    train = pd.read_parquet(
        SEQUENCES / f"train_{horizon}m.parquet"
    )

    val = pd.read_parquet(
        SEQUENCES / f"validation_{horizon}m.parquet"
    )

    print("Training records:", len(train))
    print("Validation records:", len(val))

    X_train_seq = extract_sequences(train)
    X_val_seq = extract_sequences(val)

    tabular_preprocessor = Pipeline([

        ("imputer", SimpleImputer(
            strategy="median",
            add_indicator=True
        )),

        ("scaler", StandardScaler())
    ])

    X_train_tab = (
        tabular_preprocessor.fit_transform(
            train[features]
        ).astype("float32")
    )

    X_val_tab = (
        tabular_preprocessor.transform(
            val[features]
        ).astype("float32")
    )

    target_scaler = StandardScaler()

    y_train = target_scaler.fit_transform(
        train[["residual_target"]]
    ).astype("float32")

    y_val = target_scaler.transform(
        val[["residual_target"]]
    ).astype("float32")

    for array in [
        X_train_seq,
        X_val_seq,
        X_train_tab,
        X_val_tab,
        y_train,
        y_val
    ]:
        assert np.isfinite(array).all()

    print("Training sequences:", X_train_seq.shape)
    print("Validation sequences:", X_val_seq.shape)
    print("Tabular inputs:", X_train_tab.shape)

    for architecture in ["LSTM", "GRU"]:

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)

        name = f"Hybrid{architecture}"

        print("\n" + "-" * 60)
        print("Training:", name)
        print("Horizon:", horizon, "months")
        print("-" * 60, flush=True)

        model = build_model(
            architecture,
            X_train_seq.shape[1:],
            X_train_tab.shape[1]
        )

        callbacks = [

            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=6,
                restore_best_weights=True
            ),

            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                min_lr=0.00001
            ),

            tf.keras.callbacks.TerminateOnNaN()
        ]

        start = time.time()

        history = model.fit(
            [X_train_seq, X_train_tab],
            y_train,
            validation_data=(
                [X_val_seq, X_val_tab],
                y_val
            ),
            epochs=50,
            batch_size=128,
            callbacks=callbacks,
            shuffle=True,
            verbose=2
        )

        elapsed = time.time() - start

        scaled_residual = model.predict(
            [X_val_seq, X_val_tab],
            batch_size=256,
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

        # Select correction strength using
        # validation data only.

        candidates = []

        for alpha in [
            0, 0.25, 0.5, 0.75, 1.0
        ]:

            prediction = (
                reference + alpha * residual
            )

            rmse = evaluate(
                actual, prediction
            )["RMSE"]

            candidates.append(
                (rmse, alpha)
            )

        _, alpha = min(candidates)

        prediction = (
            reference + alpha * residual
        )

        prefix = (
            f"{name.lower()}_{horizon}m"
        )

        model.save(
            MODELS / f"{prefix}.keras"
        )

        joblib.dump({

            "tabular_preprocessor":
                tabular_preprocessor,

            "target_scaler":
                target_scaler,

            "sequence_median":
                sequence_median,

            "sequence_mean":
                sequence_mean,

            "sequence_std":
                sequence_std,

            "sequence_features":
                sequence_features,

            "features": features,
            "lookback": LOOKBACK,
            "alpha": alpha,
            "horizon": horizon,
            "architecture": architecture

        }, MODELS / (
            f"{prefix}_preprocessor.joblib"
        ), compress=3)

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
                f"{prefix}_validation.parquet"
            ),
            index=False
        )

        for subset_name, subset in [

            ("all", frame),

            ("common", frame.dropna(
                subset=["seasonal_baseline"]
            ))
        ]:

            metrics = evaluate(
                subset["target"],
                subset["prediction"]
            )

            baseline_rmse = evaluate(
                subset["target"],
                subset["groundwater_anomaly_cm"]
            )["RMSE"]

            if subset_name == "common":

                seasonal_rmse = evaluate(
                    subset["target"],
                    subset["seasonal_baseline"]
                )["RMSE"]

                baseline_rmse = min(
                    baseline_rmse,
                    seasonal_rmse
                )

            skill = 1 - (
                metrics["RMSE"] / baseline_rmse
            )

            results.append({

                "model": name,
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

            print("\nSUBSET:", subset_name)
            print("Alpha:", alpha)
            print("MAE:", round(metrics["MAE"], 6))
            print("RMSE:", round(metrics["RMSE"], 6))
            print("R2:", round(metrics["R2"], 6))
            print("RMSE skill:", round(skill, 6))

        history_df = pd.DataFrame(
            history.history
        )

        history_df.index += 1
        history_df.index.name = "epoch"

        history_df.to_csv(
            OUTPUTS / f"{prefix}_history.csv"
        )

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
        plt.ylabel("Scaled residual loss")
        plt.title(
            f"{name} - {horizon} Month Forecast"
        )

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            GRAPHS / f"{prefix}_training.png",
            dpi=200
        )

        plt.close()

        pd.DataFrame(results).to_csv(
            OUTPUTS / "recurrent_model_results.csv",
            index=False
        )

        print("\nTraining seconds:", round(elapsed, 2))
        print("Saved model:", prefix)

        del model, history, history_df
        del frame, residual, scaled_residual

        tf.keras.backend.clear_session()
        gc.collect()

    del train, val
    del X_train_seq, X_val_seq
    del X_train_tab, X_val_tab
    del y_train, y_val
    del tabular_preprocessor, target_scaler

    gc.collect()

report = pd.DataFrame(results)

print("\n" + "=" * 60)
print("RECURRENT MODEL TRAINING COMPLETED")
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

print("\nSaved: outputs/recurrent_model_results.csv")
print("\nSTATUS: ALL 8 LSTM AND GRU MODELS TRAINED")
