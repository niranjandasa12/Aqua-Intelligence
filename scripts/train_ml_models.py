from pathlib import Path
import pandas as pd
import numpy as np
import json
import joblib
import gc
import time

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor

ROOT = Path.cwd()
SPLITS = ROOT / "datasets/processed/ml_splits"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
PREDICTIONS = OUTPUTS / "predictions"

MODELS.mkdir(exist_ok=True)
PREDICTIONS.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("GROUNDWATER MACHINE LEARNING TRAINING")
print("=" * 60)

with open(SPLITS / "feature_columns.json") as f:
    features = json.load(f)

print("Input features:", len(features))

results = []

def evaluate(y_true, y_pred):

    return {
        "MAE": float(
            mean_absolute_error(y_true, y_pred)
        ),
        "RMSE": float(
            np.sqrt(
                mean_squared_error(y_true, y_pred)
            )
        ),
        "R2": float(
            r2_score(y_true, y_pred)
        )
    }

for horizon in [1, 3, 6, 12]:

    print("\n" + "=" * 60)
    print("FORECAST HORIZON:", horizon, "MONTHS")
    print("=" * 60)

    train = pd.read_parquet(
        SPLITS / f"train_{horizon}m.parquet"
    )

    validation = pd.read_parquet(
        SPLITS / f"validation_{horizon}m.parquet"
    )

    test = pd.read_parquet(
        SPLITS / f"test_{horizon}m.parquet"
    )

    X_train = train[features].astype("float32")
    y_train = train["target"].astype("float32")

    X_val = validation[features].astype("float32")
    y_val = validation["target"].astype("float32")

    X_test = test[features].astype("float32")
    y_test = test["target"].astype("float32")

    print("Training records:", len(train))
    print("Validation records:", len(validation))
    print("Testing records:", len(test))

    estimators = {

        "RandomForest": Pipeline([

            ("imputer", SimpleImputer(
                strategy="median",
                add_indicator=True
            )),

            ("model", RandomForestRegressor(
                n_estimators=100,
                max_depth=14,
                min_samples_leaf=5,
                max_features=0.7,
                max_samples=0.8,
                n_jobs=2,
                random_state=42
            ))
        ]),

        "XGBoost": XGBRegressor(
            objective="reg:squarederror",
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            tree_method="hist",
            eval_metric="rmse",
            early_stopping_rounds=30,
            n_jobs=2,
            random_state=42
        )
    }

    for name, model in estimators.items():

        print("\n" + "-" * 60)
        print("Training:", name)
        print("Horizon:", horizon, "months")
        print("-" * 60, flush=True)

        start = time.time()

        if name == "XGBoost":

            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=50
            )

        else:

            model.fit(
                X_train,
                y_train
            )

        elapsed = time.time() - start

        val_pred = model.predict(X_val)
        test_pred = model.predict(X_test)

        model_path = MODELS / (
            f"{name.lower()}_{horizon}m.joblib"
        )

        joblib.dump(
            model,
            model_path,
            compress=3
        )

        for split, frame, predictions in [

            ("validation", validation, val_pred),
            ("test", test, test_pred)

        ]:

            prediction_frame = frame[[
                "grid_id",
                "date",
                "target_date",
                "lat",
                "lon",
                "target",
                "groundwater_anomaly_cm",
                "seasonal_baseline"
            ]].copy()

            prediction_frame["prediction"] = predictions

            prediction_frame["error"] = (
                prediction_frame["prediction"]
                - prediction_frame["target"]
            )

            prediction_frame.to_parquet(
                PREDICTIONS / (
                    f"{name.lower()}_"
                    f"{horizon}m_{split}.parquet"
                ),
                index=False
            )

            # Evaluate on all eligible records
            # and the common baseline subset.

            for subset_name, subset in [

                ("all", prediction_frame),

                ("common", prediction_frame.dropna(
                    subset=["seasonal_baseline"]
                ))

            ]:

                if len(subset) < 2:
                    continue

                metrics = evaluate(
                    subset["target"],
                    subset["prediction"]
                )

                persistence = evaluate(
                    subset["target"],
                    subset["groundwater_anomaly_cm"]
                )

                baseline_rmse = persistence["RMSE"]

                if subset_name == "common":

                    seasonal = evaluate(
                        subset["target"],
                        subset["seasonal_baseline"]
                    )

                    baseline_rmse = min(
                        baseline_rmse,
                        seasonal["RMSE"]
                    )

                skill = (
                    1 - metrics["RMSE"] / baseline_rmse
                    if baseline_rmse > 0
                    else np.nan
                )

                results.append({
                    "model": name,
                    "horizon": horizon,
                    "split": split,
                    "evaluation_subset": subset_name,
                    "records": len(subset),
                    **metrics,
                    "baseline_RMSE": baseline_rmse,
                    "RMSE_skill": skill,
                    "training_seconds": elapsed
                })

                if subset_name == "all":

                    print("\n", split.upper())

                    for key, value in metrics.items():
                        print(key, ":", round(value, 6))

                    print(
                        "RMSE skill:",
                        round(skill, 6)
                    )

        print("\nTraining time:",
              round(elapsed, 2), "seconds")

        print("Model saved:", model_path)

        pd.DataFrame(results).to_csv(
            OUTPUTS / "ml_model_results.csv",
            index=False
        )

    del estimators
    del model
    del train, validation, test
    del X_train, X_val, X_test
    del y_train, y_val, y_test

    gc.collect()

report = pd.DataFrame(results)

report.to_csv(
    OUTPUTS / "ml_model_results.csv",
    index=False
)

print("\n" + "=" * 60)
print("MACHINE LEARNING TRAINING COMPLETED")
print("=" * 60)

print("\nTEST RESULTS")

test_report = report.loc[
    (report["split"] == "test")
    & (report["evaluation_subset"] == "common")
]

print(
    test_report[[
        "model",
        "horizon",
        "MAE",
        "RMSE",
        "R2",
        "RMSE_skill"
    ]].round(4).to_string(index=False)
)

print("\nSaved models:", MODELS)
print("Saved predictions:", PREDICTIONS)

print("\nSTATUS: ALL 8 MACHINE LEARNING MODELS TRAINED")
