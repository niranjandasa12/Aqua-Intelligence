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

with open(SPLITS / "feature_columns.json") as f:
    original_features = json.load(f)

features = original_features + [
    "reference_forecast",
    "seasonal_available",
    "seasonal_difference"
]

results = []

def evaluate(y, pred):
    return {
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(np.sqrt(
            mean_squared_error(y, pred)
        )),
        "R2": float(r2_score(y, pred))
    }

def prepare(df, horizon):

    current = df["groundwater_anomaly_cm"]
    seasonal = df["seasonal_baseline"]

    df["seasonal_available"] = (
        seasonal.notna().astype("int8")
    )

    df["seasonal_difference"] = seasonal - current

    if horizon == 1:
        df["reference_forecast"] = current
    else:
        df["reference_forecast"] = seasonal.fillna(
            current
        )

    df["residual_target"] = (
        df["target"] - df["reference_forecast"]
    )

    return df

print("=" * 60)
print("HYBRID RESIDUAL LEARNING")
print("=" * 60)

for horizon in [1, 3, 6, 12]:

    print("\n" + "=" * 60)
    print("FORECAST HORIZON:", horizon, "MONTHS")
    print("=" * 60)

    train = prepare(
        pd.read_parquet(
            SPLITS / f"train_{horizon}m.parquet"
        ), horizon
    )

    val = prepare(
        pd.read_parquet(
            SPLITS / f"validation_{horizon}m.parquet"
        ), horizon
    )

    X_train = train[features].astype("float32")
    y_train = train["residual_target"]

    X_val = val[features].astype("float32")
    y_val = val["residual_target"]

    print("Training records:", len(train))
    print("Validation records:", len(val))
    print("Input features:", len(features))

    estimators = {

        "HybridRandomForest": Pipeline([
            ("imputer", SimpleImputer(
                strategy="median",
                add_indicator=True
            )),
            ("model", RandomForestRegressor(
                n_estimators=100,
                max_depth=12,
                min_samples_leaf=10,
                max_features=0.7,
                max_samples=0.8,
                n_jobs=2,
                random_state=42
            ))
        ]),

        "HybridXGBoost": XGBRegressor(
            objective="reg:squarederror",
            n_estimators=500,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=5.0,
            tree_method="hist",
            eval_metric="rmse",
            early_stopping_rounds=30,
            n_jobs=2,
            random_state=42
        )
    }

    for name, model in estimators.items():

        print("\nTraining:", name, flush=True)

        start = time.time()

        if name == "HybridXGBoost":
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=50
            )
        else:
            model.fit(X_train, y_train)

        elapsed = time.time() - start

        residual = model.predict(X_val)

        reference = val["reference_forecast"].to_numpy()
        actual = val["target"].to_numpy()

        # Select correction strength using validation only.
        candidates = []

        for alpha in [0, 0.25, 0.5, 0.75, 1.0]:

            pred = reference + alpha * residual

            metrics = evaluate(actual, pred)

            candidates.append((
                metrics["RMSE"], alpha
            ))

        _, alpha = min(candidates)

        prediction = reference + alpha * residual

        model_path = MODELS / (
            f"{name.lower()}_{horizon}m.joblib"
        )

        joblib.dump({
            "model": model,
            "features": features,
            "alpha": alpha,
            "horizon": horizon
        }, model_path, compress=3)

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
                f"{name.lower()}_"
                f"{horizon}m_validation.parquet"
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
                "model": name,
                "horizon": horizon,
                "split": "validation",
                "evaluation_subset": subset_name,
                "records": len(subset),
                "alpha": alpha,
                **metrics,
                "baseline_RMSE": baseline_rmse,
                "RMSE_skill": skill,
                "training_seconds": elapsed
            })

            print("\nSubset:", subset_name)
            print("Correction strength:", alpha)
            print("MAE:", round(metrics["MAE"], 6))
            print("RMSE:", round(metrics["RMSE"], 6))
            print("R2:", round(metrics["R2"], 6))
            print("RMSE skill:", round(skill, 6))

        print("Training seconds:", round(elapsed, 2))
        print("Saved:", model_path)

        pd.DataFrame(results).to_csv(
            OUTPUTS / "hybrid_model_results.csv",
            index=False
        )

    del estimators, model
    del train, val
    del X_train, X_val, y_train, y_val

    gc.collect()

report = pd.DataFrame(results)

print("\n" + "=" * 60)
print("HYBRID MODEL TRAINING COMPLETED")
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
        "RMSE_skill"
    ]
].round(4).to_string(index=False))

print("\nSaved: outputs/hybrid_model_results.csv")
print("\nSTATUS: ALL 8 HYBRID MODELS TRAINED")
