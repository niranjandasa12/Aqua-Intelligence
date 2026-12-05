import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import json
import gc
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path.cwd()
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
PRED = OUTPUTS / "predictions"
GRAPHS = OUTPUTS / "graphs"
SPLITS = ROOT / "datasets/processed/ml_splits"
SEQ = ROOT / "datasets/processed/sequences"

for folder in [OUTPUTS, PRED, GRAPHS]:
    folder.mkdir(parents=True, exist_ok=True)

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)

cube = np.load(SEQ / "sequence_cube.npy")

KEYS = ["grid_id", "date", "target_date"]

results = []

def metrics(y, p):
    return {
        "MAE": mean_absolute_error(y, p),
        "RMSE": np.sqrt(mean_squared_error(y, p)),
        "R2": r2_score(y, p),
        "Bias": np.mean(p - y)
    }

def prepare(df, h):
    df = df.copy()

    current = df["groundwater_anomaly_cm"]
    seasonal = df["seasonal_baseline"]

    df["seasonal_available"] = (
        seasonal.notna().astype("int8")
    )

    df["seasonal_difference"] = seasonal - current

    df["reference_forecast"] = (
        current if h == 1
        else seasonal.fillna(current)
    )

    return df

def evaluate(name, h, df, prediction):

    frame = df[KEYS + [
        "lat",
        "lon",
        "target",
        "groundwater_anomaly_cm",
        "seasonal_baseline"
    ]].copy()

    frame["prediction"] = np.asarray(
        prediction
    ).ravel()

    frame["error"] = (
        frame["prediction"] - frame["target"]
    )

    if name != "SeasonalNaive":
        assert np.isfinite(
            frame["prediction"]
        ).all()

    for subset_name, subset in [
        ("all", frame),
        ("common", frame.dropna(
            subset=["seasonal_baseline"]
        ))
    ]:

        subset = subset.dropna(
            subset=["prediction"]
        )

        y = subset["target"].to_numpy()
        p = subset["prediction"].to_numpy()

        m = metrics(y, p)

        baseline = metrics(
            y,
            subset["groundwater_anomaly_cm"].to_numpy()
        )["RMSE"]

        if subset_name == "common":
            seasonal = metrics(
                y,
                subset["seasonal_baseline"].to_numpy()
            )["RMSE"]

            baseline = min(baseline, seasonal)

        results.append({
            "model": name,
            "horizon": h,
            "split": "test",
            "evaluation_subset": subset_name,
            "records": len(subset),
            **m,
            "baseline_RMSE": baseline,
            "RMSE_skill": 1 - m["RMSE"] / baseline
        })

        if subset_name == "common":
            print(
                f"{name:24s} "
                f"RMSE={m['RMSE']:.4f} "
                f"R2={m['R2']:.4f}",
                flush=True
            )

    return frame

def align_predictions(base, incoming):

    assert not base.duplicated(KEYS).any()
    assert not incoming.duplicated(KEYS).any()

    aligned = base[KEYS + ["target"]].merge(
        incoming[KEYS + ["target", "prediction"]],
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

    assert len(aligned) == len(base)
    assert len(incoming) == len(base)

    np.testing.assert_allclose(
        aligned["target_x"],
        aligned["target_y"],
        rtol=1e-6,
        atol=1e-6
    )

    assert np.isfinite(aligned["prediction"]).all()

    return aligned["prediction"].to_numpy()

print("=" * 65)
print("FINAL GROUNDWATER MODEL EVALUATION")
print("=" * 65)

for h in [1, 3, 6, 12]:

    print("\n" + "=" * 65)
    print("FORECAST HORIZON:", h, "MONTHS")
    print("=" * 65)

    test = prepare(
        pd.read_parquet(
            SPLITS / f"test_{h}m.parquet"
        ),
        h
    )

    assert not test.duplicated(KEYS).any()

    print("Test records:", len(test))

    combined = test[KEYS + [
        "lat",
        "lon",
        "target",
        "groundwater_anomaly_cm",
        "seasonal_baseline"
    ]].copy()

    # Baseline models

    evaluate(
        "Persistence", h, test,
        test["groundwater_anomaly_cm"]
    )

    evaluate(
        "SeasonalNaive", h, test,
        test["seasonal_baseline"]
    )

    # Previously evaluated direct ML models

    for prefix, name in [
        ("randomforest", "RandomForest"),
        ("xgboost", "XGBoost")
    ]:

        old = pd.read_parquet(
            PRED / f"{prefix}_{h}m_test.parquet"
        )

        prediction = align_predictions(test, old)

        evaluate(name, h, test, prediction)

    # Hybrid Random Forest and XGBoost

    for prefix, name in [
        ("hybridrandomforest", "HybridRandomForest"),
        ("hybridxgboost", "HybridXGBoost")
    ]:

        cfg = joblib.load(
            MODELS / f"{prefix}_{h}m.joblib"
        )

        residual = cfg["model"].predict(
            test[cfg["features"]]
        )

        prediction = (
            test["reference_forecast"].to_numpy()
            + cfg["alpha"] * residual
        )

        frame = evaluate(
            name, h, test, prediction
        )

        frame.to_parquet(
            PRED / f"{prefix}_{h}m_test.parquet",
            index=False
        )

        combined[prefix] = prediction

        del cfg, residual, frame
        gc.collect()

    # Hybrid ANN

    prefix = "hybridann"

    cfg = joblib.load(
        MODELS / f"{prefix}_{h}m_preprocessor.joblib"
    )

    model = tf.keras.models.load_model(
        MODELS / f"{prefix}_{h}m.keras",
        compile=False
    )

    X = cfg["preprocessor"].transform(
        test[cfg["features"]]
    ).astype("float32")

    residual = cfg["target_scaler"].inverse_transform(
        model.predict(X, batch_size=512, verbose=0)
    ).ravel()

    prediction = (
        test["reference_forecast"].to_numpy()
        + cfg["alpha"] * residual
    )

    frame = evaluate(
        "HybridANN", h, test, prediction
    )

    frame.to_parquet(
        PRED / f"{prefix}_{h}m_test.parquet",
        index=False
    )

    combined[prefix] = prediction

    del model, cfg, X, residual, frame

    tf.keras.backend.clear_session()
    gc.collect()

    # Hybrid LSTM and GRU

    seq_test = pd.read_parquet(
        SEQ / f"test_{h}m.parquet"
    )

    assert len(seq_test) == len(test)

    for prefix, name in [
        ("hybridlstm", "HybridLSTM"),
        ("hybridgru", "HybridGRU")
    ]:

        cfg = joblib.load(
            MODELS /
            f"{prefix}_{h}m_preprocessor.joblib"
        )

        model = tf.keras.models.load_model(
            MODELS / f"{prefix}_{h}m.keras",
            compile=False
        )

        grids = seq_test[
            "grid_index"
        ].to_numpy(dtype=np.int64)

        times = seq_test[
            "time_index"
        ].to_numpy(dtype=np.int64)

        offsets = np.arange(
            -cfg["lookback"] + 1, 1
        )

        indices = times[:, None] + offsets[None, :]

        assert indices.min() >= 0
        assert indices.max() < cube.shape[1]

        raw = cube[
            grids[:, None], indices, :
        ]

        X_seq = np.where(
            np.isnan(raw),
            cfg["sequence_median"],
            raw
        )

        X_seq = (
            X_seq - cfg["sequence_mean"]
        ) / cfg["sequence_std"]

        X_seq = X_seq.astype("float32")

        X_tab = cfg[
            "tabular_preprocessor"
        ].transform(
            seq_test[cfg["features"]]
        ).astype("float32")

        residual = cfg[
            "target_scaler"
        ].inverse_transform(
            model.predict(
                [X_seq, X_tab],
                batch_size=256,
                verbose=0
            )
        ).ravel()

        prediction = (
            seq_test["reference_forecast"].to_numpy()
            + cfg["alpha"] * residual
        )

        frame = evaluate(
            name, h, seq_test, prediction
        )

        frame.to_parquet(
            PRED / f"{prefix}_{h}m_test.parquet",
            index=False
        )

        combined[prefix] = align_predictions(
            test, frame
        )

        del model, cfg, raw, X_seq, X_tab
        del residual, frame

        tf.keras.backend.clear_session()
        gc.collect()

    # Frozen ensemble configuration

    with open(
        MODELS / f"ensemble_{h}m.json"
    ) as f:
        cfg = json.load(f)

    weights = np.asarray(
        cfg["weights"], dtype="float64"
    )

    assert np.isclose(weights.sum(), 1)
    assert (weights >= 0).all()

    combined["prediction"] = (
        combined[cfg["models"]].to_numpy()
        @ weights
    )

    combined["error"] = (
        combined["prediction"] - combined["target"]
    )

    evaluate(
        "AdaptiveEnsemble",
        h,
        combined,
        combined["prediction"]
    )

    combined.to_parquet(
        PRED / f"ensemble_{h}m_test.parquet",
        index=False
    )

    pd.DataFrame(results).to_csv(
        OUTPUTS / "final_test_results.csv",
        index=False
    )

    # Actual versus predicted graph

    sample = combined.sample(
        min(10000, len(combined)),
        random_state=42
    )

    low = min(
        sample["target"].min(),
        sample["prediction"].min()
    )

    high = max(
        sample["target"].max(),
        sample["prediction"].max()
    )

    plt.figure(figsize=(8, 8))

    plt.scatter(
        sample["target"],
        sample["prediction"],
        s=8,
        alpha=0.2
    )

    plt.plot(
        [low, high],
        [low, high],
        "r--",
        label="Perfect prediction"
    )

    plt.xlabel("Satellite-derived GWSA (cm)")
    plt.ylabel("Predicted GWSA (cm)")
    plt.title(f"Ensemble Forecast - {h} Month")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        GRAPHS /
        f"ensemble_actual_vs_predicted_{h}m.png",
        dpi=200
    )

    plt.close()

    del test, seq_test, combined
    gc.collect()

# Final comparison

report = pd.DataFrame(results)

common = report[
    report["evaluation_subset"] == "common"
].sort_values(["horizon", "RMSE"])

common.to_csv(
    OUTPUTS / "final_model_comparison.csv",
    index=False
)

for metric in ["RMSE", "MAE", "R2"]:

    pivot = common.pivot(
        index="horizon",
        columns="model",
        values=metric
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(16, 8)
    )

    ax.set_xlabel("Forecast horizon (months)")
    ax.set_ylabel(metric)
    ax.set_title(f"Historical Test Performance - {metric}")
    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        GRAPHS / f"final_test_{metric.lower()}.png",
        dpi=200
    )

    plt.close()

print("\n" + "=" * 65)
print("FINAL TEST MODEL COMPARISON")
print("=" * 65)

print(common[[
    "model", "horizon", "MAE",
    "RMSE", "R2", "RMSE_skill"
]].round(4).to_string(index=False))

print("\nBEST MODEL BY HORIZON")

best = common.loc[
    common.groupby("horizon")["RMSE"].idxmin()
]

print(best[[
    "horizon", "model", "RMSE", "R2"
]].round(4).to_string(index=False))

print("\nSaved: outputs/final_test_results.csv")
print("Saved: outputs/final_model_comparison.csv")
print("\nSTATUS: FINAL TEST EVALUATION COMPLETED")
