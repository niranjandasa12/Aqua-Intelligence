from pathlib import Path
import json
import numpy as np
import pandas as pd

from scipy.optimize import minimize

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd()

MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
PREDICTIONS = OUTPUTS / "predictions"
GRAPHS = OUTPUTS / "graphs"

for folder in [MODELS, PREDICTIONS, GRAPHS]:
    folder.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = [
    "hybridrandomforest",
    "hybridxgboost",
    "hybridann",
    "hybridlstm",
    "hybridgru"
]

DISPLAY_NAMES = [
    "HybridRandomForest",
    "HybridXGBoost",
    "HybridANN",
    "HybridLSTM",
    "HybridGRU"
]

KEYS = [
    "grid_id",
    "date",
    "target_date"
]

results = []
weight_results = []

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

def load_predictions(horizon):

    combined = None

    for model in MODEL_NAMES:

        path = PREDICTIONS / (
            f"{model}_{horizon}m_validation.parquet"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_parquet(path)

        df["date"] = pd.to_datetime(df["date"])

        df["target_date"] = pd.to_datetime(
            df["target_date"]
        )

        assert not df.duplicated(KEYS).any()

        assert np.isfinite(
            df["prediction"]
        ).all()

        assert np.isfinite(
            df["target"]
        ).all()

        if combined is None:

            combined = df[
                KEYS + [
                    "lat",
                    "lon",
                    "target",
                    "groundwater_anomaly_cm",
                    "seasonal_baseline",
                    "prediction"
                ]
            ].copy()

            combined = combined.rename(
                columns={"prediction": model}
            )

        else:

            original_count = len(combined)

            incoming = df[
                KEYS + ["target", "prediction"]
            ].rename(columns={
                "target": "check_target",
                "prediction": model
            })

            combined = combined.merge(
                incoming,
                on=KEYS,
                how="inner",
                validate="one_to_one"
            )

            assert len(combined) == original_count
            assert len(combined) == len(df)

            np.testing.assert_allclose(
                combined["target"],
                combined["check_target"],
                rtol=1e-6,
                atol=1e-6
            )

            combined = combined.drop(
                columns=["check_target"]
            )

    return combined.sort_values(
        KEYS
    ).reset_index(drop=True)

def optimize_weights(X, y):

    n_models = X.shape[1]

    def objective(weights):

        error = X @ weights - y

        return np.mean(error ** 2)

    def gradient(weights):

        error = X @ weights - y

        return 2 * X.T @ error / len(y)

    initial_weights = np.ones(
        n_models
    ) / n_models

    constraints = [{
        "type": "eq",
        "fun": lambda w: np.sum(w) - 1
    }]

    bounds = [(0, 1)] * n_models

    solution = minimize(
        objective,
        initial_weights,
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={
            "maxiter": 1000,
            "ftol": 1e-10
        }
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    weights = np.clip(
        solution.x, 0, 1
    )

    weights = weights / weights.sum()

    # A single model is also a feasible ensemble.
    # Guard against numerical optimization issues.

    candidates = [
        weights,
        initial_weights
    ]

    candidates.extend(
        np.eye(n_models)
    )

    weights = min(
        candidates,
        key=objective
    )

    assert np.isclose(weights.sum(), 1)
    assert (weights >= 0).all()

    return weights

print("=" * 60)
print("HORIZON-SPECIFIC ENSEMBLE OPTIMIZATION")
print("=" * 60)

for horizon in [1, 3, 6, 12]:

    print("\n" + "=" * 60)
    print("FORECAST HORIZON:", horizon, "MONTHS")
    print("=" * 60)

    df = load_predictions(horizon)

    X = df[MODEL_NAMES].to_numpy(
        dtype="float64"
    )

    y = df["target"].to_numpy(
        dtype="float64"
    )

    assert np.isfinite(X).all()
    assert np.isfinite(y).all()

    print("Aligned validation records:", len(df))

    # Optimize using all validation records.

    weights = optimize_weights(X, y)

    df["prediction"] = X @ weights

    df["equal_weight_prediction"] = X.mean(
        axis=1
    )

    df["error"] = (
        df["prediction"] - df["target"]
    )

    print("\nOPTIMIZED MODEL WEIGHTS")

    for model, weight in zip(
        DISPLAY_NAMES, weights
    ):

        print(
            f"{model:25s}: {weight * 100:.4f}%"
        )

        weight_results.append({
            "horizon": horizon,
            "model": model,
            "weight": float(weight)
        })

    print("Weight sum:", weights.sum())

    # Save weights for later test inference.

    configuration = {
        "horizon": horizon,
        "method": "SLSQP convex ensemble",
        "optimization_split": "validation",
        "optimization_subset": "all",
        "models": MODEL_NAMES,
        "weights": weights.tolist()
    }

    with open(
        MODELS / f"ensemble_{horizon}m.json",
        "w"
    ) as f:

        json.dump(
            configuration,
            f,
            indent=4
        )

    df.to_parquet(
        PREDICTIONS / (
            f"ensemble_{horizon}m_validation.parquet"
        ),
        index=False
    )

    for subset_name, subset in [

        ("all", df),

        ("common", df.dropna(
            subset=["seasonal_baseline"]
        ))
    ]:

        actual = subset["target"]

        metrics = evaluate(
            actual,
            subset["prediction"]
        )

        equal_metrics = evaluate(
            actual,
            subset["equal_weight_prediction"]
        )

        individual_metrics = {
            model: evaluate(
                actual,
                subset[model]
            )
            for model in MODEL_NAMES
        }

        best_model = min(
            individual_metrics,
            key=lambda name: (
                individual_metrics[name]["RMSE"]
            )
        )

        best_model_rmse = (
            individual_metrics[best_model]["RMSE"]
        )

        persistence_rmse = evaluate(
            actual,
            subset["groundwater_anomaly_cm"]
        )["RMSE"]

        reference = (
            subset["groundwater_anomaly_cm"]
            if horizon == 1
            else subset["seasonal_baseline"].fillna(
                subset["groundwater_anomaly_cm"]
            )
        )

        reference_rmse = evaluate(
            actual,
            reference
        )["RMSE"]

        baseline_rmse = persistence_rmse

        if subset_name == "common":

            seasonal_rmse = evaluate(
                actual,
                subset["seasonal_baseline"]
            )["RMSE"]

            baseline_rmse = min(
                persistence_rmse,
                seasonal_rmse
            )

        skill = 1 - (
            metrics["RMSE"] / baseline_rmse
        )

        improvement = 1 - (
            metrics["RMSE"] / best_model_rmse
        )

        results.append({
            "model": "AdaptiveEnsemble",
            "horizon": horizon,
            "split": "validation",
            "evaluation_subset": subset_name,
            "records": len(subset),
            **metrics,
            "baseline_RMSE": baseline_rmse,
            "reference_RMSE": reference_rmse,
            "RMSE_skill": skill,
            "equal_weight_RMSE":
                equal_metrics["RMSE"],
            "best_individual_model": best_model,
            "best_individual_RMSE":
                best_model_rmse,
            "improvement_over_best":
                improvement
        })

        print("\nSUBSET:", subset_name)

        print("MAE:", round(metrics["MAE"], 6))
        print("RMSE:", round(metrics["RMSE"], 6))
        print("R2:", round(metrics["R2"], 6))

        print(
            "Baseline improvement (%):",
            round(skill * 100, 4)
        )

        print(
            "Best individual model:",
            best_model
        )

        print(
            "Improvement over best model (%):",
            round(improvement * 100, 4)
        )

    # Generate weight distribution graph.

    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        ["RF", "XGBoost", "ANN", "LSTM", "GRU"],
        weights * 100
    )

    for bar, weight in zip(bars, weights):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{weight * 100:.2f}%",
            ha="center"
        )

    plt.ylim(0, 110)
    plt.ylabel("Ensemble weight (%)")

    plt.title(
        f"Optimized Ensemble Weights - {horizon} Month"
    )

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        GRAPHS / f"ensemble_weights_{horizon}m.png",
        dpi=200
    )

    plt.close()

report = pd.DataFrame(results)

report.to_csv(
    OUTPUTS / "ensemble_model_results.csv",
    index=False
)

weight_report = pd.DataFrame(weight_results)

weight_report.to_csv(
    OUTPUTS / "ensemble_weights.csv",
    index=False
)

# Generate comparative RMSE graph.

common = report[
    report["evaluation_subset"] == "common"
].sort_values("horizon")

positions = np.arange(len(common))
width = 0.25

plt.figure(figsize=(11, 6))

plt.bar(
    positions - width,
    common["baseline_RMSE"],
    width,
    label="Best baseline"
)

plt.bar(
    positions,
    common["best_individual_RMSE"],
    width,
    label="Best individual model"
)

plt.bar(
    positions + width,
    common["RMSE"],
    width,
    label="Adaptive ensemble"
)

plt.xticks(
    positions,
    [
        f"{h} month"
        for h in common["horizon"]
    ]
)

plt.ylabel("RMSE (cm)")
plt.title("Validation Forecasting Performance")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    GRAPHS / "ensemble_rmse_comparison.png",
    dpi=200
)

plt.close()

print("\n" + "=" * 60)
print("FINAL ENSEMBLE VALIDATION SUMMARY")
print("=" * 60)

print(common[[
    "horizon",
    "MAE",
    "RMSE",
    "R2",
    "RMSE_skill",
    "improvement_over_best"
]].round(6).to_string(index=False))

print("\nOPTIMIZED WEIGHT SUMMARY")

print(
    weight_report.pivot(
        index="horizon",
        columns="model",
        values="weight"
    ).round(4).to_string()
)

print("\nSaved: outputs/ensemble_model_results.csv")
print("Saved: outputs/ensemble_weights.csv")

print("\nSTATUS: ALL 4 ENSEMBLES OPTIMIZED")
