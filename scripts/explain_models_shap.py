import gc
import json
from pathlib import Path

import joblib
import shap
import numpy as np
import pandas as pd
import xgboost as xgb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = Path("models")
SPLITS = Path("datasets/processed/ml_splits")
OUTPUT = Path("outputs/shap")
GRAPHS = Path("outputs/graphs/shap")

OUTPUT.mkdir(parents=True, exist_ok=True)
GRAPHS.mkdir(parents=True, exist_ok=True)

HORIZONS = [1, 3, 6, 12]
SAMPLE_SIZE = 300

all_importance = []
summary = []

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

print("=" * 65)
print("GROUNDWATER EXPLAINABLE AI - SHAP")
print("=" * 65)

for h in HORIZONS:

    print("\nFORECAST HORIZON:", h, "MONTHS")

    test = prepare(
        pd.read_parquet(
            SPLITS / f"test_{h}m.parquet"
        ),
        h
    )

    sample = test.sample(
        min(SAMPLE_SIZE, len(test)),
        random_state=42
    ).reset_index(drop=True)

    with open(MODELS / f"ensemble_{h}m.json") as f:
        ensemble = json.load(f)

    weights = dict(zip(
        ensemble["models"],
        ensemble["weights"]
    ))

    for prefix in [
        "hybridrandomforest",
        "hybridxgboost"
    ]:

        print("\nExplaining:", prefix, flush=True)

        cfg = joblib.load(
            MODELS / f"{prefix}_{h}m.joblib"
        )

        model = cfg["model"]
        alpha = float(cfg["alpha"])
        weight = float(weights.get(prefix, 0))

        X = sample[cfg["features"]].copy()

        residual = np.asarray(
            model.predict(X)
        ).ravel()

        if prefix == "hybridrandomforest":

            imputer = model.named_steps["imputer"]
            estimator = model.named_steps["model"]

            transformed = imputer.transform(X)

            names = imputer.get_feature_names_out(
                cfg["features"]
            )

            X_explain = pd.DataFrame(
                transformed,
                columns=names
            )

            explainer = shap.TreeExplainer(estimator)

            raw_values = np.asarray(
                explainer.shap_values(
                    X_explain,
                    check_additivity=False
                )
            )

            base = float(
                np.asarray(
                    explainer.expected_value
                ).ravel()[0]
            )

            base_values = np.full(len(X), base)

        else:

            X_explain = X.copy()

            booster = model.get_booster()

            matrix = xgb.DMatrix(
                X,
                feature_names=list(X.columns)
            )

            try:
                end = model.best_iteration + 1
            except AttributeError:
                end = booster.num_boosted_rounds()

            contributions = booster.predict(
                matrix,
                pred_contribs=True,
                iteration_range=(0, end)
            )

            raw_values = contributions[:, :-1]
            base_values = contributions[:, -1]

        # Verify SHAP reconstruction

        reconstructed = (
            base_values + raw_values.sum(axis=1)
        )

        np.testing.assert_allclose(
            reconstructed,
            residual,
            rtol=1e-3,
            atol=1e-3
        )

        # Scale SHAP by the hybrid correction factor

        scaled_values = alpha * raw_values
        scaled_base = alpha * base_values

        reference = sample[
            "reference_forecast"
        ].to_numpy()

        forecast = reference + alpha * residual

        reconstructed_forecast = (
            reference
            + scaled_base
            + scaled_values.sum(axis=1)
        )

        np.testing.assert_allclose(
            reconstructed_forecast,
            forecast,
            rtol=1e-3,
            atol=1e-3
        )

        explanation = shap.Explanation(
            values=scaled_values,
            base_values=scaled_base,
            data=X_explain.to_numpy(),
            feature_names=list(X_explain.columns)
        )

        tag = f"{prefix}_{h}m"

        importance = pd.DataFrame({
            "feature": X_explain.columns,
            "mean_abs_shap_cm": np.abs(
                scaled_values
            ).mean(axis=0),
            "mean_signed_shap_cm": (
                scaled_values.mean(axis=0)
            ),
            "weighted_mean_abs_shap_cm": (
                np.abs(
                    weight * scaled_values
                ).mean(axis=0)
            )
        }).sort_values(
            "mean_abs_shap_cm",
            ascending=False
        )

        importance["model"] = prefix
        importance["horizon"] = h
        importance["alpha"] = alpha
        importance["ensemble_weight"] = weight

        importance.to_csv(
            OUTPUT / f"{tag}_importance.csv",
            index=False
        )

        all_importance.append(importance)

        # Save individual feature contributions

        local = pd.DataFrame(
            scaled_values,
            columns=X_explain.columns
        )

        local.insert(
            0, "grid_id", sample["grid_id"]
        )

        local.insert(
            1, "date", sample["date"]
        )

        local["reference_forecast_cm"] = reference
        local["base_correction_cm"] = scaled_base
        local["predicted_forecast_cm"] = forecast
        local["actual_gwsa_cm"] = sample["target"]

        local.to_parquet(
            OUTPUT / f"{tag}_contributions.parquet",
            index=False
        )

        # Alpha zero means the model uses only
        # its reference forecast.

        if alpha != 0:

            shap.plots.beeswarm(
                explanation,
                max_display=15,
                show=False
            )

            plt.title(
                f"{prefix} - {h} Month\n"
                "SHAP Residual Correction"
            )

            plt.tight_layout()

            plt.savefig(
                GRAPHS / f"{tag}_beeswarm.png",
                dpi=200,
                bbox_inches="tight"
            )

            plt.close("all")

            shap.plots.bar(
                explanation,
                max_display=15,
                show=False
            )

            plt.title(
                f"{prefix} - {h} Month\n"
                "Global Feature Importance"
            )

            plt.tight_layout()

            plt.savefig(
                GRAPHS / f"{tag}_importance.png",
                dpi=200,
                bbox_inches="tight"
            )

            plt.close("all")

            # Explain the largest correction
            # among the sampled observations.

            index = int(
                np.argmax(np.abs(alpha * residual))
            )

            shap.plots.waterfall(
                explanation[index],
                max_display=12,
                show=False
            )

            plt.title(
                f"{prefix} - {h} Month\n"
                "Individual Residual Explanation"
            )

            plt.tight_layout()

            plt.savefig(
                GRAPHS / f"{tag}_waterfall.png",
                dpi=200,
                bbox_inches="tight"
            )

            plt.close("all")

            # Dependence plot for top feature

            top = importance.iloc[0]["feature"]

            shap.plots.scatter(
                explanation[:, top],
                show=False
            )

            plt.title(
                f"{prefix} - {h} Month\n"
                f"Dependence: {top}"
            )

            plt.tight_layout()

            plt.savefig(
                GRAPHS / f"{tag}_dependence.png",
                dpi=200,
                bbox_inches="tight"
            )

            plt.close("all")

        else:
            print(
                "Alpha is zero: reference-only forecast."
            )

        error = float(np.max(np.abs(
            reconstructed_forecast - forecast
        )))

        summary.append({
            "model": prefix,
            "horizon": h,
            "samples": len(sample),
            "alpha": alpha,
            "ensemble_weight": weight,
            "top_feature": (
                importance.iloc[0]["feature"]
                if alpha != 0 else "Reference only"
            ),
            "max_reconstruction_error_cm": error,
            "status": "PASSED"
        })

        print("Alpha:", alpha)
        print("Ensemble weight:", weight)
        print("Reconstruction error:", error)

        print("\nTOP 10 FEATURES")

        print(
            importance[
                ["feature", "mean_abs_shap_cm"]
            ].head(10).to_string(index=False)
        )

        del model, cfg, explanation
        del raw_values, scaled_values
        del X_explain, X

        if prefix == "hybridrandomforest":
            del estimator, imputer, explainer
        else:
            del booster, matrix, contributions

        gc.collect()

    del test, sample
    gc.collect()

pd.concat(
    all_importance,
    ignore_index=True
).to_csv(
    OUTPUT / "all_feature_importance.csv",
    index=False
)

report = pd.DataFrame(summary)

report.to_csv(
    OUTPUT / "shap_analysis_summary.csv",
    index=False
)

print("\n" + "=" * 65)
print("FINAL SHAP ANALYSIS SUMMARY")
print("=" * 65)

print(report.to_string(index=False))

print("\nModels explained:", len(report))
print("Total sampled explanations:", report["samples"].sum())
print("Graphs generated:", len(list(GRAPHS.glob("*.png"))))

print("\nSTATUS: SHAP ANALYSIS COMPLETED")
