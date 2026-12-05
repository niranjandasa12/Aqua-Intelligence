from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path.cwd()
SPLITS = ROOT / "datasets/processed/ml_splits"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(exist_ok=True)

print("=" * 60)
print("BASELINE GROUNDWATER FORECASTING")
print("=" * 60)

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

    for split in ["validation", "test"]:

        df = pd.read_parquet(
            SPLITS / f"{split}_{horizon}m.parquet"
        )

        print("\n" + "-" * 60)
        print("Horizon:", horizon, "months")
        print("Dataset:", split)
        print("Total records:", len(df))

        # Persistence benchmark on all eligible rows.

        metrics = evaluate(
            df["target"],
            df["groundwater_anomaly_cm"]
        )

        results.append({
            "model": "Persistence",
            "horizon": horizon,
            "split": split,
            "evaluation_subset": "all",
            "records": len(df),
            **metrics
        })

        print("Persistence:")
        print(metrics)

        # Compare both baselines on identical rows.

        common = df.dropna(
            subset=["seasonal_baseline"]
        )

        if len(common) > 1:

            for model, column in [
                ("Persistence", "groundwater_anomaly_cm"),
                ("Seasonal Persistence", "seasonal_baseline")
            ]:

                metrics = evaluate(
                    common["target"],
                    common[column]
                )

                results.append({
                    "model": model,
                    "horizon": horizon,
                    "split": split,
                    "evaluation_subset": "common",
                    "records": len(common),
                    **metrics
                })

                print(model, "(common subset):")
                print(metrics)

report = pd.DataFrame(results)

report.to_csv(
    OUTPUTS / "baseline_model_results.csv",
    index=False
)

print("\n" + "=" * 60)
print("BASELINE EVALUATION COMPLETED")
print("=" * 60)

print(report.round(4).to_string(index=False))

print("\nSaved: outputs/baseline_model_results.csv")

print("\nSTATUS: BASELINE MODELS COMPLETED")
