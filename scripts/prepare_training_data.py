from pathlib import Path
import pandas as pd
import numpy as np
import json

ROOT = Path.cwd()
PROCESSED = ROOT / "datasets/processed"
SPLITS = PROCESSED / "ml_splits"

SPLITS.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CHRONOLOGICAL MACHINE LEARNING DATA PREPARATION")
print("=" * 60)

df = pd.read_parquet(
    PROCESSED / "groundwater_features.parquet"
)

df["date"] = pd.to_datetime(df["date"])

print("\nTotal records:", len(df))
print("Total columns:", len(df.columns))

# Explicit feature selection prevents target leakage.

features = [
    "lat",
    "lon",
    "year",
    "month",
    "month_sin",
    "month_cos",
    "monsoon",
    "groundwater_anomaly_cm",
    "rainfall_mm",
    "temperature_c",
    "grace_observed",
    "gws_monthly_change",
    "gws_annual_change"
]

for lag in [1, 2, 3, 6, 12]:
    features.extend([
        f"gws_lag_{lag}",
        f"gws_lag_{lag}_available"
    ])

for variable in ["rainfall_mm", "temperature_c"]:
    for lag in [1, 3, 6, 12]:
        features.append(
            f"{variable}_lag_{lag}"
        )

for window in [3, 6, 12]:
    features.extend([
        f"gws_rolling_mean_{window}",
        f"gws_rolling_std_{window}",
        f"rainfall_cumulative_{window}",
        f"temperature_mean_{window}"
    ])

assert all(
    feature in df.columns
    for feature in features
)

assert not any(
    feature.startswith("target_")
    for feature in features
)

print("Selected input features:", len(features))

with open(
    SPLITS / "feature_columns.json", "w"
) as f:
    json.dump(features, f, indent=4)

periods = {
    "train": ("2002-04-01", "2018-12-31"),
    "validation": ("2019-01-01", "2021-12-31"),
    "test": ("2022-01-01", "2026-03-31")
}

summary = []

for horizon in [1, 3, 6, 12]:

    print("\n" + "-" * 60)
    print("FORECAST HORIZON:", horizon, "MONTHS")
    print("-" * 60)

    target = f"target_gws_{horizon}m"
    target_date = f"target_date_{horizon}m"

    df[target_date] = pd.to_datetime(
        df[target_date]
    )

    # Seasonal persistence prediction:
    # groundwater from the same month
    # in the preceding year.

    seasonal_lag = 12 - horizon

    if seasonal_lag == 0:
        seasonal = df["groundwater_anomaly_cm"]
    else:
        seasonal = df.groupby("grid_id")[
            "groundwater_anomaly_cm"
        ].shift(seasonal_lag)

    working = df[
        ["grid_id", "date", target_date, target]
        + features
    ].copy()

    working["seasonal_baseline"] = seasonal

    # Require observed origin and target.
    # Preserve missing historical input features.

    working = working.dropna(
        subset=[
            target,
            "groundwater_anomaly_cm"
        ]
    )

    working = working.rename(columns={
        target: "target",
        target_date: "target_date"
    })

    for split, (start, end) in periods.items():

        subset = working.loc[
            working["date"].between(start, end)
            & working["target_date"].between(start, end)
        ].copy()

        assert len(subset) > 0

        assert subset["target"].notna().all()

        assert (
            subset["target_date"] > subset["date"]
        ).all()

        assert (
            subset["target_date"] <= pd.Timestamp(end)
        ).all()

        output = SPLITS / (
            f"{split}_{horizon}m.parquet"
        )

        subset.to_parquet(
            output,
            index=False,
            compression="snappy"
        )

        print(
            split.upper(),
            "| Records:", len(subset),
            "| Origin months:",
            subset["date"].nunique(),
            "| Target months:",
            subset["target_date"].nunique()
        )

        summary.append({
            "horizon_months": horizon,
            "split": split,
            "records": len(subset),
            "origin_start": subset["date"].min(),
            "origin_end": subset["date"].max(),
            "target_start": subset["target_date"].min(),
            "target_end": subset["target_date"].max(),
            "input_features": len(features),
            "file_size_mb": round(
                output.stat().st_size / 1024**2, 2
            )
        })

report = pd.DataFrame(summary)

report.to_csv(
    SPLITS / "split_summary.csv",
    index=False
)

print("\n" + "=" * 60)
print("DATA SPLITTING COMPLETED")
print("=" * 60)

print(report[
    ["horizon_months", "split", "records"]
].to_string(index=False))

print("\nSelected features:", len(features))
print("Saved folder:", SPLITS)

print("\nSTATUS: ALL DATA SPLITS GENERATED")
