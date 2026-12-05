from pathlib import Path

import pandas as pd
import numpy as np
import xarray as xr

ROOT = Path("datasets/processed")
FORECAST = Path("outputs/forecasts")
OUT = Path("outputs/risk")

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 75)
print("GROUNDWATER DEPLETION RISK SCREENING")
print("=" * 75)

df = pd.read_parquet(
    FORECAST / "all_groundwater_forecasts.parquet"
)

trend_ds = xr.open_dataset(
    ROOT / "groundwater_trend_map.nc"
)

trend = (
    trend_ds["groundwater_trend_cm_year"]
    .to_dataframe()
    .reset_index()
    .dropna()
)

trend = trend[
    ["lat", "lon", "groundwater_trend_cm_year"]
]

df = df.merge(
    trend,
    on=["lat", "lon"],
    how="left",
    validate="many_to_one"
)

assert len(df) == 4432

assert df[
    "groundwater_trend_cm_year"
].notna().all()

trend_ds.close()

# COMPONENT 1:
# Negative groundwater storage anomaly.
# Maximum contribution: 35 points.
# Saturates at -50 cm.

df["storage_score"] = (
    np.clip(
        -df["predicted_gwsa_cm"] / 50,
        0, 1
    ) * 35
)

# COMPONENT 2:
# Historical groundwater depletion trend.
# Maximum contribution: 35 points.
# Saturates at -3 cm/year.

df["trend_score"] = (
    np.clip(
        -df["groundwater_trend_cm_year"] / 3,
        0, 1
    ) * 35
)

# COMPONENT 3:
# Predicted groundwater decline.
# Maximum contribution: 20 points.
# Saturates at -20 cm.

df["decline_score"] = (
    np.clip(
        -df["predicted_change_cm"] / 20,
        0, 1
    ) * 20
)

# COMPONENT 4:
# Forecast interval entirely below
# the historical reference level.
# Maximum contribution: 10 points.

df["uncertainty_score"] = np.where(
    df["upper_90"] < 0,
    10.0,
    0.0
)

df["risk_score"] = (
    df["storage_score"]
    + df["trend_score"]
    + df["decline_score"]
    + df["uncertainty_score"]
).clip(0, 100)

labels = [
    "Very Low",
    "Low",
    "Moderate",
    "High",
    "Very High"
]

df["risk_category"] = pd.cut(
    df["risk_score"],
    bins=[0, 20, 40, 60, 80, 101],
    labels=labels,
    right=False,
    include_lowest=True
)

df["risk_code"] = (
    df["risk_category"].cat.codes + 1
)

# Additional forecast interpretation flags.

df["negative_storage_forecast"] = (
    df["predicted_gwsa_cm"] < 0
)

df["historical_depletion"] = (
    df["groundwater_trend_cm_year"] < 0
)

df["forecast_decline"] = (
    df["predicted_change_cm"] < 0
)

df["interval_below_reference"] = (
    df["upper_90"] < 0
)

df["interval_below_current"] = (
    df["upper_90"]
    < df["groundwater_anomaly_cm"]
)

df["persistent_depletion_signal"] = (
    df["negative_storage_forecast"]
    & df["historical_depletion"]
    & df["forecast_decline"]
)

assert df["risk_score"].between(
    0, 100
).all()

assert df["risk_category"].notna().all()

assert not df.duplicated(
    ["grid_id", "horizon_months"]
).any()

summary = []

for horizon in [1, 3, 6, 12]:

    subset = df[
        df["horizon_months"] == horizon
    ].copy()

    assert len(subset) == 1108

    subset.to_csv(
        OUT / f"groundwater_risk_{horizon}m.csv",
        index=False
    )

    subset.to_parquet(
        OUT / f"groundwater_risk_{horizon}m.parquet",
        index=False
    )

    counts = (
        subset["risk_category"]
        .value_counts()
        .reindex(labels, fill_value=0)
    )

    weights = np.cos(
        np.deg2rad(subset["lat"])
    )

    mean_score = np.average(
        subset["risk_score"],
        weights=weights
    )

    print("\n" + "=" * 75)
    print("FORECAST HORIZON:", horizon)
    print("TARGET DATE:",
          subset["target_date"].iloc[0])

    print("\nRISK DISTRIBUTION:")

    for label in labels:

        count = int(counts[label])

        print(
            f"{label:12s}: {count:4d} cells "
            f"({count / len(subset) * 100:.2f}%)"
        )

        summary.append({
            "horizon_months": horizon,
            "target_date":
                subset["target_date"].iloc[0],
            "risk_category": label,
            "grid_cells": count,
            "percentage":
                count / len(subset) * 100,
            "mean_risk_score": mean_score
        })

    print("\nMean risk score:",
          round(mean_score, 4))

    print("Persistent depletion signals:",
          subset[
              "persistent_depletion_signal"
          ].sum())

    print("90% interval below reference:",
          subset[
              "interval_below_reference"
          ].sum())

    print("90% interval below current anomaly:",
          subset[
              "interval_below_current"
          ].sum())

    hotspots = subset.nlargest(
        25, "risk_score"
    )

    hotspots.to_csv(
        OUT / f"groundwater_hotspots_{horizon}m.csv",
        index=False
    )

df.to_parquet(
    OUT / "all_groundwater_risk.parquet",
    index=False
)

df.to_csv(
    OUT / "all_groundwater_risk.csv",
    index=False
)

report = pd.DataFrame(summary)

report.to_csv(
    OUT / "groundwater_risk_summary.csv",
    index=False
)

print("\n" + "=" * 75)
print("FINAL GROUNDWATER RISK SUMMARY")

print(
    report.round(4).to_string(index=False)
)

print("\nTotal classified records:", len(df))
print("Output directory:", OUT.resolve())

print("\nALL GROUNDWATER RISK CLASSIFICATIONS COMPLETED")
