from pathlib import Path
import xarray as xr
import numpy as np
import pandas as pd

PROCESSED = Path("datasets/processed")

print("=" * 60)
print("GROUNDWATER FEATURE ENGINEERING")
print("=" * 60)

# Load groundwater dataset
with xr.open_dataset(
    PROCESSED / "groundwater_anomaly.nc"
) as source:
    ds = source.load()

variables = [
    "groundwater_anomaly_cm",
    "rainfall_mm",
    "temperature_c",
    "grace_observed",
    "common_mask"
]

df = ds[variables].to_dataframe().reset_index()

df = df[df["common_mask"] == 1].copy()
df = df.rename(columns={"time": "date"})
df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    ["lat", "lon", "date"]
).reset_index(drop=True)

print("Original records:", len(df))

# Geographical identifiers
df["grid_id"] = df.groupby(
    ["lat", "lon"], sort=True
).ngroup()

assert not df.duplicated(
    ["grid_id", "date"]
).any()

assert (
    df.groupby("grid_id").size() == 288
).all()

print("Unique grids:", df["grid_id"].nunique())

# Temporal features
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

df["month_sin"] = np.sin(
    2 * np.pi * (df["month"] - 1) / 12
)

df["month_cos"] = np.cos(
    2 * np.pi * (df["month"] - 1) / 12
)

df["monsoon"] = df["month"].isin(
    [6, 7, 8, 9]
).astype("int8")

# Groundwater lag features
gws = df.groupby("grid_id")[
    "groundwater_anomaly_cm"
]

for lag in [1, 2, 3, 6, 12]:

    name = f"gws_lag_{lag}"
    df[name] = gws.shift(lag)

    df[f"{name}_available"] = (
        df[name].notna().astype("int8")
    )

    print("Generated:", name)

# Climate lag features
for variable in ["rainfall_mm", "temperature_c"]:

    grouped = df.groupby("grid_id")[variable]

    for lag in [1, 3, 6, 12]:

        name = f"{variable}_lag_{lag}"
        df[name] = grouped.shift(lag)

        print("Generated:", name)

# Groundwater rolling statistics
for window in [3, 6, 12]:

    df[f"gws_rolling_mean_{window}"] = (
        gws.transform(
            lambda x: x.shift(1).rolling(
                window,
                min_periods=window
            ).mean()
        )
    )

    df[f"gws_rolling_std_{window}"] = (
        gws.transform(
            lambda x: x.shift(1).rolling(
                window,
                min_periods=window
            ).std()
        )
    )

    print("Generated rolling features:", window)

# Cumulative rainfall
rainfall = df.groupby("grid_id")["rainfall_mm"]

for window in [3, 6, 12]:

    df[f"rainfall_cumulative_{window}"] = (
        rainfall.transform(
            lambda x: x.shift(1).rolling(
                window,
                min_periods=window
            ).sum()
        )
    )

# Rolling temperature
temperature = df.groupby("grid_id")["temperature_c"]

for window in [3, 6, 12]:

    df[f"temperature_mean_{window}"] = (
        temperature.transform(
            lambda x: x.shift(1).rolling(
                window,
                min_periods=window
            ).mean()
        )
    )

# Groundwater changes
df["gws_monthly_change"] = (
    df["groundwater_anomaly_cm"]
    - df["gws_lag_1"]
)

df["gws_annual_change"] = (
    df["groundwater_anomaly_cm"]
    - df["gws_lag_12"]
)

# Future forecasting targets
for horizon in [1, 3, 6, 12]:

    df[f"target_gws_{horizon}m"] = (
        gws.shift(-horizon)
    )

    df[f"target_date_{horizon}m"] = (
        df["date"] + pd.DateOffset(months=horizon)
    )

    print("Generated target:", horizon, "months")

# Optimize memory usage
float_columns = df.select_dtypes(
    include=["float64", "float32"]
).columns

df[float_columns] = df[float_columns].astype(
    "float32"
)

df["grid_id"] = df["grid_id"].astype("int32")
df["year"] = df["year"].astype("int16")
df["month"] = df["month"].astype("int8")

# Save machine learning dataset
output = PROCESSED / "groundwater_features.parquet"

df.to_parquet(
    output,
    index=False,
    compression="snappy"
)

# Feature quality report
report = pd.DataFrame({
    "feature": df.columns,
    "valid_records": df.notna().sum().values,
    "missing_records": df.isna().sum().values,
    "missing_percentage": (
        df.isna().mean().values * 100
    ).round(4)
})

report.to_csv(
    PROCESSED / "feature_quality_report.csv",
    index=False
)

print("\n" + "=" * 60)
print("FEATURE ENGINEERING COMPLETED")
print("=" * 60)

print("Total records:", len(df))
print("Total columns:", len(df.columns))
print("Unique grids:", df["grid_id"].nunique())
print("Start date:", df["date"].min())
print("End date:", df["date"].max())

print("\nAvailable prediction targets:")

for horizon in [1, 3, 6, 12]:

    target = f"target_gws_{horizon}m"

    print(
        target,
        "| Valid:", df[target].notna().sum(),
        "| Missing:", df[target].isna().sum()
    )

print("\nDataset memory usage:",
      round(df.memory_usage(deep=True).sum()
            / 1024**2, 2), "MB")

print("Saved:", output)

print("File size:",
      round(output.stat().st_size / 1024**2, 2),
      "MB")

print("\nSTATUS: FEATURE ENGINEERING SUCCESSFUL")
