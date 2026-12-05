from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path("datasets/processed/cgwb")
OUT = Path("outputs/validation")

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("EXTENDED GROUNDWATER VALIDATION: 2000-2024")
print("=" * 70)

wells = pd.read_parquet(
    ROOT / "extended_wells_observations.parquet"
)

satellite = pd.read_parquet(
    ROOT / "seasonal_satellite_gwsa.parquet"
)

wells["date"] = pd.to_datetime(wells["date"])
satellite["date"] = pd.to_datetime(satellite["date"])

print("Original wells:", wells["well_id"].nunique())
print("Original observations:", len(wells))

# Select explicitly unconfined wells.

wells = wells[
    wells["aquifer_type"].eq("unconfined")
].copy()

wells["month"] = wells["date"].dt.month

# Calculate seasonally balanced reference depth.

baseline = wells[
    wells["date"].between(
        "2004-01-01",
        "2009-12-31"
    )
]

stats = baseline.groupby(
    ["well_id", "month"]
)["groundwater_depth_m"].agg(
    ["mean", "count"]
).reset_index()

means = stats.pivot(
    index="well_id",
    columns="month",
    values="mean"
).reindex(columns=[1, 5, 8, 11])

counts = stats.pivot(
    index="well_id",
    columns="month",
    values="count"
).reindex(
    columns=[1, 5, 8, 11]
).fillna(0)

eligible = (
    counts.sum(axis=1).ge(12)
    & counts.ge(2).all(axis=1)
)

reference = means.loc[
    eligible
].mean(axis=1)

reference.name = "reference_depth_m"

wells = wells.merge(
    reference.reset_index(),
    on="well_id",
    how="inner",
    validate="many_to_one"
)

# Positive values indicate rising groundwater
# under the provisional depth-below-ground convention.

wells["groundwater_level_anomaly_m"] = (
    wells["reference_depth_m"]
    - wells["groundwater_depth_m"]
)

print("Baseline-eligible wells:",
      wells["well_id"].nunique())

# Match to 0.5-degree satellite cells.

wells["grid_lat"] = (
    np.floor(wells["latitude"] * 2) / 2
    + 0.25
)

wells["grid_lon"] = (
    np.floor(wells["longitude"] * 2) / 2
    + 0.25
)

matched = wells.merge(
    satellite,
    on=["date", "grid_lat", "grid_lon"],
    how="inner",
    validate="many_to_one"
)

matched = matched[
    matched["date"].le("2024-12-31")
].copy()

assert not matched.duplicated(
    ["well_id", "date"]
).any()

print("Matched wells:",
      matched["well_id"].nunique())

print("Matched observations:", len(matched))

print("First matched date:", matched["date"].min())
print("Last matched date:", matched["date"].max())

matched.to_parquet(
    ROOT / "extended_wells_matched.parquet",
    index=False
)

# Aggregate wells within satellite cells.

grid = matched.groupby(
    ["date", "grid_lat", "grid_lon"],
    as_index=False
).agg(
    well_level_anomaly_m=(
        "groundwater_level_anomaly_m", "mean"
    ),
    satellite_gwsa_cm=(
        "satellite_gwsa_cm", "first"
    ),
    well_count=("well_id", "nunique")
)

grid["area_weight"] = np.cos(
    np.deg2rad(grid["grid_lat"])
)

grid.to_parquet(
    ROOT / "extended_grid_comparison.parquet",
    index=False
)

# Construct combined monitored-area time series.

records = []

for date, group in grid.groupby("date"):

    records.append({
        "date": date,
        "well_level_anomaly_m": np.average(
            group["well_level_anomaly_m"],
            weights=group["area_weight"]
        ),
        "satellite_gwsa_cm": np.average(
            group["satellite_gwsa_cm"],
            weights=group["area_weight"]
        ),
        "well_count": group["well_count"].sum(),
        "grid_count": len(group)
    })

series = pd.DataFrame(records)

if series.empty:
    raise RuntimeError("No matched observations found.")

series = series.sort_values("date")
series["month"] = series["date"].dt.month


def correlation(x, y, method="pearson"):

    if len(x) < 3:
        return np.nan

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan

    if method == "pearson":
        return float(pearsonr(x, y).statistic)

    return float(spearmanr(x, y).statistic)


def evaluate(data, label):

    data = data.copy()

    x = data["well_level_anomaly_m"]
    y = data["satellite_gwsa_cm"]

    x_adjusted = x - data.groupby(
        "month"
    )["well_level_anomaly_m"].transform("mean")

    y_adjusted = y - data.groupby(
        "month"
    )["satellite_gwsa_cm"].transform("mean")

    return {
        "period": label,
        "records": len(data),
        "Pearson_R": correlation(x, y),
        "Spearman_R": correlation(
            x, y, method="spearman"
        ),
        "Deseasonalized_R": correlation(
            x_adjusted, y_adjusted
        ),
        "mean_well_count":
            data["well_count"].mean(),
        "mean_grid_count":
            data["grid_count"].mean()
    }


results = []

periods = {
    "full_matched_period": series,

    "2002_2022": series[
        series["date"].lt("2023-01-01")
    ],

    "2023_2024": series[
        series["date"].ge("2023-01-01")
    ]
}

for label, data in periods.items():

    if len(data) >= 3:
        results.append(evaluate(data, label))

# Standardize for visualization only.
# Use the 2004-2009 reference statistics.

ref = series[
    series["date"].between(
        "2004-01-01", "2009-12-31"
    )
]

for col in [
    "well_level_anomaly_m",
    "satellite_gwsa_cm"
]:

    mean = ref[col].mean()
    std = ref[col].std()

    if not np.isfinite(std) or std <= 0:
        raise RuntimeError(
            f"Invalid reference standard deviation: {col}"
        )

    series[f"{col}_zscore"] = (
        series[col] - mean
    ) / std

series.to_csv(
    OUT / "extended_groundwater_timeseries.csv",
    index=False
)

report = pd.DataFrame(results)

report.to_csv(
    OUT / "extended_validation_metrics.csv",
    index=False
)

print("\n" + "=" * 70)
print("EXTENDED VALIDATION RESULTS")
print(report.round(4).to_string(index=False))

print("\nGRID COVERAGE:")
print("Unique matched cells:",
      len(grid[["grid_lat", "grid_lon"]]
          .drop_duplicates()))

print("Matched months:",
      series["date"].nunique())

print("\nEXTENDED GROUNDWATER VALIDATION COMPLETED")
