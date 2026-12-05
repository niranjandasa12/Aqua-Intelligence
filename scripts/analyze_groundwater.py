from pathlib import Path
import xarray as xr
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import linregress

ROOT = Path.cwd()
GRAPHS = ROOT / "outputs/graphs"
PROCESSED = ROOT / "datasets/processed"

GRAPHS.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 60)
print("GROUNDWATER EXPLORATORY DATA ANALYSIS")
print("=" * 60)

with xr.open_dataset(
    PROCESSED / "groundwater_anomaly.nc"
) as source:
    ds = source.load()

india = gpd.read_file(
    ROOT / "datasets/boundaries/india_boundary.geojson"
)

gws = ds["groundwater_anomaly_cm"]
mask = ds["common_mask"].astype(bool)

# Latitude-based area weights
weights = np.cos(
    np.deg2rad(ds.lat)
).broadcast_like(mask)

weights = weights.where(mask, 0)

def regional_mean(data):
    return data.weighted(weights).mean(
        dim=["lat", "lon"]
    )

def save_graph(name):
    plt.tight_layout()
    plt.savefig(
        GRAPHS / name,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()
    print("Generated:", name)

# --------------------------------------------------
# 1. Create regional time series
# --------------------------------------------------

variables = [
    "groundwater_anomaly_cm",
    "tws_anomaly_cm",
    "soil_moisture_anomaly_cm",
    "snow_water_anomaly_cm",
    "canopy_water_anomaly_cm",
    "rainfall_mm",
    "temperature_c"
]

regional = pd.DataFrame({
    var: regional_mean(ds[var]).values
    for var in variables
}, index=pd.DatetimeIndex(ds.time.values))

regional.index.name = "date"

regional["grace_observed"] = (
    ds["grace_observed"].values
)

regional.to_csv(
    PROCESSED / "groundwater_timeseries.csv"
)

series = regional["groundwater_anomaly_cm"]

# Actual elapsed time, not observation index
years = (
    regional.index.year +
    (regional.index.month - 1) / 12
)

# Remove monthly climatology before trend estimation
climatology = series.groupby(
    series.index.month
).transform("mean")

deseasonalized = series - climatology

valid = deseasonalized.notna()

trend = linregress(
    years[valid],
    deseasonalized[valid]
)

print("\nREGIONAL GROUNDWATER STATISTICS")
print("Mean:", round(series.mean(), 4), "cm")
print("Minimum:", round(series.min(), 4), "cm")
print("Maximum:", round(series.max(), 4), "cm")

print(
    "Deseasonalized trend:",
    round(trend.slope, 4),
    "cm/year"
)

# --------------------------------------------------
# 2. Historical groundwater trend
# --------------------------------------------------

plt.figure(figsize=(15, 6))

plt.plot(
    regional.index,
    series,
    label="Groundwater anomaly",
    color="royalblue",
    linewidth=1.2
)

plt.plot(
    regional.index,
    series.rolling(
        12, min_periods=12
    ).mean(),
    color="darkorange",
    linewidth=2,
    label="12-month rolling mean"
)

plt.axhline(0, color="black", linewidth=0.8)

plt.title(
    "Historical Groundwater Storage Anomaly "
    "(2002–2026)"
)

plt.xlabel("Year")
plt.ylabel("Groundwater anomaly (cm)")
plt.legend()

save_graph("01_groundwater_historical_trend.png")

# --------------------------------------------------
# 3. Annual groundwater anomaly
# --------------------------------------------------

annual = series.resample("YS").agg(
    ["mean", "count"]
)

# Exclude incomplete calendar years
complete = annual.loc[
    annual["count"] == 12, "mean"
]

plt.figure(figsize=(14, 6))

colors = [
    "seagreen" if value >= 0 else "indianred"
    for value in complete
]

plt.bar(
    complete.index.year,
    complete.values,
    color=colors
)

plt.axhline(0, color="black", linewidth=0.8)
plt.title("Annual Groundwater Anomaly: Complete Years")
plt.xlabel("Year")
plt.ylabel("Mean groundwater anomaly (cm)")
plt.xticks(complete.index.year, rotation=45)

save_graph("02_annual_groundwater_anomaly.png")

annual.to_csv(
    PROCESSED / "annual_groundwater_statistics.csv"
)

# --------------------------------------------------
# 4. Seasonal groundwater analysis
# --------------------------------------------------

seasonal = series.groupby(
    series.index.month
).agg(["mean", "std", "count"])

months = [
    "Jan", "Feb", "Mar", "Apr",
    "May", "Jun", "Jul", "Aug",
    "Sep", "Oct", "Nov", "Dec"
]

plt.figure(figsize=(12, 6))

plt.plot(
    months,
    seasonal["mean"],
    marker="o",
    color="royalblue",
    linewidth=2
)

plt.fill_between(
    months,
    seasonal["mean"] - seasonal["std"],
    seasonal["mean"] + seasonal["std"],
    alpha=0.2,
    color="royalblue",
    label="Mean ± 1 standard deviation"
)

plt.axhline(0, color="black", linewidth=0.8)
plt.title("Seasonal Groundwater Storage Pattern")
plt.ylabel("Groundwater anomaly (cm)")
plt.legend()

save_graph("03_seasonal_groundwater_pattern.png")

# --------------------------------------------------
# 5. Groundwater distribution
# --------------------------------------------------

values = gws.values.flatten()
values = values[np.isfinite(values)]

plt.figure(figsize=(11, 6))

sns.histplot(
    values,
    bins=80,
    kde=True,
    color="steelblue"
)

plt.axvline(
    values.mean(),
    color="red",
    linestyle="--",
    label="Mean"
)

plt.title("Distribution of Groundwater Anomalies")
plt.xlabel("Groundwater anomaly (cm)")
plt.ylabel("Grid-month frequency")
plt.legend()

save_graph("04_groundwater_distribution.png")

# --------------------------------------------------
# 6. Spatial groundwater trend map
# --------------------------------------------------

monthly_climatology = gws.groupby(
    "time.month"
).mean("time", skipna=True)

adjusted = (
    gws.groupby("time.month")
    - monthly_climatology
)

trend_map = np.full(
    (ds.sizes["lat"], ds.sizes["lon"]),
    np.nan
)

for i in range(ds.sizes["lat"]):
    for j in range(ds.sizes["lon"]):

        if not mask.values[i, j]:
            continue

        y = adjusted.values[:, i, j]
        good = np.isfinite(y)

        if good.sum() >= 120:
            trend_map[i, j] = linregress(
                years[good], y[good]
            ).slope

spatial_trend = xr.DataArray(
    trend_map,
    dims=["lat", "lon"],
    coords={
        "lat": ds.lat,
        "lon": ds.lon
    },
    name="groundwater_trend_cm_year"
)

spatial_trend.attrs["units"] = "cm/year"

spatial_trend.to_netcdf(
    PROCESSED / "groundwater_trend_map.nc"
)

limit = float(
    np.nanmax(np.abs(trend_map))
)

fig, ax = plt.subplots(figsize=(10, 10))

spatial_trend.plot(
    ax=ax,
    cmap="RdBu",
    vmin=-limit,
    vmax=limit,
    cbar_kwargs={
        "label": "Groundwater trend (cm/year)"
    }
)

india.boundary.plot(
    ax=ax,
    color="black",
    linewidth=0.7
)

ax.set_xlim(68, 98)
ax.set_ylim(8, 38)
ax.set_aspect("equal")

ax.set_title(
    "Deseasonalized Groundwater Storage Trends"
)

save_graph("05_groundwater_depletion_map.png")

# --------------------------------------------------
# 7. Latest groundwater anomaly map
# --------------------------------------------------

latest = gws.dropna(
    dim="time", how="all"
).isel(time=-1)

latest_date = pd.Timestamp(
    latest.time.values
)

limit = float(abs(latest).max())

fig, ax = plt.subplots(figsize=(10, 10))

latest.plot(
    ax=ax,
    cmap="RdBu",
    vmin=-limit,
    vmax=limit,
    cbar_kwargs={
        "label": "Groundwater anomaly (cm)"
    }
)

india.boundary.plot(
    ax=ax,
    color="black",
    linewidth=0.7
)

ax.set_xlim(68, 98)
ax.set_ylim(8, 38)
ax.set_aspect("equal")

ax.set_title(
    "Groundwater Storage Anomaly: "
    + latest_date.strftime("%B %Y")
)

save_graph("06_latest_groundwater_map.png")

# --------------------------------------------------
# 8. Correlation heatmap
# --------------------------------------------------

correlation = regional[variables].dropna().corr()

plt.figure(figsize=(11, 9))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    square=True
)

plt.title("Regional Environmental Correlations")

save_graph("07_correlation_heatmap.png")

correlation.to_csv(
    PROCESSED / "groundwater_correlations.csv"
)

# --------------------------------------------------
# 9. Water storage component comparison
# --------------------------------------------------

plt.figure(figsize=(15, 7))

for var, label in [
    ("tws_anomaly_cm", "Total water storage"),
    ("groundwater_anomaly_cm", "Groundwater"),
    ("soil_moisture_anomaly_cm", "Soil moisture"),
    ("snow_water_anomaly_cm", "Snow water"),
    ("canopy_water_anomaly_cm", "Canopy water")
]:

    plt.plot(
        regional.index,
        regional[var],
        label=label,
        linewidth=1.2
    )

plt.axhline(0, color="black", linewidth=0.8)
plt.title("Comparison of Water Storage Components")
plt.xlabel("Year")
plt.ylabel("Storage anomaly (cm)")
plt.legend()

save_graph("08_water_storage_components.png")

# --------------------------------------------------
# 10. Summary statistics
# --------------------------------------------------

negative = int(
    (spatial_trend < 0).sum()
)

positive = int(
    (spatial_trend > 0).sum()
)

total = int(spatial_trend.count())

print("\n" + "=" * 60)
print("EXPLORATORY DATA ANALYSIS COMPLETED")
print("=" * 60)

print("Regional calendar months:", len(regional))
print("Observed groundwater months:", series.count())

print("Complete annual records:", len(complete))

print(
    "Regional groundwater trend:",
    round(trend.slope, 4),
    "cm/year"
)

print("Grid cells with negative trends:", negative)
print("Grid cells with positive trends:", positive)

print(
    "Percentage of cells with negative trends:",
    round(negative / total * 100, 2)
)

print(
    "Maximum negative spatial trend:",
    round(float(spatial_trend.min()), 4),
    "cm/year"
)

print(
    "Maximum positive spatial trend:",
    round(float(spatial_trend.max()), 4),
    "cm/year"
)

print("\nGroundwater correlations:")
print(
    correlation["groundwater_anomaly_cm"]
    .round(4)
    .to_string()
)

print("\nLatest observation:", latest_date)

print("\nGenerated 8 research graphs.")
print("Graph folder:", GRAPHS)

