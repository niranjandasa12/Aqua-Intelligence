from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
import geopandas as gpd

from matplotlib.colors import TwoSlopeNorm

ROOT = Path("datasets/processed/cgwb")
VAL = Path("outputs/validation")
OUT = Path("outputs/graphs/validation")

OUT.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12
})

generated = []

print("=" * 70)
print("INDEPENDENT VALIDATION VISUALIZATION")
print("=" * 70)


def save(fig, filename):

    fig.tight_layout()

    path = OUT / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    generated.append(filename)

    print("Generated:", filename)


india = gpd.read_file(
    "datasets/boundaries/india_boundary.geojson"
)

primary = pd.read_csv(
    VAL / "primary_validation_metrics.csv"
)

regional = pd.read_csv(
    VAL / "individual_region_metrics.csv"
)

regional = regional[
    (regional["dataset"] == "unconfined_dug_wells")
    & (regional["scale"] == "3deg")
    & (regional["minimum_wells"] == 3)
].copy()

combined = pd.read_csv(
    VAL / "unconfined_dug_wells_combined_min1.csv",
    parse_dates=["date"]
)

extended = pd.read_csv(
    VAL / "extended_groundwater_timeseries.csv",
    parse_dates=["date"]
)

extended_metrics = pd.read_csv(
    VAL / "extended_validation_metrics.csv"
)

locations = pd.read_parquet(
    ROOT / "unconfined_dug_wells_grid_locations.parquet"
)

grid = pd.read_parquet(
    ROOT / "unconfined_dug_wells_grid_comparison.parquet"
)

regions = pd.read_parquet(
    ROOT / "unconfined_dug_wells_3deg_min3.parquet"
)

regions["date"] = pd.to_datetime(regions["date"])


# GRAPH 1: Groundwater monitoring well distribution.

fig, ax = plt.subplots(figsize=(9, 10))

india.plot(
    ax=ax,
    color="#f1f5f9",
    edgecolor="black"
)

ax.scatter(
    locations["longitude"],
    locations["latitude"],
    s=5,
    alpha=0.55,
    color="royalblue",
    label="CGWB monitoring wells"
)

ax.set_title(
    "Spatial Distribution of Groundwater Monitoring Wells"
)

ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.legend(loc="lower left")

save(fig, "01_monitoring_well_distribution.png")


# GRAPH 2: Regional Pearson correlation map.

fig, ax = plt.subplots(figsize=(9, 10))

india.plot(
    ax=ax,
    color="#f1f5f9",
    edgecolor="black"
)

sc = ax.scatter(
    regional["region_lon"],
    regional["region_lat"],
    c=regional["Pearson_R"],
    cmap="RdYlGn",
    vmin=-1,
    vmax=1,
    s=180,
    edgecolor="black",
    linewidth=0.5
)

fig.colorbar(
    sc, ax=ax,
    label="Pearson correlation",
    shrink=0.7
)

ax.set_title(
    "Regional Satellite–Groundwater Correlation"
)

ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")

save(fig, "02_regional_correlation_map.png")


# GRAPH 3: Regional RMSE map.

fig, ax = plt.subplots(figsize=(9, 10))

india.plot(
    ax=ax,
    color="#f1f5f9",
    edgecolor="black"
)

sc = ax.scatter(
    regional["region_lon"],
    regional["region_lat"],
    c=regional["RMSE_cm"],
    cmap="YlOrRd",
    s=180,
    edgecolor="black",
    linewidth=0.5
)

fig.colorbar(
    sc, ax=ax,
    label="RMSE (cm)",
    shrink=0.7
)

ax.set_title(
    "Regional Groundwater Estimation Deviations"
)

ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")

save(fig, "03_regional_rmse_map.png")


# GRAPH 4: Regional trend direction agreement.

fig, ax = plt.subplots(figsize=(9, 10))

india.plot(
    ax=ax,
    color="#f1f5f9",
    edgecolor="black"
)

for value, color, label in [
    (1, "forestgreen", "Trend agreement"),
    (0, "crimson", "Trend disagreement")
]:

    subset = regional[
        regional["Trend_direction_agreement"] == value
    ]

    ax.scatter(
        subset["region_lon"],
        subset["region_lat"],
        color=color,
        s=140,
        edgecolor="black",
        label=label
    )

ax.set_title(
    "Regional Groundwater Trend Direction Agreement"
)

ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.legend(loc="lower left")

save(fig, "04_trend_agreement_map.png")


# GRAPH 5: Regional correlation distribution.

fig, ax = plt.subplots(figsize=(10, 6))

ax.hist(
    regional["Pearson_R"].dropna(),
    bins=np.linspace(-1, 1, 21),
    color="steelblue",
    edgecolor="white"
)

ax.axvline(
    regional["Pearson_R"].median(),
    color="darkorange",
    linestyle="--",
    label="Median correlation"
)

ax.axvline(
    0,
    color="black",
    linestyle=":"
)

ax.set_xlim(-1, 1)
ax.set_xlabel("Pearson correlation")
ax.set_ylabel("Number of regions")

ax.set_title(
    "Distribution of Regional Groundwater Correlations"
)

ax.legend()

save(fig, "05_correlation_distribution.png")


# GRAPH 6: Multi-scale correlation comparison.

fig, ax = plt.subplots(figsize=(10, 6))

sns.barplot(
    data=primary,
    x="scale",
    y="Pearson_R",
    hue="minimum_wells",
    order=["0p5deg", "1deg", "3deg"],
    ax=ax
)

ax.set_xlabel("Spatial aggregation scale")
ax.set_ylabel("Pearson correlation")
ax.set_title("Multi-Scale Groundwater Validation")
ax.legend(title="Minimum wells per cell")

save(fig, "06_multiscale_correlation.png")


# GRAPH 7: Multi-scale RMSE comparison.

fig, ax = plt.subplots(figsize=(10, 6))

sns.barplot(
    data=primary,
    x="scale",
    y="RMSE_cm",
    hue="minimum_wells",
    order=["0p5deg", "1deg", "3deg"],
    ax=ax
)

ax.set_xlabel("Spatial aggregation scale")
ax.set_ylabel("RMSE (cm)")
ax.set_title("Multi-Scale Groundwater Estimation Error")
ax.legend(title="Minimum wells per cell")

save(fig, "07_multiscale_rmse.png")


# GRAPH 8: Combined monitored-area comparison.

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(
    combined["date"],
    combined["well_gwsa_cm"],
    label="CGWB well-derived GWSA",
    color="forestgreen",
    marker="o",
    markersize=3
)

ax.plot(
    combined["date"],
    combined["satellite_gwsa_cm"],
    label="Satellite-derived GWSA",
    color="royalblue",
    marker="o",
    markersize=3
)

ax.axhline(0, color="black", linewidth=0.8)

ax.set_ylabel("Groundwater storage anomaly (cm)")
ax.set_xlabel("Year")

ax.set_title(
    "Groundwater Storage Comparison: Matched Monitored Area"
)

ax.legend()

save(fig, "08_combined_groundwater_comparison.png")


# GRAPH 9: Regional satellite vs well scatter plot.

fig, ax = plt.subplots(figsize=(8, 8))

x = regions["well_gwsa_cm"]
y = regions["satellite_gwsa_cm"]

ax.scatter(
    x, y,
    alpha=0.3,
    s=14,
    color="steelblue"
)

lower = min(x.min(), y.min())
upper = max(x.max(), y.max())

ax.plot(
    [lower, upper],
    [lower, upper],
    color="crimson",
    linestyle="--",
    label="Perfect agreement"
)

ax.set_xlim(lower, upper)
ax.set_ylim(lower, upper)
ax.set_aspect("equal", adjustable="box")

ax.set_xlabel("Well-derived GWSA (cm)")
ax.set_ylabel("Satellite-derived GWSA (cm)")

ax.set_title(
    "Regional Satellite and Ground-Based Agreement"
)

ax.legend()

save(fig, "09_groundwater_scatter_comparison.png")


# GRAPH 10: Extended standardized time series.

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(
    extended["date"],
    extended["well_level_anomaly_m_zscore"],
    color="forestgreen",
    label="Standardized well-level anomaly"
)

ax.plot(
    extended["date"],
    extended["satellite_gwsa_cm_zscore"],
    color="royalblue",
    label="Standardized satellite GWSA"
)

ax.axvspan(
    pd.Timestamp("2023-01-01"),
    pd.Timestamp("2024-12-31"),
    color="orange",
    alpha=0.12,
    label="Extended validation period"
)

ax.axhline(0, color="black", linewidth=0.8)

ax.set_ylabel("Standardized anomaly")
ax.set_xlabel("Year")

ax.set_title(
    "Extended Groundwater Validation Through 2024"
)

ax.legend()

save(fig, "10_extended_groundwater_timeseries.png")


# GRAPH 11: Extended validation correlations.

plot_data = extended_metrics.melt(
    id_vars=["period"],
    value_vars=[
        "Pearson_R",
        "Spearman_R",
        "Deseasonalized_R"
    ],
    var_name="Metric",
    value_name="Correlation"
)

fig, ax = plt.subplots(figsize=(11, 6))

sns.barplot(
    data=plot_data,
    x="period",
    y="Correlation",
    hue="Metric",
    ax=ax
)

ax.set_ylim(-1, 1)
ax.set_xlabel("Validation period")
ax.set_ylabel("Correlation")

ax.set_title(
    "Extended Groundwater Validation Performance"
)

ax.legend(title="Evaluation metric")

save(fig, "11_extended_validation_metrics.png")


# GRAPH 12: Regional trend magnitude comparison.

fig, ax = plt.subplots(figsize=(9, 8))

x = regional["Well_trend_cm_year"]
y = regional["Satellite_trend_cm_year"]

ax.scatter(
    x, y,
    c=regional["Pearson_R"],
    cmap="RdYlGn",
    vmin=-1,
    vmax=1,
    s=90,
    edgecolor="black"
)

lower = min(x.min(), y.min())
upper = max(x.max(), y.max())

ax.plot(
    [lower, upper],
    [lower, upper],
    linestyle="--",
    color="gray",
    label="Equal trends"
)

ax.axhline(0, color="black", linewidth=0.8)
ax.axvline(0, color="black", linewidth=0.8)

ax.set_xlabel("Well-derived trend (cm/year)")
ax.set_ylabel("Satellite-derived trend (cm/year)")

ax.set_title(
    "Regional Groundwater Trend Magnitude Comparison"
)

fig.colorbar(
    ax.collections[0],
    ax=ax,
    label="Pearson correlation"
)

ax.legend()

save(fig, "12_regional_trend_comparison.png")


print("\n" + "=" * 70)
print("TOTAL VALIDATION GRAPHS:", len(generated))
print("GRAPH DIRECTORY:", OUT.resolve())

print("\nALL VALIDATION GRAPHS COMPLETED")
