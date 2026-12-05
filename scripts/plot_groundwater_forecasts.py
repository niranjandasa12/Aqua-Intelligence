from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.patches import Patch, Rectangle
from matplotlib.collections import PatchCollection

import pandas as pd
import numpy as np
import geopandas as gpd

OUT = Path("outputs/maps")
GRAPH = Path("outputs/graphs/forecasts")

(OUT / "forecasts").mkdir(
    parents=True, exist_ok=True
)

(OUT / "risk").mkdir(
    parents=True, exist_ok=True
)

GRAPH.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(
    "outputs/risk/all_groundwater_risk.parquet"
)

india = gpd.read_file(
    "datasets/boundaries/india_boundary.geojson"
)

palette = [
    "#15803d",
    "#84cc16",
    "#eab308",
    "#f97316",
    "#dc2626"
]

labels = [
    "Very Low",
    "Low",
    "Moderate",
    "High",
    "Very High"
]

risk_cmap = colors.ListedColormap(palette)

risk_norm = colors.BoundaryNorm(
    [0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
    risk_cmap.N
)

gwsa_limit = float(
    df["predicted_gwsa_cm"].abs().max()
)

change_limit = float(
    df["predicted_change_cm"].abs().max()
)

gwsa_norm = colors.TwoSlopeNorm(
    vmin=-gwsa_limit,
    vcenter=0,
    vmax=gwsa_limit
)

change_norm = colors.TwoSlopeNorm(
    vmin=-change_limit,
    vcenter=0,
    vmax=change_limit
)

generated = []


def save(fig, path):

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    generated.append(str(path))

    print("Generated:", path)


def create_map(
    data, column, title,
    cmap, norm, label,
    destination, categorical=False
):

    fig, ax = plt.subplots(
        figsize=(9, 10)
    )

    india.plot(
        ax=ax,
        color="#f1f5f9",
        edgecolor="gray",
        linewidth=0.7
    )

    patches = [
        Rectangle(
            (lon - 0.25, lat - 0.25),
            0.5, 0.5
        )
        for lat, lon in zip(
            data["lat"], data["lon"]
        )
    ]

    collection = PatchCollection(
        patches,
        cmap=cmap,
        norm=norm,
        linewidth=0
    )

    collection.set_array(
        data[column].to_numpy(dtype=float)
    )

    ax.add_collection(collection)

    india.boundary.plot(
        ax=ax,
        color="black",
        linewidth=0.5
    )

    if categorical:

        handles = [
            Patch(
                facecolor=color,
                label=name
            )
            for color, name in zip(
                palette, labels
            )
        ]

        ax.legend(
            handles=handles,
            title="Screening category",
            loc="lower left"
        )

    else:

        fig.colorbar(
            collection,
            ax=ax,
            shrink=0.72,
            label=label
        )

    ax.set_xlim(67, 98.5)
    ax.set_ylim(7, 38.5)

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title, fontsize=13)

    ax.set_aspect("equal")

    fig.text(
        0.5, 0.015,
        "Forecast origin: March 2026 | "
        "0.5-degree grid spacing | "
        "Research estimates",
        ha="center",
        fontsize=8
    )

    save(fig, destination)


for horizon in [1, 3, 6, 12]:

    subset = df[
        df["horizon_months"] == horizon
    ].copy()

    date = pd.Timestamp(
        subset["target_date"].iloc[0]
    ).strftime("%B %Y")

    create_map(
        subset,
        "predicted_gwsa_cm",
        f"Predicted Groundwater Storage Anomaly\n{date}",
        "RdBu",
        gwsa_norm,
        "Groundwater anomaly (cm)",
        OUT / "forecasts" /
        f"gwsa_forecast_{horizon}m.png"
    )

    create_map(
        subset,
        "predicted_change_cm",
        f"Predicted Groundwater Change\n{date}",
        "RdBu",
        change_norm,
        "Change from March 2026 (cm)",
        OUT / "forecasts" /
        f"groundwater_change_{horizon}m.png"
    )

    create_map(
        subset,
        "risk_code",
        f"Groundwater Depletion Screening\n{date}",
        risk_cmap,
        risk_norm,
        "Screening category",
        OUT / "risk" /
        f"groundwater_risk_{horizon}m.png",
        categorical=True
    )


# GRAPH 13: Area-weighted groundwater forecasts.

summary = pd.read_csv(
    "outputs/forecasts/future_forecast_summary.csv"
)

summary["target_date"] = pd.to_datetime(
    summary["target_date"]
)

summary = summary.sort_values(
    "target_date"
)

dates = [
    pd.Timestamp("2026-03-01")
] + summary["target_date"].tolist()

values = [
    summary["mean_current_gwsa_cm"].iloc[0]
] + summary["mean_predicted_gwsa_cm"].tolist()

fig, ax = plt.subplots(figsize=(11, 6))

ax.plot(
    dates,
    values,
    marker="o",
    linewidth=2,
    linestyle="--",
    color="royalblue",
    label="Forecast trajectory"
)

ax.scatter(
    dates[0],
    values[0],
    color="black",
    s=80,
    zorder=5,
    label="Observed origin"
)

ax.axhline(
    0, color="gray", linewidth=0.8
)

ax.set_title(
    "Area-Weighted Groundwater Storage Forecast"
)

ax.set_ylabel("Groundwater anomaly (cm)")
ax.set_xlabel("Target date")
ax.grid(alpha=0.25)
ax.legend()

save(
    fig,
    GRAPH / "forecast_trajectory.png"
)


# GRAPH 14: Risk category distribution.

risk = pd.read_csv(
    "outputs/risk/groundwater_risk_summary.csv"
)

pivot = risk.pivot(
    index="horizon_months",
    columns="risk_category",
    values="grid_cells"
).reindex(columns=labels)

fig, ax = plt.subplots(figsize=(10, 6))

pivot.plot(
    kind="bar",
    stacked=True,
    color=palette,
    ax=ax
)

ax.set_title(
    "Groundwater Screening Category Distribution"
)

ax.set_xlabel("Forecast horizon (months)")
ax.set_ylabel("Number of grid cells")
ax.legend(title="Screening category")

plt.xticks(rotation=0)

save(
    fig,
    GRAPH / "risk_distribution.png"
)


# GRAPH 15: Increasing and declining cells.

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(summary))

ax.bar(
    x,
    summary["declining_grid_cells"],
    label="Declining",
    color="#dc2626"
)

ax.bar(
    x,
    summary["increasing_grid_cells"],
    bottom=summary["declining_grid_cells"],
    label="Increasing",
    color="#15803d"
)

ax.set_xticks(
    x,
    ["1 month", "3 months",
     "6 months", "12 months"]
)

ax.set_ylabel("Number of grid cells")

ax.set_title(
    "Predicted Spatial Groundwater Change"
)

ax.legend()

save(
    fig,
    GRAPH / "forecast_change_distribution.png"
)

print("\n" + "=" * 70)
print("TOTAL MAPS AND GRAPHS:", len(generated))
print("ALL FORECAST VISUALIZATIONS COMPLETED")
