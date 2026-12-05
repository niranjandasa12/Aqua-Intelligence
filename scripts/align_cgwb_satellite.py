from pathlib import Path
import pandas as pd
import numpy as np
import xarray as xr

ROOT = Path("datasets/processed")
CGWB = ROOT / "cgwb"
OUT = Path("outputs/validation")

OUT.mkdir(parents=True, exist_ok=True)

SEASONS = [1, 5, 8, 11]

print("=" * 70)
print("CGWB AND SATELLITE SPATIAL-TEMPORAL ALIGNMENT")
print("=" * 70)

# Load existing satellite groundwater estimates.

ds = xr.open_dataset(
    ROOT / "groundwater_anomaly.nc"
).load()

gws = ds["groundwater_anomaly_cm"].transpose(
    "time", "lat", "lon"
)

mask = ds["common_mask"]

latitudes = ds["lat"].values
longitudes = ds["lon"].values

print("Satellite dimensions:", dict(ds.sizes))
print("Valid satellite cells:", int(mask.sum().item()))

# Select seasonal observations.

seasonal = gws.sel(
    time=gws.time.dt.month.isin(SEASONS)
)

# Recalculate the reference period using
# equally weighted seasonal means.

baseline = seasonal.sel(
    time=slice("2004-01-01", "2009-12-31")
)

seasonal_means = baseline.groupby(
    "time.month"
).mean("time", skipna=True)

seasonal_counts = baseline.groupby(
    "time.month"
).count("time")

reference = seasonal_means.mean(
    "month", skipna=False
)

reference = reference.where(
    (seasonal_counts >= 2).all("month")
)

satellite_anomaly = (
    seasonal - reference
).where(mask == 1)

satellite_anomaly.name = "satellite_gwsa_cm"

satellite_df = (
    satellite_anomaly
    .to_dataframe()
    .reset_index()
    .rename(columns={
        "time": "date",
        "lat": "grid_lat",
        "lon": "grid_lon"
    })
)

satellite_df = satellite_df.dropna(
    subset=["satellite_gwsa_cm"]
)

satellite_df["date"] = (
    pd.to_datetime(satellite_df["date"])
    .dt.to_period("M")
    .dt.to_timestamp()
)

satellite_df = satellite_df[
    [
        "date",
        "grid_lat",
        "grid_lon",
        "satellite_gwsa_cm"
    ]
]

assert not satellite_df.duplicated(
    ["date", "grid_lat", "grid_lon"]
).any()

print("Valid seasonal satellite records:",
      len(satellite_df))

satellite_df.to_parquet(
    CGWB / "seasonal_satellite_gwsa.parquet",
    index=False
)

# Assign wells to their nearest grid centres.

def nearest_grid(values, coordinates):

    values = np.asarray(values)

    indices = np.abs(
        values[:, None] - coordinates[None, :]
    ).argmin(axis=1)

    return coordinates[indices]


valid_cells = (
    mask.to_dataframe(name="valid")
    .reset_index()
    .rename(columns={
        "lat": "grid_lat",
        "lon": "grid_lon"
    })
)

valid_cells = valid_cells[
    valid_cells["valid"] == 1
][["grid_lat", "grid_lon"]]

summary = []

for name in [
    "unconfined_dug_wells",
    "all_suitable_dug_wells"
]:

    print("\n" + "=" * 70)
    print("ALIGNING:", name)

    wells = pd.read_parquet(
        CGWB / f"{name}_gwsa.parquet"
    )

    wells["date"] = pd.to_datetime(wells["date"])

    locations = wells[
        ["well_id", "latitude", "longitude"]
    ].drop_duplicates("well_id").copy()

    original_wells = len(locations)

    locations["grid_lat"] = nearest_grid(
        locations["latitude"],
        latitudes
    )

    locations["grid_lon"] = nearest_grid(
        locations["longitude"],
        longitudes
    )

    # Ensure locations fall inside grid boundaries.

    locations = locations[
        (locations["latitude"]
         - locations["grid_lat"]).abs().le(0.25)

        &

        (locations["longitude"]
         - locations["grid_lon"]).abs().le(0.25)
    ]

    locations = locations.merge(
        valid_cells,
        on=["grid_lat", "grid_lon"],
        how="inner",
        validate="many_to_one"
    )

    print("Original eligible wells:", original_wells)
    print("Spatially matched wells:", len(locations))
    print("Excluded wells:",
          original_wells - len(locations))

    locations.to_parquet(
        CGWB / f"{name}_grid_locations.parquet",
        index=False
    )

    aligned = wells.merge(
        locations[
            ["well_id", "grid_lat", "grid_lon"]
        ],
        on="well_id",
        how="inner",
        validate="many_to_one"
    )

    matched = aligned.merge(
        satellite_df,
        on=["date", "grid_lat", "grid_lon"],
        how="inner",
        validate="many_to_one"
    )

    assert not matched.duplicated(
        ["well_id", "date"]
    ).any()

    matched["difference_cm"] = (
        matched["satellite_gwsa_cm"]
        - matched["well_gwsa_cm"]
    )

    matched.to_parquet(
        CGWB / f"{name}_matched_observations.parquet",
        index=False
    )

    # Aggregate monitoring wells within each cell.

    grid = matched.groupby(
        ["date", "grid_lat", "grid_lon"],
        as_index=False
    ).agg(
        well_gwsa_cm=("well_gwsa_cm", "mean"),
        median_well_gwsa_cm=("well_gwsa_cm", "median"),
        satellite_gwsa_cm=("satellite_gwsa_cm", "first"),
        well_count=("well_id", "nunique"),
        well_std_cm=("well_gwsa_cm", "std")
    )

    grid["difference_cm"] = (
        grid["satellite_gwsa_cm"]
        - grid["well_gwsa_cm"]
    )

    grid.to_parquet(
        CGWB / f"{name}_grid_comparison.parquet",
        index=False
    )

    unique_cells = grid[
        ["grid_lat", "grid_lon"]
    ].drop_duplicates()

    print("\nALIGNMENT RESULTS")
    print("Temporally matched wells:",
          matched["well_id"].nunique())

    print("Matched well observations:", len(matched))
    print("Unique satellite grid cells:", len(unique_cells))
    print("Grid-month comparisons:", len(grid))
    print("First matched date:", matched["date"].min())
    print("Last matched date:", matched["date"].max())

    print("\nWELLS PER GRID-MONTH:")
    print(grid["well_count"].describe())

    print("Grid-months with >= 3 wells:",
          (grid["well_count"] >= 3).sum())

    print("Grid-months with >= 5 wells:",
          (grid["well_count"] >= 5).sum())

    print("\nDIFFERENCE STATISTICS (cm):")
    print(grid["difference_cm"].describe())

    summary.append({
        "dataset": name,
        "original_wells": original_wells,
        "spatially_matched_wells": len(locations),
        "temporally_matched_wells":
            matched["well_id"].nunique(),
        "matched_observations": len(matched),
        "unique_grid_cells": len(unique_cells),
        "grid_month_comparisons": len(grid),
        "grid_months_min_3_wells":
            (grid["well_count"] >= 3).sum(),
        "grid_months_min_5_wells":
            (grid["well_count"] >= 5).sum(),
        "first_date": matched["date"].min(),
        "last_date": matched["date"].max()
    })

    print("\nSTATUS: ALIGNMENT SUCCESSFUL")

report = pd.DataFrame(summary)

report.to_csv(
    OUT / "cgwb_satellite_alignment_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL ALIGNMENT SUMMARY")
print(report.to_string(index=False))

ds.close()

print("\nALL CGWB-SATELLITE ALIGNMENTS COMPLETED")
