from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path("datasets/processed/cgwb")
OUT = Path("outputs/validation")

OUT.mkdir(parents=True, exist_ok=True)

DATASETS = [
    "unconfined_dug_wells",
    "all_suitable_dug_wells"
]

summary = []

print("=" * 70)
print("MULTI-SCALE REGIONAL GROUNDWATER COMPARISON")
print("=" * 70)


def weighted_average(group, column):

    return np.average(
        group[column],
        weights=group["area_weight"]
    )


def aggregate_regions(data, scale):

    data = data.copy()

    data["region_lat"] = (
        np.floor((data["grid_lat"] - 8) / scale)
        * scale + 8 + scale / 2
    )

    data["region_lon"] = (
        np.floor((data["grid_lon"] - 68) / scale)
        * scale + 68 + scale / 2
    )

    records = []

    for keys, group in data.groupby(
        ["date", "region_lat", "region_lon"]
    ):

        date, lat, lon = keys

        records.append({
            "date": date,
            "region_lat": lat,
            "region_lon": lon,
            "well_gwsa_cm": weighted_average(
                group, "well_gwsa_cm"
            ),
            "satellite_gwsa_cm": weighted_average(
                group, "satellite_gwsa_cm"
            ),
            "well_count": group["well_count"].sum(),
            "grid_count": len(group)
        })

    return pd.DataFrame(records)


for name in DATASETS:

    print("\n" + "=" * 70)
    print("DATASET:", name)

    df = pd.read_parquet(
        ROOT / f"{name}_grid_comparison.parquet"
    )

    df["date"] = pd.to_datetime(df["date"])

    df["area_weight"] = np.cos(
        np.deg2rad(df["grid_lat"])
    )

    for min_wells in [1, 3, 5]:

        subset = df[
            df["well_count"] >= min_wells
        ].copy()

        if subset.empty:
            continue

        print("\nMinimum wells per cell:", min_wells)
        print("Available grid-months:", len(subset))

        # Local 0.5-degree comparisons.

        local = subset.rename(columns={
            "grid_lat": "region_lat",
            "grid_lon": "region_lon"
        }).copy()

        local["grid_count"] = 1

        scales = {
            "0p5deg": local,
            "1deg": aggregate_regions(subset, 1),
            "3deg": aggregate_regions(subset, 3)
        }

        for scale, regional in scales.items():

            regional["difference_cm"] = (
                regional["satellite_gwsa_cm"]
                - regional["well_gwsa_cm"]
            )

            regional["month"] = (
                regional["date"].dt.month
            )

            regional["year"] = (
                regional["date"].dt.year
            )

            destination = ROOT / (
                f"{name}_{scale}_min{min_wells}.parquet"
            )

            regional.to_parquet(
                destination,
                index=False
            )

            regions = regional[
                ["region_lat", "region_lon"]
            ].drop_duplicates()

            summary.append({
                "dataset": name,
                "scale": scale,
                "minimum_wells": min_wells,
                "regions": len(regions),
                "comparison_records": len(regional),
                "observation_months":
                    regional["date"].nunique(),
                "mean_well_count":
                    regional["well_count"].mean(),
                "mean_grid_count":
                    regional["grid_count"].mean()
            })

            print(
                scale,
                "| Regions:", len(regions),
                "| Records:", len(regional)
            )

        # Overall comparison across matched cells.
        # This is not a complete India-wide average.

        records = []

        for date, group in subset.groupby("date"):

            records.append({
                "date": date,
                "well_gwsa_cm": weighted_average(
                    group, "well_gwsa_cm"
                ),
                "satellite_gwsa_cm": weighted_average(
                    group, "satellite_gwsa_cm"
                ),
                "well_count":
                    group["well_count"].sum(),
                "grid_count": len(group)
            })

        combined = pd.DataFrame(records)

        combined["difference_cm"] = (
            combined["satellite_gwsa_cm"]
            - combined["well_gwsa_cm"]
        )

        combined.to_csv(
            OUT / f"{name}_combined_min{min_wells}.csv",
            index=False
        )

        print("Combined monitored-area months:",
              len(combined))

    # Fixed-cell sensitivity comparison.
    # Retain cells present in every matched month.

    total_months = df["date"].nunique()

    counts = df.groupby(
        ["grid_lat", "grid_lon"]
    )["date"].nunique()

    fixed_cells = counts[
        counts == total_months
    ].reset_index()[
        ["grid_lat", "grid_lon"]
    ]

    fixed = df.merge(
        fixed_cells,
        on=["grid_lat", "grid_lon"],
        how="inner",
        validate="many_to_one"
    )

    print("\nFIXED-CELL SENSITIVITY")
    print("Complete-coverage cells:", len(fixed_cells))

    if not fixed.empty:

        records = []

        for date, group in fixed.groupby("date"):

            records.append({
                "date": date,
                "well_gwsa_cm": weighted_average(
                    group, "well_gwsa_cm"
                ),
                "satellite_gwsa_cm": weighted_average(
                    group, "satellite_gwsa_cm"
                ),
                "well_count":
                    group["well_count"].sum(),
                "grid_count": len(group)
            })

        fixed_series = pd.DataFrame(records)

        fixed_series["difference_cm"] = (
            fixed_series["satellite_gwsa_cm"]
            - fixed_series["well_gwsa_cm"]
        )

        fixed_series.to_csv(
            OUT / f"{name}_fixed_cells.csv",
            index=False
        )

    print("STATUS: REGIONAL COMPARISON COMPLETED")

report = pd.DataFrame(summary)

report.to_csv(
    OUT / "regional_comparison_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL REGIONAL COMPARISON SUMMARY")
print(report.to_string(index=False))

print("\nALL REGIONAL COMPARISONS COMPLETED")
