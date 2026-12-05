from pathlib import Path
import pandas as pd
import numpy as np
import re

ROOT = Path(
    "datasets/cgwb/"
    "Quality_controlled_groundwater_levels_over_India/Output"
)

OUT = Path("datasets/processed/cgwb")
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "all_wells": ROOT /
    "CGWB_India_filtered_GWLs_ref_sy_2000_2022.csv",

    "dug_wells": ROOT /
    "CGWB_India_filtered_Dug_wells_GWLs_ref_sy_2000_2022.csv",

    "extended_wells": ROOT /
    "Filtered_GWLs_2000_2024/CGWB_filtered_wells_2000_2024.csv"
}

summary = []

for name, path in FILES.items():

    print("\n" + "=" * 70)
    print("PROCESSING:", name)

    df = pd.read_csv(
        path,
        dtype={"Station Code": str},
        low_memory=False
    )

    df.columns = df.columns.str.strip()

    original_wells = len(df)

    date_cols = [
        c for c in df.columns
        if re.fullmatch(
            r"(Jan|May|Aug|Nov)-\d{2,4}",
            c,
            re.IGNORECASE
        )
    ]

    print("Original wells:", original_wells)
    print("Observation columns:", len(date_cols))

    print("\nAQUIFER TYPES:")
    print(df["Aquifer Type"].value_counts(dropna=False))

    print("\nWELL TYPES:")
    print(df["Type of Well"].value_counts(dropna=False))

    print("\nMEASUREMENT UNITS:")
    print(df["Unit"].value_counts(dropna=False))

    df = df.rename(columns={
        "Station Code": "station_code",
        "Station Name": "station_name",
        "Latitude": "latitude",
        "Longitude": "longitude",
        "State": "state",
        "District": "district",
        "Type of Well": "well_type",
        "Aquifer Type": "aquifer_type",
        "Reference_Sy": "specific_yield",
        "Well Depth": "well_depth_m",
        "Unit": "unit"
    })

    for col in ["latitude", "longitude", "well_depth_m"]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    for col in ["well_type", "aquifer_type", "unit"]:
        df[col] = (
            df[col]
            .astype("string")
            .str.strip()
            .str.lower()
        )

    df["aquifer_type"] = df["aquifer_type"].replace(
        {"-": "unknown", "": "unknown"}
    ).fillna("unknown")

    df = df[
        df["latitude"].between(8, 38)
        & df["longitude"].between(68, 98)
        & df["unit"].eq("m")
    ].copy()

    has_sy = "specific_yield" in df.columns

    if has_sy:

        df["specific_yield"] = pd.to_numeric(
            df["specific_yield"],
            errors="coerce"
        )

        df = df[
            df["specific_yield"].gt(0)
            & df["specific_yield"].le(1)
        ].copy()

    # Station codes may be rounded in the source CSV.
    # Use dataset-specific row identifiers to avoid
    # accidentally merging distinct monitoring wells.

    df["well_id"] = [
        f"{name}_{i:05d}"
        for i in range(len(df))
    ]

    print("\nDuplicate station codes:",
          df["station_code"].duplicated().sum())

    metadata = [
        "well_id",
        "station_code",
        "station_name",
        "latitude",
        "longitude",
        "state",
        "district",
        "well_type",
        "aquifer_type",
        "well_depth_m"
    ]

    if has_sy:
        metadata.append("specific_yield")

    df[metadata].to_parquet(
        OUT / f"{name}_metadata.parquet",
        index=False
    )

    long = df.melt(
        id_vars=metadata,
        value_vars=date_cols,
        var_name="observation_month",
        value_name="groundwater_depth_m"
    )

    long["date"] = pd.to_datetime(
        long["observation_month"],
        format="%b-%y",
        errors="coerce"
    )

    long["groundwater_depth_m"] = pd.to_numeric(
        long["groundwater_depth_m"],
        errors="coerce"
    )

    long = long.dropna(subset=[
        "date",
        "groundwater_depth_m"
    ])

    long = long[
        np.isfinite(long["groundwater_depth_m"])
        & long["groundwater_depth_m"].ge(0)
    ].copy()

    long = long.drop(columns="observation_month")

    long = long.sort_values(
        ["well_id", "date"]
    ).reset_index(drop=True)

    assert not long.duplicated(
        ["well_id", "date"]
    ).any()

    long.to_parquet(
        OUT / f"{name}_observations.parquet",
        index=False
    )

    # Count observations during the common baseline.

    baseline = long[
        long["date"].between(
            "2004-01-01",
            "2009-12-31"
        )
    ]

    baseline_counts = baseline.groupby(
        "well_id"
    )["groundwater_depth_m"].count()

    print("\nCLEANED DATA SUMMARY")
    print("Valid wells:", long["well_id"].nunique())
    print("Valid observations:", len(long))
    print("First date:", long["date"].min())
    print("Last date:", long["date"].max())

    print("Minimum depth:",
          long["groundwater_depth_m"].min())

    print("Maximum depth:",
          long["groundwater_depth_m"].max())

    print("Wells with >=12 baseline observations:",
          (baseline_counts >= 12).sum())

    print("Explicitly unconfined wells:",
          df["aquifer_type"].eq("unconfined").sum())

    print("Unknown aquifer wells:",
          df["aquifer_type"].eq("unknown").sum())

    summary.append({
        "dataset": name,
        "original_wells": original_wells,
        "valid_wells": long["well_id"].nunique(),
        "valid_observations": len(long),
        "start_date": long["date"].min(),
        "end_date": long["date"].max(),
        "specific_yield_available": has_sy,
        "unconfined_wells":
            df["aquifer_type"].eq("unconfined").sum(),
        "baseline_eligible_wells":
            (baseline_counts >= 12).sum()
    })

    print("STATUS: PREPROCESSING SUCCESSFUL")

report = pd.DataFrame(summary)

report.to_csv(
    OUT / "cgwb_preprocessing_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL PREPROCESSING SUMMARY")
print(report.to_string(index=False))

print("\nALL CGWB DATASETS PREPROCESSED")
