from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path("datasets/processed/cgwb")
OUT = Path("outputs/validation")
OUT.mkdir(parents=True, exist_ok=True)

BASELINE_START = "2004-01-01"
BASELINE_END = "2009-12-31"

SEASONS = [1, 5, 8, 11]

# Preliminary assumption:
# HGZ measurements represent depth below ground
# in metres. Confirm against source documentation.

df = pd.read_parquet(
    ROOT / "dug_wells_observations.parquet"
)

df["date"] = pd.to_datetime(df["date"])
df["month"] = df["date"].dt.month

print("=" * 70)
print("CGWB GROUNDWATER STORAGE ANOMALY ESTIMATION")
print("=" * 70)

print("Total dug wells:", df["well_id"].nunique())
print("Total observations:", len(df))

print("\nAQUIFER CLASSIFICATION:")
print(
    df.drop_duplicates("well_id")
    ["aquifer_type"].value_counts()
)

datasets = {
    "unconfined_dug_wells": df[
        df["aquifer_type"].eq("unconfined")
    ].copy(),

    "all_suitable_dug_wells": df[
        df["aquifer_type"].isin([
            "unconfined", "unknown"
        ])
    ].copy()
}

summary = []

for name, data in datasets.items():

    print("\n" + "=" * 70)
    print("PROCESSING:", name)

    baseline = data[
        data["date"].between(
            BASELINE_START,
            BASELINE_END
        )
    ].copy()

    seasonal = baseline.groupby(
        ["well_id", "month"]
    )["groundwater_depth_m"].agg(
        ["mean", "count"]
    ).reset_index()

    seasonal_mean = seasonal.pivot(
        index="well_id",
        columns="month",
        values="mean"
    ).reindex(columns=SEASONS)

    seasonal_count = seasonal.pivot(
        index="well_id",
        columns="month",
        values="count"
    ).reindex(columns=SEASONS).fillna(0)

    # Require at least 12 baseline observations
    # and at least two observations per season.

    eligible = (
        seasonal_count.sum(axis=1).ge(12)
        & seasonal_count.ge(2).all(axis=1)
    )

    reference = seasonal_mean.loc[
        eligible
    ].mean(axis=1)

    reference.name = "reference_depth_m"

    data = data.merge(
        reference.reset_index(),
        on="well_id",
        how="inner",
        validate="many_to_one"
    )

    data["depth_anomaly_m"] = (
        data["groundwater_depth_m"]
        - data["reference_depth_m"]
    )

    data["well_gwsa_cm"] = (
        -100
        * data["specific_yield"]
        * data["depth_anomaly_m"]
    )

    assert np.isfinite(
        data["well_gwsa_cm"]
    ).all()

    assert not data.duplicated(
        ["well_id", "date"]
    ).any()

    # Check the seasonally balanced baseline.

    baseline_check = data[
        data["date"].between(
            BASELINE_START,
            BASELINE_END
        )
    ]

    baseline_error = (
        baseline_check.groupby(
            ["well_id", "month"]
        )["well_gwsa_cm"].mean()
        .groupby("well_id").mean()
        .abs().max()
    )

    assert baseline_error < 1e-8

    data = data.sort_values(
        ["well_id", "date"]
    ).reset_index(drop=True)

    destination = ROOT / f"{name}_gwsa.parquet"

    data.to_parquet(
        destination,
        index=False
    )

    print("Eligible wells:",
          data["well_id"].nunique())

    print("Valid observations:", len(data))

    print("Reference period:",
          BASELINE_START, "to", BASELINE_END)

    print("\nGWSA STATISTICS (cm):")
    print(data["well_gwsa_cm"].describe())

    print("\nMaximum balanced baseline error:",
          baseline_error)

    print("Saved:", destination)

    summary.append({
        "dataset": name,
        "eligible_wells": data["well_id"].nunique(),
        "observations": len(data),
        "minimum_gwsa_cm": data["well_gwsa_cm"].min(),
        "maximum_gwsa_cm": data["well_gwsa_cm"].max(),
        "mean_gwsa_cm": data["well_gwsa_cm"].mean(),
        "std_gwsa_cm": data["well_gwsa_cm"].std(),
        "baseline_error_cm": baseline_error
    })

    print("STATUS: SUCCESSFUL")

report = pd.DataFrame(summary)

report.to_csv(
    OUT / "cgwb_gwsa_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL GROUNDWATER ANOMALY SUMMARY")
print(report.to_string(index=False))

print("\nALL WELL-BASED GWSA ESTIMATIONS COMPLETED")
