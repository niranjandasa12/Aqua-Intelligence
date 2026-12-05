from pathlib import Path
import xarray as xr
import numpy as np
import pandas as pd

files = sorted(
    Path("datasets/gldas_storage").glob("*.nc")
)

records = []

print("=" * 60)
print("GLDAS SNOW WATER QUALITY CHECK")
print("=" * 60)

for i, file in enumerate(files, 1):

    with xr.open_dataset(
        file, engine="netcdf4"
    ) as ds:

        snow = ds["SWE_inst"].isel(time=0)
        values = snow.values

        index = np.unravel_index(
            np.nanargmax(values),
            values.shape
        )

        maximum = float(values[index])

        records.append({
            "date": pd.Timestamp(ds.time.values[0]),
            "maximum_swe_kg_m2": maximum,
            "mean_swe_kg_m2": float(np.nanmean(values)),
            "latitude": float(snow.lat.values[index[0]]),
            "longitude": float(snow.lon.values[index[1]]),
            "cells_above_10000": int(
                np.sum(values > 10000)
            ),
            "negative_cells": int(
                np.sum(values < 0)
            ),
            "missing_cells": int(
                np.isnan(values).sum()
            )
        })

    if i % 50 == 0 or i == len(files):
        print(f"Checked {i}/{len(files)} files")

report = pd.DataFrame(records)

report.to_csv(
    "outputs/snow_quality_report.csv",
    index=False
)

print("\nTop 10 highest snow water observations:")
print(
    report.nlargest(
        10, "maximum_swe_kg_m2"
    ).to_string(index=False)
)

print("\nTotal negative snow cells:",
      report["negative_cells"].sum())

print("\n" + "=" * 60)
print("GRACE QUALITY CHECK")
print("=" * 60)

with xr.open_dataset(
    "datasets/grace/grace",
    engine="netcdf4"
) as ds:

    region = ds.where(
        (ds.lat >= 8) &
        (ds.lat <= 38) &
        (ds.lon >= 68) &
        (ds.lon <= 98),
        drop=True
    )

    print("Regional dimensions:", dict(region.sizes))

    months = pd.DatetimeIndex(
        ds.time.values
    ).to_period("M")

    expected = pd.period_range(
        "2002-04", "2026-03", freq="M"
    )

    missing = expected.difference(months)

    print("GRACE observations:", len(months))
    print("Unique months:", months.nunique())
    print("Duplicate months:", months.duplicated().sum())
    print("Missing months:", len(missing))
    print("Missing dates:", list(missing.astype(str)))

    land = region["land_mask"].values

    print("Land mask values:",
          np.unique(land))

    tws = region["lwe_thickness"].where(
        region["land_mask"] == 1
    )

    print("Regional TWS minimum:",
          float(tws.min()))

    print("Regional TWS maximum:",
          float(tws.max()))

    print("Regional TWS mean:",
          float(tws.mean()))

    print("TWS units:",
          tws.attrs.get("units"))

print("\nQUALITY CHECK COMPLETED")
print("Report: outputs/snow_quality_report.csv")
