from pathlib import Path
import xarray as xr
import numpy as np
import pandas as pd

path = Path(
    "datasets/processed/groundwater_anomaly.nc"
)

with xr.open_dataset(path) as source:
    ds = source.load()

gws = ds["groundwater_anomaly_cm"]
mask = ds["common_mask"].astype(bool)
observed = ds["grace_observed"] == 1

print("=" * 60)
print("GROUNDWATER DATASET VALIDATION")
print("=" * 60)

print("\nDimensions:", dict(ds.sizes))
print("Variables:", list(ds.data_vars))
print("Start date:", ds.time.values[0])
print("End date:", ds.time.values[-1])

print("\nCalendar months:", ds.sizes["time"])
print("Observed months:", int(observed.sum()))
print("Missing months:", int((~observed).sum()))
print("Common spatial cells:", int(mask.sum()))

expected = int(mask.sum()) * int(observed.sum())
actual = int(gws.count())

print("\nExpected groundwater records:", expected)
print("Actual groundwater records:", actual)
print("Unexpected missing records:", expected - actual)

print("\nGROUNDWATER STATISTICS")
print("Minimum:", float(gws.min()), "cm")
print("Maximum:", float(gws.max()), "cm")
print("Mean:", float(gws.mean()), "cm")
print("Standard deviation:", float(gws.std()), "cm")

baseline = gws.sel(
    time=slice("2004-01-01", "2009-12-31")
)

baseline_error = float(
    abs(baseline.mean("time", skipna=False)).max()
)

print("\nBaseline months:", baseline.sizes["time"])
print("Maximum baseline mean error:", baseline_error)

reconstructed = (
    ds["tws_anomaly_cm"]
    - ds["soil_moisture_anomaly_cm"]
    - ds["snow_water_anomaly_cm"]
    - ds["canopy_water_anomaly_cm"]
)

formula_error = float(
    abs(gws - reconstructed).max()
)

print("Maximum formula error:", formula_error)

missing_records = int(
    gws.where(~observed).count()
)

outside_records = int(
    gws.where(~mask).count()
)

print("Records in missing GRACE months:", missing_records)
print("Records outside common mask:", outside_records)

print("\nVARIABLE QUALITY CHECK")

for var in ds.data_vars:

    if ds[var].ndim == 3:

        print(
            var,
            "| Valid:", int(ds[var].count()),
            "| Infinite:", int(np.isinf(ds[var]).sum())
        )

checks = {
    "Calendar length": ds.sizes["time"] == 288,
    "Observed months": int(observed.sum()) == 254,
    "Missing months": int((~observed).sum()) == 34,
    "Spatial cells": int(mask.sum()) == 1108,
    "Record completeness": actual == expected,
    "Baseline consistency": baseline_error < 0.001,
    "Formula consistency": formula_error < 0.001,
    "Missing month integrity": missing_records == 0,
    "Spatial mask integrity": outside_records == 0,
    "Finite groundwater values": int(np.isinf(gws).sum()) == 0
}

print("\n" + "=" * 60)
print("VALIDATION RESULTS")
print("=" * 60)

for name, passed in checks.items():
    print(name, ":", "PASS" if passed else "FAIL")

if all(checks.values()):
    print("\nSTATUS: ALL VALIDATION CHECKS PASSED")
else:
    print("\nSTATUS: FURTHER INVESTIGATION REQUIRED")
    raise SystemExit(1)

