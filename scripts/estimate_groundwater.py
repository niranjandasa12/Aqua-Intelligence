from pathlib import Path
import xarray as xr
import numpy as np
import pandas as pd

ROOT = Path.cwd()
PROCESSED = ROOT / "datasets/processed"

print("=" * 60)
print("GROUNDWATER STORAGE ANOMALY ESTIMATION")
print("=" * 60)

# --------------------------------------------------
# 1. Load common spatial mask
# --------------------------------------------------

with xr.open_dataset(
    PROCESSED / "common_satellite_mask.nc"
) as ds:

    mask = ds["common_mask"].load().astype(bool)

mask = mask.sortby("lat").sortby("lon")

print("\nCommon valid grid cells:", int(mask.sum()))

# --------------------------------------------------
# 2. Load aligned GLDAS data
# --------------------------------------------------

with xr.open_dataset(
    PROCESSED / "gldas_aligned_monthly.nc"
) as ds:

    gldas = ds.load()

gldas = gldas.sortby("lat").sortby("lon")

print("GLDAS months:", gldas.sizes["time"])

# --------------------------------------------------
# 3. Load regional GRACE data
# --------------------------------------------------

with xr.open_dataset(
    ROOT / "datasets/grace/grace",
    engine="netcdf4"
) as ds:

    grace = ds["lwe_thickness"].sel(
        lat=mask.lat.values,
        lon=mask.lon.values
    ).load()

grace = grace.transpose("time", "lat", "lon")
grace = grace.where(mask)

print("Original GRACE observations:",
      grace.sizes["time"])

# --------------------------------------------------
# 4. Resolve duplicate calendar month
# --------------------------------------------------

dates = pd.DatetimeIndex(grace.time.values)
months = dates.to_period("M")

monthly_grace = []

for month in months.unique():

    indices = np.where(months == month)[0]

    if len(indices) == 1:

        observation = grace.isel(
            time=int(indices[0]),
            drop=True
        )

    elif str(month) == "2018-11" and len(indices) == 2:

        first = grace.isel(
            time=int(indices[0]),
            drop=True
        )

        second = grace.isel(
            time=int(indices[1]),
            drop=True
        )

        # Approximate November using November-day
        # coverage of the two gravity solutions.
        observation = (
            first * 9 + second * 21
        ) / 30

        print("Resolved November 2018 observations")

    else:
        raise RuntimeError(
            f"Unexpected duplicate month: {month}"
        )

    observation = observation.expand_dims(
        time=[month.to_timestamp()]
    )

    monthly_grace.append(observation)

grace = xr.concat(
    monthly_grace, dim="time"
).sortby("time")

grace = grace.rename("tws_anomaly_cm")

print("Unique GRACE months:", grace.sizes["time"])

# --------------------------------------------------
# 5. Match satellite observation months
# --------------------------------------------------

grace, gldas = xr.align(
    grace, gldas, join="inner"
)

print("Matched observation months:",
      grace.sizes["time"])

assert grace.sizes["time"] == 254

# --------------------------------------------------
# 6. Reference baseline: 2004-2009
# --------------------------------------------------

baseline_start = "2004-01-01"
baseline_end = "2009-12-31"

grace_baseline = grace.sel(
    time=slice(baseline_start, baseline_end)
)

gldas_baseline = gldas.sel(
    time=slice(baseline_start, baseline_end)
)

assert grace_baseline.sizes["time"] == 72
assert gldas_baseline.sizes["time"] == 72

print("Reference baseline months:",
      grace_baseline.sizes["time"])

# Recenter GRACE to the exact common baseline.
tws = grace - grace_baseline.mean(
    "time", skipna=False
)

# Calculate GLDAS storage anomalies.
soil_anomaly = (
    gldas["soil_moisture_cm"] -
    gldas_baseline["soil_moisture_cm"].mean(
        "time", skipna=False
    )
)

snow_anomaly = (
    gldas["snow_water_cm"] -
    gldas_baseline["snow_water_cm"].mean(
        "time", skipna=False
    )
)

canopy_anomaly = (
    gldas["canopy_water_cm"] -
    gldas_baseline["canopy_water_cm"].mean(
        "time", skipna=False
    )
)

# --------------------------------------------------
# 7. Estimate groundwater storage anomaly
# --------------------------------------------------

groundwater = (
    tws -
    soil_anomaly -
    snow_anomaly -
    canopy_anomaly
).where(mask)

# --------------------------------------------------
# 8. Create final integrated dataset
# --------------------------------------------------

result = xr.Dataset({

    "tws_anomaly_cm": tws,

    "soil_moisture_anomaly_cm": soil_anomaly,

    "snow_water_anomaly_cm": snow_anomaly,

    "canopy_water_anomaly_cm": canopy_anomaly,

    "groundwater_anomaly_cm": groundwater,

    "rainfall_mm": gldas["rainfall_mm"],

    "temperature_c": gldas["temperature_c"],

    "common_mask": mask.astype("int8")
})

# Retain missing months as missing observations.
full_calendar = pd.date_range(
    "2002-04-01",
    "2026-03-01",
    freq="MS"
)

observed_months = pd.DatetimeIndex(
    result.time.values
)

result = result.reindex(time=full_calendar)

result["grace_observed"] = xr.DataArray(
    full_calendar.isin(observed_months).astype("int8"),
    dims=["time"],
    coords={"time": full_calendar}
)

# Restore GLDAS rainfall and temperature for all
# calendar months, including missing GRACE months.
with xr.open_dataset(
    PROCESSED / "gldas_aligned_monthly.nc"
) as ds:

    for var in ["rainfall_mm", "temperature_c"]:
        result[var] = ds[var].sel(
            time=full_calendar
        ).load().where(mask)

# --------------------------------------------------
# 9. Add scientific metadata
# --------------------------------------------------

for var in [
    "tws_anomaly_cm",
    "soil_moisture_anomaly_cm",
    "snow_water_anomaly_cm",
    "canopy_water_anomaly_cm",
    "groundwater_anomaly_cm"
]:
    result[var].attrs["units"] = "cm"

result["rainfall_mm"].attrs["units"] = "mm/month"
result["temperature_c"].attrs["units"] = "degree_Celsius"

result["groundwater_anomaly_cm"].attrs[
    "long_name"
] = "Estimated groundwater storage anomaly"

result.attrs["source"] = (
    "NASA GSFC GRACE RL06 and GLDAS Noah V2.1"
)

result.attrs["reference_period"] = "2004-2009"

result.attrs["method"] = (
    "GWSA = TWSA - SMSA - SWEA - CWSA"
)

result.attrs["november_2018_method"] = (
    "Approximate November-day weighted average: 9:21"
)

result.attrs["limitation"] = (
    "Surface water storage not explicitly removed; "
    "groundwater anomaly is a residual estimate."
)

result.attrs["missing_month_policy"] = (
    "Missing GRACE months retained as NaN"
)

# --------------------------------------------------
# 10. Save compressed dataset
# --------------------------------------------------

encoding = {}

for var in result.data_vars:

    if np.issubdtype(result[var].dtype, np.floating):

        encoding[var] = {
            "zlib": True,
            "complevel": 4,
            "dtype": "float32"
        }

output = PROCESSED / "groundwater_anomaly.nc"

result.to_netcdf(
    output,
    encoding=encoding
)

# --------------------------------------------------
# 11. Generate validation statistics
# --------------------------------------------------

gws = result["groundwater_anomaly_cm"]

valid_counts = gws.count(
    dim=["lat", "lon"]
)

observed_counts = valid_counts.where(
    result["grace_observed"] == 1,
    drop=True
)

baseline_mean = gws.sel(
    time=slice(baseline_start, baseline_end)
).mean("time", skipna=False)

print("\n" + "=" * 60)
print("GROUNDWATER ESTIMATION COMPLETED")
print("=" * 60)

print("Dataset dimensions:", dict(result.sizes))

print("Calendar months:", result.sizes["time"])

print("Observed GRACE months:",
      int(result["grace_observed"].sum()))

print("Missing GRACE months:",
      int((result["grace_observed"] == 0).sum()))

print("Common spatial cells:", int(mask.sum()))

print("Minimum valid cells per observed month:",
      int(observed_counts.min()))

print("Maximum valid cells per observed month:",
      int(observed_counts.max()))

print("Valid groundwater observations:",
      int(gws.count()))

print("\nGroundwater anomaly statistics:")

print("Minimum:", round(float(gws.min()), 4), "cm")
print("Maximum:", round(float(gws.max()), 4), "cm")
print("Mean:", round(float(gws.mean()), 4), "cm")
print("Std:", round(float(gws.std()), 4), "cm")

print("Maximum absolute baseline mean:",
      float(abs(baseline_mean).max()), "cm")

print("\nVariables:", list(result.data_vars))

print("\nSaved:", output)

print("File size:",
      round(output.stat().st_size / 1024**2, 2),
      "MB")

