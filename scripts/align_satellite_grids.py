from pathlib import Path
import xarray as xr
import numpy as np
import pandas as pd

ROOT = Path.cwd()
PROCESSED = ROOT / "datasets/processed"

print("=" * 60)
print("SATELLITE SPATIAL ALIGNMENT")
print("=" * 60)

# Load geographical masks
with xr.open_dataset(
    PROCESSED / "grace_india_mask.nc"
) as ds:
    grace_mask = ds["valid_land_mask"].load().astype(bool)

with xr.open_dataset(
    PROCESSED / "gldas_india_mask.nc"
) as ds:
    gldas_mask = ds["quality_mask"].load().astype(bool)

grace_mask = grace_mask.sortby("lat").sortby("lon")
gldas_mask = gldas_mask.sortby("lat").sortby("lon")

# Calculate latitude-based area weights
weights = np.cos(
    np.deg2rad(gldas_mask.lat)
).broadcast_like(gldas_mask)

def aggregate(data):

    data = data.sortby("lat").sortby("lon")

    data, mask = xr.align(
        data, gldas_mask, join="exact"
    )

    valid = mask & np.isfinite(data)

    numerator = (
        data.where(valid, 0) * weights
    ).coarsen(
        lat=2, lon=2, boundary="exact"
    ).sum()

    denominator = weights.where(
        valid, 0
    ).coarsen(
        lat=2, lon=2, boundary="exact"
    ).sum()

    result = numerator / denominator.where(
        denominator > 0
    )

    # Verify grid alignment
    np.testing.assert_allclose(
        result.lat.values,
        grace_mask.lat.values,
        atol=1e-6
    )

    np.testing.assert_allclose(
        result.lon.values,
        grace_mask.lon.values,
        atol=1e-6
    )

    result = result.assign_coords(
        lat=grace_mask.lat,
        lon=grace_mask.lon
    )

    return result.where(grace_mask)

# Identify common valid grid cells
support = aggregate(
    xr.ones_like(gldas_mask, dtype=float)
)

common_mask = (
    grace_mask & np.isfinite(support)
)

print("GRACE land cells:",
      int(grace_mask.sum()))

print("Common valid grid cells:",
      int(common_mask.sum()))

common_mask.astype("int8").rename(
    "common_mask"
).to_netcdf(
    PROCESSED / "common_satellite_mask.nc"
)

files = sorted(
    (ROOT / "datasets/gldas_storage").glob("*.nc")
)

assert len(files) == 291

soil_variables = [
    "SoilMoi0_10cm_inst",
    "SoilMoi10_40cm_inst",
    "SoilMoi40_100cm_inst",
    "SoilMoi100_200cm_inst"
]

monthly_data = []

print("\nProcessing GLDAS monthly files...")

for i, file in enumerate(files, 1):

    with xr.open_dataset(
        file, engine="netcdf4"
    ) as ds:

        date = pd.Timestamp(
            ds.time.values[0]
        )

        month = ds.isel(
            time=0, drop=True
        ).load()

        # Soil moisture: kg/m2 to cm
        soil = sum(
            month[var] for var in soil_variables
        ) / 10.0

        # Snow water equivalent: kg/m2 to cm
        snow = month["SWE_inst"] / 10.0

        # Canopy water: kg/m2 to cm
        canopy = month["CanopInt_inst"] / 10.0

        # Rainfall rate to monthly rainfall in mm
        seconds = date.days_in_month * 86400

        rainfall = (
            month["Rainf_f_tavg"] * seconds
        )

        # Temperature: Kelvin to Celsius
        temperature = (
            month["Tair_f_inst"] - 273.15
        )

        result = xr.Dataset({
            "soil_moisture_cm": aggregate(soil),
            "snow_water_cm": aggregate(snow),
            "canopy_water_cm": aggregate(canopy),
            "rainfall_mm": aggregate(rainfall),
            "temperature_c": aggregate(temperature)
        })

        result = result.where(common_mask)

        result = result.expand_dims(
            time=[date.to_period("M").to_timestamp()]
        )

        monthly_data.append(
            result.astype("float32")
        )

    if i % 25 == 0 or i == len(files):
        print(f"Processed {i}/{len(files)} months")

combined = xr.concat(
    monthly_data, dim="time"
).sortby("time")

combined["soil_moisture_cm"].attrs["units"] = "cm"
combined["snow_water_cm"].attrs["units"] = "cm"
combined["canopy_water_cm"].attrs["units"] = "cm"
combined["rainfall_mm"].attrs["units"] = "mm/month"
combined["temperature_c"].attrs["units"] = "degree_Celsius"

combined.attrs["source"] = "NASA GLDAS Noah V2.1"
combined.attrs["method"] = "Area-weighted 2x2 aggregation"
combined.attrs["grid_spacing"] = "0.5 degree"
combined.attrs["snow_quality_threshold"] = "10000 kg/m2"

encoding = {
    var: {
        "zlib": True,
        "complevel": 4,
        "dtype": "float32"
    }
    for var in combined.data_vars
}

output = PROCESSED / "gldas_aligned_monthly.nc"

combined.to_netcdf(
    output,
    encoding=encoding
)

print("\n" + "=" * 60)
print("SPATIAL ALIGNMENT COMPLETED")
print("=" * 60)

print("Dimensions:", dict(combined.sizes))
print("Variables:", list(combined.data_vars))
print("Start date:", combined.time.values[0])
print("End date:", combined.time.values[-1])

print("\nVariable statistics:")

for var in combined.data_vars:

    print(
        var,
        "| Min:", round(float(combined[var].min()), 3),
        "| Max:", round(float(combined[var].max()), 3),
        "| Mean:", round(float(combined[var].mean()), 3)
    )

print("\nSaved:", output)

print(
    "File size:",
    round(output.stat().st_size / 1024**2, 2),
    "MB"
)
