from pathlib import Path
import xarray as xr
import numpy as np

grace_path = Path("datasets/grace/grace")
gldas_files = sorted(
    Path("datasets/gldas_storage").glob("*.nc")
)

print("=" * 60)
print("GRACE DATASET INSPECTION")
print("=" * 60)

with xr.open_dataset(
    grace_path, engine="netcdf4"
) as ds:

    print("Dimensions:", dict(ds.sizes))
    print("Variables:", list(ds.data_vars))
    print("Start date:", ds.time.values[0])
    print("End date:", ds.time.values[-1])

    print("\nGRACE metadata:")
    for key, value in ds.attrs.items():
        print(f"{key}: {value}")

    print("\nVariable information:")

    for var in ds.data_vars:
        print(f"\nVariable: {var}")
        print("Dimensions:", ds[var].dims)
        print("Units:", ds[var].attrs.get("units", "Unknown"))
        print("Attributes:", ds[var].attrs)

    print("\nLatitude range:",
          float(ds.lat.min()), float(ds.lat.max()))

    print("Longitude range:",
          float(ds.lon.min()), float(ds.lon.max()))

print("\n" + "=" * 60)
print("GLDAS DATASET INSPECTION")
print("=" * 60)

print("Total files:", len(gldas_files))

with xr.open_dataset(
    gldas_files[0], engine="netcdf4"
) as ds:

    print("Sample file:", gldas_files[0].name)
    print("Dimensions:", dict(ds.sizes))

    for var in ds.data_vars:

        values = ds[var].values
        finite = values[np.isfinite(values)]

        print(f"\nVariable: {var}")
        print("Units:", ds[var].attrs.get("units", "Unknown"))
        print("Long name:",
              ds[var].attrs.get("long_name", "Unknown"))

        if finite.size:
            print("Minimum:", float(finite.min()))
            print("Maximum:", float(finite.max()))
            print("Mean:", float(finite.mean()))

        print("Missing values:",
              int(np.isnan(values).sum()))

    print("\nLatitude range:",
          float(ds.lat.min()), float(ds.lat.max()))

    print("Longitude range:",
          float(ds.lon.min()), float(ds.lon.max()))

print("\nINSPECTION COMPLETED")
