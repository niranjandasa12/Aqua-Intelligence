from pathlib import Path
import geopandas as gpd
import regionmask
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path.cwd()

BOUNDARY = ROOT / "datasets" / "boundaries"
PROCESSED = ROOT / "datasets" / "processed"
GRAPHS = ROOT / "outputs" / "graphs"

for folder in [BOUNDARY, PROCESSED, GRAPHS]:
    folder.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("INDIA GEOGRAPHICAL MASK GENERATION")
print("=" * 60)

# Obtain Natural Earth geographical boundaries
print("\nLoading geographical boundaries...")


world = gpd.read_file(
    BOUNDARY / "world_countries.geojson"
)

india = world.loc[
    world["ADMIN"] == "India",
    ["geometry"]
].copy().reset_index(drop=True)

if india.empty:
    raise RuntimeError("India boundary not found.")

india = india.to_crs("EPSG:4326")

india.to_file(
    BOUNDARY / "india_boundary.geojson",
    driver="GeoJSON"
)

print("India boundary saved successfully.")

# Load GRACE coordinates and land mask
with xr.open_dataset(
    ROOT / "datasets/grace/grace",
    engine="netcdf4"
) as ds:

    grace = ds[["land_mask"]].sel(
        lat=slice(
            8 if ds.lat.values[0] < ds.lat.values[-1] else 38,
            38 if ds.lat.values[0] < ds.lat.values[-1] else 8
        ),
        lon=slice(68, 98)
    ).load()

# Create GRACE India mask
grace_india = regionmask.mask_geopandas(
    india,
    grace.lon,
    grace.lat
).notnull()

grace_mask = grace_india & (
    grace["land_mask"] == 1
)

print("\nGRACE grid dimensions:",
      dict(grace_mask.sizes))

print("GRACE India land cells:",
      int(grace_mask.sum()))

# Load GLDAS coordinates
files = sorted(
    (ROOT / "datasets/gldas_storage").glob("*.nc")
)

with xr.open_dataset(
    files[0], engine="netcdf4"
) as ds:

    sample = ds.isel(time=0, drop=True).load()

gldas_india = regionmask.mask_geopandas(
    india,
    sample.lon,
    sample.lat
).notnull()

storage_variables = [
    "SoilMoi0_10cm_inst",
    "SoilMoi10_40cm_inst",
    "SoilMoi40_100cm_inst",
    "SoilMoi100_200cm_inst",
    "SWE_inst",
    "CanopInt_inst"
]

valid_land = xr.ones_like(
    sample["SWE_inst"],
    dtype=bool
)

extreme_snow = xr.zeros_like(
    sample["SWE_inst"],
    dtype=bool
)

print("\nChecking GLDAS cells across all months...")

for i, file in enumerate(files, 1):

    with xr.open_dataset(
        file, engine="netcdf4"
    ) as ds:

        month = ds.isel(time=0, drop=True).load()

        for var in storage_variables:
            valid_land = (
                valid_land &
                np.isfinite(month[var]) &
                (month[var] >= 0)
            )

        extreme_snow = extreme_snow | (
            month["SWE_inst"] > 10000
        )

    if i % 50 == 0 or i == len(files):
        print(f"Checked {i}/{len(files)} months")

gldas_mask = gldas_india & valid_land

snow_quality_mask = (
    gldas_mask & ~extreme_snow
)

print("\nGLDAS grid dimensions:",
      dict(gldas_mask.sizes))

print("India geographical cells:",
      int(gldas_india.sum()))

print("Valid India storage cells:",
      int(gldas_mask.sum()))

print("Extreme snow cells in full region:",
      int(extreme_snow.sum()))

print("Extreme snow cells inside valid India:",
      int((gldas_mask & extreme_snow).sum()))

print("India cells after snow quality masking:",
      int(snow_quality_mask.sum()))

# Save GRACE mask
xr.Dataset({
    "india_mask": grace_india.astype("int8"),
    "valid_land_mask": grace_mask.astype("int8")
}).to_netcdf(
    PROCESSED / "grace_india_mask.nc"
)

# Save GLDAS masks
xr.Dataset({
    "india_mask": gldas_india.astype("int8"),
    "valid_land_mask": gldas_mask.astype("int8"),
    "extreme_snow_mask": extreme_snow.astype("int8"),
    "quality_mask": snow_quality_mask.astype("int8")
}).to_netcdf(
    PROCESSED / "gldas_india_mask.nc"
)

# Visualize the geographical masks
fig, axes = plt.subplots(
    1, 2, figsize=(14, 7)
)

grace_mask.astype(int).plot(
    ax=axes[0],
    cmap="Greens",
    add_colorbar=False
)

india.boundary.plot(
    ax=axes[0],
    color="black",
    linewidth=0.7
)

axes[0].set_title("GRACE India Land Mask")

snow_quality_mask.astype(int).plot(
    ax=axes[1],
    cmap="Greens",
    add_colorbar=False
)

india.boundary.plot(
    ax=axes[1],
    color="black",
    linewidth=0.7
)

axes[1].set_title("GLDAS India Quality Mask")

for ax in axes:
    ax.set_xlim(68, 98)
    ax.set_ylim(8, 38)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")

plt.tight_layout()

plt.savefig(
    GRAPHS / "india_satellite_masks.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\n" + "=" * 60)
print("GEOGRAPHICAL MASK GENERATION COMPLETED")
print("=" * 60)

print("Boundary: datasets/boundaries/india_boundary.geojson")
print("GRACE mask: datasets/processed/grace_india_mask.nc")
print("GLDAS mask: datasets/processed/gldas_india_mask.nc")
print("Graph: outputs/graphs/india_satellite_masks.png")
