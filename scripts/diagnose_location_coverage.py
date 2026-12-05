from pathlib import Path
import sys

import numpy as np
import geopandas as gpd
import xarray as xr

from shapely.geometry import Point

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.modules.location_validator import (
    load_supported_grids,
    haversine_distance
)

grids = load_supported_grids()

boundary = gpd.read_file(
    ROOT / "datasets/boundaries/india_boundary.geojson"
).to_crs("EPSG:4326")

geometry = boundary.geometry.union_all()

locations = [
    ("Kozhikode", 11.2588, 75.7804),
    ("Thalassery", 11.7480, 75.4929),
    ("Mumbai", 19.0760, 72.8777),
    ("Chennai", 13.0827, 80.2707),
    ("Indian Ocean", 10.0, 85.0)
]

print("=" * 65)
print("COASTAL GROUNDWATER COVERAGE DIAGNOSTICS")
print("=" * 65)

grace = xr.open_dataset(
    ROOT / "datasets/processed/grace_india_mask.nc"
)

common = xr.open_dataset(
    ROOT / "datasets/processed/common_satellite_mask.nc"
)

for name, lat, lon in locations:

    print("\nLocation:", name)
    print("Coordinates:", lat, lon)

    inside = geometry.covers(
        Point(lon, lat)
    )

    print("Inside study boundary:", inside)

    cell_lat = np.floor(lat * 2) / 2 + 0.25
    cell_lon = np.floor(lon * 2) / 2 + 0.25

    print("Expected grid:", cell_lat, cell_lon)

    try:
        cell = grace.sel(
            lat=cell_lat,
            lon=cell_lon
        )

        for variable in grace.data_vars:
            print(
                variable + ":",
                cell[variable].item()
            )

        print(
            "Common satellite mask:",
            common["common_mask"].sel(
                lat=cell_lat,
                lon=cell_lon
            ).item()
        )

    except Exception as error:
        print("Mask inspection:", error)

    distances = np.array([
        haversine_distance(
            lat, lon,
            row.lat, row.lon
        )
        for row in grids.itertuples()
    ])

    nearest = np.argsort(distances)[:3]

    print("\nNearest supported grids:")

    for index in nearest:

        grid = grids.iloc[index]

        print(
            "Grid ID:", int(grid["grid_id"]),
            "| Lat:", grid["lat"],
            "| Lon:", grid["lon"],
            "| Distance:",
            round(distances[index], 2),
            "km"
        )

    print("-" * 65)

grace.close()
common.close()

print("\nCOVERAGE DIAGNOSTICS COMPLETED")
