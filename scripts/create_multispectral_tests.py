from pathlib import Path

import numpy as np
import rasterio

from rasterio.transform import from_origin


OUTPUT = Path("datasets/multispectral/test")
OUTPUT.mkdir(parents=True, exist_ok=True)

SIZE = 256

names = [
    "green",
    "red",
    "nir",
    "swir1",
    "clear_mask"
]


def create_raster(
    filename,
    values,
    band_names,
    georeferenced=True
):

    arrays = np.stack([
        np.full(
            (SIZE, SIZE),
            value,
            dtype=np.float32
        )
        for value in values
    ])

    with rasterio.open(
        OUTPUT / filename,
        "w",
        driver="GTiff",
        width=SIZE,
        height=SIZE,
        count=len(values),
        dtype="float32",
        crs="EPSG:4326" if georeferenced else None,
        transform=from_origin(
            80.20, 13.15,
            0.0005, 0.0005
        ),
        nodata=-9999,
        compress="deflate"
    ) as dst:

        dst.write(arrays)

        for index, name in enumerate(
            band_names, start=1
        ):
            dst.set_band_description(index, name)

    print("Created:", filename)


create_raster(
    "vegetation.tif",
    [0.15, 0.10, 0.60, 0.25, 1],
    names
)

create_raster(
    "surface_water.tif",
    [0.20, 0.08, 0.02, 0.01, 1],
    names
)

create_raster(
    "dry_soil.tif",
    [0.25, 0.30, 0.35, 0.50, 1],
    names
)

create_raster(
    "built_up.tif",
    [0.20, 0.25, 0.30, 0.55, 1],
    names
)

create_raster(
    "cloud_obstructed.tif",
    [0.60, 0.60, 0.60, 0.60, 0],
    names
)

create_raster(
    "rgb_only.tif",
    [0.20, 0.30, 0.10],
    ["red", "green", "blue"]
)

create_raster(
    "missing_crs.tif",
    [0.15, 0.10, 0.60, 0.25, 1],
    names,
    georeferenced=False
)

create_raster(
    "invalid_band_names.tif",
    [0.15, 0.10, 0.60, 0.25, 1],
    ["band1", "band2", "band3", "band4", "band5"]
)

print("\nSYNTHETIC MULTISPECTRAL DATASETS CREATED")
