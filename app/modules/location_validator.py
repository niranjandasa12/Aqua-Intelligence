from pathlib import Path
from functools import lru_cache
from io import BytesIO

import numpy as np
import pandas as pd

from PIL import Image, ExifTags


ROOT = Path(__file__).resolve().parents[2]

FORECAST_PATH = (
    ROOT / "outputs/forecasts/"
    "all_groundwater_forecasts.parquet"
)


def reject(code, message):

    return {
        "accepted": False,
        "error_code": code,
        "message": message
    }


def convert_gps(values, reference):

    if len(values) != 3:
        raise ValueError("Invalid GPS values")

    degrees = float(values[0])
    minutes = float(values[1])
    seconds = float(values[2])

    if degrees < 0 or not (
        0 <= minutes < 60 and 0 <= seconds < 60
    ):
        raise ValueError("Invalid GPS coordinates")

    coordinate = (
        degrees
        + minutes / 60
        + seconds / 3600
    )

    if isinstance(reference, bytes):
        reference = reference.decode("ascii")

    reference = str(reference).upper()

    if reference not in {"N", "S", "E", "W"}:
        raise ValueError("Invalid GPS reference")

    if reference in {"S", "W"}:
        coordinate = -coordinate

    return coordinate


def extract_gps(file_bytes):

    try:

        with Image.open(BytesIO(file_bytes)) as image:

            exif = image.getexif()

            gps = exif.get_ifd(
                ExifTags.IFD.GPSInfo
            )

            if not gps:

                return reject(
                    "GPS_NOT_FOUND",
                    "No GPS metadata found. "
                    "Enter the location manually."
                )

            latitude = convert_gps(
                gps[2], gps[1]
            )

            longitude = convert_gps(
                gps[4], gps[3]
            )

            if not (
                -90 <= latitude <= 90
                and -180 <= longitude <= 180
            ):
                raise ValueError("GPS out of range")

            return {
                "accepted": True,
                "latitude": latitude,
                "longitude": longitude,
                "source": "EXIF GPS metadata",
                "message": (
                    "GPS coordinates extracted. "
                    "Please confirm the location."
                )
            }

    except Exception:

        return reject(
            "GPS_UNAVAILABLE",
            "GPS metadata could not be read. "
            "Enter the location manually."
        )


@lru_cache(maxsize=1)
def load_supported_grids():

    data = pd.read_parquet(
        FORECAST_PATH,
        columns=["grid_id", "lat", "lon"]
    )

    grids = (
        data.drop_duplicates()
        .sort_values("grid_id")
        .reset_index(drop=True)
    )

    if grids.empty:
        raise ValueError("No supported grids found")

    if grids["grid_id"].duplicated().any():
        raise ValueError("Duplicate grid identifiers")

    if not np.isfinite(
        grids[["lat", "lon"]].to_numpy()
    ).all():
        raise ValueError("Invalid grid coordinates")

    return grids


def haversine_distance(lat1, lon1, lat2, lon2):

    radius = 6371.0

    lat1, lon1, lat2, lon2 = np.radians(
        [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    return float(
        2 * radius * np.arcsin(
            np.sqrt(np.clip(a, 0, 1))
        )
    )


def validate_location(latitude, longitude):

    try:

        latitude = float(latitude)
        longitude = float(longitude)

    except (ValueError, TypeError):

        return reject(
            "INVALID_COORDINATES",
            "Latitude and longitude must be numbers."
        )

    if not (
        np.isfinite(latitude)
        and np.isfinite(longitude)
        and -90 <= latitude <= 90
        and -180 <= longitude <= 180
    ):

        return reject(
            "INVALID_COORDINATES",
            "Latitude or longitude is invalid."
        )

    # Existing mainland study bounding box.

    if not (
        8 <= latitude < 38
        and 68 <= longitude < 98
    ):

        return reject(
            "OUTSIDE_STUDY_AREA",
            "Location is outside the supported "
            "groundwater study region."
        )

    try:

        grids = load_supported_grids()

    except Exception:

        return reject(
            "GRID_DATA_ERROR",
            "Groundwater grid data could not be loaded."
        )

    # Match the actual containing 0.5-degree cell.
    # Do not assign distant unsupported locations
    # to the nearest available grid.

    cell_lat = (
        np.floor(latitude * 2) / 2 + 0.25
    )

    cell_lon = (
        np.floor(longitude * 2) / 2 + 0.25
    )

    matches = grids[
        np.isclose(
            grids["lat"], cell_lat,
            atol=1e-6, rtol=0
        )
        &
        np.isclose(
            grids["lon"], cell_lon,
            atol=1e-6, rtol=0
        )
    ]

    if matches.empty:

        return reject(
            "UNSUPPORTED_GRID",
            "No groundwater forecast is available "
            "for the selected location."
        )

    if len(matches) != 1:

        return reject(
            "GRID_DATA_ERROR",
            "Location matched multiple grid records."
        )

    grid = matches.iloc[0]

    distance = haversine_distance(
        latitude,
        longitude,
        float(grid["lat"]),
        float(grid["lon"])
    )

    return {
        "accepted": True,
        "error_code": None,
        "latitude": latitude,
        "longitude": longitude,
        "grid_id": int(grid["grid_id"]),
        "grid_latitude": float(grid["lat"]),
        "grid_longitude": float(grid["lon"]),
        "distance_to_grid_center_km": round(
            distance, 3
        ),
        "message": (
            "Location matched a supported "
            "groundwater forecast grid."
        )
    }


import geopandas as gpd
from shapely.geometry import Point

BOUNDARY_PATH = ROOT / "datasets/boundaries/india_boundary.geojson"

MAX_FALLBACK_DISTANCE_KM = 50.0


@lru_cache(maxsize=1)
def load_study_boundary():

    boundary = gpd.read_file(
        BOUNDARY_PATH
    ).to_crs("EPSG:4326")

    geometry = boundary.geometry.union_all()

    if geometry.is_empty or not geometry.is_valid:
        raise ValueError("Invalid study boundary")

    return geometry


def validate_location_enhanced(
    latitude,
    longitude,
    allow_approximate=False
):

    direct = validate_location(latitude, longitude)

    if not direct["accepted"]:
        if direct["error_code"] != "UNSUPPORTED_GRID":
            return direct

    latitude = float(latitude)
    longitude = float(longitude)

    try:
        boundary = load_study_boundary()
        inside = boundary.covers(
            Point(longitude, latitude)
        )

    except Exception:
        return reject(
            "BOUNDARY_ERROR",
            "Study boundary could not be verified."
        )

    if not inside:
        return reject(
            "OUTSIDE_LAND_BOUNDARY",
            "Location is outside the supported study land boundary."
        )

    if direct["accepted"]:
        return {
            **direct,
            "coverage_type": "DIRECT",
            "requires_confirmation": False,
            "approximate": False
        }

    try:
        grids = load_supported_grids()

        distances = np.array([
            haversine_distance(
                latitude,
                longitude,
                row.lat,
                row.lon
            )
            for row in grids.itertuples()
        ])

        nearest_index = int(np.argmin(distances))
        grid = grids.iloc[nearest_index]
        distance = float(distances[nearest_index])

    except Exception:
        return reject(
            "GRID_DATA_ERROR",
            "Nearby groundwater coverage could not be evaluated."
        )

    if distance > MAX_FALLBACK_DISTANCE_KM:
        return {
            **reject(
                "NO_NEARBY_COVERAGE",
                "No supported groundwater grid within 50 km."
            ),
            "nearest_distance_km": round(distance, 3)
        }

    details = {
        "latitude": latitude,
        "longitude": longitude,
        "grid_id": int(grid["grid_id"]),
        "grid_latitude": float(grid["lat"]),
        "grid_longitude": float(grid["lon"]),
        "distance_to_grid_center_km": round(distance, 3),
        "coverage_type": "NEARBY_REGIONAL",
        "approximate": True,
        "warning": (
            "Results describe a nearby regional grid, "
            "not the uploaded location itself."
        )
    }

    if not allow_approximate:
        return {
            "accepted": False,
            "error_code": "CONFIRMATION_REQUIRED",
            "requires_confirmation": True,
            "message": "Nearby coverage available. User confirmation required.",
            **details
        }

    return {
        "accepted": True,
        "error_code": None,
        "requires_confirmation": False,
        "message": "Nearby regional groundwater assessment confirmed.",
        **details
    }
