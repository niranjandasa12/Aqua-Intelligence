from io import BytesIO

import numpy as np
import rasterio

from rasterio.io import MemoryFile
from rasterio.warp import transform


MAX_FILE_SIZE = 50 * 1024 * 1024
MAX_PIXELS = 2_000_000

REQUIRED_BANDS = [
    "green",
    "red",
    "nir",
    "swir1",
    "clear_mask"
]


def reject(code, message):

    return {
        "accepted": False,
        "error_code": code,
        "message": message
    }


def normalized_difference(a, b):

    denominator = a + b

    valid = (
        np.isfinite(a)
        & np.isfinite(b)
        & (denominator > 1e-6)
    )

    result = np.full(
        a.shape, np.nan,
        dtype=np.float32
    )

    np.divide(
        a - b,
        denominator,
        out=result,
        where=valid
    )

    return result


def calculate_statistics(array):

    values = array[np.isfinite(array)]

    if values.size == 0:
        return None

    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "standard_deviation": float(np.std(values)),
        "valid_pixels": int(values.size),
        "valid_pixel_pct": float(
            100 * values.size / array.size
        )
    }


def analyze_multispectral(file_bytes):

    if not file_bytes:
        return reject(
            "EMPTY_FILE",
            "The uploaded file is empty."
        )

    if len(file_bytes) > MAX_FILE_SIZE:
        return reject(
            "FILE_TOO_LARGE",
            "Upload a GeoTIFF smaller than 50 MB."
        )

    try:

        with MemoryFile(file_bytes) as memory:

            with memory.open() as src:

                if src.driver != "GTiff":
                    return reject(
                        "INVALID_FORMAT",
                        "Upload a multispectral GeoTIFF."
                    )

                if src.crs is None:
                    return reject(
                        "MISSING_CRS",
                        "Geographical reference is missing."
                    )

                if src.width * src.height > MAX_PIXELS:
                    return reject(
                        "RASTER_TOO_LARGE",
                        "Crop the raster to two million pixels or less."
                    )

                if src.count < len(REQUIRED_BANDS):
                    return reject(
                        "MISSING_SPECTRAL_BANDS",
                        "Green, red, NIR, SWIR1 and clear-mask "
                        "bands are required."
                    )

                descriptions = [
                    str(name or "").strip().lower()
                    for name in src.descriptions
                ]

                band_map = {}

                for name in REQUIRED_BANDS:

                    if descriptions.count(name) != 1:
                        return reject(
                            "INVALID_BAND_METADATA",
                            f"Missing or ambiguous band: {name}"
                        )

                    band_map[name] = (
                        descriptions.index(name) + 1
                    )

                bands = {}

                # Convert stored values to reflectance using
                # scale and offset declared in the GeoTIFF.

                for name in REQUIRED_BANDS[:-1]:

                    index = band_map[name]

                    array = src.read(
                        index,
                        masked=True
                    ).astype(np.float32).filled(np.nan)

                    scale = src.scales[index - 1]
                    offset = src.offsets[index - 1]

                    if not (
                        np.isfinite(scale)
                        and scale > 0
                        and np.isfinite(offset)
                    ):
                        return reject(
                            "INVALID_SCALE",
                            f"Invalid reflectance scale for {name}."
                        )

                    bands[name] = array * scale + offset

                clear = src.read(
                    band_map["clear_mask"],
                    masked=True
                ).astype(np.float32).filled(np.nan)

                # Input convention:
                # 1 = clear valid observation
                # 0 = cloud, shadow or unusable observation

                known_mask = clear[np.isfinite(clear)]

                if not np.isin(
                    known_mask, [0, 1]
                ).all():
                    return reject(
                        "INVALID_QUALITY_MASK",
                        "Clear mask must contain only 0 and 1."
                    )

                valid = clear == 1

                # Conservative reflectance validity range.

                for array in bands.values():

                    valid &= (
                        np.isfinite(array)
                        & (array >= 0)
                        & (array <= 1)
                    )

                valid_fraction = float(np.mean(valid))

                if valid_fraction < 0.25:
                    return reject(
                        "INSUFFICIENT_VALID_PIXELS",
                        "Less than 25% of pixels are usable."
                    )

                for name in bands:

                    bands[name] = np.where(
                        valid,
                        bands[name],
                        np.nan
                    )

                green = bands["green"]
                red = bands["red"]
                nir = bands["nir"]
                swir = bands["swir1"]

                indices = {
                    "NDVI": normalized_difference(nir, red),
                    "NDWI": normalized_difference(green, nir),
                    "NDMI": normalized_difference(nir, swir),
                    "NDBI": normalized_difference(swir, nir)
                }

                statistics = {}

                for name, array in indices.items():

                    statistics[name] = calculate_statistics(
                        array
                    )

                    if statistics[name] is None:
                        return reject(
                            "UNDEFINED_INDEX",
                            f"No valid pixels available for {name}."
                        )

                # Extract approximate raster centre.

                x, y = src.transform * (
                    src.width / 2,
                    src.height / 2
                )

                longitude, latitude = transform(
                    src.crs,
                    "EPSG:4326",
                    [x],
                    [y]
                )

                if not (
                    np.isfinite(latitude[0])
                    and np.isfinite(longitude[0])
                    and -90 <= latitude[0] <= 90
                    and -180 <= longitude[0] <= 180
                ):
                    return reject(
                        "INVALID_GEOREFERENCE",
                        "Raster coordinates are invalid."
                    )

                metadata = {
                    "width": src.width,
                    "height": src.height,
                    "band_count": src.count,
                    "crs": str(src.crs),
                    "centre_latitude": float(latitude[0]),
                    "centre_longitude": float(longitude[0]),
                    "valid_pixel_pct": valid_fraction * 100,
                    "band_mapping": band_map
                }

        return {
            "accepted": True,
            "error_code": None,
            "message": "Multispectral analysis completed.",
            "metadata": metadata,
            "statistics": statistics,
            "index_arrays": indices,
            "limitation": (
                "Spectral indices indicate surface conditions. "
                "They do not directly measure groundwater."
            )
        }

    except Exception as error:

        return {
            **reject(
                "RASTER_PROCESSING_ERROR",
                "The raster could not be processed."
            ),
            "technical_error": str(error)
        }
