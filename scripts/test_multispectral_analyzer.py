from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.modules.multispectral_analyzer import (
    analyze_multispectral
)

DATA = ROOT / "datasets/multispectral/test"
OUTPUT = ROOT / "outputs/multispectral"

OUTPUT.mkdir(parents=True, exist_ok=True)

expected = {
    "vegetation": "ACCEPTED",
    "surface_water": "ACCEPTED",
    "dry_soil": "ACCEPTED",
    "built_up": "ACCEPTED",
    "cloud_obstructed": "INSUFFICIENT_VALID_PIXELS",
    "rgb_only": "MISSING_SPECTRAL_BANDS",
    "missing_crs": "MISSING_CRS",
    "invalid_band_names": "INVALID_BAND_METADATA"
}

reflectance = {
    "vegetation": (0.15, 0.10, 0.60, 0.25),
    "surface_water": (0.20, 0.08, 0.02, 0.01),
    "dry_soil": (0.25, 0.30, 0.35, 0.50),
    "built_up": (0.20, 0.25, 0.30, 0.55)
}

records = []
details = []
passed = 0

print("=" * 65)
print("MULTISPECTRAL SATELLITE ANALYSIS TESTING")
print("=" * 65)

for name, expected_status in expected.items():

    path = DATA / f"{name}.tif"

    result = analyze_multispectral(
        path.read_bytes()
    )

    status = (
        "ACCEPTED" if result["accepted"]
        else result["error_code"]
    )

    success = status == expected_status

    record = {
        "image": name,
        "expected": expected_status,
        "actual": status
    }

    print("\nImage:", name)
    print("Expected:", expected_status)
    print("Actual:", status)

    if result["accepted"]:

        arrays = result.pop("index_arrays")

        if name not in reflectance:

            success = False

        else:

            green, red, nir, swir = reflectance[name]

            known_values = {
                "NDVI": (nir-red)/(nir+red),
                "NDWI": (green-nir)/(green+nir),
                "NDMI": (nir-swir)/(nir+swir),
                "NDBI": (swir-nir)/(swir+nir)
            }

            for index, array in arrays.items():

                stats = result["statistics"][index]

                print(
                    index + ":",
                    round(stats["mean"], 6)
                )

                record[index] = stats["mean"]

                success &= bool(
                    np.allclose(
                        array,
                        known_values[index],
                        atol=1e-5,
                        rtol=0
                    )
                )

            success &= bool(
                np.allclose(
                    arrays["NDMI"],
                    -arrays["NDBI"],
                    equal_nan=True
                )
            )

        fig, axes = plt.subplots(
            2, 2,
            figsize=(10, 8)
        )

        cmaps = {
            "NDVI": "RdYlGn",
            "NDWI": "BrBG",
            "NDMI": "BrBG",
            "NDBI": "RdYlBu_r"
        }

        for ax, (index, array) in zip(
            axes.flat, arrays.items()
        ):

            plot = ax.imshow(
                array,
                cmap=cmaps[index],
                vmin=-1,
                vmax=1
            )

            ax.set_title(index)
            ax.axis("off")

            fig.colorbar(
                plot,
                ax=ax,
                shrink=0.8
            )

        fig.suptitle(
            f"Synthetic spectral test: {name}"
        )

        fig.tight_layout()

        fig.savefig(
            OUTPUT / f"{name}_spectral_indices.png",
            dpi=160,
            bbox_inches="tight"
        )

        plt.close(fig)

    if "technical_error" in result:
        print("Technical error:", result["technical_error"])

    record["test_passed"] = success

    passed += int(success)

    print(
        "Test:",
        "PASSED" if success else "FAILED"
    )

    records.append(record)

    details.append({
        "image": name,
        **result
    })

pd.DataFrame(records).to_csv(
    OUTPUT / "multispectral_test_results.csv",
    index=False
)

with open(
    OUTPUT / "multispectral_details.json",
    "w"
) as f:

    json.dump(details, f, indent=4)

print("\n" + "=" * 65)
print("MULTISPECTRAL ANALYSIS SUMMARY")
print("=" * 65)

print("Tests passed:", passed, "/", len(expected))

if passed != len(expected):
    raise SystemExit("Some multispectral tests failed.")

print("ALL MULTISPECTRAL TESTS PASSED")
