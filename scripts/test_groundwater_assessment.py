from pathlib import Path
import sys
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.modules.groundwater_assessment import (
    assess_groundwater,
    load_forecast_data
)


OUTPUT = ROOT / "outputs/assessments"
OUTPUT.mkdir(parents=True, exist_ok=True)


def first_image(category):

    folder = ROOT / "datasets/image_validation" / category

    files = sorted([
        p for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".webp"
        }
    ])

    if not files:
        raise ValueError(
            f"No images found in {category}"
        )

    return files[0].read_bytes()


valid = first_image("valid")
invalid = first_image("invalid")

multispectral = (
    ROOT / "datasets/multispectral/test/vegetation.tif"
).read_bytes()

cloud = (
    ROOT / "datasets/multispectral/test/cloud_obstructed.tif"
).read_bytes()


print("=" * 65)
print("INTEGRATED GROUNDWATER ASSESSMENT TEST")
print("=" * 65)

data = load_forecast_data()

print("Forecast records:", len(data))
print("Supported grids:", data["grid_id"].nunique())


tests = [
    (
        "Valid image - Chennai",
        valid,
        {
            "latitude": 13.0827,
            "longitude": 80.2707,
            "location_confirmed": True
        },
        "ACCEPTED"
    ),

    (
        "Invalid image",
        invalid,
        {
            "latitude": 13.0827,
            "longitude": 80.2707,
            "location_confirmed": True
        },
        "IRRELEVANT_IMAGE"
    ),

    (
        "Missing location",
        valid,
        {},
        "LOCATION_REQUIRED"
    ),

    (
        "Unconfirmed location",
        valid,
        {
            "latitude": 13.0827,
            "longitude": 80.2707
        },
        "LOCATION_CONFIRMATION_REQUIRED"
    ),

    (
        "Foreign location",
        valid,
        {
            "latitude": 51.5074,
            "longitude": -0.1278,
            "location_confirmed": True
        },
        "OUTSIDE_STUDY_AREA"
    ),

    (
        "Nearby coverage unconfirmed",
        valid,
        {
            "latitude": 11.748,
            "longitude": 75.4929,
            "location_confirmed": True
        },
        "CONFIRMATION_REQUIRED"
    ),

    (
        "Nearby coverage confirmed",
        valid,
        {
            "latitude": 11.748,
            "longitude": 75.4929,
            "location_confirmed": True,
            "allow_approximate": True
        },
        "ACCEPTED"
    ),

    (
        "Unsupported coastal location",
        valid,
        {
            "latitude": 11.2588,
            "longitude": 75.7804,
            "location_confirmed": True,
            "allow_approximate": True
        },
        "NO_NEARBY_COVERAGE"
    ),

    (
        "Valid synthetic multispectral",
        multispectral,
        {
            "mode": "multispectral",
            "location_confirmed": True
        },
        "ACCEPTED"
    ),

    (
        "Cloud obstructed multispectral",
        cloud,
        {
            "mode": "multispectral",
            "location_confirmed": True
        },
        "INSUFFICIENT_VALID_PIXELS"
    )
]


records = []
passed = 0

for index, (name, content, options, expected) in enumerate(
    tests, start=1
):

    result = assess_groundwater(
        content, **options
    )

    actual = (
        "ACCEPTED" if result["accepted"]
        else result["error_code"]
    )

    success = actual == expected

    print("\nTest:", name)
    print("Expected:", expected)
    print("Actual:", actual)

    if result["accepted"]:

        location = result["location"]
        forecasts = result["groundwater_forecasts"]

        success &= len(forecasts) == 4

        print("Grid ID:", location["grid_id"])
        print("Coverage:", location["coverage_type"])

        print("\nGROUNDWATER FORECASTS")

        for forecast in forecasts:

            print(
                forecast["horizon_months"],
                "months |",
                forecast["target_date"],
                "| GWSA:",
                round(
                    forecast[
                        "predicted_groundwater_anomaly_cm"
                    ], 3
                ),
                "cm | Risk:",
                forecast["risk_category"]
            )

        result["test_context"] = (
            "Software integration test only. "
            "Image and location pairing is not "
            "verified real-world evidence."
        )

        with open(
            OUTPUT / f"test_assessment_{index}.json",
            "w"
        ) as f:

            json.dump(
                result, f,
                indent=4,
                allow_nan=False
            )

    else:

        success &= (
            "groundwater_forecasts" not in result
        )

    if "technical_error" in result:

        print(
            "Technical error:",
            result["technical_error"]
        )

    print(
        "Result:",
        "PASSED" if success else "FAILED"
    )

    passed += int(success)

    records.append({
        "test": name,
        "expected": expected,
        "actual": actual,
        "test_passed": success
    })

    print("-" * 65)


pd.DataFrame(records).to_csv(
    OUTPUT / "integration_test_results.csv",
    index=False
)

print("\n" + "=" * 65)
print("INTEGRATION TEST SUMMARY")
print("=" * 65)

print("Tests passed:", passed, "/", len(tests))

if passed != len(tests):
    raise SystemExit("Some integration tests failed.")

print("ALL INTEGRATION TESTS PASSED")
