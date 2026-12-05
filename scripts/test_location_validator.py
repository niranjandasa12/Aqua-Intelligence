from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.modules.location_validator import (
    extract_gps,
    validate_location,
    load_supported_grids
)

print("=" * 65)
print("GEOGRAPHICAL LOCATION VALIDATION")
print("=" * 65)

grids = load_supported_grids()

print("Supported groundwater grids:", len(grids))

locations = [
    ("Kozhikode", 11.2588, 75.7804),
    ("Thalassery", 11.7480, 75.4929),
    ("Chennai", 13.0827, 80.2707),
    ("Coimbatore", 11.0168, 76.9558),
    ("Bengaluru", 12.9716, 77.5946),
    ("Delhi", 28.6139, 77.2090),
    ("Punjab", 30.9010, 75.8573),
    ("Mumbai", 19.0760, 72.8777),
    ("London", 51.5074, -0.1278),
    ("New York", 40.7128, -74.0060),
    ("Indian Ocean", 10.0, 85.0),
    ("Invalid latitude", 150, 75),
    ("Invalid longitude", 20, 250),
    ("Invalid text", "abc", 75),
    ("Missing latitude", None, 75),
    ("Non-finite latitude", float("nan"), 75)
]

records = []

for name, lat, lon in locations:

    result = validate_location(lat, lon)

    print("\nLocation:", name)

    print(
        "Status:",
        "ACCEPTED" if result["accepted"]
        else "REJECTED"
    )

    print("Message:", result["message"])

    if result["accepted"]:

        print("Grid ID:", result["grid_id"])

        print(
            "Grid coordinates:",
            result["grid_latitude"],
            result["grid_longitude"]
        )

        print(
            "Distance to grid centre:",
            result["distance_to_grid_center_km"],
            "km"
        )

    records.append({
        "location": name,
        **result
    })

print("\n" + "=" * 65)
print("GPS METADATA TESTING")
print("=" * 65)

gps_records = []

folder = ROOT / "datasets/image_validation/valid"

for path in sorted(folder.iterdir()):

    if not path.is_file():
        continue

    if path.suffix.lower() not in {
        ".jpg", ".jpeg", ".png", ".webp"
    }:
        continue

    result = extract_gps(path.read_bytes())

    print("\nImage:", path.name)
    print("Message:", result["message"])

    if result["accepted"]:

        print("Latitude:", result["latitude"])
        print("Longitude:", result["longitude"])

        coverage = validate_location(
            result["latitude"],
            result["longitude"]
        )

        result["coverage"] = coverage

        print(
            "Coverage:",
            coverage["message"]
        )

    gps_records.append({
        "file": path.name,
        **result
    })

output = ROOT / "outputs/image_validation"
output.mkdir(parents=True, exist_ok=True)

with open(
    output / "location_validation_results.json",
    "w"
) as f:

    json.dump(records, f, indent=4)

with open(
    output / "gps_metadata_results.json",
    "w"
) as f:

    json.dump(gps_records, f, indent=4)

print("\n" + "=" * 65)
print("TEST SUMMARY")
print("=" * 65)

print("Locations tested:", len(records))

print(
    "Locations accepted:",
    sum(r["accepted"] for r in records)
)

print(
    "Locations rejected:",
    sum(not r["accepted"] for r in records)
)

print("Images checked for GPS:", len(gps_records))

print(
    "Images containing GPS:",
    sum(r["accepted"] for r in gps_records)
)

print("\nLOCATION VALIDATION COMPLETED")
