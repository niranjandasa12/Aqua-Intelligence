from pathlib import Path
import sys
import json
import hashlib

import pandas as pd

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.modules.environment_analyzer import (
    analyze_environment
)

DATA = ROOT / "datasets/image_validation"
OUTPUT = ROOT / "outputs/image_analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

records = []
details = []

print("=" * 65)
print("ENVIRONMENTAL IMAGE ANALYSIS")
print("=" * 65)

for category in ["valid", "invalid", "uncertain"]:

    folder = DATA / category

    for path in sorted(folder.iterdir()):

        if not path.is_file():
            continue

        if path.suffix.lower() not in {
            ".jpg", ".jpeg", ".png", ".webp"
        }:
            continue

        data = path.read_bytes()

        image_id = hashlib.sha256(
            data
        ).hexdigest()[:12]

        result = analyze_environment(data)

        original = result.pop(
            "original_image", None
        )

        segmentation = result.pop(
            "segmentation_image", None
        )

        print("\nImage ID:", image_id)
        print("Expected category:", category)
        print("Accepted:", result["accepted"])
        print("Message:", result["message"])

        record = {
            "image_id": image_id,
            "file": path.name,
            "expected_category": category,
            "accepted": result["accepted"],
            "error_code": result.get("error_code"),
            "image_type": result.get("image_type"),
            "cloud_obstruction_score": result.get(
                "cloud_obstruction_score"
            )
        }

        if "indicators" in result:

            indicators = result["indicators"]

            for name, value in indicators.items():

                print(
                    name + ":",
                    round(value, 3)
                )

            record.update(indicators)

            colour_total = sum(
                indicators[key]
                for key in [
                    "green_vegetation_pct",
                    "exposed_soil_like_pct",
                    "water_like_colour_pct",
                    "bright_neutral_pct",
                    "dark_region_pct",
                    "other_region_pct"
                ]
            )

            assert abs(colour_total - 100) < 0.02

        for reason in result.get("review_reasons", []):

            print("Review warning:", reason)

        if original is not None and segmentation is not None:

            width, height = original.size

            comparison = Image.new(
                "RGB",
                (width * 2, height + 40),
                "white"
            )

            comparison.paste(original, (0, 40))

            comparison.paste(
                segmentation,
                (width, 40)
            )

            draw = ImageDraw.Draw(comparison)

            draw.text(
                (10, 12),
                "Original image",
                fill="black"
            )

            draw.text(
                (width + 10, 12),
                "RGB colour segmentation",
                fill="black"
            )

            comparison.save(
                OUTPUT / f"{image_id}_comparison.png"
            )

        records.append(record)

        details.append({
            "image_id": image_id,
            "file": path.name,
            "expected_category": category,
            **result
        })

        print("-" * 65)


df = pd.DataFrame(records)

df.to_csv(
    OUTPUT / "environmental_analysis_results.csv",
    index=False
)

with open(
    OUTPUT / "environmental_analysis_details.json",
    "w"
) as f:

    json.dump(details, f, indent=4)

print("\n" + "=" * 65)
print("ENVIRONMENTAL ANALYSIS SUMMARY")
print("=" * 65)

print("Total images:", len(df))

if not df.empty:

    print("Accepted:", int(df["accepted"].sum()))

    print(
        "Blocked:",
        int((~df["accepted"]).sum())
    )

    print("\nResults by category:")

    print(
        df.groupby(
            ["expected_category", "accepted"]
        ).size()
    )

    print(
        "\nUsability review required:",
        int(
            (
                df["error_code"]
                == "IMAGE_USABILITY_REVIEW"
            ).sum()
        )
    )

    invalid_accepted = df[
        (df["expected_category"] == "invalid")
        & df["accepted"]
    ]

    print(
        "Invalid images incorrectly accepted:",
        len(invalid_accepted)
    )

    print(
        "Model execution errors:",
        int(
            df["error_code"].isin([
                "MODEL_ERROR",
                "USABILITY_MODEL_ERROR"
            ]).sum()
        )
    )

print("\nResults saved to:", OUTPUT)
print("ENVIRONMENTAL ANALYSIS COMPLETED")
