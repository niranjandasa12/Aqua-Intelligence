from pathlib import Path
from io import BytesIO
import sys
import json

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.modules.image_validator import validate_image


def image_bytes(size, color):

    image = Image.new("RGB", size, color)
    buffer = BytesIO()
    image.save(buffer, format="PNG")

    return buffer.getvalue()


tests = [
    (
        "Empty file",
        b"",
        "EMPTY_FILE"
    ),
    (
        "Corrupted image",
        b"This is not an image",
        "CORRUPTED_IMAGE"
    ),
    (
        "Low resolution image",
        image_bytes((50, 50), "green"),
        "LOW_RESOLUTION"
    ),
    (
        "Completely dark image",
        image_bytes((512, 512), "black"),
        "TOO_DARK"
    ),
    (
        "Completely bright image",
        image_bytes((512, 512), "white"),
        "TOO_BRIGHT"
    ),
    (
        "Blank image",
        image_bytes((512, 512), "gray"),
        "LOW_CONTRAST"
    )
]

print("=" * 65)
print("AUTOMATED IMAGE VALIDATION TESTING")
print("=" * 65)

passed = 0

for name, data, expected in tests:

    result = validate_image(data)

    success = (
        not result["accepted"]
        and result["error_code"] == expected
    )

    passed += int(success)

    print(
        f"{name:30s} "
        f"{'PASSED' if success else 'FAILED'}"
    )

    if not success:
        print(result)

print("\nTests passed:", passed, "/", len(tests))

print("\nREAL IMAGE CLASSIFICATION")
print("=" * 65)

records = []

for category in ["valid", "invalid", "uncertain"]:

    folder = (
        ROOT / "datasets/image_validation" / category
    )

    folder.mkdir(parents=True, exist_ok=True)

    for path in sorted(folder.iterdir()):

        if not path.is_file():
            continue

        if path.suffix.lower() not in {
            ".jpg", ".jpeg", ".png", ".webp"
        }:
            continue

        result = validate_image(path.read_bytes())

        print("\nImage:", path.name)
        print("Expected category:", category)
        print("Result:", result["status"])
        print("Message:", result["message"])

        if "relevance_score" in result:

            print(
                "Relevance score:",
                round(result["relevance_score"], 4)
            )

            print(
                "Detected category:",
                result["detected_category"]
            )

        records.append({
            "file": path.name,
            "expected_category": category,
            **result
        })

output = ROOT / "outputs/image_validation"
output.mkdir(parents=True, exist_ok=True)

with open(output / "validation_results.json", "w") as f:

    json.dump(records, f, indent=4)

print("\nReal images tested:", len(records))
print("Results saved successfully.")
