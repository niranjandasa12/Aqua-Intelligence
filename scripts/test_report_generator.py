from pathlib import Path
from io import BytesIO
from copy import deepcopy

import sys
import json

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.modules.report_generator import (
    generate_assessment_pdf
)

INPUT = ROOT / "outputs/assessments"
OUTPUT = ROOT / "outputs/reports"

OUTPUT.mkdir(parents=True, exist_ok=True)

tests = {
    "test_assessment_1.json":
        "chennai_groundwater_report.pdf",

    "test_assessment_7.json":
        "nearby_regional_groundwater_report.pdf",

    "test_assessment_9.json":
        "multispectral_groundwater_report.pdf"
}

print("=" * 65)
print("AUTOMATIC PDF REPORT GENERATION")
print("=" * 65)

passed = 0

for source, destination in tests.items():

    with open(INPUT / source) as file:
        assessment = json.load(file)

    pdf = generate_assessment_pdf(assessment)

    assert pdf.startswith(b"%PDF-")

    reader = PdfReader(BytesIO(pdf))

    text = "\n".join(
        page.extract_text() or ""
        for page in reader.pages
    )

    assert "Groundwater Assessment Report" in text

    assert "Scientific limitations" in text

    assert "TEST REPORT" in text

    for forecast in assessment["groundwater_forecasts"]:

        assert forecast["target_date"] in text

    if assessment["location"].get("approximate"):

        assert "Nearby regional information only" in text

    path = OUTPUT / destination

    path.write_bytes(pdf)

    passed += 1

    print("\nReport:", destination)
    print("Pages:", len(reader.pages))
    print("Size:", round(len(pdf) / 1024, 2), "KB")
    print("PDF verification: PASSED")


print("\n" + "=" * 65)
print("REPORT SECURITY AND VALIDATION TESTING")
print("=" * 65)

with open(INPUT / "test_assessment_1.json") as file:
    valid = json.load(file)

rejected = deepcopy(valid)
rejected["accepted"] = False

unconfirmed = deepcopy(valid)
unconfirmed["location"]["requires_confirmation"] = True

invalid_environment = deepcopy(valid)
invalid_environment["environmental_analysis"]["accepted"] = False

incomplete = deepcopy(valid)
incomplete["groundwater_forecasts"] = incomplete[
    "groundwater_forecasts"
][:2]

blocked_tests = [
    ("Rejected assessment", rejected),
    ("Unconfirmed location", unconfirmed),
    ("Rejected environmental image", invalid_environment),
    ("Incomplete forecasts", incomplete)
]

blocked = 0

for name, assessment in blocked_tests:

    try:

        generate_assessment_pdf(assessment)

    except ValueError:

        print(name, "| BLOCKED | PASSED")
        blocked += 1

    else:

        raise AssertionError(
            f"Invalid report generated: {name}"
        )

print("\n" + "=" * 65)
print("PDF GENERATION SUMMARY")
print("=" * 65)

print("Valid reports generated:", passed, "/", len(tests))

print(
    "Invalid report requests blocked:",
    blocked, "/", len(blocked_tests)
)

print(
    "Total tests passed:",
    passed + blocked,
    "/",
    len(tests) + len(blocked_tests)
)

print("\nALL PDF GENERATION TESTS PASSED")
