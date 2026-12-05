from pathlib import Path
import pandas as pd
import xarray as xr
import re

folder = Path("datasets/gldas_storage")
files = sorted(folder.glob("*.nc"))

expected = set(
    pd.period_range(
        "2002-01", "2026-03", freq="M"
    ).strftime("%Y%m")
)

required = [
    "SoilMoi0_10cm_inst",
    "SoilMoi10_40cm_inst",
    "SoilMoi40_100cm_inst",
    "SoilMoi100_200cm_inst",
    "SWE_inst",
    "CanopInt_inst",
    "Rainf_f_tavg",
    "Tair_f_inst"
]

available = set()
errors = []
valid = 0

for file in files:
    try:
        month = re.search(
            r"\.A(\d{6})\.", file.name
        ).group(1)

        with xr.open_dataset(
            file, engine="netcdf4"
        ) as ds:

            assert all(
                v in ds.data_vars for v in required
            ), "Missing variables"

            assert ds.sizes["lat"] == 120
            assert ds.sizes["lon"] == 120
            assert ds.sizes["time"] == 1

            actual_month = pd.Timestamp(
                ds.time.values[0]
            ).strftime("%Y%m")

            assert actual_month == month, "Date mismatch"

            ds.load()

        available.add(month)
        valid += 1

    except Exception as e:
        errors.append((file.name, str(e)))

missing = sorted(expected - available)

print("=" * 60)
print("GLDAS DATASET VERIFICATION")
print("=" * 60)
print("Expected files:", len(expected))
print("Available files:", len(files))
print("Valid files:", valid)
print("Missing months:", missing)
print("Unexpected months:", sorted(available - expected))
print("Invalid files:", len(errors))

for error in errors:
    print(error)

if (
    not missing
    and not errors
    and len(files) == len(expected)
    and available == expected
):
    print("STATUS: DATASET COMPLETE AND VERIFIED")
else:
    print("STATUS: DATASET NEEDS CORRECTION")

print("=" * 60)
