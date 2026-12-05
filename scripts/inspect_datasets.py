
from pathlib import Path
import pandas as pd
import xarray as xr
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"

success = 0
failed = 0
skipped = 0

print("=" * 70)
print("GROUNDWATER PROJECT - DATASET INSPECTION")
print("=" * 70)

for file in sorted(DATASETS.rglob("*")):

    if not file.is_file():
        continue

    if file.name.startswith("."):
        continue

    ext = file.suffix.lower()

    print("\n" + "=" * 70)
    print("FILE:", file.name)
    print("PATH:", file.relative_to(ROOT))
    print("SIZE (MB):", round(
        file.stat().st_size / 1024**2, 3
    ))

    try:

        # Identify GRACE files without extensions
        if not ext:
            result = subprocess.run(
                ["file", "-b", str(file)],
                capture_output=True,
                text=True
            )

            file_type = result.stdout.strip()
            print("FILE TYPE:", file_type)

            if any(x in file_type.lower() for x in
                   ["netcdf", "hierarchical data"]):
                ext = ".nc"

            elif "csv" in file_type.lower():
                ext = ".csv"

        # Inspect CSV and Excel datasets
        if ext in [".csv", ".xlsx", ".xls"]:

            if ext == ".csv":
                df = pd.read_csv(file, nrows=1000)
            else:
                df = pd.read_excel(file, nrows=1000)

            print("\nSAMPLE SHAPE:", df.shape)

            print("\nCOLUMNS:")
            print(df.columns.tolist())

            print("\nFIRST FIVE ROWS:")
            print(df.head().to_string())

            print("\nDATA TYPES:")
            print(df.dtypes)

            print("\nMISSING VALUES:")
            print(df.isnull().sum())

            print("\nDUPLICATE ROWS:")
            print(df.duplicated().sum())

        # Inspect GRACE and GLDAS datasets
        elif ext in [".nc", ".nc4", ".netcdf"]:

            with xr.open_dataset(file) as ds:

                print("\nDATASET SUMMARY:")
                print(ds)

                print("\nDIMENSIONS:")
                print(dict(ds.sizes))

                print("\nVARIABLES:")

                for var in ds.data_vars:
                    print(
                        var,
                        "| Units:",
                        ds[var].attrs.get(
                            "units", "Unknown"
                        ),
                        "| Description:",
                        ds[var].attrs.get(
                            "long_name", ""
                        )
                    )

                print("\nCOORDINATES:")
                print(list(ds.coords))

                if "time" in ds.coords and ds.time.size:

                    print("\nSTART DATE:")
                    print(ds.time.values.flat[0])

                    print("\nEND DATE:")
                    print(ds.time.values.flat[-1])

                print("\nMETADATA:")
                print(ds.attrs)

        else:
            print("Skipped: Unsupported file format")
            skipped += 1
            continue

        success += 1
        print("\nINSPECTION SUCCESSFUL")

    except Exception as e:
        failed += 1
        print("\nERROR:", str(e))

print("\n" + "=" * 70)
print("SUCCESSFUL FILES:", success)
print("FAILED FILES:", failed)
print("SKIPPED FILES:", skipped)
print("DATASET INSPECTION COMPLETED")
print("=" * 70)
