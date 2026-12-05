
from pathlib import Path
import earthaccess
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "datasets" / "gldas_storage"
TEMP = ROOT / "datasets" / "gldas_temp"

OUTPUT.mkdir(parents=True, exist_ok=True)
TEMP.mkdir(parents=True, exist_ok=True)

VARIABLES = [
    "SoilMoi0_10cm_inst",
    "SoilMoi10_40cm_inst",
    "SoilMoi40_100cm_inst",
    "SoilMoi100_200cm_inst",
    "SWE_inst",
    "CanopInt_inst",
    "Rainf_f_tavg",
    "Tair_f_inst"
]

# Login to NASA Earthdata
auth = earthaccess.login(strategy="interactive")

if not auth.authenticated:
    raise RuntimeError("NASA authentication failed.")

print("NASA authentication successful!")

# Test mode: download January 2004 only
TEST_MODE = False

if TEST_MODE:
    START_DATE = "2004-01-01"
    END_DATE = "2004-01-31"
else:
    START_DATE = "2022-07-01"
    END_DATE = "2026-03-31"

# Search NASA GLDAS dataset
results = earthaccess.search_data(
    short_name="GLDAS_NOAH025_M",
    version="2.1",
    temporal=(START_DATE, END_DATE),
    count=-1
)

print("Total files found:", len(results))

if not results:
    raise RuntimeError("No GLDAS files found.")

success = 0
failed = 0

for index, granule in enumerate(results, start=1):

    print("\n" + "=" * 60)
    print(f"Processing file {index}/{len(results)}")

    try:
        files = earthaccess.download(
            [granule],
            local_path=str(TEMP),
            threads=1
        )

        if not files:
            raise RuntimeError("Download failed.")

        for downloaded_file in files:

            source = Path(downloaded_file)
            destination = OUTPUT / (
                source.stem + "_india.nc"
            )

            if destination.exists():
                print("Already processed:", destination.name)
                source.unlink(missing_ok=True)
                success += 1
                continue

            print("Downloaded:", source.name)

            with xr.open_dataset(
                source, engine="netcdf4"
            ) as ds:

                missing = [
                    v for v in VARIABLES
                    if v not in ds.data_vars
                ]

                if missing:
                    raise ValueError(
                        f"Missing variables: {missing}"
                    )

                subset = ds[VARIABLES].where(
                    (ds.lat >= 8) &
                    (ds.lat <= 38) &
                    (ds.lon >= 68) &
                    (ds.lon <= 98),
                    drop=True
                )

                encoding = {
                    v: {
                        "zlib": True,
                        "complevel": 4
                    }
                    for v in VARIABLES
                }

                subset.to_netcdf(
                    destination,
                    engine="netcdf4",
                    encoding=encoding
                )

            # Verify saved file
            with xr.open_dataset(destination) as check:
                assert all(
                    v in check.data_vars
                    for v in VARIABLES
                )
                assert check.sizes["lat"] > 0
                assert check.sizes["lon"] > 0
                check.load()

                print("Dimensions:", dict(check.sizes))
                print("Variables:", list(check.data_vars))

            # Delete only the temporary downloaded file
            source.unlink()

            print("Saved:", destination.name)
            print(
                "Size (MB):",
                round(
                    destination.stat().st_size / 1024**2,
                    2
                )
            )

            success += 1

    except Exception as e:
        failed += 1
        print("ERROR:", e)

print("\n" + "=" * 60)
print("GLDAS DOWNLOAD COMPLETED")
print("Successful files:", success)
print("Failed files:", failed)
print("=" * 60)
