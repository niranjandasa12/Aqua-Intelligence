import xarray as xr
import pandas as pd
import numpy as np

with xr.open_dataset(
    "datasets/grace/grace",
    engine="netcdf4"
) as ds:

    dates = pd.DatetimeIndex(ds.time.values)
    months = dates.to_period("M")

    duplicates = months.duplicated(keep=False)

    print("=" * 60)
    print("GRACE DUPLICATE MONTH INSPECTION")
    print("=" * 60)

    for index in np.where(duplicates)[0]:

        print("\nObservation index:", index)
        print("Timestamp:", dates[index])
        print("Calendar month:", months[index])

        if "time_bounds" in ds:
            print(
                "Observation boundaries:",
                ds.time_bounds.isel(time=index).values
            )

    print("\nReference baseline observations:")

    baseline = (
        (dates.year >= 2004) &
        (dates.year <= 2009)
    )

    print("Total:", int(baseline.sum()))
    print("Unique months:", months[baseline].nunique())

print("\nINSPECTION COMPLETED")
