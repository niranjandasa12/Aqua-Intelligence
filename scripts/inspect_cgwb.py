from pathlib import Path
import pandas as pd

ROOT = Path(
    "datasets/cgwb/"
    "Quality_controlled_groundwater_levels_over_India"
)

files = [
    ROOT / "Output/CGWB_India_filtered_GWLs_ref_sy_2000_2022.csv",

    ROOT / "Output/CGWB_India_filtered_Dug_wells_GWLs_ref_sy_2000_2022.csv",

    ROOT / "Output/Filtered_GWLs_2000_2024/CGWB_filtered_wells_2000_2024.csv",

    ROOT / "Input/1_India_GWLs_2000_2024_wells_within_India.csv",

    ROOT / "Output/4_India_GWLs_2000_2024_after_3sigma.csv"
]

for path in files:

    print("\n" + "=" * 80)
    print("FILE:", path.name)

    if not path.exists():
        print("ERROR: FILE NOT FOUND")
        continue

    print("SIZE (MB):",
          round(path.stat().st_size / 1024**2, 2))

    df = pd.read_csv(path, low_memory=False)

    print("SHAPE:", df.shape)

    print("\nCOLUMN NAMES:")
    for i, col in enumerate(df.columns, 1):
        print(f"{i}. {col}")

    print("\nFIRST THREE RECORDS:")
    print(df.iloc[:3, :15].to_string(index=False))

    print("\nDATA TYPES:")
    print(df.dtypes.to_string())

    print("\nMISSING VALUES:")
    missing = df.isna().sum()
    print(missing[missing > 0].to_string())

    print("\nNUMERICAL STATISTICS:")
    print(df.select_dtypes(
        include="number"
    ).describe().iloc[:, :15].to_string())

    print("\nSTATUS: INSPECTION SUCCESSFUL")

    del df

print("\n" + "=" * 80)
print("CGWB DATASET INSPECTION COMPLETED")
