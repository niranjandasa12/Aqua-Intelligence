from pathlib import Path
import pandas as pd
import numpy as np
import json

ROOT = Path.cwd()

PROCESSED = ROOT / "datasets/processed"
SPLITS = PROCESSED / "ml_splits"
SEQUENCES = PROCESSED / "sequences"

SEQUENCES.mkdir(parents=True, exist_ok=True)

LOOKBACK = 12

print("=" * 60)
print("TEMPORAL SEQUENCE PREPROCESSING")
print("=" * 60)

df = pd.read_parquet(
    PROCESSED / "groundwater_features.parquet"
)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    ["grid_id", "date"]
).reset_index(drop=True)

sequence_features = [
    "groundwater_anomaly_cm",
    "rainfall_mm",
    "temperature_c",
    "grace_observed",
    "month_sin",
    "month_cos",
    "monsoon"
]

assert not df.duplicated(
    ["grid_id", "date"]
).any()

grid_ids = np.sort(
    df["grid_id"].unique()
)

dates = pd.DatetimeIndex(
    sorted(df["date"].unique())
)

expected_dates = pd.date_range(
    dates.min(),
    dates.max(),
    freq="MS"
)

assert dates.equals(expected_dates)

grid_count = len(grid_ids)
month_count = len(dates)
feature_count = len(sequence_features)

assert len(df) == grid_count * month_count

expected_index = pd.MultiIndex.from_product(
    [grid_ids, dates],
    names=["grid_id", "date"]
)

actual_index = pd.MultiIndex.from_frame(
    df[["grid_id", "date"]]
)

assert actual_index.equals(expected_index)

cube = df[sequence_features].to_numpy(
    dtype="float32"
).reshape(
    grid_count,
    month_count,
    feature_count
)

assert not np.isinf(cube).any()

print("Spatial grids:", grid_count)
print("Calendar months:", month_count)
print("Sequence features:", feature_count)
print("Historical window:", LOOKBACK)
print("Data cube shape:", cube.shape)

np.save(
    SEQUENCES / "sequence_cube.npy",
    cube
)

np.save(
    SEQUENCES / "grid_ids.npy",
    grid_ids
)

with open(
    SEQUENCES / "sequence_metadata.json", "w"
) as f:

    json.dump({
        "lookback": LOOKBACK,
        "features": sequence_features,
        "grid_count": grid_count,
        "month_count": month_count,
        "dates": [
            str(d.date()) for d in dates
        ],
        "missing_policy": (
            "Preserve NaN and observation indicators"
        )
    }, f, indent=4)

summary = []

for horizon in [1, 3, 6, 12]:

    print("\n" + "-" * 60)
    print("FORECAST HORIZON:", horizon)
    print("-" * 60)

    for split in [
        "train",
        "validation",
        "test"
    ]:

        frame = pd.read_parquet(
            SPLITS / f"{split}_{horizon}m.parquet"
        )

        frame["date"] = pd.to_datetime(
            frame["date"]
        )

        frame["target_date"] = pd.to_datetime(
            frame["target_date"]
        )

        grid_index = pd.Index(
            grid_ids
        ).get_indexer(frame["grid_id"])

        time_index = dates.get_indexer(
            frame["date"]
        )

        assert (grid_index >= 0).all()
        assert (time_index >= 0).all()

        assert (
            frame["target_date"]
            == frame["date"]
            + pd.DateOffset(months=horizon)
        ).all()

        eligible = time_index >= LOOKBACK - 1

        frame = frame.loc[
            eligible
        ].copy().reset_index(drop=True)

        frame["grid_index"] = grid_index[
            eligible
        ]

        frame["time_index"] = time_index[
            eligible
        ]

        frame["sequence_start"] = (
            frame["date"]
            - pd.DateOffset(
                months=LOOKBACK - 1
            )
        )

        current = frame[
            "groundwater_anomaly_cm"
        ]

        seasonal = frame[
            "seasonal_baseline"
        ]

        frame["seasonal_available"] = (
            seasonal.notna().astype("int8")
        )

        frame["seasonal_difference"] = (
            seasonal - current
        )

        if horizon == 1:
            frame["reference_forecast"] = current
        else:
            frame["reference_forecast"] = (
                seasonal.fillna(current)
            )

        frame["residual_target"] = (
            frame["target"]
            - frame["reference_forecast"]
        )

        assert frame["target"].notna().all()

        assert (
            frame["sequence_start"]
            <= frame["date"]
        ).all()

        assert (
            frame["date"]
            < frame["target_date"]
        ).all()

        # Verify that the sequence ends at
        # the correct groundwater observation.

        final_observations = cube[
            frame["grid_index"].to_numpy(),
            frame["time_index"].to_numpy(),
            0
        ]

        np.testing.assert_allclose(
            final_observations,
            current.to_numpy(),
            rtol=1e-5,
            atol=1e-5
        )

        output = SEQUENCES / (
            f"{split}_{horizon}m.parquet"
        )

        frame.to_parquet(
            output,
            index=False,
            compression="snappy"
        )

        summary.append({
            "horizon": horizon,
            "split": split,
            "records": len(frame),
            "lookback": LOOKBACK,
            "sequence_features": feature_count,
            "origin_start": frame["date"].min(),
            "origin_end": frame["date"].max(),
            "target_start": frame[
                "target_date"
            ].min(),
            "target_end": frame[
                "target_date"
            ].max(),
            "file_size_mb": round(
                output.stat().st_size / 1024**2,
                2
            )
        })

        print(
            split.upper(),
            "| Records:", len(frame),
            "| Saved:", output.name
        )

report = pd.DataFrame(summary)

report.to_csv(
    SEQUENCES / "sequence_summary.csv",
    index=False
)

print("\n" + "=" * 60)
print("SEQUENCE PREPROCESSING COMPLETED")
print("=" * 60)

print(report.to_string(index=False))

print("\nSequence cube size:",
      round(cube.nbytes / 1024**2, 2), "MB")

print("\nMissing values by feature:")

for i, name in enumerate(sequence_features):

    missing = np.isnan(
        cube[:, :, i]
    ).sum()

    print(name, ":", missing)

print("\nSTATUS: TEMPORAL SEQUENCES READY")
