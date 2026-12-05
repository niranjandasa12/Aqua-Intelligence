from pathlib import Path
import json
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PRED = Path("outputs/predictions")
OUT = Path("outputs/uncertainty")
GRAPHS = Path("outputs/graphs/uncertainty")

OUT.mkdir(parents=True, exist_ok=True)
GRAPHS.mkdir(parents=True, exist_ok=True)

HORIZONS = [1, 3, 6, 12]
LEVELS = [0.80, 0.90, 0.95]

results = []
calibration = {}

print("=" * 65)
print("GROUNDWATER FORECAST UNCERTAINTY")
print("=" * 65)

for h in HORIZONS:

    print("\nFORECAST HORIZON:", h, "MONTHS")

    val = pd.read_parquet(
        PRED / f"ensemble_{h}m_validation.parquet"
    )

    test = pd.read_parquet(
        PRED / f"ensemble_{h}m_test.parquet"
    )

    keys = ["grid_id", "date", "target_date"]

    assert not val.duplicated(keys).any()
    assert not test.duplicated(keys).any()

    for frame in [val, test]:
        frame["date"] = pd.to_datetime(
            frame["date"]
        )

        frame["target_date"] = pd.to_datetime(
            frame["target_date"]
        )

        assert np.isfinite(
            frame[["target", "prediction"]]
            .to_numpy()
        ).all()

    assert (
        val["target_date"].max()
        < test["target_date"].min()
    )

    scores = np.abs(
        val["target"].to_numpy()
        - val["prediction"].to_numpy()
    )

    y = test["target"].to_numpy()
    p = test["prediction"].to_numpy()

    n = len(scores)

    output = test[[
        "grid_id",
        "date",
        "target_date",
        "lat",
        "lon",
        "target",
        "prediction"
    ]].copy()

    calibration[str(h)] = {}

    for level in LEVELS:

        label = int(level * 100)

        rank = min(
            n,
            int(np.ceil((n + 1) * level))
        )

        q = float(
            np.partition(scores, rank - 1)[rank - 1]
        )

        lower = p - q
        upper = p + q

        covered = (
            (y >= lower) & (y <= upper)
        )

        coverage = float(covered.mean())
        width = float(np.mean(upper - lower))

        alpha = 1 - level

        interval_score = (
            upper - lower
            + (2 / alpha)
            * np.maximum(lower - y, 0)
            + (2 / alpha)
            * np.maximum(y - upper, 0)
        )

        output[f"lower_{label}"] = lower
        output[f"upper_{label}"] = upper
        output[f"covered_{label}"] = covered

        calibration[str(h)][str(label)] = {
            "half_width_cm": q,
            "validation_records": n,
            "nominal_coverage": level
        }

        results.append({
            "horizon": h,
            "nominal_coverage": level,
            "empirical_coverage": coverage,
            "coverage_gap": coverage - level,
            "half_width_cm": q,
            "mean_interval_width_cm": width,
            "mean_interval_score": float(
                interval_score.mean()
            ),
            "validation_records": n,
            "test_records": len(test)
        })

        print(
            f"{label}% interval | "
            f"Coverage={coverage * 100:.2f}% | "
            f"Width={width:.4f} cm"
        )

    output.to_parquet(
        OUT / f"prediction_intervals_{h}m.parquet",
        index=False
    )

    # Monthly empirical coverage

    monthly = output.groupby("target_date").agg(
        coverage_80=("covered_80", "mean"),
        coverage_90=("covered_90", "mean"),
        coverage_95=("covered_95", "mean")
    )

    monthly.to_csv(
        OUT / f"monthly_coverage_{h}m.csv"
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    for label in [80, 90, 95]:

        ax.plot(
            monthly.index,
            monthly[f"coverage_{label}"] * 100,
            label=f"{label}% interval"
        )

        ax.axhline(
            label,
            linestyle="--",
            alpha=0.35
        )

    ax.set_title(
        f"Monthly Prediction Interval Coverage - {h}m"
    )

    ax.set_ylabel("Empirical coverage (%)")
    ax.set_xlabel("Target date")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        GRAPHS / f"monthly_coverage_{h}m.png",
        dpi=200
    )

    plt.close(fig)

    # Illustrate intervals for one grid cell

    grid_errors = (
        output.assign(
            abs_error=np.abs(
                output["target"]
                - output["prediction"]
            )
        )
        .groupby("grid_id")["abs_error"]
        .mean()
    )

    median_error = grid_errors.median()

    selected_grid = (
        grid_errors - median_error
    ).abs().idxmin()

    example = output[
        output["grid_id"] == selected_grid
    ].sort_values("target_date")

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.fill_between(
        example["target_date"],
        example["lower_95"],
        example["upper_95"],
        alpha=0.15,
        label="95% prediction interval"
    )

    ax.fill_between(
        example["target_date"],
        example["lower_80"],
        example["upper_80"],
        alpha=0.25,
        label="80% prediction interval"
    )

    ax.plot(
        example["target_date"],
        example["target"],
        color="black",
        linewidth=1.8,
        label="Satellite-derived GWSA"
    )

    ax.plot(
        example["target_date"],
        example["prediction"],
        linestyle="--",
        linewidth=1.8,
        label="Predicted GWSA"
    )

    ax.set_title(
        f"{h}-Month Forecast Uncertainty "
        f"- Grid {selected_grid}"
    )

    ax.set_ylabel("Groundwater anomaly (cm)")
    ax.set_xlabel("Target date")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        GRAPHS / f"prediction_interval_{h}m.png",
        dpi=200
    )

    plt.close(fig)

# Save final report

report = pd.DataFrame(results)

report.to_csv(
    OUT / "uncertainty_summary.csv",
    index=False
)

with open(
    OUT / "interval_calibration.json", "w"
) as f:
    json.dump(calibration, f, indent=4)

# Coverage comparison

fig, ax = plt.subplots(figsize=(9, 6))

for h in HORIZONS:

    subset = report[
        report["horizon"] == h
    ]

    ax.plot(
        subset["nominal_coverage"] * 100,
        subset["empirical_coverage"] * 100,
        marker="o",
        label=f"{h}-month forecast"
    )

ax.plot(
    [75, 100],
    [75, 100],
    "k--",
    label="Ideal calibration"
)

ax.set_xlabel("Nominal coverage (%)")
ax.set_ylabel("Empirical coverage (%)")
ax.set_title("Prediction Interval Calibration")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    GRAPHS / "coverage_comparison.png",
    dpi=200
)

plt.close(fig)

# Interval width comparison

pivot = report.pivot(
    index="horizon",
    columns="nominal_coverage",
    values="mean_interval_width_cm"
)

pivot.columns = [
    f"{int(x * 100)}%" for x in pivot.columns
]

ax = pivot.plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_xlabel("Forecast horizon (months)")
ax.set_ylabel("Prediction interval width (cm)")
ax.set_title("Forecast Uncertainty by Horizon")
ax.grid(axis="y", alpha=0.3)

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    GRAPHS / "interval_width_comparison.png",
    dpi=200
)

plt.close()

print("\n" + "=" * 65)
print("FINAL UNCERTAINTY SUMMARY")
print("=" * 65)

print(report.round(4).to_string(index=False))

print("\nSTATUS: UNCERTAINTY ESTIMATION COMPLETED")
