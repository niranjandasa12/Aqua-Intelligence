from pathlib import Path
import pandas as pd
import numpy as np

from scipy.stats import (
    pearsonr,
    spearmanr,
    linregress
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path("datasets/processed/cgwb")
OUT = Path("outputs/validation")

OUT.mkdir(parents=True, exist_ok=True)

DATASETS = [
    "unconfined_dug_wells",
    "all_suitable_dug_wells"
]

SCALES = ["0p5deg", "1deg", "3deg"]

WELL_THRESHOLDS = [1, 3, 5]

results = []
regional_results = []
combined_results = []

print("=" * 75)
print("INDEPENDENT GROUNDWATER STATISTICAL VALIDATION")
print("=" * 75)


def correlation(x, y, method="pearson"):

    x = np.asarray(x)
    y = np.asarray(y)

    if len(x) < 3:
        return np.nan

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan

    if method == "pearson":
        return float(pearsonr(x, y).statistic)

    return float(spearmanr(x, y).statistic)


def calculate_metrics(df):

    x = df["well_gwsa_cm"].to_numpy()
    y = df["satellite_gwsa_cm"].to_numpy()

    return {
        "records": len(df),
        "Pearson_R": correlation(x, y),
        "Spearman_R": correlation(
            x, y, method="spearman"
        ),
        "R2": r2_score(x, y) if (
            len(x) >= 2 and np.std(x) > 0
        ) else np.nan,
        "RMSE_cm": np.sqrt(
            mean_squared_error(x, y)
        ),
        "MAE_cm": mean_absolute_error(x, y),
        "Bias_cm": np.mean(y - x)
    }


def deseasonalize(df):

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month

    for col in [
        "well_gwsa_cm",
        "satellite_gwsa_cm"
    ]:

        climatology = df.groupby(
            "month"
        )[col].transform("mean")

        df[f"{col}_deseasonalized"] = (
            df[col] - climatology
        )

    return df


def calculate_trend(df, column):

    df = df.sort_values("date")

    if len(df) < 12:
        return np.nan

    if df["date"].dt.month.nunique() < 4:
        return np.nan

    # Joint regression with seasonal indicators.

    time = (
        df["date"] - df["date"].min()
    ).dt.days.to_numpy() / 365.2425

    if np.ptp(time) < 5:
        return np.nan

    months = df["date"].dt.month.to_numpy()

    design = np.column_stack([
        np.ones(len(df)),
        time,
        months == 5,
        months == 8,
        months == 11
    ]).astype(float)

    coefficients = np.linalg.lstsq(
        design,
        df[column].to_numpy(),
        rcond=None
    )[0]

    return float(coefficients[1])


for name in DATASETS:

    print("\n" + "=" * 75)
    print("DATASET:", name)

    for scale in SCALES:

        for threshold in WELL_THRESHOLDS:

            path = ROOT / (
                f"{name}_{scale}_min{threshold}.parquet"
            )

            df = pd.read_parquet(path)

            df["date"] = pd.to_datetime(
                df["date"]
            )

            df = df.dropna(subset=[
                "well_gwsa_cm",
                "satellite_gwsa_cm"
            ])

            metrics = calculate_metrics(df)

            metrics.update({
                "dataset": name,
                "scale": scale,
                "minimum_wells": threshold
            })

            region_rows = []
            deseasonalized_parts = []

            for keys, region in df.groupby([
                "region_lat",
                "region_lon"
            ]):

                if len(region) < 12:
                    continue

                if region["date"].dt.month.nunique() < 4:
                    continue

                region = deseasonalize(region)

                deseasonalized_parts.append(region)

                regional = calculate_metrics(region)

                well_trend = calculate_trend(
                    region, "well_gwsa_cm"
                )

                satellite_trend = calculate_trend(
                    region, "satellite_gwsa_cm"
                )

                if (
                    np.isfinite(well_trend)
                    and np.isfinite(satellite_trend)
                ):

                    agreement = int(
                        np.sign(well_trend)
                        == np.sign(satellite_trend)
                    )

                else:
                    agreement = np.nan

                regional.update({
                    "dataset": name,
                    "scale": scale,
                    "minimum_wells": threshold,
                    "region_lat": keys[0],
                    "region_lon": keys[1],
                    "mean_well_count":
                        region["well_count"].mean(),
                    "Deseasonalized_R": correlation(
                        region[
                            "well_gwsa_cm_deseasonalized"
                        ],
                        region[
                            "satellite_gwsa_cm_deseasonalized"
                        ]
                    ),
                    "Well_trend_cm_year": well_trend,
                    "Satellite_trend_cm_year":
                        satellite_trend,
                    "Trend_direction_agreement":
                        agreement
                })

                region_rows.append(regional)
                regional_results.append(regional)

            if region_rows:

                region_df = pd.DataFrame(region_rows)

                metrics["evaluated_regions"] = len(
                    region_df
                )

                metrics["Median_regional_R"] = (
                    region_df["Pearson_R"].median()
                )

                metrics["Median_deseasonalized_R"] = (
                    region_df[
                        "Deseasonalized_R"
                    ].median()
                )

                metrics["Trend_agreement_percent"] = (
                    region_df[
                        "Trend_direction_agreement"
                    ].mean() * 100
                )

                metrics["Trend_eligible_regions"] = (
                    region_df[
                        "Trend_direction_agreement"
                    ].notna().sum()
                )

            if deseasonalized_parts:

                adjusted = pd.concat(
                    deseasonalized_parts,
                    ignore_index=True
                )

                metrics["Deseasonalized_R"] = (
                    correlation(
                        adjusted[
                            "well_gwsa_cm_deseasonalized"
                        ],
                        adjusted[
                            "satellite_gwsa_cm_deseasonalized"
                        ]
                    )
                )

            results.append(metrics)

            print(
                f"{scale:7s} | "
                f"Min wells: {threshold} | "
                f"R: {metrics['Pearson_R']:.4f} | "
                f"RMSE: {metrics['RMSE_cm']:.4f} cm | "
                f"MAE: {metrics['MAE_cm']:.4f} cm"
            )

    # Combined monitored-area time series.

    series_files = [
        (
            f"minimum_{threshold}_wells",
            OUT / f"{name}_combined_min{threshold}.csv"
        )
        for threshold in WELL_THRESHOLDS
    ]

    series_files.append((
        "fixed_cells",
        OUT / f"{name}_fixed_cells.csv"
    ))

    for label, path in series_files:

        if not path.exists():
            continue

        df = pd.read_csv(path)

        df["date"] = pd.to_datetime(df["date"])

        df = df.dropna(subset=[
            "well_gwsa_cm",
            "satellite_gwsa_cm"
        ])

        df = deseasonalize(df)

        metrics = calculate_metrics(df)

        metrics.update({
            "dataset": name,
            "comparison": label,
            "Deseasonalized_R": correlation(
                df["well_gwsa_cm_deseasonalized"],
                df["satellite_gwsa_cm_deseasonalized"]
            ),
            "Well_trend_cm_year": calculate_trend(
                df, "well_gwsa_cm"
            ),
            "Satellite_trend_cm_year": calculate_trend(
                df, "satellite_gwsa_cm"
            ),
            "Mean_grid_count": df["grid_count"].mean(),
            "Mean_well_count": df["well_count"].mean()
        })

        combined_results.append(metrics)

        print(
            f"Combined {label} | "
            f"R: {metrics['Pearson_R']:.4f} | "
            f"RMSE: {metrics['RMSE_cm']:.4f} cm"
        )


summary = pd.DataFrame(results)

regional_summary = pd.DataFrame(
    regional_results
)

combined_summary = pd.DataFrame(
    combined_results
)

summary.to_csv(
    OUT / "independent_validation_metrics.csv",
    index=False
)

regional_summary.to_csv(
    OUT / "individual_region_metrics.csv",
    index=False
)

combined_summary.to_csv(
    OUT / "combined_area_validation_metrics.csv",
    index=False
)

primary = summary[
    summary["dataset"].eq(
        "unconfined_dug_wells"
    )
].copy()

primary.to_csv(
    OUT / "primary_validation_metrics.csv",
    index=False
)

print("\n" + "=" * 75)
print("PRIMARY MULTI-SCALE VALIDATION RESULTS")

columns = [
    "scale",
    "minimum_wells",
    "records",
    "Pearson_R",
    "Spearman_R",
    "R2",
    "RMSE_cm",
    "MAE_cm",
    "Bias_cm",
    "Deseasonalized_R",
    "Trend_agreement_percent"
]

print(primary[columns].round(4).to_string(
    index=False
))

print("\n" + "=" * 75)
print("PRIMARY COMBINED MONITORED-AREA RESULTS")

print(
    combined_summary[
        combined_summary["dataset"].eq(
            "unconfined_dug_wells"
        )
    ].round(4).to_string(index=False)
)

print("\nALL INDEPENDENT VALIDATION METRICS GENERATED")
