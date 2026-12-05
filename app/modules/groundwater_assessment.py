from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

from app.modules.environment_analyzer import (
    analyze_environment
)

from app.modules.multispectral_analyzer import (
    analyze_multispectral
)

from app.modules.location_validator import (
    extract_gps,
    validate_location_enhanced
)


ROOT = Path(__file__).resolve().parents[2]

RISK_PATH = (
    ROOT / "outputs/risk/all_groundwater_risk.parquet"
)

HORIZONS = {1, 3, 6, 12}

REQUIRED_COLUMNS = [
    "grid_id",
    "lat",
    "lon",
    "horizon_months",
    "forecast_origin",
    "target_date",
    "groundwater_anomaly_cm",
    "predicted_gwsa_cm",
    "predicted_change_cm",
    "lower_80",
    "upper_80",
    "lower_90",
    "upper_90",
    "lower_95",
    "upper_95",
    "groundwater_trend_cm_year",
    "risk_score",
    "risk_category"
]


def reject(code, message, **details):

    return {
        "accepted": False,
        "error_code": code,
        "message": message,
        **details
    }


@lru_cache(maxsize=1)
def load_forecast_data():

    data = pd.read_parquet(RISK_PATH)

    missing = set(REQUIRED_COLUMNS) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing forecast columns: {sorted(missing)}"
        )

    data = data[REQUIRED_COLUMNS].copy()

    if data.duplicated(
        ["grid_id", "horizon_months"]
    ).any():

        raise ValueError(
            "Duplicate grid forecast records"
        )

    return data


def get_grid_forecasts(grid_id):

    data = load_forecast_data()

    selected = data[
        data["grid_id"] == grid_id
    ].sort_values("horizon_months")

    if (
        len(selected) != 4
        or set(selected["horizon_months"]) != HORIZONS
    ):

        raise ValueError(
            "Incomplete groundwater forecast records"
        )

    numeric = [
        "groundwater_anomaly_cm",
        "predicted_gwsa_cm",
        "predicted_change_cm",
        "lower_80",
        "upper_80",
        "lower_90",
        "upper_90",
        "lower_95",
        "upper_95",
        "risk_score",
        "groundwater_trend_cm_year"
    ]

    if not np.isfinite(
        selected[numeric].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Non-finite groundwater forecast values"
        )

    if selected["forecast_origin"].nunique() != 1:
        raise ValueError(
            "Inconsistent forecast origins"
        )

    forecasts = []

    for row in selected.itertuples():

        prediction = float(row.predicted_gwsa_cm)

        origin = pd.Timestamp(row.forecast_origin)
        target = pd.Timestamp(row.target_date)

        expected_target = origin + pd.DateOffset(
            months=int(row.horizon_months)
        )

        if target != expected_target:
            raise ValueError(
                "Incorrect forecast target date"
            )

        if not (
            row.lower_95 <= row.lower_90
            <= row.lower_80 <= prediction
            <= row.upper_80 <= row.upper_90
            <= row.upper_95
        ):

            raise ValueError(
                "Invalid prediction intervals"
            )

        if not 0 <= row.risk_score <= 100:
            raise ValueError("Invalid risk score")

        risk_category = str(row.risk_category)

        if risk_category not in {
            "Very Low", "Low", "Moderate",
            "High", "Very High"
        }:

            raise ValueError("Invalid risk category")

        forecasts.append({
            "horizon_months": int(row.horizon_months),

            "forecast_origin": origin.strftime(
                "%Y-%m-%d"
            ),

            "target_date": target.strftime(
                "%Y-%m-%d"
            ),

            "current_groundwater_anomaly_cm": float(
                row.groundwater_anomaly_cm
            ),

            "predicted_groundwater_anomaly_cm":
                prediction,

            "predicted_change_cm": float(
                row.predicted_change_cm
            ),

            "historical_trend_cm_year": float(
                row.groundwater_trend_cm_year
            ),

            "risk_score": float(row.risk_score),

            "risk_category": risk_category,

            "prediction_intervals": {
                "80": [
                    float(row.lower_80),
                    float(row.upper_80)
                ],
                "90": [
                    float(row.lower_90),
                    float(row.upper_90)
                ],
                "95": [
                    float(row.lower_95),
                    float(row.upper_95)
                ]
            }
        })

    return forecasts


def generate_recommendations(forecasts):

    recommendations = []

    high_risk = any(
        row["risk_category"] in {
            "High", "Very High"
        }
        for row in forecasts
    )

    negative_trend = (
        forecasts[0]["historical_trend_cm_year"] < 0
    )

    if high_risk:

        recommendations.append(
            "Prioritize independent groundwater "
            "monitoring and local hydrogeological "
            "assessment."
        )

        recommendations.append(
            "Evaluate groundwater extraction and "
            "water conservation requirements."
        )

    if negative_trend:

        recommendations.append(
            "Monitor long-term depletion and evaluate "
            "the feasibility of recharge measures."
        )

    recommendations.append(
        "Compare regional predictions with local "
        "monitoring-well measurements before making "
        "groundwater management decisions."
    )

    return recommendations


def assess_groundwater(
    file_bytes,
    mode="rgb",
    latitude=None,
    longitude=None,
    location_confirmed=False,
    allow_approximate=False
):

    # Stage 1: Image validation and analysis

    if mode == "rgb":

        analysis = analyze_environment(file_bytes)

    elif mode == "multispectral":

        analysis = analyze_multispectral(file_bytes)

    else:

        return reject(
            "INVALID_MODE",
            "Select RGB or multispectral analysis."
        )

    if not analysis["accepted"]:

        return reject(
            analysis["error_code"],
            analysis["message"],
            failed_stage="IMAGE_VALIDATION"
        )

    # Keep assessment data JSON serializable.

    analysis.pop("original_image", None)
    analysis.pop("segmentation_image", None)
    analysis.pop("index_arrays", None)

    # Stage 2: Identify location

    if mode == "multispectral":

        metadata = analysis["metadata"]

        latitude = metadata["centre_latitude"]
        longitude = metadata["centre_longitude"]

        location_source = "GeoTIFF raster centre"

    else:

        gps = extract_gps(file_bytes)

        if gps["accepted"]:

            latitude = gps["latitude"]
            longitude = gps["longitude"]

            location_source = "EXIF GPS metadata"

        else:

            if latitude is None or longitude is None:

                return reject(
                    "LOCATION_REQUIRED",
                    "No GPS metadata found. "
                    "Enter latitude and longitude.",
                    failed_stage="LOCATION",
                    environmental_analysis=analysis
                )

            location_source = "Manual coordinates"

    # Stage 3: Geographical validation

    location = validate_location_enhanced(
        latitude,
        longitude,
        allow_approximate=(
            allow_approximate
            and location_confirmed
        )
    )

    location["location_source"] = location_source

    if not location["accepted"]:

        return reject(
            location["error_code"],
            location["message"],
            failed_stage="COVERAGE",
            location=location,
            environmental_analysis=analysis
        )

    if not location_confirmed:

        return reject(
            "LOCATION_CONFIRMATION_REQUIRED",
            "Confirm the selected location before "
            "generating a groundwater assessment.",
            failed_stage="LOCATION",
            location=location,
            environmental_analysis=analysis
        )

    # Stage 4: Retrieve regional forecasts

    try:

        forecasts = get_grid_forecasts(
            location["grid_id"]
        )

    except Exception as error:

        return reject(
            "FORECAST_DATA_ERROR",
            "Groundwater forecast data is unavailable "
            "or incomplete.",
            failed_stage="FORECAST",
            technical_error=str(error)
        )

    # Stage 5: Integrated assessment

    return {
        "accepted": True,
        "error_code": None,
        "message": (
            "Integrated groundwater assessment completed."
        ),

        "project": (
            "Satellite-Based Modeling and Monitoring "
            "of Groundwater Storage Using Machine Learning"
        ),

        "analysis_mode": mode,

        "location": location,

        "environmental_analysis": analysis,

        "groundwater_forecasts": forecasts,

        "recommendations": generate_recommendations(
            forecasts
        ),

        "limitations": [
            "Groundwater results represent regional "
            "satellite-derived storage anomalies.",

            "Uploaded images provide environmental "
            "context, not direct groundwater measurements.",

            "Image information does not modify the "
            "trained groundwater model predictions.",

            "Forecasts use a fixed historical origin "
            "and are not live satellite predictions.",

            "Risk categories are heuristic screening "
            "indicators, not official risk classifications.",

            "Location metadata cannot authenticate "
            "the actual origin of an image.",

            "GeoTIFF assessments use the raster centre "
            "rather than its entire geographical footprint.",

            "Prediction intervals are empirical and "
            "do not guarantee local coverage."
        ]
    }
