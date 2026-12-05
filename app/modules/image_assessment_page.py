from pathlib import Path
import hashlib
import json

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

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

from app.modules.groundwater_assessment import (
    assess_groundwater
)

from app.modules.report_generator import (
    generate_assessment_pdf
)


ROOT = Path(__file__).resolve().parents[2]

RISK_COLORS = {
    "Very Low": "#16A34A",
    "Low": "#84CC16",
    "Moderate": "#EAB308",
    "High": "#F97316",
    "Very High": "#DC2626"
}

RGB_INDICATORS = {
    "green_vegetation_pct": "Green vegetation-like",
    "exposed_soil_like_pct": "Exposed-soil-like",
    "water_like_colour_pct": "Water-like colours",
    "bright_neutral_pct": "Bright neutral",
    "dark_region_pct": "Dark regions",
    "other_region_pct": "Other regions"
}


def show_environment(analysis, mode):

    st.subheader("Environmental image analysis")

    if mode == "rgb":

        validation = analysis["validation"]

        c1, c2 = st.columns(2)

        c1.metric(
            "Image relevance score",
            f'{validation["relevance_score"]:.4f}'
        )

        c2.metric(
            "Image type",
            analysis["image_type"].replace("_", " ").title()
        )

        st.write(
            "Detected category:",
            analysis["detected_category"]
        )

        if analysis.get("original_image") is not None:

            left, right = st.columns(2)

            with left:
                st.image(
                    analysis["original_image"],
                    caption="Uploaded image",
                    use_container_width=True
                )

            with right:
                st.image(
                    analysis["segmentation_image"],
                    caption="RGB colour segmentation",
                    use_container_width=True
                )

        indicators = analysis["indicators"]

        labels = list(RGB_INDICATORS.values())

        values = [
            indicators[key]
            for key in RGB_INDICATORS
        ]

        fig = go.Figure(
            go.Pie(
                labels=labels,
                values=values,
                hole=0.4,
                marker=dict(
                    colors=[
                        "#22C55E",
                        "#B46E2D",
                        "#1E90FF",
                        "#CBD5E1",
                        "#475569",
                        "#94A3B8"
                    ]
                )
            )
        )

        fig.update_layout(
            title="Visible colour distribution",
            height=380
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        for observation in analysis["observations"]:
            st.write("-", observation)

    else:

        metadata = analysis["metadata"]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Spectral bands",
            metadata["band_count"]
        )

        c2.metric(
            "Usable pixels",
            f'{metadata["valid_pixel_pct"]:.1f}%'
        )

        c3.metric(
            "Raster dimensions",
            f'{metadata["width"]} x {metadata["height"]}'
        )

        columns = st.columns(4)

        for column, name in zip(
            columns,
            ["NDVI", "NDWI", "NDMI", "NDBI"]
        ):

            column.metric(
                name,
                f'{analysis["statistics"][name]["mean"]:.4f}'
            )

        statistics = pd.DataFrame(
            analysis["statistics"]
        ).T

        st.dataframe(
            statistics.round(4),
            use_container_width=True
        )

        st.caption(
            "NDMI and NDBI are mathematical negatives "
            "when calculated from the same bands."
        )

    st.info(analysis["limitation"])


def show_forecasts(assessment):

    st.divider()

    st.header("Groundwater Forecast Results")

    forecasts = assessment["groundwater_forecasts"]

    first = forecasts[0]

    st.caption(
        f'Forecast origin: {first["forecast_origin"]} | '
        "Reference period: 2004-2009"
    )

    st.warning(
        "Archived forecasts from March 2026. "
        "These are not live groundwater measurements."
    )

    location = assessment["location"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Origin storage anomaly",
        f'{first["current_groundwater_anomaly_cm"]:.2f} cm'
    )

    c2.metric(
        "Historical trend",
        f'{first["historical_trend_cm_year"]:+.3f} cm/year'
    )

    c3.metric(
        "Groundwater grid",
        location["grid_id"]
    )

    st.subheader("Forecast horizons")

    columns = st.columns(4)

    for column, row in zip(columns, forecasts):

        with column:

            st.metric(
                f'{row["horizon_months"]}-month forecast',
                f'{row["predicted_groundwater_anomaly_cm"]:.2f} cm',
                delta=f'{row["predicted_change_cm"]:+.2f} cm',
                delta_color="off"
            )

            st.caption(row["target_date"])

            risk = row["risk_category"]

            colour = RISK_COLORS.get(risk, "#64748B")

            st.markdown(
                f'<div style="color:{colour};'
                f'font-weight:bold;">{risk} Risk</div>',
                unsafe_allow_html=True
            )

    interval_level = st.selectbox(
        "Prediction interval",
        ["80", "90", "95"],
        index=1,
        format_func=lambda value: f"{value}%",
        key="assessment_interval_level"
    )

    dates = [
        row["target_date"]
        for row in forecasts
    ]

    predictions = [
        row["predicted_groundwater_anomaly_cm"]
        for row in forecasts
    ]

    lower = [
        row["prediction_intervals"][interval_level][0]
        for row in forecasts
    ]

    upper = [
        row["prediction_intervals"][interval_level][1]
        for row in forecasts
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=predictions,
            mode="lines+markers",
            name="Groundwater forecast",
            error_y=dict(
                type="data",
                symmetric=False,
                array=[
                    u-p for u, p in zip(
                        upper, predictions
                    )
                ],
                arrayminus=[
                    p-l for p, l in zip(
                        predictions, lower
                    )
                ],
                visible=True
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[first["forecast_origin"]],
            y=[first["current_groundwater_anomaly_cm"]],
            mode="markers",
            name="Origin estimate",
            marker=dict(
                size=12,
                symbol="diamond"
            )
        )
    )

    fig.add_hline(
        y=0,
        line_dash="dot"
    )

    fig.update_layout(
        title="Regional groundwater forecast",
        xaxis_title="Forecast target date",
        yaxis_title="Groundwater storage anomaly (cm)",
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    table = []

    for row in forecasts:

        interval = row["prediction_intervals"][
            interval_level
        ]

        table.append({
            "Horizon": row["horizon_months"],
            "Target date": row["target_date"],
            "GWSA (cm)": round(
                row["predicted_groundwater_anomaly_cm"], 3
            ),
            "Change (cm)": round(
                row["predicted_change_cm"], 3
            ),
            "Lower bound": round(interval[0], 3),
            "Upper bound": round(interval[1], 3),
            "Risk score": round(row["risk_score"], 2),
            "Risk category": row["risk_category"]
        })

    st.dataframe(
        pd.DataFrame(table),
        use_container_width=True
    )

    st.subheader("Recommendations")

    for recommendation in assessment["recommendations"]:
        st.write("-", recommendation)

    with st.expander("Scientific limitations"):

        for limitation in assessment["limitations"]:
            st.write("-", limitation)


def identify_test_fixture(content):

    folders = [
        ROOT / "datasets/multispectral/test",
        ROOT / "datasets/image_validation/valid"
    ]

    digest = hashlib.sha256(content).digest()

    for folder in folders:

        if not folder.exists():
            continue

        for path in folder.iterdir():

            if not path.is_file():
                continue

            if path.stat().st_size != len(content):
                continue

            if hashlib.sha256(
                path.read_bytes()
            ).digest() == digest:

                return True

    return False


def render_image_assessment():

    st.title("Image-Based Groundwater Assessment")

    st.markdown(
        "Upload environmental imagery or a calibrated "
        "multispectral GeoTIFF to obtain environmental "
        "indicators and existing regional groundwater forecasts."
    )

    st.info(
        "Uploaded images provide environmental context. "
        "They do not independently measure groundwater "
        "or modify the trained forecasting models."
    )

    mode = st.radio(
        "Select image analysis mode",
        ["rgb", "multispectral"],
        format_func=lambda value: (
            "Environmental / RGB image"
            if value == "rgb"
            else "Multispectral GeoTIFF"
        ),
        horizontal=True
    )

    if mode == "rgb":

        uploaded = st.file_uploader(
            "Upload environmental image",
            type=["jpg", "jpeg", "png", "webp"],
            key="groundwater_rgb_upload"
        )

    else:

        st.caption(
            "Required band descriptions: green, red, "
            "nir, swir1, clear_mask. "
            "The raster must have valid georeferencing "
            "and calibrated reflectance."
        )

        uploaded = st.file_uploader(
            "Upload multispectral GeoTIFF",
            type=["tif", "tiff"],
            key="groundwater_multispectral_upload"
        )

    if uploaded is None:

        st.session_state.pop(
            "image_assessment_state", None
        )

        st.info("Upload an image to begin.")

        return

    content = uploaded.getvalue()

    upload_id = hashlib.sha256(
        mode.encode() + content
    ).hexdigest()

    state = st.session_state.get(
        "image_assessment_state"
    )

    # Analyse each uploaded image once per session.

    if state is None or state["upload_id"] != upload_id:

        st.session_state.pop(
            "image_assessment_state", None
        )

        try:

            with st.spinner(
                "Validating and analysing uploaded image..."
            ):

                if mode == "rgb":

                    analysis = analyze_environment(
                        content
                    )

                else:

                    analysis = analyze_multispectral(
                        content
                    )

                    # Avoid retaining large spectral arrays
                    # in Streamlit session memory.

                    analysis.pop("index_arrays", None)

        except Exception:

            st.error(
                "The uploaded image could not be analysed."
            )

            return

        state = {
            "upload_id": upload_id,
            "analysis": analysis,
            "assessment": None,
            "signature": None,
            "pdf": None
        }

        st.session_state[
            "image_assessment_state"
        ] = state

    analysis = state["analysis"]

    # Invalid images must never proceed to forecasts.

    if not analysis["accepted"]:

        st.error(analysis["message"])

        st.caption(
            f'Error code: {analysis["error_code"]}'
        )

        for reason in analysis.get("review_reasons", []):
            st.warning(reason)

        return

    st.success("Image validation passed.")

    show_environment(analysis, mode)

    st.divider()

    st.header("Location and Coverage Validation")

    widget_id = upload_id[:16]

    if mode == "multispectral":

        latitude = analysis["metadata"][
            "centre_latitude"
        ]

        longitude = analysis["metadata"][
            "centre_longitude"
        ]

        source = "GeoTIFF raster centre"

    else:

        gps = extract_gps(content)

        if gps["accepted"]:

            latitude = gps["latitude"]
            longitude = gps["longitude"]

            source = "EXIF GPS metadata"

            st.success("GPS metadata detected.")

        else:

            st.warning(
                "GPS metadata unavailable. "
                "Enter the actual image location manually."
            )

            c1, c2 = st.columns(2)

            latitude = c1.text_input(
                "Latitude",
                placeholder="Example: 13.0827",
                key=f"latitude_{widget_id}"
            )

            longitude = c2.text_input(
                "Longitude",
                placeholder="Example: 80.2707",
                key=f"longitude_{widget_id}"
            )

            source = "Manual coordinates"

            if not latitude or not longitude:

                state["assessment"] = None
                state["pdf"] = None

                return

    st.write("Location source:", source)

    coverage = validate_location_enhanced(
        latitude,
        longitude
    )

    nearby_available = (
        coverage.get("error_code")
        == "CONFIRMATION_REQUIRED"
    )

    if not coverage["accepted"] and not nearby_available:

        state["assessment"] = None
        state["pdf"] = None

        st.error(coverage["message"])

        return

    latitude = float(latitude)
    longitude = float(longitude)

    signature = (
        upload_id,
        latitude,
        longitude,
        coverage["grid_id"]
    )

    # Invalidate previous results when inputs change.

    if state["signature"] != signature:

        state["assessment"] = None
        state["pdf"] = None
        state["signature"] = signature

    location_key = hashlib.sha256(
        repr(signature).encode()
    ).hexdigest()[:16]

    c1, c2, c3 = st.columns(3)

    c1.metric("Latitude", f"{latitude:.5f}")

    c2.metric("Longitude", f"{longitude:.5f}")

    c3.metric(
        "Grid ID",
        coverage["grid_id"]
    )

    st.write(
        "Grid centre:",
        coverage["grid_latitude"],
        coverage["grid_longitude"]
    )

    st.write(
        "Distance to grid centre:",
        f'{coverage["distance_to_grid_center_km"]:.2f} km'
    )

    if nearby_available:

        st.warning(coverage["warning"])

    else:

        st.success("Direct regional coverage available.")

    allow_approximate = False

    if nearby_available:

        allow_approximate = st.checkbox(
            "I accept nearby regional information "
            "instead of direct coverage.",
            key=f"approximate_{location_key}"
        )

    confirmed = st.checkbox(
        "I confirm that these coordinates describe "
        "the intended image location.",
        key=f"confirm_{location_key}"
    )

    ready = confirmed and (
        not nearby_available or allow_approximate
    )

    if not ready:

        state["assessment"] = None
        state["pdf"] = None

    if st.button(
        "Generate Groundwater Assessment",
        type="primary",
        disabled=not ready,
        key="generate_groundwater_assessment"
    ):

        state["assessment"] = None
        state["pdf"] = None

        try:

            with st.spinner(
                "Preparing groundwater assessment..."
            ):

                result = assess_groundwater(
                    content,
                    mode=mode,
                    latitude=latitude,
                    longitude=longitude,
                    location_confirmed=confirmed,
                    allow_approximate=allow_approximate
                )

        except Exception:

            st.error(
                "Groundwater assessment could not be completed."
            )

            return

        if not result["accepted"]:

            st.error(result["message"])

            return

        if identify_test_fixture(content):

            result["test_context"] = (
                "Known development test image. "
                "Image provenance and location pairing "
                "are not independently verified."
            )

        state["assessment"] = result

        try:

            state["pdf"] = generate_assessment_pdf(
                result
            )

        except Exception:

            st.warning(
                "Assessment completed, but PDF generation failed. "
                "JSON export remains available."
            )

    assessment = state.get("assessment")

    if assessment is None or not ready:
        return

    st.success(
        "Integrated groundwater assessment completed."
    )

    if assessment.get("test_context"):

        st.warning(assessment["test_context"])

    show_forecasts(assessment)

    st.divider()

    st.header("Download Assessment Reports")

    c1, c2 = st.columns(2)

    if state.get("pdf") is not None:

        c1.download_button(
            "Download PDF Report",
            data=state["pdf"],
            file_name="groundwater_assessment.pdf",
            mime="application/pdf"
        )

    c2.download_button(
        "Download JSON Report",
        data=json.dumps(
            assessment,
            indent=4,
            allow_nan=False
        ),
        file_name="groundwater_assessment.json",
        mime="application/json"
    )


