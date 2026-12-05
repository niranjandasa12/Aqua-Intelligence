from io import BytesIO
from datetime import datetime
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle
)

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak
)


NAVY = colors.HexColor("#0F172A")
BLUE = colors.HexColor("#0369A1")
LIGHT = colors.HexColor("#F1F5F9")

RISK_COLORS = {
    "Very Low": "#DCFCE7",
    "Low": "#ECFCCB",
    "Moderate": "#FEF3C7",
    "High": "#FED7AA",
    "Very High": "#FECACA"
}


def create_forecast_chart(forecasts):

    origin = datetime.fromisoformat(
        forecasts[0]["forecast_origin"]
    )

    dates = [
        datetime.fromisoformat(row["target_date"])
        for row in forecasts
    ]

    predictions = np.array([
        row["predicted_groundwater_anomaly_cm"]
        for row in forecasts
    ])

    lower = np.array([
        row["prediction_intervals"]["90"][0]
        for row in forecasts
    ])

    upper = np.array([
        row["prediction_intervals"]["90"][1]
        for row in forecasts
    ])

    current = forecasts[0][
        "current_groundwater_anomaly_cm"
    ]

    fig, ax = plt.subplots(figsize=(8, 3.3))

    ax.scatter(
        [origin], [current],
        marker="s",
        color="black",
        label="Origin estimate",
        zorder=4
    )

    ax.errorbar(
        dates,
        predictions,
        yerr=[
            predictions - lower,
            upper - predictions
        ],
        fmt="o--",
        color="#0369A1",
        capsize=5,
        linewidth=1.8,
        label="Forecast with 90% interval"
    )

    ax.axhline(
        0,
        color="gray",
        linestyle=":",
        linewidth=1
    )

    ax.set_ylabel("Storage anomaly (cm)")
    ax.set_title("Regional Groundwater Forecast")
    ax.set_xticks([origin] + dates)

    ax.set_xticklabels([
        date.strftime("%b %Y")
        for date in [origin] + dates
    ])

    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

    fig.tight_layout()

    buffer = BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    buffer.seek(0)

    return buffer


def generate_assessment_pdf(assessment):

    # Never generate reports for rejected assessments.

    if assessment.get("accepted") is not True:
        raise ValueError(
            "Cannot generate a report for a rejected assessment."
        )

    location = assessment["location"]

    if (
        location.get("accepted") is not True
        or location.get("requires_confirmation", True)
    ):
        raise ValueError(
            "Location is not confirmed."
        )

    environment = assessment["environmental_analysis"]

    if environment.get("accepted") is not True:
        raise ValueError(
            "Environmental analysis was not accepted."
        )

    forecasts = sorted(
        assessment["groundwater_forecasts"],
        key=lambda row: row["horizon_months"]
    )

    if (
        len(forecasts) != 4
        or {
            row["horizon_months"]
            for row in forecasts
        } != {1, 3, 6, 12}
    ):
        raise ValueError(
            "Incomplete forecast information."
        )

    output = BytesIO()

    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=48,
        bottomMargin=48,
        title="Groundwater Assessment Report",
        author="Groundwater Intelligence System"
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="ReportTitle",
        fontName="Helvetica-Bold",
        fontSize=22,
        leading=26,
        textColor=NAVY,
        spaceAfter=10
    ))

    styles.add(ParagraphStyle(
        name="ReportSection",
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=BLUE,
        spaceBefore=10,
        spaceAfter=8
    ))

    styles.add(ParagraphStyle(
        name="ReportBody",
        fontName="Helvetica",
        fontSize=9.5,
        leading=14,
        textColor=NAVY,
        spaceAfter=6
    ))

    story = []

    def paragraph(text, style="ReportBody"):

        story.append(
            Paragraph(
                escape(str(text)),
                styles[style]
            )
        )

    def heading(text):
        paragraph(text, "ReportSection")

    def add_table(rows, widths, risk_column=None):

        table = Table(
            rows,
            colWidths=widths,
            repeatRows=1,
            hAlign="LEFT"
        )

        commands = [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, LIGHT]),
            ("LINEBELOW", (0, 0), (-1, -1),
             0.3, colors.HexColor("#CBD5E1"))
        ]

        if risk_column is not None:

            for index, row in enumerate(
                rows[1:], start=1
            ):

                colour = RISK_COLORS.get(
                    row[risk_column]
                )

                if colour:

                    commands.append((
                        "BACKGROUND",
                        (risk_column, index),
                        (risk_column, index),
                        colors.HexColor(colour)
                    ))

        table.setStyle(TableStyle(commands))

        story.append(table)
        story.append(Spacer(1, 8))

    # PAGE 1: Groundwater assessment

    paragraph(
        "Groundwater Assessment Report",
        "ReportTitle"
    )

    paragraph(assessment["project"])

    paragraph(
        "Generated: "
        + datetime.now().strftime("%d %B %Y")
    )

    if assessment.get("test_context"):
        paragraph(
            "TEST REPORT - "
            + assessment["test_context"]
        )

    heading("1. Location and coverage")

    coverage_rows = [
        ["Parameter", "Value"],
        ["Requested latitude",
         f'{location["latitude"]:.6f}'],
        ["Requested longitude",
         f'{location["longitude"]:.6f}'],
        ["Location source",
         location["location_source"]],
        ["Groundwater grid ID",
         str(location["grid_id"])],
        ["Grid centre",
         f'{location["grid_latitude"]:.2f}, '
         f'{location["grid_longitude"]:.2f}'],
        ["Coverage type",
         location["coverage_type"]],
        ["Distance to grid centre",
         f'{location["distance_to_grid_center_km"]:.2f} km']
    ]

    add_table(coverage_rows, [180, 330])

    if location.get("approximate"):

        paragraph(
            "WARNING: Nearby regional information only. "
            "The requested location has no direct coverage."
        )

    heading("2. Groundwater forecast")

    first = forecasts[0]

    paragraph(
        "Forecast origin: "
        + first["forecast_origin"]
        + ". Reference period: 2004-2009. "
        + "These are archived model forecasts, not live predictions."
    )

    paragraph(
        "Origin storage anomaly: "
        f'{first["current_groundwater_anomaly_cm"]:.2f} cm. '
        "Historical trend: "
        f'{first["historical_trend_cm_year"]:+.3f} cm/year.'
    )

    forecast_rows = [[
        "Horizon",
        "Target date",
        "GWSA (cm)",
        "Change (cm)",
        "Risk"
    ]]

    for row in forecasts:

        forecast_rows.append([
            f'{row["horizon_months"]} months',
            row["target_date"],
            f'{row["predicted_groundwater_anomaly_cm"]:.2f}',
            f'{row["predicted_change_cm"]:+.2f}',
            row["risk_category"]
        ])

    add_table(
        forecast_rows,
        [85, 105, 100, 110, 110],
        risk_column=4
    )

    chart = create_forecast_chart(forecasts)

    story.append(
        Image(
            chart,
            width=495,
            height=204
        )
    )

    # PAGE 2: Uncertainty and image analysis

    story.append(PageBreak())

    heading("3. Forecast uncertainty")

    uncertainty_rows = [[
        "Horizon",
        "80% interval",
        "90% interval",
        "95% interval"
    ]]

    for row in forecasts:

        intervals = row["prediction_intervals"]

        uncertainty_rows.append([
            f'{row["horizon_months"]} months',
            *[
                f'{intervals[level][0]:.2f} to '
                f'{intervals[level][1]:.2f}'
                for level in ["80", "90", "95"]
            ]
        ])

    add_table(
        uncertainty_rows,
        [85, 141, 142, 142]
    )

    paragraph(
        "Intervals are expressed in centimetres of "
        "equivalent water thickness and are empirically calibrated."
    )

    heading("4. Environmental image analysis")

    paragraph(
        "Analysis mode: "
        + assessment["analysis_mode"].upper()
    )

    if assessment["analysis_mode"] == "rgb":

        validation = environment["validation"]

        paragraph(
            "Detected image category: "
            + environment["detected_category"]
        )

        paragraph(
            "CLIP relevance score: "
            f'{validation["relevance_score"]:.5f}. '
            "This is not a calibrated probability of correctness."
        )

        indicator_names = {
            "green_vegetation_pct":
                "Green vegetation-like pixels",
            "exposed_soil_like_pct":
                "Exposed-soil-like pixels",
            "water_like_colour_pct":
                "Water-like colour pixels",
            "bright_neutral_pct":
                "Bright neutral pixels",
            "dark_region_pct":
                "Dark regions",
            "other_region_pct":
                "Other regions"
        }

        rows = [["Visual indicator", "Percentage"]]

        for key, label in indicator_names.items():

            value = environment["indicators"][key]

            rows.append([
                label,
                f"{value:.2f}%"
            ])

        add_table(rows, [350, 160])

        for observation in environment["observations"]:
            paragraph(observation)

    else:

        metadata = environment["metadata"]

        paragraph(
            "Raster CRS: "
            + metadata["crs"]
        )

        paragraph(
            "Usable raster pixels: "
            f'{metadata["valid_pixel_pct"]:.2f}%'
        )

        rows = [[
            "Index",
            "Mean",
            "Minimum",
            "Maximum"
        ]]

        for name, stats in (
            environment["statistics"].items()
        ):

            rows.append([
                name,
                f'{stats["mean"]:.4f}',
                f'{stats["minimum"]:.4f}',
                f'{stats["maximum"]:.4f}'
            ])

        add_table(
            rows,
            [120, 130, 130, 130]
        )

    paragraph(environment["limitation"])

    # PAGE 3: Recommendations and limitations

    story.append(PageBreak())

    heading("5. Groundwater risk screening")

    rows = [["Horizon", "Risk score", "Category"]]

    for row in forecasts:

        rows.append([
            f'{row["horizon_months"]} months',
            f'{row["risk_score"]:.2f} / 100',
            row["risk_category"]
        ])

    add_table(
        rows,
        [140, 180, 190],
        risk_column=2
    )

    heading("6. Recommendations")

    for index, recommendation in enumerate(
        assessment["recommendations"],
        start=1
    ):

        paragraph(
            f"{index}. {recommendation}"
        )

    heading("7. Scientific limitations")

    for index, limitation in enumerate(
        assessment["limitations"],
        start=1
    ):

        paragraph(
            f"{index}. {limitation}"
        )

    heading("8. Data and methodology")

    paragraph(
        "Groundwater source data: NASA GRACE/GRACE-FO "
        "and GLDAS Noah land-surface storage estimates."
    )

    paragraph(
        "Forecasting: weighted ensemble of trained "
        "machine learning and deep learning models."
    )

    paragraph(
        "Environmental analysis: local CLIP, OpenCV "
        "and multispectral normalized difference indices."
    )

    paragraph(
        "Research prototype. Not a substitute for "
        "professional hydrogeological surveys."
    )

    def draw_page(canvas, doc):

        width, height = A4

        canvas.setFillColor(NAVY)

        canvas.setFont("Helvetica-Bold", 9)

        canvas.drawString(
            36,
            height - 25,
            "GROUNDWATER INTELLIGENCE SYSTEM"
        )

        canvas.setStrokeColor(
            colors.HexColor("#CBD5E1")
        )

        canvas.line(
            36, height - 32,
            width - 36, height - 32
        )

        canvas.line(
            36, 35,
            width - 36, 35
        )

        canvas.setFont("Helvetica", 8)

        footer = (
            "TEST REPORT - Research prototype"
            if assessment.get("test_context")
            else "Research prototype"
        )

        canvas.drawString(
            36, 23, footer
        )

        canvas.drawRightString(
            width - 36,
            23,
            f"Page {doc.page}"
        )

    document.build(
        story,
        onFirstPage=draw_page,
        onLaterPages=draw_page
    )

    return output.getvalue()
