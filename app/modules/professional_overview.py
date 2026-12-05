from pathlib import Path
from functools import lru_cache

import streamlit as st
import pandas as pd
import numpy as np
import geopandas as gpd
import plotly.graph_objects as go


ROOT = Path(__file__).resolve().parents[2]

RISK_PATH = ROOT / "outputs/risk/all_groundwater_risk.parquet"

BOUNDARY_PATH = ROOT / "datasets/boundaries/india_boundary.geojson"

LABELS = [
    "Very Low", "Low", "Moderate",
    "High", "Very High"
]

COLORS = [
    "#16A34A", "#84CC16", "#EAB308",
    "#F97316", "#DC2626"
]

HORIZONS = {
    1: "April 2026",
    3: "June 2026",
    6: "September 2026",
    12: "March 2027"
}


@lru_cache(maxsize=1)
def load_data():

    data = pd.read_parquet(RISK_PATH)

    boundary = gpd.read_file(
        BOUNDARY_PATH
    ).to_crs("EPSG:4326")

    return data, boundary


def area_mean(frame, column):

    weights = np.cos(
        np.radians(frame["lat"])
    )

    return float(
        np.average(
            frame[column],
            weights=weights
        )
    )


def create_risk_map(data, boundary):

    data = data.copy()

    data["display_risk"] = (
        data["risk_category"].map({
            label: i
            for i, label in enumerate(LABELS, 1)
        }).astype(float)
    )

    latitudes = np.arange(
        8.25, 38, 0.5
    )

    longitudes = np.arange(
        68.25, 98, 0.5
    )

    def pivot(column):

        return data.pivot(
            index="lat",
            columns="lon",
            values=column
        ).reindex(
            index=latitudes,
            columns=longitudes
        ).to_numpy()

    risk = pivot("display_risk")
    prediction = pivot("predicted_gwsa_cm")
    grid_ids = pivot("grid_id")
    scores = pivot("risk_score")

    custom = np.stack(
        [grid_ids, prediction, scores],
        axis=-1
    )

    scale = []

    for i, color in enumerate(COLORS):

        scale.extend([
            [i / 5, color],
            [(i + 1) / 5, color]
        ])

    fig = go.Figure()

    fig.add_trace(
        go.Heatmap(
            x=longitudes,
            y=latitudes,
            z=risk,
            customdata=custom,
            colorscale=scale,
            zmin=0.5,
            zmax=5.5,
            hoverongaps=False,
            xgap=0.5,
            ygap=0.5,
            colorbar=dict(
                tickvals=[1, 2, 3, 4, 5],
                ticktext=LABELS,
                title="Risk"
            ),
            hovertemplate=(
                "Grid %{customdata[0]:.0f}<br>"
                "Latitude: %{y:.2f}<br>"
                "Longitude: %{x:.2f}<br>"
                "GWSA: %{customdata[1]:.2f} cm<br>"
                "Risk score: %{customdata[2]:.2f}"
                "<extra></extra>"
            )
        )
    )

    for geometry in boundary.geometry:

        polygons = (
            list(geometry.geoms)
            if geometry.geom_type == "MultiPolygon"
            else [geometry]
        )

        for polygon in polygons:

            if polygon.geom_type != "Polygon":
                continue

            x, y = polygon.exterior.xy

            fig.add_trace(
                go.Scatter(
                    x=list(x),
                    y=list(y),
                    mode="lines",
                    line=dict(
                        color="#334155",
                        width=1
                    ),
                    hoverinfo="skip",
                    showlegend=False
                )
            )

    fig.update_layout(
        height=590,
        margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="#EAF2F8",
        paper_bgcolor="#FFFFFF",
        dragmode="zoom",
        xaxis=dict(
            title="Longitude",
            range=[67.5, 98.5],
            showgrid=False
        ),
        yaxis=dict(
            title="Latitude",
            range=[7.5, 38.5],
            scaleanchor="x",
            scaleratio=1,
            showgrid=False
        )
    )

    return fig


def render_professional_overview():

    data, boundary = load_data()

    st.markdown("""
    <div style="
        background:linear-gradient(
            120deg,#071C33,#075985
        );
        color:white;
        padding:30px;
        border-radius:18px;
        margin-bottom:20px;
    ">
        <div style="
            color:#7DD3FC;
            font-size:12px;
            letter-spacing:3px;
        ">
            ENVIRONMENTAL INTELLIGENCE PLATFORM
        </div>
        <h1 style="
            color:white;
            margin:8px 0;
            font-size:38px;
        ">
            Groundwater AI
        </h1>
        <p style="color:#CBD5E1;">
            Satellite-based monitoring, predictive
            analytics and regional groundwater
            risk assessment.
        </p>
        <div style="
            color:#BAE6FD;
            font-size:13px;
        ">
            INDIA | LOCAL AI | RESEARCH PROTOTYPE
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "Satellite observations: 2002–March 2026 | "
        "Forecast origin: March 2026 | "
        "Archived forecasts, not live monitoring"
    )

    horizon = st.selectbox(
        "Select monitoring horizon",
        [1, 3, 6, 12],
        index=3,
        format_func=lambda h: (
            f"{h} months — {HORIZONS[h]}"
        ),
        key="professional_horizon"
    )

    selected = data[
        data["horizon_months"] == horizon
    ].copy()

    high_risk = selected[
        selected["risk_category"].isin(
            ["High", "Very High"]
        )
    ]

    national_prediction = area_mean(
        selected, "predicted_gwsa_cm"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Monitored grid cells",
        f'{selected["grid_id"].nunique():,}'
    )

    c2.metric(
        "Trained forecasting models",
        "28"
    )

    c3.metric(
        "High & very high risk",
        len(high_risk)
    )

    c4.metric(
        "Mean storage anomaly",
        f"{national_prediction:.2f} cm"
    )

    if not high_risk.empty:

        st.warning(
            f"{len(high_risk)} grid cells are "
            f"classified as High or Very High "
            f"for {HORIZONS[horizon]}. "
            "These are heuristic screening results."
        )

    st.divider()

    left, right = st.columns([3, 2])

    with left:

        st.subheader("National groundwater risk map")

        st.plotly_chart(
            create_risk_map(selected, boundary),
            use_container_width=True
        )

        st.caption(
            "Hover over a cell for groundwater "
            "anomaly, coordinates and risk score. "
            "Zoom to explore regional conditions."
        )

    with right:

        st.subheader("Risk distribution")

        counts = (
            selected["risk_category"]
            .value_counts()
            .reindex(LABELS, fill_value=0)
        )

        fig = go.Figure(
            go.Pie(
                labels=LABELS,
                values=counts.tolist(),
                hole=0.65,
                sort=False,
                marker=dict(colors=COLORS)
            )
        )

        fig.update_layout(
            height=340,
            margin=dict(l=10, r=10, t=20, b=20),
            annotations=[dict(
                text=f"{len(selected):,}<br>Grids",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=18)
            )],
            legend=dict(
                orientation="h",
                y=-0.1
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        for label, count in counts.items():

            st.write(f"{label}: **{count} grids**")

            st.progress(
                float(count / len(selected))
            )

    st.divider()

    st.subheader("National groundwater forecast")

    dates = ["2026-03-01"]
    values = [
        area_mean(
            selected,
            "groundwater_anomaly_cm"
        )
    ]

    for h in [1, 3, 6, 12]:

        frame = data[
            data["horizon_months"] == h
        ]

        dates.append(
            str(
                pd.Timestamp(
                    frame["target_date"].iloc[0]
                ).date()
            )
        )

        values.append(
            area_mean(
                frame,
                "predicted_gwsa_cm"
            )
        )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=values,
            mode="lines+markers",
            fill="tozeroy",
            fillcolor="rgba(14,165,233,0.10)",
            line=dict(
                color="#0284C7",
                width=3
            ),
            marker=dict(size=10),
            name="Storage anomaly",
            hovertemplate="%{x}<br>%{y:.2f} cm"
        )
    )

    fig.add_hline(
        y=0,
        line_dash="dot"
    )

    fig.update_layout(
        height=360,
        xaxis_title="Forecast target date",
        yaxis_title="Storage anomaly (cm)",
        margin=dict(t=20, b=20)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Area-weighted regional estimates relative "
        "to the 2004–2009 reference period. "
        "The first point is the origin estimate."
    )

    st.divider()

    st.subheader("Priority groundwater hotspots")

    hotspots = selected.sort_values(
        "risk_score",
        ascending=False
    ).head(10)

    table = hotspots[[
        "grid_id",
        "lat",
        "lon",
        "predicted_gwsa_cm",
        "groundwater_trend_cm_year",
        "risk_score",
        "risk_category"
    ]].copy()

    table.columns = [
        "Grid ID",
        "Latitude",
        "Longitude",
        "Forecast (cm)",
        "Trend (cm/year)",
        "Risk score",
        "Risk level"
    ]

    st.dataframe(
        table.round(3),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download priority hotspot data",
        data=table.to_csv(index=False),
        file_name=f"groundwater_hotspots_{horizon}m.csv",
        mime="text/csv"
    )

    st.divider()

    st.subheader("Regional groundwater explorer")

    grid_id = st.selectbox(
        "Select groundwater grid",
        sorted(selected["grid_id"].unique()),
        key="overview_grid_selector"
    )

    profile = data[
        data["grid_id"] == grid_id
    ].sort_values("horizon_months")

    first = profile.iloc[0]

    st.caption(
        f'Grid {grid_id} | '
        f'{first["lat"]:.2f} N, '
        f'{first["lon"]:.2f} E'
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=profile["target_date"],
            y=profile["predicted_gwsa_cm"],
            mode="lines+markers",
            name="Forecast",
            error_y=dict(
                type="data",
                symmetric=False,
                array=(
                    profile["upper_90"]
                    - profile["predicted_gwsa_cm"]
                ),
                arrayminus=(
                    profile["predicted_gwsa_cm"]
                    - profile["lower_90"]
                )
            ),
            line=dict(color="#0284C7")
        )
    )

    fig.update_layout(
        height=350,
        title="Regional forecast — 90% intervals",
        yaxis_title="Storage anomaly (cm)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        "Data sources: NASA GRACE/GRACE-FO, "
        "GLDAS and independent CGWB monitoring "
        "data. Predictions describe regional "
        "storage anomalies, not individual wells."
    )
