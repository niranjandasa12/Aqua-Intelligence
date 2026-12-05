from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import folium

from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DATA = ROOT / "datasets" / "processed"

st.set_page_config(
    page_title="Groundwater Intelligence",
    page_icon="💧",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
[data-testid="stMetric"] {
    background: #F1F5F9;
    padding: 16px;
    border-radius: 10px;
    border: 1px solid #E2E8F0;
}
</style>
""", unsafe_allow_html=True)

COLORS = {
    "Very Low": "#15803d",
    "Low": "#84cc16",
    "Moderate": "#eab308",
    "High": "#f97316",
    "Very High": "#dc2626"
}

LABELS = list(COLORS.keys())

HORIZONS = {
    1: "April 2026",
    3: "June 2026",
    6: "September 2026",
    12: "March 2027"
}


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_data
def load_parquet(path):
    return pd.read_parquet(path)


def image(path, caption=None):

    if path.exists():
        st.image(
            str(path),
            caption=caption,
            use_container_width=True
        )
    else:
        st.warning(f"Image unavailable: {path.name}")


def download_csv(df, filename):

    st.download_button(
        "Download CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv"
    )


forecast = load_csv(
    OUT / "forecasts" /
    "future_forecast_summary.csv"
)

risk = load_parquet(
    OUT / "risk" /
    "all_groundwater_risk.parquet"
)

risk_summary = load_csv(
    OUT / "risk" /
    "groundwater_risk_summary.csv"
)

performance = load_csv(
    OUT / "final_test_results.csv"
)

st.sidebar.title("💧 Groundwater AI")

st.sidebar.caption(
    "Satellite-Based Modeling and Monitoring "
    "of Groundwater Storage Using Machine Learning"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Historical Analysis",
        "AI Model Performance",
        "Groundwater Forecasting",
        "Risk Screening",
        "Explainable AI",
        "Uncertainty Analysis",
        "Independent Validation",
        "Image Assessment", "Data Export"
    ]
)

# AQUA DESIGN START
import sys as _aqua_sys
from pathlib import Path as _AquaPath
_aqua_root = str(_AquaPath(__file__).resolve().parents[1])
if _aqua_root not in _aqua_sys.path:
    _aqua_sys.path.insert(0, _aqua_root)
from app.modules.aqua_design import apply_design as _aqua_apply_design
_aqua_apply_design(page)
# AQUA DESIGN END


st.sidebar.divider()

st.sidebar.info(
    "Satellite observations: 2002–March 2026\n\n"
    "Forecast origin: March 2026\n\n"
    "Research prototype — not live monitoring."
)


# ===================================================
# PAGE 1: OVERVIEW
# ===================================================

if page == "Overview":

    from app.modules.aqua_overview import render_professional_overview as _aqua_overview
    _aqua_overview()


# ===================================================
# PAGE 2: HISTORICAL ANALYSIS
# ===================================================

elif page == "Historical Analysis":

    st.title("Historical Groundwater Analysis")

    history = load_csv(
        DATA / "groundwater_timeseries.csv"
    )

    history["date"] = pd.to_datetime(
        history["date"]
    )

    years = st.slider(
        "Select year range",
        2002, 2026, (2002, 2026)
    )

    filtered = history[
        history["date"].dt.year.between(
            years[0], years[1]
        )
    ]

    fig = px.line(
        filtered,
        x="date",
        y="groundwater_anomaly_cm",
        title="Historical Groundwater Storage Anomaly",
        labels={
            "date": "Date",
            "groundwater_anomaly_cm": "GWSA (cm)"
        }
    )

    fig.update_traces(connectgaps=False)
    fig.add_hline(y=0, line_dash="dash")

    st.plotly_chart(
        fig, use_container_width=True
    )

    left, right = st.columns(2)

    with left:

        image(
            OUT / "graphs" /
            "05_groundwater_depletion_map.png"
        )

        image(
            OUT / "graphs" /
            "03_seasonal_groundwater_pattern.png"
        )

    with right:

        image(
            OUT / "graphs" /
            "06_latest_groundwater_map.png"
        )

        image(
            OUT / "graphs" /
            "07_correlation_heatmap.png"
        )

    st.dataframe(
        filtered,
        use_container_width=True
    )

    download_csv(
        filtered,
        "historical_groundwater.csv"
    )


# ===================================================
# PAGE 3: AI MODEL PERFORMANCE
# ===================================================

elif page == "AI Model Performance":

    st.title("AI Model Performance")

    horizon = st.selectbox(
        "Forecast horizon (months)",
        [1, 3, 6, 12]
    )

    selected = performance[
        (performance["horizon"] == horizon)
        & (
            performance["evaluation_subset"]
            == "common"
        )
    ].copy()

    if selected.empty:

        st.warning(
            "No matching evaluation records found."
        )

    else:

        metric = st.selectbox(
            "Evaluation metric",
            ["RMSE", "MAE", "R2", "RMSE_skill"]
        )

        selected = selected.sort_values(
            metric,
            ascending=metric in ["RMSE", "MAE"]
        )

        fig = px.bar(
            selected,
            x="model",
            y=metric,
            color="model",
            title=f"{horizon}-Month Model Comparison"
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(
            fig, use_container_width=True
        )

        st.dataframe(
            selected,
            use_container_width=True
        )

        download_csv(
            selected,
            f"model_comparison_{horizon}m.csv"
        )

    st.info(
        "R² measures explained variance, "
        "not classification accuracy. "
        "The six-month ensemble underperformed "
        "the seasonal baseline. Test results were "
        "examined during model development."
    )


# ===================================================
# PAGE 4: GROUNDWATER FORECASTING
# ===================================================

elif page == "Groundwater Forecasting":

    st.title("Groundwater Storage Forecasting")

    horizon = st.selectbox(
        "Forecast horizon",
        [1, 3, 6, 12],
        format_func=lambda x:
            f"{x} months — {HORIZONS[x]}"
    )

    subset = risk[
        risk["horizon_months"] == horizon
    ].copy()

    row = forecast[
        forecast["horizon_months"] == horizon
    ].iloc[0]

    a, b, c = st.columns(3)

    a.metric(
        "Predicted mean GWSA",
        f"{row['mean_predicted_gwsa_cm']:.2f} cm"
    )

    b.metric(
        "Change from March 2026",
        f"{row['mean_predicted_change_cm']:.2f} cm"
    )

    c.metric(
        "Declining grid cells",
        int(row["declining_grid_cells"])
    )

    left, right = st.columns(2)

    with left:

        image(
            OUT / "maps" / "forecasts" /
            f"gwsa_forecast_{horizon}m.png"
        )

    with right:

        image(
            OUT / "maps" / "forecasts" /
            f"groundwater_change_{horizon}m.png"
        )

    st.subheader("Interactive grid-cell forecast")

    grid_id = st.selectbox(
        "Select satellite grid ID",
        sorted(subset["grid_id"].unique())
    )

    cell = subset[
        subset["grid_id"] == grid_id
    ].iloc[0]

    st.write(
        f"Latitude: {cell['lat']:.2f}°, "
        f"Longitude: {cell['lon']:.2f}°"
    )

    cell_history = risk[
        risk["grid_id"] == grid_id
    ].sort_values("horizon_months")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=cell_history["target_date"],
        y=cell_history["upper_90"],
        line=dict(width=0),
        showlegend=False
    ))

    fig.add_trace(go.Scatter(
        x=cell_history["target_date"],
        y=cell_history["lower_90"],
        fill="tonexty",
        fillcolor="rgba(14,165,233,0.18)",
        line=dict(width=0),
        name="90% prediction interval"
    ))

    fig.add_trace(go.Scatter(
        x=cell_history["target_date"],
        y=cell_history["predicted_gwsa_cm"],
        mode="lines+markers",
        name="Predicted GWSA"
    ))

    fig.add_trace(go.Scatter(
        x=["2026-03-01"],
        y=[cell["groundwater_anomaly_cm"]],
        mode="markers",
        name="Observed origin"
    ))

    fig.update_layout(
        yaxis_title="GWSA (cm)",
        xaxis_title="Target date"
    )

    st.plotly_chart(
        fig, use_container_width=True
    )

    download_csv(
        subset,
        f"groundwater_forecast_{horizon}m.csv"
    )


# ===================================================
# PAGE 5: RISK SCREENING
# ===================================================

elif page == "Risk Screening":

    st.title("Groundwater Depletion Risk Screening")

    horizon = st.selectbox(
        "Forecast horizon",
        [1, 3, 6, 12],
        format_func=lambda x: HORIZONS[x]
    )

    subset = risk[
        risk["horizon_months"] == horizon
    ].copy()

    high = subset[
        subset["risk_category"].isin(
            ["High", "Very High"]
        )
    ]

    a, b, c = st.columns(3)

    a.metric("Evaluated cells", len(subset))
    b.metric("High / Very High", len(high))
    c.metric(
        "High-risk cell share",
        f"{len(high)/len(subset)*100:.2f}%"
    )

    left, right = st.columns(2)

    with left:

        image(
            OUT / "maps" / "risk" /
            f"groundwater_risk_{horizon}m.png"
        )

    with right:

        counts = risk_summary[
            risk_summary["horizon_months"]
            == horizon
        ]

        fig = px.pie(
            counts,
            names="risk_category",
            values="grid_cells",
            color="risk_category",
            color_discrete_map=COLORS,
            hole=0.45
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    st.subheader("Interactive groundwater risk map")

    categories = st.multiselect(
        "Display risk categories",
        LABELS,
        default=["High", "Very High"]
    )

    mapped = subset[
        subset["risk_category"].isin(categories)
    ]

    m = folium.Map(
        location=[22.5, 79.0],
        zoom_start=5,
        tiles="CartoDB positron"
    )

    for _, r in mapped.iterrows():

        popup = (
            f"Grid: {r['grid_id']}<br>"
            f"Risk: {r['risk_category']}<br>"
            f"Score: {r['risk_score']:.2f}<br>"
            f"GWSA: {r['predicted_gwsa_cm']:.2f} cm<br>"
            f"Change: {r['predicted_change_cm']:.2f} cm"
        )

        folium.Rectangle(
            bounds=[
                [r["lat"]-0.25, r["lon"]-0.25],
                [r["lat"]+0.25, r["lon"]+0.25]
            ],
            color=COLORS[str(r["risk_category"])],
            weight=0.5,
            fill=True,
            fill_opacity=0.65,
            popup=popup
        ).add_to(m)

    st_folium(
        m,
        height=550,
        use_container_width=True,
        returned_objects=[]
    )

    st.subheader("Top 25 screening hotspots")

    hotspots = subset.nlargest(
        25, "risk_score"
    )

    st.dataframe(
        hotspots[[
            "grid_id",
            "lat",
            "lon",
            "predicted_gwsa_cm",
            "predicted_change_cm",
            "groundwater_trend_cm_year",
            "risk_score",
            "risk_category"
        ]],
        use_container_width=True
    )

    st.warning(
        "Screening thresholds and weights are "
        "heuristic and are not independently "
        "validated groundwater stress categories."
    )

    download_csv(
        hotspots,
        f"groundwater_hotspots_{horizon}m.csv"
    )


# ===================================================
# PAGE 6: EXPLAINABLE AI
# ===================================================

elif page == "Explainable AI":

    st.title("Explainable Artificial Intelligence")

    st.write(
        "SHAP analysis of hybrid tree-model "
        "residual corrections."
    )

    horizon = st.selectbox(
        "Forecast horizon",
        [1, 3, 6, 12]
    )

    model = st.selectbox(
        "Model",
        ["hybridrandomforest", "hybridxgboost"]
    )

    folder = OUT / "graphs" / "shap"

    files = sorted(
        folder.glob(
            f"{model}_{horizon}m_*.png"
        )
    )

    if not files:

        st.info(
            "No SHAP graphs for this selection. "
            "Some models use a zero residual weight."
        )

    for i in range(0, len(files), 2):

        columns = st.columns(2)

        for col, path in zip(
            columns, files[i:i+2]
        ):

            with col:
                image(path)

    report = OUT / "shap" / \
        "shap_analysis_summary.csv"

    if report.exists():

        st.dataframe(
            load_csv(report),
            use_container_width=True
        )

    st.info(
        "SHAP explains model contributions, "
        "not physical causality or the entire ensemble."
    )


# ===================================================
# PAGE 7: UNCERTAINTY ANALYSIS
# ===================================================

elif page == "Uncertainty Analysis":

    st.title("Forecast Uncertainty Analysis")

    horizon = st.selectbox(
        "Forecast horizon",
        [1, 3, 6, 12]
    )

    level = st.selectbox(
        "Prediction interval",
        [80, 90, 95],
        index=1
    )

    subset = risk[
        risk["horizon_months"] == horizon
    ].copy()

    subset["interval_width_cm"] = (
        subset[f"upper_{level}"]
        - subset[f"lower_{level}"]
    )

    a, b = st.columns(2)

    a.metric(
        "Nominal interval coverage",
        f"{level}%"
    )

    b.metric(
        "Mean interval width",
        f"{subset['interval_width_cm'].mean():.2f} cm"
    )

    left, right = st.columns(2)

    with left:

        image(
            OUT / "graphs" / "uncertainty" /
            f"prediction_interval_{horizon}m.png"
        )

    with right:

        image(
            OUT / "graphs" / "uncertainty" /
            "coverage_comparison.png"
        )

    summary = load_csv(
        OUT / "uncertainty" /
        "uncertainty_summary.csv"
    )

    st.dataframe(
        summary,
        use_container_width=True
    )

    st.warning(
        "Prediction intervals are empirically "
        "calibrated from validation residuals. "
        "They do not guarantee future coverage "
        "or represent all physical uncertainties."
    )


# ===================================================
# PAGE 8: INDEPENDENT VALIDATION
# ===================================================

elif page == "Independent Validation":

    st.title("Independent Groundwater Validation")

    a, b, c, d = st.columns(4)

    a.metric("Matched wells", "1,970")
    b.metric("Matched observations", "129,827")
    c.metric("Maximum regional R", "0.849")
    d.metric("Trend agreement", "64.71%")

    left, right = st.columns(2)

    with left:

        image(
            OUT / "graphs" / "validation" /
            "02_regional_correlation_map.png"
        )

    with right:

        image(
            OUT / "graphs" / "validation" /
            "04_trend_agreement_map.png"
        )

    image(
        OUT / "graphs" / "validation" /
        "10_extended_groundwater_timeseries.png"
    )

    st.subheader("Combined-area validation")

    combined = load_csv(
        OUT / "validation" /
        "combined_area_validation_metrics.csv"
    )

    st.dataframe(
        combined,
        use_container_width=True
    )

    st.subheader("Extended validation through 2024")

    extended = load_csv(
        OUT / "validation" /
        "extended_validation_metrics.csv"
    )

    st.dataframe(
        extended,
        use_container_width=True
    )

    st.warning(
        "Combined-area storage validation shows "
        "weak correlations and negative R². "
        "Regional agreement varies substantially. "
        "The 2023–2024 extension contains only "
        "eight seasonal observations."
    )


# ===================================================
# PAGE 9: DATA EXPORT
# ===================================================

elif page == "Image Assessment":
    import sys
    from pathlib import Path
    root_path = str(Path(__file__).resolve().parents[1])
    if root_path not in sys.path:
        sys.path.insert(0, root_path)
    from app.modules.image_assessment_page import render_image_assessment
    render_image_assessment()

elif page == "Data Export":

    st.title("Research Data Export")

    exports = {
        "All groundwater forecasts":
            OUT / "forecasts" /
            "all_groundwater_forecasts.csv",

        "Forecast summary":
            OUT / "forecasts" /
            "future_forecast_summary.csv",

        "Groundwater risk screening":
            OUT / "risk" /
            "all_groundwater_risk.csv",

        "Risk screening summary":
            OUT / "risk" /
            "groundwater_risk_summary.csv",

        "Model evaluation results":
            OUT / "final_test_results.csv",

        "Independent validation metrics":
            OUT / "validation" /
            "independent_validation_metrics.csv",

        "Extended validation metrics":
            OUT / "validation" /
            "extended_validation_metrics.csv"
    }

    for label, path in exports.items():

        if path.exists():

            st.download_button(
                label=f"Download {label}",
                data=path.read_bytes(),
                file_name=path.name,
                mime="text/csv",
                key=path.name
            )

        else:

            st.warning(
                f"Unavailable: {path.name}"
            )


st.divider()

st.caption(
    "Groundwater Intelligence Platform | "
    "Academic Research Prototype | "
    "NASA GRACE / GRACE-FO, GLDAS and "
    "CGWB-derived monitoring observations"
)
