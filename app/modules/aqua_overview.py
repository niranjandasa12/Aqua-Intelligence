
"National monitoring overview, using existing archived model outputs only."
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import plotly.graph_objects as go
import streamlit as st
from app.modules.aqua_design import palette

ROOT = Path(__file__).resolve().parents[2]
LEVELS = ["Very Low", "Low", "Moderate", "High", "Very High"]
RISK_COLORS = ["#16A34A", "#84CC16", "#EAB308", "#F97316", "#DC2626"]
HORIZONS = [1, 3, 6, 12]

@st.cache_data(show_spinner=False)
def load_overview(risk_mtime, boundary_mtime):
    data = pd.read_parquet(ROOT / "outputs/risk/all_groundwater_risk.parquet")
    boundary = gpd.read_file(ROOT / "datasets/boundaries/india_boundary.geojson").to_crs(4326)
    return data, boundary


def mean(frame, name):
    values = frame[name].to_numpy(float)
    weights = np.cos(np.deg2rad(frame["lat"].to_numpy(float)))
    mask = np.isfinite(values) & np.isfinite(weights)
    return float(np.average(values[mask], weights=weights[mask])) if mask.any() else np.nan


def format_chart(fig, height=350):
    fig.update_layout(height=height, margin=dict(l=12,r=12,t=30,b=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=-.18))
    return fig


def risk_map(frame, boundary, mode):
    lat = np.arange(8.25, 38, .5)
    lon = np.arange(68.25, 98, .5)
    frame = frame.assign(risk_code=frame.risk_category.map(dict(zip(LEVELS, range(1,6)))).astype(float))
    def pivot(key):
        return frame.pivot(index="lat",columns="lon",values=key).reindex(index=lat,columns=lon).to_numpy(float)
    custom = np.stack([pivot("grid_id"),pivot("predicted_gwsa_cm"),pivot("risk_score"),pivot("groundwater_trend_cm_year")],axis=-1)
    options = dict(x=lon,y=lat,customdata=custom,hoverongaps=False,xgap=.4,ygap=.4,
        hovertemplate="Grid %{customdata[0]:.0f}<br>%{y:.2f}° N, %{x:.2f}° E<br>Forecast: %{customdata[1]:.2f} cm<br>Risk score: %{customdata[2]:.2f}<br>Trend: %{customdata[3]:.2f} cm/year<extra></extra>")
    if mode == "Risk level":
        scale = [item for i,c in enumerate(RISK_COLORS) for item in ([i/5,c],[(i+1)/5,c])]
        options.update(z=pivot("risk_code"),zmin=.5,zmax=5.5,colorscale=scale,
                       colorbar=dict(tickvals=list(range(1,6)),ticktext=LEVELS,title="Risk"))
    else:
        col = "predicted_gwsa_cm" if mode == "Storage anomaly" else "groundwater_trend_cm_year"
        z = pivot(col)
        bound = max(float(np.nanmax(np.abs(z))),.01)
        options.update(z=z,zmin=-bound,zmax=bound,colorscale="RdBu",colorbar=dict(title="cm" if mode=="Storage anomaly" else "cm/year"))
    fig = go.Figure(go.Heatmap(**options))
    # Outline is a simplified study boundary, not an official territorial map.
    for geom in boundary.geometry:
        for poly in (geom.geoms if geom.geom_type=="MultiPolygon" else [geom]):
            if poly.geom_type == "Polygon":
                x,y = poly.exterior.xy
                fig.add_trace(go.Scatter(x=list(x),y=list(y),mode="lines",line=dict(color="#64748B",width=1.1),hoverinfo="skip",showlegend=False))
    fig.update_xaxes(title="Longitude",range=[67.5,98.5],showgrid=False)
    fig.update_yaxes(title="Latitude",range=[7.5,38.5],scaleanchor="x",scaleratio=1,showgrid=False)
    return format_chart(fig,560)


def render_professional_overview():
    accent, glow, _, _ = palette()
    risk_path = ROOT / "outputs/risk/all_groundwater_risk.parquet"
    boundary_path = ROOT / "datasets/boundaries/india_boundary.geojson"
    data, boundary = load_overview(risk_path.stat().st_mtime_ns, boundary_path.stat().st_mtime_ns)
    labels = {h: pd.Timestamp(data.loc[data.horizon_months==h,"target_date"].iloc[0]).strftime("%b %Y") for h in HORIZONS}
    origin = pd.Timestamp(data.forecast_origin.iloc[0])
    st.markdown(f'''<div class="aqua-hero"><div class="eyebrow">AQUA INTELLIGENCE / NATIONAL WORKSPACE</div><h1>Groundwater intelligence centre</h1><p>Explore satellite-derived groundwater conditions, regional forecasts and environmental evidence in one research workspace.</p><div class="meta">INDIA STUDY REGION &nbsp; • &nbsp; FORECAST ORIGIN {origin.strftime('%b %Y').upper()} &nbsp; • &nbsp; ARCHIVED FORECASTS</div></div>''',unsafe_allow_html=True)
    left,right = st.columns([2,3])
    h = left.selectbox("Forecast horizon",HORIZONS,index=3,format_func=lambda v:f"{v} months · {labels[v]}",key="aqua_overview_horizon")
    layer = right.radio("Map layer",["Risk level","Storage anomaly","Historical trend"],horizontal=True,key="aqua_map_layer")
    selected = data.loc[data.horizon_months==h].copy()
    high = selected.risk_category.isin(["High","Very High"])
    c = st.columns(4)
    c[0].metric("Supported grids",f"{selected.grid_id.nunique():,}")
    c[1].metric("Forecast storage anomaly",f"{mean(selected,'predicted_gwsa_cm'):+.2f} cm",f"{mean(selected,'predicted_change_cm'):+.2f} cm vs origin",delta_color="off")
    c[2].metric("High / very high risk",f"{high.sum():,}",f"{high.mean():.1%} of grids",delta_color="off")
    c[3].metric("Forecasting models","28")
    st.caption("Storage anomaly relative to 2004–2009; risk counts are grid counts, not population or area. All forecasts are from the fixed origin, not live observations.")
    a,b = st.columns([3,2])
    with a:
        with st.container(border=True):
            st.subheader("Geospatial explorer")
            st.plotly_chart(risk_map(selected,boundary,layer),use_container_width=True,key="aqua_map")
            st.caption("Hover for cell values; zoom or pan to explore. Blank cells have no coverage. Simplified study boundary; 0.5° display grid does not imply native satellite resolution.")
    with b:
        with st.container(border=True):
            st.subheader("Risk distribution")
            counts = selected.risk_category.value_counts().reindex(LEVELS,fill_value=0)
            fig = go.Figure(go.Pie(labels=LEVELS,values=counts.tolist(),hole=.72,sort=False,marker=dict(colors=RISK_COLORS),textinfo="percent"))
            fig.add_annotation(text=f"{len(selected):,}<br>cells",x=.5,y=.5,showarrow=False,font=dict(size=18))
            st.plotly_chart(format_chart(fig,320),use_container_width=True,key="aqua_risk_donut")
            for name,num,color in zip(LEVELS,counts,RISK_COLORS):
                st.markdown(f'<div style="display:flex;align-items:center;gap:8px;font-size:.86rem"><span style="width:10px;height:10px;border-radius:50%;background:{color}"></span><span>{name}</span><span style="margin-left:auto;font-weight:600">{num:,}</span></div>',unsafe_allow_html=True)
                st.progress(float(num/len(selected)))
            st.caption("Screening categories, not official groundwater classifications.")
    a,b = st.columns([3,2])
    with a:
        with st.container(border=True):
            st.subheader("Study-region forecast")
            dates=[origin]+[pd.Timestamp(data.loc[data.horizon_months==k,"target_date"].iloc[0]) for k in HORIZONS]
            vals=[mean(selected,"groundwater_anomaly_cm")]+[mean(data.loc[data.horizon_months==k],"predicted_gwsa_cm") for k in HORIZONS]
            fig=go.Figure(go.Scatter(x=dates[1:],y=vals[1:],mode="lines+markers",line=dict(color=accent,width=3,dash="dash"),marker=dict(size=9),name="Forecast"))
            fig.add_trace(go.Scatter(x=dates[:1],y=vals[:1],mode="markers",marker=dict(color=glow,size=11,symbol="diamond"),name="Origin estimate"))
            fig.add_hline(y=0,line_dash="dot",line_color="#64748B")
            fig.update_yaxes(title="Storage anomaly (cm)")
            st.plotly_chart(format_chart(fig),use_container_width=True,key="aqua_national")
            st.caption("Cosine-latitude-weighted means of supported cells; dashed lines connect discrete forecast horizons.")
    with b:
        with st.container(border=True):
            st.subheader("Priority hotspots")
            hot=selected.sort_values(["risk_score","grid_id"],ascending=[False,True]).head(10)
            table=hot[["grid_id","lat","lon","risk_score","risk_category"]].rename(columns={"grid_id":"Grid","lat":"Lat","lon":"Lon","risk_score":"Score","risk_category":"Risk"})
            st.dataframe(table.round(2),hide_index=True,use_container_width=True)
            st.download_button("Export hotspot list",table.to_csv(index=False),f"hotspots_{h}m.csv","text/csv",key="aqua_hotspot_export")
    with st.container(border=True):
        st.subheader("Regional forecast profile")
        grid_labels = {r.grid_id: f"Grid {r.grid_id} · {r.lat:.2f}° N, {r.lon:.2f}° E" for r in selected.itertuples()}
        grid = st.selectbox("Find a grid by ID or coordinates",list(grid_labels),format_func=grid_labels.__getitem__,key="aqua_grid")
        profile=data.loc[data.grid_id==grid].sort_values("horizon_months")
        level=st.radio("Prediction interval",[80,90,95],index=1,horizontal=True,key="aqua_interval")
        y=profile.predicted_gwsa_cm
        fig=go.Figure(go.Scatter(x=profile.target_date,y=y,mode="lines+markers",line=dict(color=accent,width=3),name="Forecast",error_y=dict(type="data",symmetric=False,array=profile[f"upper_{level}"]-y,arrayminus=y-profile[f"lower_{level}"],visible=True)))
        fig.add_trace(go.Scatter(x=[origin],y=[profile.groundwater_anomaly_cm.iloc[0]],mode="markers",name="Origin estimate",marker=dict(color=glow,size=11,symbol="diamond")))
        fig.add_hline(y=0,line_dash="dot",line_color="#64748B")
        fig.update_yaxes(title="Storage anomaly (cm)")
        st.plotly_chart(format_chart(fig),use_container_width=True,key="aqua_profile")
        st.dataframe(profile[["target_date","predicted_gwsa_cm",f"lower_{level}",f"upper_{level}","risk_category"]].round(3),hide_index=True,use_container_width=True)
    with st.expander("Data provenance and workflow"):
        st.write("NASA GRACE/GRACE-FO and GLDAS → storage anomaly estimation → ML/DL forecasts → weighted ensemble → uncertainty and heuristic risk screening. CGWB monitoring wells provide an independent comparison. Uploaded images add contextual evidence, not model inputs.")
        st.write("Observation period: April 2002–March 2026 (with missing GRACE months). All AI processing is local. No LLM or autonomous AI agent is used.")
        st.caption("Use the sidebar for historical analysis, validation, image scanning and data export.")
