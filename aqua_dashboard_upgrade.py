#!/usr/bin/env python3
"""Install Aqua Intelligence UI on the existing groundwater project (Python 3.11+)."""
import argparse
import ast
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import tomllib

DESIGN = r"""
"Shared visual design; does not change scientific computations."
import streamlit as st
from html import escape

PALETTES = {
    "Ocean blue": ("#0284C7", "#22D3EE", "#082F49", "#075985"),
    "Emerald forest": ("#059669", "#34D399", "#052E2B", "#065F46"),
    "Aurora violet": ("#7C3AED", "#A78BFA", "#24134F", "#4338CA"),
    "Earth & copper": ("#B45309", "#FDBA74", "#431E12", "#92400E"),
}
PAGES = {
    "Overview": ("01 / MONITOR", "National monitoring centre"),
    "Historical Analysis": ("02 / EXPLORE", "Historical observations and seasonal patterns"),
    "AI Model Performance": ("03 / EVALUATE", "Forecast errors, baselines and model comparison"),
    "Groundwater Forecasting": ("04 / PREDICT", "Archived regional forecasts and uncertainty"),
    "Risk Screening": ("05 / PRIORITIZE", "Heuristic risk scores and regional hotspots"),
    "Explainable AI": ("06 / EXPLAIN", "Model contribution analysis"),
    "Uncertainty Analysis": ("07 / QUANTIFY", "Empirical prediction intervals and coverage"),
    "Independent Validation": ("08 / VERIFY", "Comparison with groundwater monitoring wells"),
    "Image Assessment": ("09 / SCAN", "Environmental image checks and regional assessment"),
    "Data Export": ("10 / EXPORT", "Research datasets and downloadable results"),
}


def palette():
    return PALETTES.get(st.session_state.get("aqua_palette"), PALETTES["Ocean blue"])


def apply_design(page):
    st.sidebar.divider()
    st.sidebar.selectbox("Interface accent", list(PALETTES), key="aqua_palette",
                         help="Changes interface accents, not groundwater risk colours.")
    st.sidebar.caption("Light / dark mode: open the top-right app menu, then Settings → Theme.")
    st.sidebar.caption("Research workspace · Local AI · March 2026 forecast origin")
    accent, glow, deep, gradient = palette()
    css = '''
    <style>
    :root { --aqua-accent: ACCENT; --aqua-glow: GLOW; }
    .stApp { font-variant-numeric: tabular-nums; }
    [data-testid="stMainBlockContainer"], .block-container {max-width: 1500px; padding-top: 2.7rem; padding-bottom: 3rem;}
    [data-testid="stSidebar"] {border-right: 1px solid color-mix(in srgb, currentColor 13%, transparent);}
    [data-testid="stSidebar"] [role="radiogroup"] {gap: 5px;}
    [data-testid="stSidebar"] [role="radiogroup"] label {padding: 8px 10px; border-radius: 10px; transition: background .15s ease;}
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {background: color-mix(in srgb, var(--aqua-accent) 12%, transparent);}
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background: color-mix(in srgb, var(--aqua-accent) 16%, transparent); box-shadow: inset 3px 0 var(--aqua-accent);}
    [data-testid="stMetric"] {box-sizing:border-box; background: color-mix(in srgb, currentColor 3%, transparent) !important; border: 1px solid color-mix(in srgb, currentColor 12%, transparent) !important; border-top: 3px solid var(--aqua-accent) !important; border-radius: 15px !important; padding: 17px 16px !important; box-shadow: 0 4px 16px rgba(0,0,0,.05); min-height: 112px; transition: transform .18s ease, box-shadow .18s ease;}
    [data-testid="stMetric"]:hover {transform: translateY(-2px); box-shadow: 0 7px 20px rgba(0,0,0,.10);}
    [data-testid="stMetricValue"] {font-size: clamp(1.4rem, 2.2vw, 2rem); font-weight: 700;}
    [data-testid="stMetricLabel"] {font-weight: 550;}
    [data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [data-testid="stImage"] {border-radius: 13px; overflow: hidden;}
    [data-testid="stFileUploaderDropzone"] {border: 1.5px dashed var(--aqua-accent); border-radius: 16px; padding: 20px;}
    [data-testid="stFileUploaderDropzone"]:hover {border-color: var(--aqua-glow);}
    [data-testid="stButton"] button, [data-testid="stDownloadButton"] button {border-radius: 10px; font-weight: 600; transition: transform .15s ease, box-shadow .15s ease;}
    [data-testid="stButton"] button:not(:disabled):hover, [data-testid="stDownloadButton"] button:not(:disabled):hover {box-shadow: 0 3px 12px color-mix(in srgb, var(--aqua-accent) 24%, transparent); transform: translateY(-1px);}
    [data-testid="stAlert"] {border-radius: 12px;}
    [data-testid="stExpander"] details {border-radius: 12px;}
    .aqua-crumb {border-left: 3px solid var(--aqua-accent); padding: 7px 12px; margin: 0 0 1rem; background: color-mix(in srgb, var(--aqua-accent) 7%, transparent); border-radius: 0 9px 9px 0;}
    .aqua-crumb small {font-size: .69rem; letter-spacing: .13em; font-weight: 700;}
    .aqua-crumb div {font-size: .86rem; margin-top: 4px;}
    .aqua-hero {padding: 30px; color: #fff; border-radius: 20px; background: radial-gradient(ellipse at 90% 10%, GLOW33, transparent 48%), linear-gradient(125deg, DEEP, GRADIENT); position: relative; overflow: hidden; margin-bottom: 1rem;}
    .aqua-hero h1 {color: white !important; font-size: clamp(1.9rem, 3vw, 3rem); line-height:1.15; margin: 8px 0; padding: 0; letter-spacing: -.04em;}
    .aqua-hero p {color:#E2E8F0 !important; max-width:680px; font-size:1rem;}
    .aqua-hero .eyebrow {font-size:.72rem; font-weight:700; letter-spacing:.19em; color:#BAE6FD;}
    .aqua-hero .meta {font-size:.76rem; color:#E2E8F0; border-top:1px solid #FFFFFF38; padding-top:13px; margin-top:20px;}
    @media(max-width: 700px) {.aqua-hero{padding:20px;} [data-testid="stMetric"]{min-height:unset; padding:12px !important;}}
    @media(prefers-reduced-motion: reduce) {* {transition:none !important;} [data-testid="stMetric"]:hover {transform:none;}}
    </style>
    '''.replace("ACCENT", accent).replace("GLOW", glow).replace("DEEP", deep).replace("GRADIENT", gradient)
    st.markdown(css, unsafe_allow_html=True)
    label, description = PAGES.get(page, ("WORKSPACE", str(page)))
    st.markdown(f'<div class="aqua-crumb"><small>AQUA INTELLIGENCE &nbsp; / &nbsp; {escape(label)}</small><div>{escape(description)}</div></div>', unsafe_allow_html=True)
"""

OVERVIEW = r"""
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
"""

THEME = '''
[theme]
font = "sans serif"
baseRadius = "medium"
buttonRadius = "medium"
showWidgetBorder = true
showSidebarBorder = true

[theme.light]
primaryColor = "#0284C7"
backgroundColor = "#F7FAFC"
secondaryBackgroundColor = "#E9F0F6"
textColor = "#10243A"
borderColor = "#CCDCE8"
chartCategoricalColors = ["#0284C7", "#0D9488", "#7C3AED", "#C2410C", "#475569", "#CA8A04"]

[theme.dark]
primaryColor = "#38BDF8"
backgroundColor = "#0B1726"
secondaryBackgroundColor = "#17283B"
textColor = "#E5EEF7"
borderColor = "#354C63"
chartCategoricalColors = ["#38BDF8", "#2DD4BF", "#A78BFA", "#FB923C", "#94A3B8", "#FACC15"]

[theme.light.sidebar]
backgroundColor = "#EDF4F9"
secondaryBackgroundColor = "#FFFFFF"

[theme.dark.sidebar]
backgroundColor = "#081321"
secondaryBackgroundColor = "#16273B"
'''


def patch_dashboard(code):
    if "# AQUA DESIGN START" in code:
        return code
    tree = ast.parse(code)
    nav = []
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        call = node.value
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute) or call.func.attr != 'radio':
            continue
        literals = {x.value for x in ast.walk(call) if isinstance(x, ast.Constant) and isinstance(x.value,str)}
        if {'Overview','Data Export'} <= literals:
            nav.append(node)
    if len(nav)!=1:
        raise ValueError('Cannot identify one top-level navigation radio; dashboard unchanged.')
    nav=nav[0]
    variable=nav.targets[0].id
    branches=[n for n in ast.walk(tree) if isinstance(n,ast.If) and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name) and n.test.left.id==variable and any(isinstance(c,ast.Constant) and c.value=='Overview' for c in n.test.comparators)]
    if len(branches)!=1:
        raise ValueError('Cannot identify Overview branch; dashboard unchanged.')
    node=branches[0]
    if node.body[0].lineno==node.lineno:
        raise ValueError('Unsupported inline Overview branch; dashboard unchanged.')
    lines=code.splitlines(keepends=True)
    insert = '''\n# AQUA DESIGN START\nimport sys as _aqua_sys\nfrom pathlib import Path as _AquaPath\n_aqua_root = str(_AquaPath(__file__).resolve().parents[1])\nif _aqua_root not in _aqua_sys.path:\n    _aqua_sys.path.insert(0, _aqua_root)\nfrom app.modules.aqua_design import apply_design as _aqua_apply_design\n_aqua_apply_design(PAGE_VAR)\n# AQUA DESIGN END\n\n'''.replace('PAGE_VAR',variable)
    indent=' '*node.body[0].col_offset
    body=indent+'from app.modules.aqua_overview import render_professional_overview as _aqua_overview\n'+indent+'_aqua_overview()\n'
    edits=[(nav.end_lineno,nav.end_lineno,insert),(node.body[0].lineno-1,node.body[-1].end_lineno,body)]
    for start,end,replacement in sorted(edits,reverse=True):
        lines[start:end]=[replacement]
    result=''.join(lines)
    compile(result,'dashboard.py','exec')
    return result


def patch_config(old):
    # Preserve unrelated sections exactly, replace only theme tables.
    kept=[]; skip=False
    for line in old.splitlines(keepends=True):
        m=re.match(r'^\s*\[\[?\s*([^\]]+)\]\]?',line)
        if m:
            name=m.group(1).strip()
            skip=name=='theme' or name.startswith('theme.')
        if not skip:
            kept.append(line)
    result=''.join(kept).rstrip()+'\n\n'+THEME.strip()+'\n'
    tomllib.loads(result)
    return result


def install(root):
    files={ 'app/dashboard.py':None, '.streamlit/config.toml':None, 'app/modules/aqua_design.py':DESIGN, 'app/modules/aqua_overview.py':OVERVIEW }
    if not (root/'app/dashboard.py').is_file():
        raise ValueError('Run from GROUNDWATER_PROJECT, where app/dashboard.py exists.')
    for data in ['outputs/risk/all_groundwater_risk.parquet','datasets/boundaries/india_boundary.geojson']:
        if not (root/data).is_file():
            raise ValueError('Required existing project file missing: '+data)
    files['app/dashboard.py']=patch_dashboard((root/'app/dashboard.py').read_text())
    config=root/'.streamlit/config.toml'
    files['.streamlit/config.toml']=patch_config(config.read_text() if config.exists() else '')
    for key,value in files.items():
        if key.endswith('.py'):
            compile(value,key,'exec')
    backup=root/'.aqua_ui_backup'
    if not backup.exists():
        backup.mkdir()
        manifest={}
        for key in files:
            target=root/key
            manifest[key]=target.exists()
            if target.exists():
                dest=backup/key; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(target,dest)
        (backup/'manifest.json').write_text(json.dumps(manifest,indent=2))
    elif not (backup/'manifest.json').is_file():
        raise ValueError('Incomplete backup directory; no changes made.')
    for key,value in files.items():
        target=root/key; target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(value)
    print('AQUA INTELLIGENCE UI INSTALLED')
    print('All original non-Overview page branches retained.')
    print('Backup:',backup)
    print('No datasets, models, forecast values or validation thresholds modified.')


def restore(root):
    backup=root/'.aqua_ui_backup'
    manifest=json.loads((backup/'manifest.json').read_text())
    for key,existed in manifest.items():
        if existed and not (backup/key).is_file():
            raise ValueError('Missing backup: '+key)
    for key,existed in manifest.items():
        target=root/key
        if existed:
            target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(backup/key,target)
        elif target.exists():
            target.unlink()
    print('Original dashboard and theme restored. Backup retained.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--restore',action='store_true')
    args=parser.parse_args()
    root=Path.cwd()
    if args.restore:
        restore(root); return
    version=importlib.metadata.version('streamlit')
    match=re.match(r'(\d+)\.(\d+)',version)
    if not match or tuple(map(int,match.groups()))<(1,51):
        raise SystemExit(f'Streamlit {version} detected. Custom dual themes need 1.51+. No files changed. Send this message to ChatGPT before upgrading.')
    print('Streamlit:',version)
    install(root)

if __name__=='__main__':
    main()
