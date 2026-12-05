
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
