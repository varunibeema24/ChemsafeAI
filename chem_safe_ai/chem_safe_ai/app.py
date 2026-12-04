"""ChemSafe AI - Streamlit front end (light "Control Room" theme).

All probabilities shown here come from ``bayesian_model.predict_accident_risk``;
this file contains no prediction logic of its own. The redesign only changes
presentation: layout, colours, charts and small UX helpers.
"""
from __future__ import annotations

import html
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import database as db
import recommendations as rec
import report_generator as rg
from bayesian_model import (DISCLAIMER, INPUT_VARIABLES, STATES, InvalidEvidenceError,
                            ChemSafeModelError, predict_accident_risk)
import bayesian_model as bm

st.set_page_config(page_title="ChemSafe AI", page_icon=":material/shield:", layout="wide")

PAGES = ["Overview Dashboard", "Risk Assessment", "Bayesian Network Explorer",
         "Probability Tables", "Assessment History", "Reports"]
PAGE_ICONS = {"Overview Dashboard": "dashboard", "Risk Assessment": "monitor_heart",
              "Bayesian Network Explorer": "hub", "Probability Tables": "table_chart",
              "Assessment History": "history", "Reports": "description"}
PAGE_CHIPS = {
    "Overview Dashboard": ["Bayesian Network", "Variable Elimination", "pgmpy"],
    "Risk Assessment": ["5 inputs", "Low / Medium / High", "Exact inference"],
    "Bayesian Network Explorer": ["8 variables", "7 dependencies", "Live from model"],
    "Probability Tables": ["CPDs", "Illustrative values"],
    "Assessment History": ["SQLite", "Filter and review"],
    "Reports": ["CSV", "PDF"],
}

# palette -------------------------------------------------------------------
INK, MUTED, LINE = "#0b2545", "#5b6b82", "#dde6f0"
TEAL, NAVY = "#0d9488", "#0b2545"
RISK_COLORS = {"Low": "#14b8a6", "Medium": "#f59e0b", "High": "#ef4444"}
LEVEL_COLORS = {"critical": "#ef4444", "warning": "#f59e0b", "info": "#0ea5e9"}
LEVEL_ICONS = {"critical": "&#9888;", "warning": "&#9650;", "info": "&#8505;"}
LABELS = {"GasLeakage": "Gas leakage", "EquipmentCondition": "Equipment condition"}
PRETTY = {"EquipmentStress": "Equipment stress", "GasAccumulation": "Gas accumulation"}
INPUT_ICONS = {"Temperature": "&#127777;&#65039;", "Pressure": "&#9201;&#65039;",
               "EquipmentCondition": "&#9881;&#65039;", "GasLeakage": "&#9729;&#65039;",
               "Ventilation": "&#128168;"}

# One-click input presets (these only fill the *inputs*; the model does the predicting).
PRESETS = {
    "Normal operation": {"Temperature": "Normal", "Pressure": "Normal", "EquipmentCondition": "Good",
                         "GasLeakage": "Not Detected", "Ventilation": "Good"},
    "Gas leak, poor airflow": {"Temperature": "Normal", "Pressure": "Normal", "EquipmentCondition": "Good",
                               "GasLeakage": "Detected", "Ventilation": "Poor"},
    "Overheated, faulty unit": {"Temperature": "Critical", "Pressure": "High", "EquipmentCondition": "Faulty",
                                "GasLeakage": "Not Detected", "Ventilation": "Good"},
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
:root { --ink:#0b2545; --muted:#5b6b82; --line:#dde6f0; --canvas:#f4f7fb; --teal:#0d9488; --teal2:#14b8a6; }
html, body, [class*="css"], .stApp { font-family:'DM Sans','Segoe UI',sans-serif; color:var(--ink); }
.stApp { background:
  radial-gradient(900px 380px at 100% -5%, rgba(20,184,166,.10), transparent 60%),
  radial-gradient(700px 320px at -5% 0%, rgba(11,37,69,.06), transparent 60%), var(--canvas); }
header[data-testid="stHeader"] { background:transparent; }
.block-container { padding-top:1.6rem; padding-bottom:2.5rem; max-width:1400px; }
h5 { font-family:'Manrope','Segoe UI',sans-serif; font-weight:800; letter-spacing:-.2px; color:var(--ink); }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--line); }
section[data-testid="stSidebar"] > div { padding-top:1.4rem; }
.cs-brand { display:flex; align-items:center; gap:12px; padding:14px 14px; border-radius:16px; margin-bottom:6px;
  background:linear-gradient(135deg,#0b2545 0%,#12476b 60%,#0d9488 130%); box-shadow:0 8px 20px rgba(11,37,69,.18); }
.cs-brand b { font-family:'Manrope',sans-serif; font-size:1.2rem; color:#fff; letter-spacing:-.3px; }
.cs-brand small { display:block; color:#7ee7da; font-size:.58rem; letter-spacing:1.3px; text-transform:uppercase; margin-top:2px; }
.cs-navlabel { font-size:.68rem; font-weight:700; letter-spacing:1.4px; color:#94a3b8; text-transform:uppercase; margin:18px 4px 4px; }
section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] { gap:4px; }
section[data-testid="stSidebar"] label[data-baseweb="radio"] { padding:9px 12px; border-radius:12px; width:100%; border:1px solid transparent; transition:all .15s ease; }
section[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child { display:none; }
section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover { background:#f1f6fa; }
section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) { background:linear-gradient(90deg,rgba(13,148,136,.14),rgba(13,148,136,.04)); border-color:rgba(13,148,136,.35); font-weight:700; }
.cs-status { font-size:.84rem; color:var(--muted); padding:13px 14px; border:1px solid var(--line); border-radius:14px; background:#f8fafc; line-height:1.7; margin-top:18px; }
.cs-dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:7px; box-shadow:0 0 0 4px rgba(13,148,136,.15); }

/* ---------- hero ---------- */
.cs-herobox { position:relative; overflow:hidden; border-radius:24px; padding:30px 34px; margin-bottom:22px; color:#fff;
  background:linear-gradient(120deg,#0b2545 0%,#10436a 55%,#0d9488 135%); box-shadow:0 14px 34px rgba(11,37,69,.20); }
.cs-herobox.big { padding:44px 40px 40px; }
.cs-herobox::before { content:""; position:absolute; inset:0; opacity:.5;
  background-image:linear-gradient(rgba(255,255,255,.06) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.06) 1px,transparent 1px);
  background-size:34px 34px; -webkit-mask-image:linear-gradient(90deg,transparent 0%,#000 70%); mask-image:linear-gradient(90deg,transparent 0%,#000 70%); }
.cs-herobox::after { content:""; position:absolute; right:-70px; top:-90px; width:300px; height:300px; border-radius:50%; background:radial-gradient(circle,rgba(45,212,191,.35),transparent 65%); }
.cs-herotext { position:relative; z-index:2; max-width:70%; }
.cs-eyebrow { color:#7ee7da; font-size:.74rem; font-weight:700; letter-spacing:2px; text-transform:uppercase; }
.cs-herobox h1 { font-family:'Manrope',sans-serif; margin:8px 0 0; font-size:2.1rem; line-height:1.15; letter-spacing:-.8px; color:#fff; font-weight:800; padding:0; }
.cs-herobox.big h1 { font-size:2.8rem; }
.cs-herosub { margin-top:10px; color:#cfe3ef; font-size:1rem; max-width:560px; line-height:1.6; }
.cs-hchip { display:inline-block; margin:14px 8px 0 0; padding:5px 13px; border-radius:999px; font-size:.76rem; font-weight:600; color:#d7f5f1; background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.22); backdrop-filter:blur(4px); }
.cs-heroart { position:absolute; right:0; bottom:0; width:46%; max-width:520px; z-index:1; opacity:.95; }

/* ---------- cards ---------- */
.cs-card { background:#fff; border:1px solid var(--line); border-radius:20px; padding:20px 22px; margin-bottom:14px; box-shadow:0 6px 20px rgba(28,49,79,.05); }
.cs-card h4 { margin:0 0 10px; font-family:'Manrope',sans-serif; font-size:1.02rem; color:var(--ink); font-weight:800; }
.cs-muted { color:var(--muted); font-size:.9rem; line-height:1.65; }
div[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:20px; padding:18px 22px; box-shadow:0 6px 20px rgba(28,49,79,.05); transition:transform .15s ease, box-shadow .15s ease; }
div[data-testid="stMetric"]:hover { transform:translateY(-2px); box-shadow:0 12px 26px rgba(28,49,79,.09); }
div[data-testid="stMetricLabel"] p { color:var(--muted); font-size:.86rem; font-weight:600; }
div[data-testid="stMetricValue"] { font-family:'Manrope',sans-serif; color:var(--ink); font-size:2rem; font-weight:800; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius:20px; }
div[data-testid="stForm"] { background:transparent; border:none; padding:0; }

.cs-kpi { display:flex; align-items:center; gap:16px; background:#fff; border:1px solid var(--line); border-radius:20px; padding:18px 20px; box-shadow:0 6px 20px rgba(28,49,79,.05); transition:transform .15s ease; }
.cs-kpi:hover { transform:translateY(-2px); }
.cs-kpi-ico { width:52px; height:52px; border-radius:16px; display:flex; align-items:center; justify-content:center; font-size:1.5rem; flex:none; }
.cs-kpi-label { color:var(--muted); font-size:.82rem; font-weight:600; }
.cs-kpi-val { font-family:'Manrope',sans-serif; font-size:1.7rem; font-weight:800; color:var(--ink); line-height:1.15; }

.cs-flow { display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin:6px 0 10px; }
.cs-step { position:relative; background:#fff; border:1px solid var(--line); border-radius:20px; padding:18px 18px 16px; box-shadow:0 6px 20px rgba(28,49,79,.04); }
.cs-step:not(:last-child)::after { content:"\\2192"; position:absolute; right:-14px; top:50%; transform:translateY(-50%); width:26px; height:26px; border-radius:50%; background:var(--teal); color:#fff; font-weight:800; display:flex; align-items:center; justify-content:center; z-index:3; box-shadow:0 4px 10px rgba(13,148,136,.4); }
.cs-step .n { width:30px; height:30px; border-radius:10px; background:rgba(13,148,136,.12); color:var(--teal); font-weight:800; display:flex; align-items:center; justify-content:center; margin-bottom:10px; font-family:'Manrope',sans-serif; }
.cs-step b { display:block; font-family:'Manrope',sans-serif; font-size:.98rem; }
.cs-step span { color:var(--muted); font-size:.84rem; }

.cs-recent-head { display:flex; align-items:center; justify-content:space-between; gap:10px; margin-bottom:4px; }
.cs-recent-head h4 { margin:0; }
.cs-stack { display:flex; gap:3px; height:14px; border-radius:99px; overflow:hidden; background:#eaf0f6; }
.cs-stack i { display:block; height:100%; }
.cs-legend { display:flex; flex-wrap:wrap; gap:6px 18px; margin-top:10px; font-size:.84rem; color:var(--muted); }
.cs-legend s { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; text-decoration:none; }
.cs-legend b { color:var(--ink); }
.cs-badge { display:inline-block; padding:5px 13px; border-radius:999px; font-weight:700; font-size:.82rem; border:1px solid; }
.cs-chip { display:inline-flex; align-items:center; gap:6px; margin:0 8px 8px 0; padding:6px 13px; border-radius:999px; font-size:.84rem; font-weight:600; border:1px solid; }

.cs-verdict { position:relative; overflow:hidden; border-radius:24px; padding:26px 30px; margin:10px 0 18px; border:1px solid; background:#fff; box-shadow:0 12px 30px rgba(28,49,79,.08); }
.cs-verdict .lab { color:var(--muted); font-size:.74rem; font-weight:700; letter-spacing:1.6px; text-transform:uppercase; }
.cs-verdict .big { font-family:'Manrope',sans-serif; font-size:3rem; font-weight:800; line-height:1.1; letter-spacing:-1px; margin:6px 0 2px; }
.cs-verdict .pct { font-size:1.05rem; font-weight:600; color:var(--muted); }
.cs-verdict .note { margin-top:10px; font-size:.84rem; color:var(--muted); max-width:70%; }
.cs-verdict .orb { position:absolute; right:-40px; top:-60px; width:260px; height:260px; border-radius:50%; opacity:.18; }

.cs-rec { display:flex; gap:14px; border-radius:16px; padding:14px 18px; margin-bottom:10px; background:#fff; border:1px solid var(--line); border-left-width:5px; box-shadow:0 4px 14px rgba(28,49,79,.04); }
.cs-rec .ic { font-size:1.2rem; line-height:1.4; }
.cs-rec b { display:block; margin-bottom:3px; }
.cs-rec .msg { color:#33445c; font-size:.92rem; line-height:1.55; }

.cs-trail-row { display:flex; align-items:center; gap:10px; margin:6px 0; font-size:.85rem; }
.cs-trail-row .l { width:92px; color:var(--muted); font-weight:600; }
.cs-trail-row .bar { flex:1; height:10px; border-radius:99px; background:#eaf0f6; overflow:hidden; }
.cs-trail-row .bar i { display:block; height:100%; border-radius:99px; background:linear-gradient(90deg,#0d9488,#2dd4bf); }
.cs-trail-row .v { width:50px; text-align:right; font-weight:700; }
.cs-trail-title { font-weight:800; font-size:.8rem; letter-spacing:1px; text-transform:uppercase; color:var(--teal); margin:12px 0 2px; }

.cs-empty { text-align:center; padding:42px 22px; border:1.5px dashed #c5d4e4; border-radius:22px; background:rgba(255,255,255,.7); }
.cs-empty .ico { font-size:2.4rem; }
.cs-empty h4 { font-family:'Manrope',sans-serif; margin:8px 0 6px; }
.cs-disclaimer { font-size:.8rem; color:var(--muted); border-top:1px solid var(--line); padding-top:12px; margin-top:22px; line-height:1.6; }

/* ---------- inputs ---------- */
.cs-field { display:flex; align-items:center; gap:10px; margin-bottom:6px; font-family:'Manrope',sans-serif; font-weight:800; font-size:1rem; }
.cs-field .e { width:36px; height:36px; border-radius:12px; background:rgba(13,148,136,.12); display:flex; align-items:center; justify-content:center; font-size:1.1rem; }
[data-testid="stMain"] div[data-testid="stRadio"] > label { display:none; }
[data-testid="stMain"] div[data-testid="stRadio"] [role="radiogroup"] { gap:8px; flex-wrap:wrap; }
[data-testid="stMain"] label[data-baseweb="radio"] { padding:8px 16px; border-radius:999px; border:1.5px solid var(--line); background:#fff; transition:all .15s ease; margin:0; }
[data-testid="stMain"] label[data-baseweb="radio"] > div:first-child { display:none; }
[data-testid="stMain"] label[data-baseweb="radio"]:hover { border-color:var(--teal2); background:#f0fdfa; }
[data-testid="stMain"] label[data-baseweb="radio"]:has(input:checked) { background:var(--teal); border-color:var(--teal); box-shadow:0 6px 14px rgba(13,148,136,.30); }
[data-testid="stMain"] label[data-baseweb="radio"]:has(input:checked) * { color:#fff !important; font-weight:700; }

.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button { border-radius:12px; font-weight:700; padding:.62rem 1.1rem; transition:all .15s ease; }
.stButton > button[kind="secondary"] { background:#fff; border:1.5px solid var(--line); color:var(--ink); }
.stButton > button[kind="secondary"]:hover { border-color:var(--teal); color:var(--teal); transform:translateY(-1px); }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primaryFormSubmit"] { background:linear-gradient(135deg,#0d9488,#0b7a8a); border:none; color:#fff; box-shadow:0 10px 22px rgba(13,148,136,.32); }
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primaryFormSubmit"]:hover { transform:translateY(-2px); box-shadow:0 14px 28px rgba(13,148,136,.4); }
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:14px; overflow:hidden; box-shadow:0 4px 14px rgba(28,49,79,.04); }
button[data-baseweb="tab"] { font-weight:700; }
div[data-testid="stExpander"] { border:1px solid var(--line); border-radius:16px; background:#fff; }

@media (max-width: 900px) { .cs-flow { grid-template-columns:1fr 1fr; } .cs-herotext { max-width:100%; } .cs-heroart { display:none; } }
</style>
"""

LOGO = """<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#7ee7da" stroke-width="1.7"
stroke-linecap="round" stroke-linejoin="round"><path d="M12 2l8 3v6c0 5-3.4 9.3-8 11-4.6-1.7-8-6-8-11V5l8-3z"
fill="#0f766e" fill-opacity=".5"/><circle cx="12" cy="9" r="1.6"/><circle cx="8.5" cy="14" r="1.6"/>
<circle cx="15.5" cy="14" r="1.6"/><path d="M12 10.6l-3 2.2M12 10.6l3 2.2"/></svg>"""

HERO_ART = (
    "<svg class='cs-heroart' viewBox='0 0 520 150' xmlns='http://www.w3.org/2000/svg' preserveAspectRatio='xMaxYMax meet'>"
    "<g fill='#ffffff' fill-opacity='.13'><rect x='0' y='130' width='520' height='20'/>"
    "<rect x='20' y='84' width='64' height='48' rx='6'/><ellipse cx='52' cy='84' rx='32' ry='10'/>"
    "<rect x='104' y='36' width='20' height='96' rx='10'/><rect x='100' y='58' width='28' height='4'/><rect x='100' y='82' width='28' height='4'/><rect x='100' y='106' width='28' height='4'/>"
    "<rect x='146' y='62' width='24' height='70' rx='12'/>"
    "<rect x='196' y='20' width='13' height='112'/><rect x='191' y='20' width='23' height='9'/>"
    "<rect x='236' y='76' width='78' height='56' rx='6'/><ellipse cx='275' cy='76' rx='39' ry='11'/>"
    "<rect x='334' y='54' width='18' height='78' rx='9'/>"
    "<rect x='366' y='92' width='66' height='40' rx='5'/><ellipse cx='399' cy='92' rx='33' ry='9'/>"
    "<rect x='206' y='110' width='240' height='7'/>"
    "<rect x='456' y='34' width='10' height='98'/><path d='M461 34 C454 16 468 12 461 -4 C478 12 475 26 461 34 Z' fill='#5eead4' fill-opacity='.55'/>"
    "<rect x='482' y='80' width='36' height='52' rx='5'/></g></svg>"
)


# ------------------------------------------------------------------ helpers
@st.cache_resource
def _init_db() -> bool:
    db.init_db()
    return True


def goto(page: str) -> None:
    st.session_state["nav"] = page


def apply_preset(name: str) -> None:
    """Fill the five input widgets (inputs only - the model still does all predicting)."""
    for var, state in PRESETS[name].items():
        st.session_state[f"in_{var}"] = state


def hero(title: str, subtitle: str, chips: List[str] | None = None, tagline: str = "", big: bool = False) -> None:
    chip_html = "".join(f"<span class='cs-hchip'>{html.escape(c)}</span>" for c in (chips or []))
    tag_html = f"<div class='cs-herosub'>{html.escape(tagline)}</div>" if tagline else ""
    st.markdown(
        f"<div class='cs-herobox{' big' if big else ''}'><div class='cs-herotext'>"
        f"<div class='cs-eyebrow'>{html.escape(subtitle)}</div><h1>{html.escape(title)}</h1>{tag_html}{chip_html}"
        f"</div>{HERO_ART}</div>", unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    hero(title, subtitle, PAGE_CHIPS.get(title))


def badge(category: str) -> str:
    c = RISK_COLORS.get(category, "#94a3b8")
    return (f"<span class='cs-badge' style='color:{c};border-color:{c};background:{c}22'>"
            f"{html.escape(category)}</span>")


def disclaimer() -> None:
    st.markdown(f"<div class='cs-disclaimer'>{html.escape(DISCLAIMER)}</div>", unsafe_allow_html=True)


def empty_state(title: str, text: str, icon: str = "&#128737;") -> None:
    st.markdown(f"<div class='cs-empty'><div class='ico'>{icon}</div><h4>{html.escape(title)}</h4>"
                f"<div class='cs-muted'>{html.escape(text)}</div></div>", unsafe_allow_html=True)


def kpi(label: str, value: Any, icon: str, color: str) -> str:
    return (f"<div class='cs-kpi'><div class='cs-kpi-ico' style='background:{color}1f;color:{color}'>{icon}</div>"
            f"<div><div class='cs-kpi-label'>{html.escape(label)}</div>"
            f"<div class='cs-kpi-val'>{html.escape(str(value))}</div></div></div>")


def style_fig(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=height, margin=dict(l=10, r=10, t=44, b=10),
                      font=dict(family="DM Sans, Segoe UI, sans-serif", color=INK))
    return fig


def probability_chart(low: float, med: float, high: float, title: str = "Posterior distribution of AccidentRisk") -> go.Figure:
    cats, vals = ["Low", "Medium", "High"], [low, med, high]
    fig = go.Figure(go.Bar(
        x=cats, y=vals, marker_color=[RISK_COLORS[c] for c in cats], width=0.55,
        text=[f"{v:.1%}" for v in vals], textposition="outside", textfont=dict(size=14, color=INK),
        hovertemplate="P(AccidentRisk = %{x} | evidence) = %{y:.4f}<extra></extra>"))
    fig.update_yaxes(range=[0, 1.15], tickformat=".0%", gridcolor="#e6edf5", title="Posterior probability", zeroline=False)
    fig.update_xaxes(title="Risk category")
    fig.update_layout(title=dict(text=title, font=dict(size=15)), showlegend=False)
    return style_fig(fig)


def risk_gauge(high: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=high * 100,
        number={"suffix": "%", "valueformat": ".1f", "font": {"size": 44, "color": INK}},
        title={"text": "Probability of HIGH risk", "font": {"size": 15, "color": MUTED}},
        gauge={"axis": {"range": [0, 100], "tickcolor": "#c3cfdd", "ticksuffix": "%"},
               "bar": {"color": RISK_COLORS["High"], "thickness": 0.3},
               "bgcolor": "#e9eff6", "borderwidth": 0}))
    return style_fig(fig, 300)


def records_to_df(records: List[Dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame([{
        "ID": db.format_assessment_id(r["id"]), "Timestamp": r["timestamp"],
        "Temperature": r["temperature"], "Pressure": r["pressure"], "Gas leakage": r["gas_leakage"],
        "Ventilation": r["ventilation"], "Equipment": r["equipment_condition"],
        "Low": r["low_probability"], "Medium": r["medium_probability"],
        "High": r["high_probability"], "Predicted": r["predicted_category"],
    } for r in records])


PROB_COLS = {c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="percent")
             for c in ("Low", "Medium", "High")}


def render_recs(recs: List[Dict[str, Any]]) -> None:
    for r in recs:
        c = LEVEL_COLORS.get(r["level"], "#94a3b8")
        ic = LEVEL_ICONS.get(r["level"], "&#8505;")
        st.markdown(f"<div class='cs-rec' style='border-left-color:{c}'><div class='ic' style='color:{c}'>{ic}</div>"
                    f"<div><b style='color:{c}'>{html.escape(r['title'])}</b>"
                    f"<div class='msg'>{html.escape(r['message'])}</div></div></div>", unsafe_allow_html=True)


def condition_chips(evidence: Dict[str, str]) -> str:
    """Colour-coded chips for the five inputs (teal = normal, amber = warning, red = critical)."""
    sev = {h["variable"]: h["severity"] for h in rec.get_hazard_summary(evidence)}
    chips = ""
    for var in INPUT_VARIABLES:
        state = evidence.get(var)
        if state is None:
            continue
        color = {"critical": "#ef4444", "warning": "#f59e0b"}.get(sev.get(var), "#0d9488")
        chips += (f"<span class='cs-chip' style='color:{color};border-color:{color}55;background:{color}14'>"
                  f"{INPUT_ICONS.get(var, '')} {html.escape(LABELS.get(var, var))}: "
                  f"<b>{html.escape(state)}</b></span>")
    return chips


def render_hazards(evidence: Dict[str, str]) -> None:
    sev = rec.get_hazard_summary(evidence)
    note = ("All observed inputs are in their normal state." if not sev
            else f"{len(sev)} input(s) outside the normal state.")
    st.markdown(f"<div class='cs-card'><h4>Conditions assessed</h4>{condition_chips(evidence)}"
                f"<div class='cs-muted' style='margin-top:4px'>{note}</div></div>", unsafe_allow_html=True)


def recent_card(latest: Dict[str, Any]) -> str:
    """Most-recent-assessment card: badge, id/time, stacked probability bar and input chips."""
    probs = [("Low", latest["low_probability"]), ("Medium", latest["medium_probability"]),
             ("High", latest["high_probability"])]
    bar = "".join(f"<i style='width:{max(p, 0.0) * 100:.2f}%;background:{RISK_COLORS[n]}'></i>" for n, p in probs)
    legend = "".join(f"<span><s style='background:{RISK_COLORS[n]}'></s>{n} <b>{p:.1%}</b></span>" for n, p in probs)
    evidence = {"Temperature": latest["temperature"], "Pressure": latest["pressure"],
                "EquipmentCondition": latest["equipment_condition"], "GasLeakage": latest["gas_leakage"],
                "Ventilation": latest["ventilation"]}
    return (f"<div class='cs-card'><div class='cs-recent-head'><h4>Most recent assessment</h4>"
            f"{badge(latest['predicted_category'])}</div>"
            f"<div class='cs-muted' style='margin-bottom:14px'>{db.format_assessment_id(latest['id'])}"
            f" &middot; {html.escape(str(latest['timestamp']))}</div>"
            f"<div class='cs-stack'>{bar}</div><div class='cs-legend'>{legend}</div>"
            f"<div style='margin-top:16px'>{condition_chips(evidence)}</div></div>")


def render_trail(inter: Dict[str, Dict[str, float]]) -> None:
    """Mini bar charts of the hidden-variable posteriors (values come straight from the model)."""
    body = ""
    for var, dist in inter.items():
        body += f"<div class='cs-trail-title'>{html.escape(PRETTY.get(var, var))}</div>"
        for state, p in dist.items():
            body += (f"<div class='cs-trail-row'><div class='l'>{html.escape(str(state))}</div>"
                     f"<div class='bar'><i style='width:{max(0.0, min(1.0, p)) * 100:.1f}%'></i></div>"
                     f"<div class='v'>{p:.1%}</div></div>")
    st.markdown(f"<div class='cs-card'><h4>How the model got there</h4>"
                f"<div class='cs-muted'>Inputs &rarr; hidden factors &rarr; accident risk</div>{body}</div>",
                unsafe_allow_html=True)


def to_record(cur: Dict[str, Any]) -> Dict[str, Any]:
    ev = cur["evidence"]
    return {"id": cur.get("saved_id"), "timestamp": cur["timestamp"],
            "temperature": ev["Temperature"], "pressure": ev["Pressure"], "gas_leakage": ev["GasLeakage"],
            "ventilation": ev["Ventilation"], "equipment_condition": ev["EquipmentCondition"],
            "low_probability": cur["low_probability"], "medium_probability": cur["medium_probability"],
            "high_probability": cur["high_probability"], "predicted_category": cur["predicted_category"],
            "recommendations": cur["recommendations"]}


def download_buttons(records: List[Dict[str, Any]], key: str, stem: str) -> None:
    c1, c2 = st.columns(2)
    c1.download_button("Download CSV", rg.records_to_csv(records), f"{stem}.csv", "text/csv",
                       key=f"csv_{key}", on_click="ignore", width="stretch")
    if rg.pdf_available():
        c2.download_button("Download PDF", rg.records_to_pdf(records), f"{stem}.pdf", "application/pdf",
                           key=f"pdf_{key}", on_click="ignore", width="stretch")
    else:
        c2.caption("PDF export needs `reportlab` (pip install reportlab).")


# ------------------------------------------------------------------ pages
def page_dashboard() -> None:
    total = db.count_assessments()
    status = bm.get_model_status()
    latest = db.get_latest_assessment()
    dist = db.category_distribution()

    hero("Chemical Plant Risk Intelligence", "ChemSafe AI  |  Overview", PAGE_CHIPS["Overview Dashboard"],
         tagline="Enter what you observe on the plant floor and get a probabilistic risk estimate "
                 "with safety recommendations in seconds.", big=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Saved assessments", total, "&#128193;", "#0d9488"), unsafe_allow_html=True)
    k2.markdown(kpi("High-risk predictions", dist["High"], "&#128293;", "#ef4444"), unsafe_allow_html=True)
    k3.markdown(kpi("Latest prediction", latest["predicted_category"] if latest else "-", "&#127919;", "#f59e0b"),
                unsafe_allow_html=True)
    k4.markdown(kpi("Model status", "Valid" if status["valid"] else "Error", "&#128737;&#65039;", "#0b2545"),
                unsafe_allow_html=True)
    st.write("")

    if total == 0:
        empty_state("No assessments yet",
                    "Run a risk assessment and save it - your history and risk distribution will appear here.")
        st.button("Start new assessment", type="primary", on_click=goto, args=("Risk Assessment",),
                  key="dash_start")
    else:
        left, right = st.columns([3, 2])
        with left:
            fig = go.Figure(go.Pie(
                labels=list(dist.keys()), values=list(dist.values()), hole=0.64, sort=False,
                marker=dict(colors=[RISK_COLORS[k] for k in dist], line=dict(color="#ffffff", width=3)),
                textinfo="label+value", textfont=dict(size=13)))
            fig.add_annotation(text=f"<b>{total}</b><br><span style='font-size:12px;color:{MUTED}'>saved</span>",
                               showarrow=False, font=dict(size=30, color=INK))
            fig.update_layout(title=dict(text="Distribution of predicted risk categories", font=dict(size=15)),
                              showlegend=False)
            st.plotly_chart(style_fig(fig, 360), width="stretch", key="dash_dist")
            st.button("Start new assessment", type="primary", on_click=goto, args=("Risk Assessment",),
                      key="dash_start")
        with right:
            if latest:
                st.markdown(recent_card(latest), unsafe_allow_html=True)

    st.markdown("##### How ChemSafe works")
    steps = [("1", "Enter conditions", "Five plant inputs"), ("2", "Bayesian inference", "Exact Variable Elimination"),
             ("3", "Risk estimate", "Low, Medium or High"), ("4", "Save and report", "History, CSV and PDF")]
    st.markdown("<div class='cs-flow'>" + "".join(
        f"<div class='cs-step'><div class='n'>{n}</div><b>{html.escape(t)}</b><span>{html.escape(d)}</span></div>"
        for n, t, d in steps) + "</div>", unsafe_allow_html=True)

    if total:
        st.markdown("##### Recent assessments")
        st.dataframe(records_to_df(db.list_assessments(limit=8)), hide_index=True, width="stretch",
                     column_config=PROB_COLS)
    disclaimer()


def render_result(cur: Dict[str, Any]) -> None:
    st.divider()
    st.markdown("#### Assessment result")
    st.caption(f"Assessed at {cur['timestamp']}")

    cat = cur["predicted_category"]
    top = cur[f"{cat.lower()}_probability"]
    col = RISK_COLORS[cat]
    st.markdown(
        f"<div class='cs-verdict' style='border-color:{col}66;background:linear-gradient(120deg,{col}14,#ffffff 60%)'>"
        f"<div class='orb' style='background:{col}'></div>"
        f"<div class='lab'>Most probable risk category under the model</div>"
        f"<div class='big' style='color:{col}'>{html.escape(cat)} risk</div>"
        f"<div class='pct'>{top:.1%} posterior probability</div>"
        f"<div class='note'>This is the category with the highest posterior probability. "
        f"It is not a certified real-world safety level.</div></div>", unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Low risk", f"{cur['low_probability']:.1%}")
    m2.metric("Medium risk", f"{cur['medium_probability']:.1%}")
    m3.metric("High risk", f"{cur['high_probability']:.1%}")
    st.write("")

    g1, g2 = st.columns([2, 3])
    with g1:
        st.plotly_chart(risk_gauge(cur["high_probability"]), width="stretch", key="assess_gauge")
    with g2:
        st.plotly_chart(probability_chart(cur["low_probability"], cur["medium_probability"],
                                          cur["high_probability"]), width="stretch", key="assess_chart")

    c1, c2 = st.columns(2)
    with c1:
        render_hazards(cur["evidence"])
    with c2:
        inter = cur.get("intermediate_posteriors") or {}
        if inter:
            render_trail(inter)

    st.markdown("##### Safety recommendations")
    render_recs(cur["recommendations"])

    st.markdown("##### Saved and export")
    a, b = st.columns([1, 2])
    with a:
        if cur.get("saved_id"):
            st.success(f"Auto-saved as {db.format_assessment_id(cur['saved_id'])}")
        elif st.button("Save to history", key="save_btn", width="stretch"):
            cur["saved_id"] = db.save_assessment(cur, cur["recommendations"], timestamp=cur["timestamp"])
            st.rerun()
    with b:
        download_buttons([to_record(cur)], "current", "chemsafe_assessment")
    disclaimer()


def field_header(var: str) -> None:
    st.markdown(f"<div class='cs-field'><div class='e'>{INPUT_ICONS[var]}</div>"
                f"{html.escape(LABELS.get(var, var))}</div>", unsafe_allow_html=True)


def page_assessment() -> None:
    page_header("Risk Assessment", "Enter observed plant conditions")

    st.markdown("<div class='cs-muted' style='margin:-6px 0 8px'>Quick scenarios - fill the inputs with one click, "
                "then press <b>Assess Risk</b>.</div>", unsafe_allow_html=True)
    pc = st.columns(len(PRESETS) + 1)
    for col, name in zip(pc, PRESETS):
        col.button(name, key=f"preset_{name}", on_click=apply_preset, args=(name,), width="stretch")
    st.write("")

    with st.form("assessment_form", border=False):
        left, right = st.columns(2)
        with left:
            st.markdown("##### Process conditions")
            for var in ("Temperature", "Pressure", "EquipmentCondition"):
                with st.container(border=True):
                    field_header(var)
                    st.radio(LABELS.get(var, var), STATES[var], key=f"in_{var}", horizontal=True, label_visibility="collapsed")
        with right:
            st.markdown("##### Gas hazard conditions")
            for var in ("GasLeakage", "Ventilation"):
                with st.container(border=True):
                    field_header(var)
                    st.radio(LABELS.get(var, var), STATES[var], key=f"in_{var}", horizontal=True, label_visibility="collapsed")
        submitted = st.form_submit_button("Assess Risk", type="primary")

    if submitted:
        evidence = {var: st.session_state[f"in_{var}"] for var in INPUT_VARIABLES}
        try:
            result = predict_accident_risk(evidence)
        except InvalidEvidenceError as exc:
            st.error(f"Invalid evidence: {exc}")
        except ChemSafeModelError as exc:
            st.error(f"Inference error: {exc}")
        else:
            recs = rec.generate_recommendations(result["evidence"], result["predicted_category"])
            current = {**result, "recommendations": recs, "saved_id": None,
                       "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
            try:  # auto-save every assessment (runs once per click, not on reruns)
                current["saved_id"] = db.save_assessment(current, recs, timestamp=current["timestamp"])
            except Exception as exc:  # keep the result visible; manual save button stays as a fallback
                st.warning(f"Could not save automatically ({exc}). Use 'Save to history' below.")
            st.session_state["current"] = current

    cur = st.session_state.get("current")
    if cur:
        render_result(cur)
    else:
        st.write("")
        empty_state("No assessment yet", "Choose the observed conditions above and press Assess Risk. "
                    "The evidence is sent to the Bayesian inference engine.", "&#129514;")
        disclaimer()


def network_figure(selected: str) -> go.Figure:
    import networkx as nx
    g, layers = bm.get_graph(), bm.get_layers()
    pos: Dict[str, tuple] = {}
    for li, layer in enumerate(layers):
        for i, n in enumerate(layer):
            y = -float(i) if li == 0 else sum(pos[p][1] for p in g.predecessors(n)) / g.in_degree(n)
            pos[n] = (li * 3.0, y)
    ups = nx.ancestors(g, selected) if selected else set()
    downs = nx.descendants(g, selected) if selected else set()

    def node_color(n: str) -> str:
        if n == selected:
            return "#0d9488"
        if n in ups:
            return "#38bdf8"
        if n in downs:
            return "#f59e0b"
        return "#94a3b8"

    def edge_color(a: str, b: str) -> str:
        if selected and b in ups | {selected} and a in ups:
            return "#38bdf8"
        if selected and a in downs | {selected} and b in downs:
            return "#f59e0b"
        return "#b6c3d3"

    fig = go.Figure()
    for a, b in g.edges():
        fig.add_annotation(x=pos[b][0], y=pos[b][1], ax=pos[a][0], ay=pos[a][1], xref="x", yref="y",
                           axref="x", ayref="y", showarrow=True, arrowhead=3, arrowsize=1.3, arrowwidth=2.2,
                           arrowcolor=edge_color(a, b), standoff=26, startstandoff=26, text="")
    ymax = max(y for _, y in pos.values())
    if len(layers) == 3:
        for li, label in enumerate(["OBSERVED INPUTS", "HIDDEN FACTORS", "RISK CATEGORY"]):
            fig.add_annotation(x=li * 3.0, y=ymax + 0.75, text=f"<b>{label}</b>", showarrow=False,
                               font=dict(size=11, color=MUTED))
    nodes = list(g.nodes())
    hover = []
    for n in nodes:
        info = bm.get_node_info(n)
        hover.append(f"<b>{n}</b><br>States: {', '.join(info['states'])}<br>"
                     f"Parents: {', '.join(info['parents']) or 'none (root)'}")
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
        text=nodes, textposition="bottom center", textfont=dict(size=13, color=INK),
        marker=dict(size=36, color=[node_color(n) for n in nodes], line=dict(width=3, color="#ffffff")),
        hovertext=hover, hoverinfo="text"))
    fig.update_xaxes(visible=False, range=[-1, 7])
    fig.update_yaxes(visible=False, range=[min(y for _, y in pos.values()) - 1, ymax + 1.3])
    fig.update_layout(showlegend=False)
    return style_fig(fig, 540)


def info_card(title: str, body: str) -> str:
    return (f"<div class='cs-card' style='padding:14px 18px'><div class='cs-muted' style='font-weight:700;"
            f"letter-spacing:1px;text-transform:uppercase;font-size:.7rem'>{html.escape(title)}</div>"
            f"<div style='margin-top:4px;font-weight:600'>{html.escape(body)}</div></div>")


def page_explorer() -> None:
    page_header("Bayesian Network Explorer", "Structure generated from the running model")
    g = bm.get_graph()
    nodes = list(g.nodes())
    selected = st.selectbox("Inspect a variable (highlights its influences)", nodes,
                            index=nodes.index("AccidentRisk"), key="explorer_node")
    tab1, tab2, tab3 = st.tabs(["Network diagram", "Variables and edges", "Graphviz view"])
    with tab1:
        st.plotly_chart(network_figure(selected), width="stretch", key="net_fig")
        st.caption("Arrows point from cause (parent) to effect (child). "
                   "Teal = selected variable, blue = variables that influence it, amber = variables it influences.")
        info = bm.get_node_info(selected)
        c1, c2, c3 = st.columns(3)
        c1.markdown(info_card("States", ", ".join(info["states"])), unsafe_allow_html=True)
        c2.markdown(info_card("Direct parents", ", ".join(info["parents"]) or "None (root node)"), unsafe_allow_html=True)
        c3.markdown(info_card("Direct children", ", ".join(info["children"]) or "None (target node)"),
                    unsafe_allow_html=True)
        if info["ancestors"]:
            st.info(f"**{selected}** is influenced directly by {', '.join(info['parents'])}"
                    + (f" and indirectly by {', '.join(a for a in info['ancestors'] if a not in info['parents'])}."
                       if set(info["ancestors"]) - set(info["parents"]) else "."))
        else:
            st.info(f"**{selected}** is a root node: it has a prior distribution and no parents.")
    with tab2:
        rows = []
        for n in nodes:
            i = bm.get_node_info(n)
            kind = "Root (observable)" if not i["parents"] else ("Target" if not i["children"] else "Intermediate")
            rows.append({"Variable": n, "Role": kind, "States": ", ".join(i["states"]),
                         "Parents": ", ".join(i["parents"]) or "-", "Children": ", ".join(i["children"]) or "-"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown("**Directed edges**")
        st.dataframe(pd.DataFrame(list(g.edges()), columns=["From (parent)", "To (child)"]),
                     hide_index=True, width="stretch")
    with tab3:
        st.graphviz_chart(bm.to_dot())
        with st.expander("DOT source"):
            st.code(bm.to_dot(), language="dot")
    disclaimer()


def page_tables() -> None:
    page_header("Probability Tables", "Conditional Probability Distributions of the running model")
    st.caption("Tables are read directly from the pgmpy model. All values are illustrative.")
    model = bm.get_model()
    order = [n for layer in bm.get_layers() for n in layer]
    for node in order:
        info = bm.get_node_info(node)
        df = bm.get_cpd_dataframe(node)
        prob_cols = [c for c in df.columns if c.startswith("P(")]
        ok = bool(((df[prob_cols].sum(axis=1) - 1).abs() < 1e-6).all())
        with st.expander(f"{node}  -  states: {', '.join(info['states'])}", expanded=(node == "AccidentRisk")):
            st.markdown(f"**Parents:** {', '.join(info['parents']) or 'none (root node - prior distribution)'}")
            st.dataframe(df, hide_index=True, width="stretch", height=min(38 * (len(df) + 1) + 3, 700),
                         column_config={c: st.column_config.ProgressColumn(
                             c, min_value=0.0, max_value=1.0, format="%.4f") for c in prob_cols})
            st.caption(("Each row sums to 1." if ok else "Normalization problem detected!")
                       + f"  CPD shape: {model.get_cpds(node).cardinality.tolist()}")
    disclaimer()


def history_filters(prefix: str):
    c1, c2 = st.columns(2)
    cats = c1.multiselect("Predicted category", ["Low", "Medium", "High"], key=f"{prefix}_cats")
    dates = c2.date_input("Date range", value=(), key=f"{prefix}_dates")
    d_from = d_to = None
    if isinstance(dates, (list, tuple)):
        if len(dates) >= 1:
            d_from = dates[0].isoformat()
        if len(dates) == 2:
            d_to = dates[1].isoformat()
    inputs = {}
    if prefix == "hist":
        with st.expander("Filter by input conditions"):
            cols = st.columns(5)
            for col, var in zip(cols, INPUT_VARIABLES):
                inputs[var] = col.multiselect(LABELS.get(var, var), STATES[var], key=f"{prefix}_in_{var}")
    return cats, d_from, d_to, inputs


def page_history() -> None:
    page_header("Assessment History", "Saved assessments stored in SQLite")
    if db.count_assessments() == 0:
        empty_state("No saved assessments", "Save an assessment from the Risk Assessment page to see it here.")
        st.button("Start new assessment", type="primary", on_click=goto, args=("Risk Assessment",), key="hist_start")
        return
    cats, d_from, d_to, inputs = history_filters("hist")
    id_text = st.text_input("Find by assessment ID (e.g. 12 or CSA-00012)", key="hist_id")
    records = db.list_assessments(categories=cats or None, date_from=d_from, date_to=d_to,
                                  inputs={k: v for k, v in inputs.items() if v})
    if id_text.strip():
        digits = "".join(ch for ch in id_text if ch.isdigit())
        records = [r for r in records if digits and r["id"] == int(digits)]
    st.caption(f"{len(records)} record(s) match")
    if not records:
        empty_state("No matching records", "Adjust or clear the filters.", "&#128269;")
        return
    st.dataframe(records_to_df(records), hide_index=True, width="stretch", column_config=PROB_COLS)

    st.markdown("##### Record details")
    chosen = st.selectbox("Select a record", records, key="hist_select",
                          format_func=lambda r: f"{db.format_assessment_id(r['id'])}  -  {r['timestamp']}  -  {r['predicted_category']}")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(probability_chart(chosen["low_probability"], chosen["medium_probability"],
                                          chosen["high_probability"], "Stored posterior probabilities"),
                        width="stretch", key=f"hist_chart_{chosen['id']}")
    with c2:
        st.markdown(f"**Predicted category:** {badge(chosen['predicted_category'])}", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({"Input": ["Temperature", "Pressure", "Gas leakage", "Ventilation", "Equipment condition"],
                                   "State": [chosen["temperature"], chosen["pressure"], chosen["gas_leakage"],
                                             chosen["ventilation"], chosen["equipment_condition"]]}),
                     hide_index=True, width="stretch")
    st.markdown("**Safety recommendations**")
    render_recs(chosen["recommendations"])
    st.caption("Need a file? Export one assessment right after running it, or export many from Reports.")
    st.button("Go to Reports", on_click=goto, args=("Reports",), key="hist_to_reports")
    disclaimer()


def page_reports() -> None:
    page_header("Reports", "Export saved assessment results")
    if db.count_assessments() == 0:
        empty_state("Nothing to export yet", "Save at least one assessment to generate CSV or PDF reports.",
                    "&#128196;")
        return
    cats, d_from, d_to, _ = history_filters("rep")
    records = db.list_assessments(categories=cats or None, date_from=d_from, date_to=d_to)
    if not records:
        empty_state("No records in this selection", "Adjust the filters.", "&#128269;")
        return
    n = len(records)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Records selected", n)
    m2.metric("Mean low", f"{sum(r['low_probability'] for r in records) / n:.1%}")
    m3.metric("Mean medium", f"{sum(r['medium_probability'] for r in records) / n:.1%}")
    m4.metric("Mean high", f"{sum(r['high_probability'] for r in records) / n:.1%}")
    st.dataframe(records_to_df(records), hide_index=True, width="stretch", column_config=PROB_COLS)
    download_buttons(records, "report", f"chemsafe_report_{datetime.now():%Y%m%d_%H%M}")
    disclaimer()


def sidebar() -> str:
    with st.sidebar:
        st.markdown(f"<div class='cs-brand'>{LOGO}<div><b>ChemSafe AI</b><small>Chemical Plant Risk Intelligence"
                    f"</small></div></div><div class='cs-navlabel'>Navigate</div>", unsafe_allow_html=True)
        page = st.radio("Navigation", PAGES, key="nav", label_visibility="collapsed",
                        format_func=lambda p: f":material/{PAGE_ICONS[p]}: {p}")
    return page


def main() -> None:
    _init_db()
    st.markdown(CSS, unsafe_allow_html=True)
    if "nav" not in st.session_state:
        st.session_state["nav"] = PAGES[0]
    page = sidebar()
    {"Overview Dashboard": page_dashboard, "Risk Assessment": page_assessment,
     "Bayesian Network Explorer": page_explorer, "Probability Tables": page_tables,
     "Assessment History": page_history, "Reports": page_reports}[page]()


main()