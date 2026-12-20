"""Shared UI building blocks: styling, cards, badges and chart theme."""

from __future__ import annotations

import html
from typing import Optional

import streamlit as st

# Colour system -------------------------------------------------------------
PRIMARY = "#4F46E5"
PRIMARY_DARK = "#3730A3"
INK = "#0F172A"
MUTED = "#64748B"
BORDER = "#E2E8F0"
SUCCESS = "#059669"
WARNING = "#D97706"
DANGER = "#DC2626"
INFO = "#0284C7"
# Categorical palette for clients (distinguishable, colour-blind friendly order)
CLIENT_COLORS = ["#4F46E5", "#0EA5E9", "#F59E0B", "#10B981", "#E11D48", "#8B5CF6", "#14B8A6"]
GLOBAL_COLOR = "#4F46E5"
LOSS_COLOR = "#E11D48"

STATUS_STYLE = {
    "running": ("Running", INFO, "#E0F2FE"),
    "starting": ("Starting", INFO, "#E0F2FE"),
    "completed": ("Completed", SUCCESS, "#D1FAE5"),
    "stopped": ("Stopped", WARNING, "#FEF3C7"),
    "failed": ("Failed", DANGER, "#FEE2E2"),
    "idle": ("Idle", MUTED, "#F1F5F9"),
    "unknown": ("Unknown", MUTED, "#F1F5F9"),
}
CLIENT_STATE_STYLE = {
    "Loading data": (INFO, "#E0F2FE"),
    "Ready": (MUTED, "#F1F5F9"),
    "Waiting": (MUTED, "#F1F5F9"),
    "Training": (PRIMARY, "#EEF2FF"),
    "Update sent": (WARNING, "#FEF3C7"),
    "Synced": (SUCCESS, "#D1FAE5"),
    "Completed": (SUCCESS, "#D1FAE5"),
    "Stopped": (WARNING, "#FEF3C7"),
    "Idle": (MUTED, "#F1F5F9"),
}

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {{
  font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif !important;
}}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
/* Sidebar */
section[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, #111133 0%, #1E1B4B 55%, #312E81 100%);
}}
section[data-testid="stSidebar"] * {{ color: #E0E7FF; }}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] {{
  border-radius: 10px; margin: 2px 6px; padding: 6px 10px;
}}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:hover {{ background: rgba(255,255,255,.08); }}
section[data-testid="stSidebar"] a[aria-current="page"] {{ background: rgba(129,140,248,.28) !important; }}
section[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"] {{ border-color: rgba(255,255,255,.12); }}
.sb-group {{ font-size:.68rem; text-transform:uppercase; letter-spacing:.12em; opacity:.55; margin:.9rem 0 .2rem .4rem; font-weight:700; }}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {{ border-radius:10px; padding:.35rem .6rem; }}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {{ background: rgba(255,255,255,.08); }}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"],
section[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"] {{ background: rgba(129,140,248,.30); }}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{ padding-top: 1.2rem; }}
.sb-brand {{ display:flex; align-items:center; gap:.7rem; padding:.2rem .2rem 1rem .2rem; }}
.sb-logo {{ width:40px; height:40px; border-radius:12px; display:flex; align-items:center; justify-content:center;
  background: linear-gradient(135deg,#818CF8,#22D3EE); font-weight:800; color:#111133 !important; font-size:1.05rem; }}
.sb-title {{ font-weight:800; font-size:1.02rem; line-height:1.1; color:#FFFFFF !important; }}
.sb-sub {{ font-size:.72rem; opacity:.75; letter-spacing:.04em; text-transform:uppercase; }}
.sb-run {{ background: rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.12); border-radius:12px;
  padding:.7rem .8rem; font-size:.8rem; margin-top:.6rem; }}
.sb-run b {{ color:#FFFFFF !important; }}
/* Page header */
.page-hero {{ display:flex; justify-content:space-between; align-items:flex-end; margin-bottom:1.1rem; }}
.page-eyebrow {{ color:{PRIMARY}; font-weight:700; font-size:.75rem; letter-spacing:.12em; text-transform:uppercase; }}
.page-title {{ font-size:1.85rem; font-weight:800; color:{INK}; margin:.15rem 0 .2rem 0; letter-spacing:-.02em; }}
.page-sub {{ color:{MUTED}; font-size:.95rem; max-width: 820px; }}
/* Cards */
.card {{ background:#FFFFFF; border:1px solid {BORDER}; border-radius:16px; padding:1.05rem 1.15rem;
  box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px -12px rgba(15,23,42,.08); height:100%; }}
.kpi {{ position:relative; overflow:hidden; }}
.kpi:before {{ content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background:var(--accent,{PRIMARY}); }}
.kpi-label {{ color:{MUTED}; font-size:.74rem; font-weight:600; text-transform:uppercase; letter-spacing:.06em; }}
.kpi-value {{ color:{INK}; font-size:1.55rem; font-weight:800; margin-top:.25rem; letter-spacing:-.02em; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.kpi-hint {{ color:{MUTED}; font-size:.78rem; margin-top:.15rem; }}
.section-title {{ font-weight:700; color:{INK}; font-size:1.05rem; margin: 1.1rem 0 .55rem 0; display:flex; align-items:center; gap:.5rem; }}
.section-title:before {{ content:""; width:8px; height:8px; border-radius:3px; background:{PRIMARY}; display:inline-block; }}
.badge {{ display:inline-flex; align-items:center; gap:.35rem; padding:.18rem .6rem; border-radius:999px;
  font-size:.76rem; font-weight:700; border:1px solid transparent; }}
.badge .dot {{ width:7px; height:7px; border-radius:99px; background: currentColor; }}
.pulse .dot {{ animation: pulse 1.2s infinite; }}
@keyframes pulse {{ 0% {{opacity:1}} 50% {{opacity:.25}} 100% {{opacity:1}} }}
.client-card .cid {{ font-weight:800; font-size:1.02rem; color:{INK}; }}
.client-row {{ display:flex; justify-content:space-between; font-size:.83rem; color:{MUTED}; padding:.18rem 0; border-bottom:1px dashed #EEF2F7; }}
.client-row b {{ color:{INK}; font-weight:600; }}
.bar {{ height:8px; background:#EEF2FF; border-radius:99px; overflow:hidden; margin:.55rem 0 .35rem 0; }}
.bar > div {{ height:100%; background: linear-gradient(90deg,{PRIMARY},#22D3EE); border-radius:99px; }}
.kv {{ display:grid; grid-template-columns: 1fr 1.2fr; gap:.3rem .8rem; font-size:.87rem; }}
.kv .k {{ color:{MUTED}; }} .kv .v {{ color:{INK}; font-weight:600; text-align:right; }}
.note {{ background:#F8FAFC; border:1px solid {BORDER}; border-radius:12px; padding:.7rem .9rem; color:{MUTED}; font-size:.84rem; }}
.unavail {{ color:{MUTED}; font-style:italic; font-size:.85rem; padding:1.6rem; text-align:center;
  border:1px dashed #CBD5E1; border-radius:14px; background:#FBFCFE; }}
div[data-testid="stMetric"] {{ background:#fff; border:1px solid {BORDER}; border-radius:14px; padding:.7rem .9rem; }}
.stButton > button, .stDownloadButton > button {{ border-radius:10px; font-weight:600; }}
.stButton > button[kind="primary"] {{ background: linear-gradient(135deg,{PRIMARY},#6366F1); border:0; }}
div[data-testid="stExpander"] {{ border-radius:14px; border-color:{BORDER}; background:#fff; }}
div[data-testid="stDataFrame"] {{ border-radius:12px; overflow:hidden; }}
.stTabs [data-baseweb="tab-list"] {{ gap: .3rem; }}
.stTabs [data-baseweb="tab"] {{ border-radius: 10px 10px 0 0; padding: .4rem .9rem; font-weight:600; }}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def page_header(eyebrow: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f"""<div class="page-hero"><div>
        <div class="page-eyebrow">{esc(eyebrow)}</div>
        <div class="page-title">{esc(title)}</div>
        <div class="page-sub">{esc(subtitle)}</div></div></div>""",
        unsafe_allow_html=True,
    )


def section(title: str) -> None:
    st.markdown(f'<div class="section-title">{esc(title)}</div>', unsafe_allow_html=True)


def kpi(label: str, value, hint: str = "", accent: str = PRIMARY) -> None:
    st.markdown(
        f"""<div class="card kpi" style="--accent:{accent}">
        <div class="kpi-label">{esc(label)}</div>
        <div class="kpi-value" title="{esc(value)}">{esc(value)}</div>
        <div class="kpi-hint">{esc(hint) if hint else '&nbsp;'}</div></div>""",
        unsafe_allow_html=True,
    )


def status_badge(status: Optional[str]) -> str:
    label, fg, bg = STATUS_STYLE.get(status or "idle", STATUS_STYLE["unknown"])
    cls = "badge pulse" if status in ("running", "starting") else "badge"
    return f'<span class="{cls}" style="color:{fg};background:{bg};border-color:{fg}33"><span class="dot"></span>{label}</span>'


def state_badge(state: Optional[str]) -> str:
    state = state or "Idle"
    fg, bg = CLIENT_STATE_STYLE.get(state, (MUTED, "#F1F5F9"))
    cls = "badge pulse" if state == "Training" else "badge"
    return f'<span class="{cls}" style="color:{fg};background:{bg};border-color:{fg}33"><span class="dot"></span>{esc(state)}</span>'


def unavailable(msg: str) -> None:
    st.markdown(f'<div class="unavail">{esc(msg)}</div>', unsafe_allow_html=True)


def kv_card(title: str, items: dict) -> None:
    rows = "".join(f'<div class="k">{esc(k)}</div><div class="v">{esc(v)}</div>' for k, v in items.items())
    st.markdown(
        f'<div class="card"><div class="kpi-label" style="margin-bottom:.6rem">{esc(title)}</div>'
        f'<div class="kv">{rows}</div></div>',
        unsafe_allow_html=True,
    )


def fmt_num(v, nd: int = 2, suffix: str = "", na: str = "N/A") -> str:
    try:
        if v is None:
            return na
        f = float(v)
        if f != f:
            return na
        return f"{f:.{nd}f}{suffix}"
    except Exception:
        return na


def fmt_duration(sec) -> str:
    try:
        sec = int(float(sec))
    except Exception:
        return "N/A"
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def style_fig(fig, height: int = 340, legend: bool = True):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=INK),
        title_font=dict(size=14, color=INK),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        hovermode="x unified",
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor="#EEF2F7", zeroline=False, linecolor=BORDER)
    fig.update_yaxes(gridcolor="#EEF2F7", zeroline=False, linecolor=BORDER)
    return fig


def client_color(i: int) -> str:
    return CLIENT_COLORS[i % len(CLIENT_COLORS)]
