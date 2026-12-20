"""MPI-specific views: server/rank status and communication metrics."""

from __future__ import annotations

from typing import Dict, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend import mpi_utils
from gui.components import (
    section, kpi, state_badge, esc, fmt_num, style_fig, unavailable,
    PRIMARY, SUCCESS, INFO,
)


@st.cache_data(ttl=300, show_spinner=False)
def mpi_info() -> Dict:
    return mpi_utils.probe_mpi()


def mpi_availability_card():
    info = mpi_info()
    ok = info.get("ready")
    color = SUCCESS if ok else "#DC2626"
    rows = [
        ("mpi4py", f"{info.get('mpi4py_version')}" if info.get("mpi4py") else "not importable"),
        ("MPI library", info.get("library_version") or "N/A"),
        ("mpiexec", info.get("mpiexec") or "not found"),
    ]
    body = "".join(f'<div class="client-row"><span>{esc(k)}</span><b style="max-width:70%;text-align:right;'
                   f'overflow-wrap:anywhere">{esc(v)}</b></div>' for k, v in rows)
    st.markdown(
        f'<div class="card" style="border-left:4px solid {color}"><div style="display:flex;justify-content:'
        f'space-between"><b>MPI runtime</b><span style="color:{color};font-weight:700">'
        f'{"Ready" if ok else "Not available"}</span></div>{body}'
        + (f'<div style="color:#DC2626;font-size:.8rem;margin-top:.4rem">{esc(info.get("error"))}</div>'
           if info.get("error") else "")
        + "</div>",
        unsafe_allow_html=True,
    )
    return ok


def _server_card(mpi: Dict, status: str):
    srv = mpi.get("server", {})
    rows = [
        ("MPI rank", srv.get("rank", 0)),
        ("Role", "Central FL server (FedAvg)"),
        ("Process id", srv.get("pid", "N/A")),
        ("Host", srv.get("host", "N/A")),
        ("World size", f"{mpi.get('world_size', '?')} processes"),
        ("MPI library", mpi.get("library_version", "N/A")),
    ]
    body = "".join(f'<div class="client-row"><span>{esc(k)}</span><b>{esc(v)}</b></div>' for k, v in rows)
    state = srv.get("state", "N/A")
    st.markdown(
        f"""<div class="card" style="border-top:4px solid {PRIMARY};background:linear-gradient(180deg,#EEF2FF 0,#fff 90px)">
        <div style="display:flex;justify-content:space-between;align-items:center">
        <span class="cid">MPI Server · rank 0</span>{state_badge('Training' if status == 'running' else 'Completed' if status == 'completed' else 'Stopped')}</div>
        <div style="font-size:.8rem;color:#4338CA;margin:.45rem 0 .3rem 0;font-weight:600">{esc(state)}</div>{body}</div>""",
        unsafe_allow_html=True,
    )


def rank_table(status: Dict) -> pd.DataFrame:
    mpi = status.get("mpi", {}) or {}
    rows = []
    srv = mpi.get("server", {})
    if srv:
        rows.append({"MPI rank": 0, "Role": "Server", "Process id": srv.get("pid"), "Host": srv.get("host"),
                     "State": srv.get("state", "")[:60], "Local samples": None})
    for cid, c in sorted((status.get("clients") or {}).items(), key=lambda x: x[1].get("rank", 0)):
        rows.append({"MPI rank": c.get("rank"), "Role": f"Client ({cid})", "Process id": c.get("pid"),
                     "Host": c.get("host"), "State": c.get("state"), "Local samples": c.get("samples")})
    return pd.DataFrame(rows)


def mpi_status_panel(status: Dict, gdf: pd.DataFrame):
    """Shown on the Training page for MPI experiments."""
    mpi = status.get("mpi")
    if not mpi:
        return
    section("MPI distributed execution")
    left, right = st.columns([1, 1.6])
    with left:
        _server_card(mpi, status.get("status", ""))
    with right:
        df = rank_table(status)
        st.dataframe(df, width="stretch", hide_index=True, height=min(60 + 36 * len(df), 260))
        pids = [p for p in df["Process id"].tolist() if p]
        st.caption(f"{len(set(pids))} distinct OS processes for {mpi.get('world_size')} MPI ranks · "
                   "model exchange: comm.bcast (server→clients), comm.send/recv (clients→server)")
    tot = mpi.get("comm_totals", {})
    last = mpi.get("last_round_comm", {}) or {}
    c = st.columns(5)
    with c[0]:
        kpi("Model broadcast", fmt_num(last.get("broadcast_time_sec", None) and last["broadcast_time_sec"] * 1000, 1, " ms"),
            "last round, at rank 0", PRIMARY)
    with c[1]:
        kpi("Avg. download", fmt_num(last.get("download_time_avg_sec") and last["download_time_avg_sec"] * 1000, 1, " ms"),
            "bcast start → client received", INFO)
    with c[2]:
        kpi("Avg. upload", fmt_num(last.get("upload_time_avg_sec") and last["upload_time_avg_sec"] * 1000, 1, " ms"),
            "client send → server received", "#0EA5E9")
    with c[3]:
        kpi("Aggregation", fmt_num(last.get("aggregation_time_sec") and last["aggregation_time_sec"] * 1000, 1, " ms"),
            "FedAvg on rank 0", "#8B5CF6")
    with c[4]:
        mb = (tot.get("bytes_uploaded", 0) + tot.get("bytes_broadcast", 0)) / 2**20
        kpi("Data exchanged", f"{mb:.1f} MB", "total over MPI", SUCCESS)


def comm_round_fig(gdf: pd.DataFrame, height=330) -> Optional[go.Figure]:
    if gdf is None or "upload_time_avg_sec" not in gdf or not gdf["upload_time_avg_sec"].notna().any():
        return None
    d = gdf[gdf["upload_time_avg_sec"].notna()]
    fig = go.Figure()
    series = [("broadcast_time_sec", "Broadcast (rank 0)", PRIMARY),
              ("download_time_avg_sec", "Avg. download (clients)", "#22D3EE"),
              ("upload_time_avg_sec", "Avg. upload (to rank 0)", "#F59E0B"),
              ("aggregation_time_sec", "FedAvg aggregation", "#8B5CF6")]
    for col, name, color in series:
        if col in d and d[col].notna().any():
            fig.add_trace(go.Bar(x=d["round"], y=d[col] * 1000, name=name, marker_color=color))
    fig.update_layout(title="MPI communication & aggregation time per round", barmode="group",
                      hovermode="x unified")
    fig.update_xaxes(title="Communication round", dtick=1)
    fig.update_yaxes(title="Milliseconds")
    fig = style_fig(fig, height)
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0),
                      margin=dict(l=10, r=10, t=40, b=70))
    return fig


def client_comm_fig(cdf: pd.DataFrame, height=330) -> Optional[go.Figure]:
    if cdf is None or "upload_time_sec" not in cdf or not cdf["upload_time_sec"].notna().any():
        return None
    d = cdf[cdf["upload_time_sec"].notna()].copy()
    d["label"] = d.apply(lambda r: f"{r['client']} (rank {int(r['rank'])})" if r.get("rank") == r.get("rank") else r["client"], axis=1)
    fig = go.Figure()
    for col, name, color in (("download_time_sec", "Model download (bcast)", "#22D3EE"),
                             ("upload_time_sec", "Update upload (send)", "#F59E0B")):
        if col in d:
            fig.add_trace(go.Bar(x=[d["label"], d["round"].astype(str)], y=d[col] * 1000, name=name,
                                 marker_color=color,
                                 hovertemplate="%{x}<br>%{y:.1f} ms<extra>" + name + "</extra>"))
    fig.update_layout(title="Per-client MPI communication (client · round)", barmode="group",
                      hovermode="closest")
    fig.update_yaxes(title="Milliseconds")
    fig = style_fig(fig, height)
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0),
                      margin=dict(l=10, r=10, t=40, b=70))
    return fig


def comm_charts(gdf: pd.DataFrame, cdf: pd.DataFrame, key: str):
    l, r = st.columns(2)
    with l:
        f = comm_round_fig(gdf)
        if f:
            st.plotly_chart(f, width="stretch", key=f"{key}_comm_r")
        else:
            unavailable("Communication metrics are recorded in MPI mode only.")
    with r:
        f = client_comm_fig(cdf)
        if f:
            st.plotly_chart(f, width="stretch", key=f"{key}_comm_c")
        else:
            unavailable("Per-client communication metrics are recorded in MPI mode only.")
