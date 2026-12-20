"""Plotly figures built only from metrics recorded by the APPFL runner."""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from gui.components import (
    style_fig, client_color, GLOBAL_COLOR, LOSS_COLOR, MUTED, PRIMARY,
)


def _has(df: pd.DataFrame, col: str) -> bool:
    return df is not None and len(df) > 0 and col in df and df[col].notna().any()


def global_accuracy_fig(gdf: pd.DataFrame, height=330) -> Optional[go.Figure]:
    if not _has(gdf, "global_accuracy"):
        return None
    fig = go.Figure(go.Scatter(
        x=gdf["round"], y=gdf["global_accuracy"], mode="lines+markers",
        line=dict(color=GLOBAL_COLOR, width=3, shape="spline", smoothing=0.4),
        marker=dict(size=8, color="#FFFFFF", line=dict(color=GLOBAL_COLOR, width=2)),
        fill="tozeroy", fillcolor="rgba(79,70,229,0.08)", name="Global accuracy",
        hovertemplate="Round %{x}<br>Accuracy %{y:.2f}%<extra></extra>",
    ))
    fig.update_layout(title="Global model accuracy (test set)")
    fig.update_xaxes(title="Communication round", dtick=1 if len(gdf) <= 25 else None)
    fig.update_yaxes(title="Accuracy (%)", rangemode="tozero")
    return style_fig(fig, height, legend=False)


def global_loss_fig(gdf: pd.DataFrame, height=330) -> Optional[go.Figure]:
    if not _has(gdf, "global_loss"):
        return None
    fig = go.Figure(go.Scatter(
        x=gdf["round"], y=gdf["global_loss"], mode="lines+markers",
        line=dict(color=LOSS_COLOR, width=3, shape="spline", smoothing=0.4),
        marker=dict(size=8, color="#FFFFFF", line=dict(color=LOSS_COLOR, width=2)),
        fill="tozeroy", fillcolor="rgba(225,29,72,0.07)", name="Global loss",
        hovertemplate="Round %{x}<br>Loss %{y:.4f}<extra></extra>",
    ))
    fig.update_layout(title="Global model loss (test set)")
    fig.update_xaxes(title="Communication round", dtick=1 if len(gdf) <= 25 else None)
    fig.update_yaxes(title="Cross-entropy loss", rangemode="tozero")
    return style_fig(fig, height, legend=False)


def client_metric_fig(cdf: pd.DataFrame, metric: str, title: str, ytitle: str,
                      height=330) -> Optional[go.Figure]:
    if not _has(cdf, metric):
        return None
    fig = go.Figure()
    for i, (cid, d) in enumerate(sorted(cdf.groupby("client"), key=lambda x: str(x[0]))):
        d = d.sort_values("round")
        fig.add_trace(go.Scatter(
            x=d["round"], y=d[metric], mode="lines+markers", name=str(cid),
            line=dict(color=client_color(i), width=2.5),
            marker=dict(size=7),
        ))
    fig.update_layout(title=title)
    fig.update_xaxes(title="Communication round", dtick=1)
    fig.update_yaxes(title=ytitle)
    return style_fig(fig, height)


def client_final_bar(cdf: pd.DataFrame, height=330) -> Optional[go.Figure]:
    if not _has(cdf, "local_val_accuracy"):
        return None
    last = cdf.sort_values("round").groupby("client").tail(1).sort_values("client")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=last["client"], y=last["local_val_accuracy"], name="Local model (test acc.)",
        marker_color=[client_color(i) for i in range(len(last))],
        text=[f"{v:.1f}%" for v in last["local_val_accuracy"]], textposition="outside",
    ))
    if _has(last, "train_accuracy"):
        fig.add_trace(go.Bar(
            x=last["client"], y=last["train_accuracy"], name="Train accuracy",
            marker_color="rgba(100,116,139,0.35)",
        ))
    fig.update_layout(title=f"Client comparison - round {int(last['round'].max())}",
                      barmode="group", hovermode="closest")
    fig.update_yaxes(title="Accuracy (%)", range=[0, 105])
    return style_fig(fig, height)


def training_timeline_fig(events: List[Dict], height=300) -> Optional[go.Figure]:
    """Gantt-style view of when each client trained (from runner events)."""
    starts = {}
    bars = []
    for e in events:
        if e.get("type") == "client_train_start":
            starts[(e["client"], e["round"])] = e["elapsed_sec"]
        elif e.get("type") == "client_update":
            k = (e["client"], e["round"])
            if k in starts:
                bars.append({"client": e["client"], "round": e["round"],
                             "start": starts[k], "dur": max(e["elapsed_sec"] - starts[k], 0.01),
                             "train": e.get("train_time_sec")})
    if not bars:
        return None
    df = pd.DataFrame(bars)
    clients = sorted(df["client"].unique())
    fig = go.Figure()
    for i, c in enumerate(clients):
        d = df[df["client"] == c]
        fig.add_trace(go.Bar(
            y=[c] * len(d), x=d["dur"], base=d["start"], orientation="h", name=c,
            marker=dict(color=client_color(i), line=dict(width=0)),
            customdata=d[["round", "train"]].values,
            hovertemplate="%{y} - round %{customdata[0]}<br>start %{base:.1f}s, "
                          "local training %{customdata[1]:.2f}s<extra></extra>",
        ))
    aggs = [e for e in events if e.get("type") == "aggregation_done"]
    for a in aggs:
        fig.add_vline(x=a["elapsed_sec"], line=dict(color=MUTED, width=1, dash="dot"))
    fig.update_layout(title="Training timeline (bars = local training, dotted = server aggregation)",
                      barmode="overlay", hovermode="closest", showlegend=False)
    fig.update_xaxes(title="Elapsed time (s)")
    fig.update_yaxes(autorange="reversed")
    return style_fig(fig, height, legend=False)


def round_history_fig(gdf: pd.DataFrame, height=330) -> Optional[go.Figure]:
    d = gdf[gdf["round"] > 0] if len(gdf) else gdf
    if not _has(d, "round_time_sec"):
        return None
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=d["round"], y=d["round_time_sec"], name="Round duration (s)",
                         marker_color="rgba(14,165,233,0.55)"), secondary_y=False)
    if _has(d, "global_accuracy"):
        fig.add_trace(go.Scatter(x=d["round"], y=d["global_accuracy"], name="Global accuracy (%)",
                                 mode="lines+markers", line=dict(color=PRIMARY, width=2.5)),
                      secondary_y=True)
    fig.update_layout(title="Communication round history")
    fig.update_xaxes(title="Communication round", dtick=1 if len(d) <= 25 else None)
    fig.update_yaxes(title_text="Seconds", secondary_y=False)
    fig.update_yaxes(title_text="Accuracy (%)", secondary_y=True, showgrid=False)
    return style_fig(fig, height)


def progress_donut(done: int, total: int, height=230) -> go.Figure:
    total = max(int(total or 0), 1)
    done = min(int(done or 0), total)
    fig = go.Figure(go.Pie(
        values=[done, total - done], hole=0.72, sort=False, direction="clockwise",
        marker=dict(colors=[PRIMARY, "#E2E8F0"]), textinfo="none", hoverinfo="skip",
    ))
    fig.update_layout(
        annotations=[dict(text=f"<b>{done}/{total}</b><br><span style='font-size:11px;color:{MUTED}'>rounds</span>",
                          x=0.5, y=0.5, showarrow=False, font=dict(size=20))],
        showlegend=False, height=height, margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def label_distribution_fig(counts: List[List[int]], class_names: List[str],
                           client_names: List[str], height=320) -> go.Figure:
    import plotly.express as px

    palette = px.colors.qualitative.Safe + px.colors.qualitative.Pastel
    fig = go.Figure()
    for k, cname in enumerate(class_names):
        fig.add_trace(go.Bar(
            x=client_names, y=[c[k] if k < len(c) else 0 for c in counts],
            name=str(cname), marker_color=palette[k % len(palette)],
        ))
    fig.update_layout(barmode="stack", title="Training samples per client and class",
                      hovermode="closest")
    fig.update_yaxes(title="Samples")
    return style_fig(fig, height)


def experiments_compare_fig(curves: Dict[str, pd.DataFrame], height=360) -> Optional[go.Figure]:
    if not curves:
        return None
    fig = go.Figure()
    for i, (label, d) in enumerate(curves.items()):
        if not _has(d, "global_accuracy"):
            continue
        fig.add_trace(go.Scatter(x=d["round"], y=d["global_accuracy"], mode="lines+markers",
                                 name=label, line=dict(color=client_color(i), width=2.5)))
    if not fig.data:
        return None
    fig.update_layout(title="Global accuracy - experiment comparison")
    fig.update_xaxes(title="Communication round")
    fig.update_yaxes(title="Accuracy (%)")
    return style_fig(fig, height)
