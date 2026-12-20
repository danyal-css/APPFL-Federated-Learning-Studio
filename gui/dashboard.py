"""Module 1 - Main dashboard."""

from __future__ import annotations

import streamlit as st

from backend import metrics_manager, training_manager
from backend.config_manager import DATASETS
from gui import charts
from gui.components import (
    page_header, section, kpi, status_badge, unavailable, kv_card, fmt_num,
    fmt_duration, esc, CLIENT_STATE_STYLE, PRIMARY, SUCCESS, WARNING, INFO, MUTED, DANGER,
    client_color,
)
from gui.state import get_settings, focus_experiment


def architecture_svg(num_clients: int, server_label: str, client_states: dict,
                     aggregator: str, active: bool, mpi: bool = False) -> str:
    """Server / client topology drawn as SVG, coloured by real client states."""
    w, h = 900, 330
    sx, sy = w / 2, 70
    n = max(num_clients, 1)
    xs = [w * (i + 1) / (n + 1) for i in range(n)]
    cy = 250
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
             'style="font-family:Inter,Segoe UI,sans-serif">',
             '<defs><linearGradient id="sg" x1="0" x2="1" y1="0" y2="1">'
             '<stop offset="0" stop-color="#4F46E5"/><stop offset="1" stop-color="#06B6D4"/></linearGradient>'
             '<marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">'
             '<path d="M0,0 L8,4 L0,8 z" fill="#94A3B8"/></marker></defs>']
    for i, x in enumerate(xs):
        cid = f"Client{i + 1}"
        state = client_states.get(cid, {}).get("state", "Idle")
        fg, _ = CLIENT_STATE_STYLE.get(state, (MUTED, "#F1F5F9"))
        dash = "" if state in ("Training", "Update sent") else 'stroke-dasharray="5 5"'
        parts.append(f'<line x1="{x}" y1="{cy - 34}" x2="{sx}" y2="{sy + 40}" stroke="{fg}" '
                     f'stroke-width="2" {dash} marker-end="url(#arr)" opacity="0.8">'
                     + ('<animate attributeName="stroke-dashoffset" from="20" to="0" dur="0.8s" repeatCount="indefinite"/>'
                        if state == "Training" and active else "") + '</line>')
    parts.append(f'<rect x="{sx - 150}" y="{sy - 42}" width="300" height="84" rx="18" fill="url(#sg)"/>')
    parts.append(f'<text x="{sx}" y="{sy - 12}" text-anchor="middle" fill="#fff" font-size="16" font-weight="800">'
                 f'{"MPI rank 0 · " if mpi else ""}APPFL ServerAgent</text>')
    parts.append(f'<text x="{sx}" y="{sy + 9}" text-anchor="middle" fill="#E0E7FF" font-size="12">{esc(aggregator)} · SyncScheduler</text>')
    parts.append(f'<text x="{sx}" y="{sy + 27}" text-anchor="middle" fill="#E0E7FF" font-size="12">{esc(server_label)}</text>')
    for i, x in enumerate(xs):
        cid = f"Client{i + 1}"
        cs = client_states.get(cid, {})
        state = cs.get("state", "Idle")
        fg, bg = CLIENT_STATE_STYLE.get(state, (MUTED, "#F1F5F9"))
        samples = cs.get("samples")
        bw = min(150, (w / (n + 1)) - 14)
        parts.append(f'<rect x="{x - bw / 2}" y="{cy - 34}" width="{bw}" height="74" rx="14" fill="#fff" '
                     f'stroke="{client_color(i)}" stroke-width="2"/>')
        parts.append(f'<text x="{x}" y="{cy - 12}" text-anchor="middle" fill="#0F172A" font-size="13" font-weight="700">{"Rank " + str(i + 1) + " · " if mpi else ""}ClientAgent {i + 1}</text>')
        parts.append(f'<text x="{x}" y="{cy + 6}" text-anchor="middle" fill="{fg}" font-size="11.5" font-weight="700">● {esc(state)}</text>')
        parts.append(f'<text x="{x}" y="{cy + 24}" text-anchor="middle" fill="#64748B" font-size="11">'
                     f'{(str(samples) + " samples") if samples is not None else "local data"}</text>')
    parts.append(f'<text x="{w - 10}" y="{h - 8}" text-anchor="end" fill="#94A3B8" font-size="11">'
                 + ("MPI: comm.send updates to rank 0 · comm.bcast global model to ranks 1..N"
                    if mpi else "arrows: local model updates to server · global model broadcast back each round")
                 + '</text>')
    parts.append("</svg>")
    return "".join(parts)


def render():
    page_header(
        "Overview",
        "Federated Learning Dashboard",
        "Live overview of your APPFL experiments: server, clients, training status and global model quality.",
    )
    settings = get_settings()
    exp_id = focus_experiment()
    running = training_manager.get_active_experiment()

    @st.fragment(run_every=2 if running else None)
    def live():
        st_ = training_manager.get_status(exp_id) if exp_id else {}
        se = metrics_manager.read_settings(exp_id) if exp_id else None
        # Show the experiment's own settings if there is one, otherwise the draft config
        ds = (se or {}).get("dataset", settings.dataset)
        algo = (se or {}).get("algorithm", settings.algorithm)
        n_clients = (se or {}).get("num_clients", settings.num_clients)
        total_rounds = st_.get("total_rounds", settings.num_rounds)
        clients = st_.get("clients", {}) or {}
        is_run = st_.get("status") in ("running", "starting")
        active_clients = sum(1 for c in clients.values() if c.get("state") in ("Training", "Update sent", "Loading data")) if is_run else 0
        g = st_.get("global", {}) or {}

        c = st.columns(4)
        with c[0]:
            kpi("Federated clients", n_clients, f"{len(clients)} initialised" if clients else "configured", PRIMARY)
        with c[1]:
            kpi("Active clients", active_clients if is_run else 0,
                "training / uploading now" if is_run else "no training running", INFO)
        with c[2]:
            kpi("Dataset", DATASETS.get(ds, {}).get("label", ds), (se or settings.to_dict()).get("model", ""), "#0EA5E9")
        with c[3]:
            mode = (se or settings.to_dict()).get("execution_mode", "serial")
            kpi("Algorithm", algo, ("MPI distributed" if mode == "mpi" else "serial simulation") + " · "
                + (se or settings.to_dict()).get("partition_strategy", ""), "#8B5CF6")
        c = st.columns(4)
        with c[0]:
            kpi("Training status", (st_.get("status") or "idle").title(), st_.get("phase", "no experiment yet")[:48],
                {"completed": SUCCESS, "failed": DANGER, "stopped": WARNING}.get(st_.get("status"), INFO))
        with c[1]:
            kpi("Communication round", f"{st_.get('current_round', 0)} / {total_rounds}",
                f"elapsed {fmt_duration(st_.get('elapsed_sec', 0))}" if exp_id else "", "#F59E0B")
        with c[2]:
            kpi("Global accuracy", fmt_num(g.get("accuracy"), 2, " %"),
                f"after round {g.get('round')}" if g.get("round") is not None else "not measured yet", SUCCESS)
        with c[3]:
            kpi("Global loss", fmt_num(g.get("loss"), 4),
                f"after round {g.get('round')}" if g.get("round") is not None else "not measured yet", "#E11D48")

        section("Federated learning architecture")
        agg = {"FedAvg": "FedAvgAggregator", "FedProx": "FedAvgAggregator + FedProxTrainer",
               "FedAdam": "FedAdamAggregator", "FedAvgM": "FedAvgMAggregator",
               "FedYogi": "FedYogiAggregator", "FedAdagrad": "FedAdagradAggregator"}.get(algo, algo)
        st.markdown('<div class="card">' + architecture_svg(
            int(n_clients), f"{DATASETS.get(ds, {}).get('label', ds)} · global model", clients, agg, is_run
            , mpi=bool(st_.get("mpi")) or (se or settings.to_dict()).get("execution_mode") == "mpi",
        ) + "</div>", unsafe_allow_html=True)

        left, right = st.columns([1.6, 1])
        with left:
            section("Global accuracy")
            gdf = metrics_manager.load_global_df(exp_id) if exp_id else None
            fig = charts.global_accuracy_fig(gdf, height=300) if gdf is not None else None
            if fig:
                st.plotly_chart(fig, width="stretch", key="dash_acc")
            else:
                unavailable("Global accuracy is unavailable - no experiment metrics recorded yet. "
                            "Start a run in the Training Control Center.")
        with right:
            section("Latest experiment")
            if exp_id:
                summ = metrics_manager.experiment_summary(exp_id)
                st.markdown(status_badge(st_.get("status")), unsafe_allow_html=True)
                kv_card(exp_id, {
                    "Dataset": DATASETS.get(summ["dataset"], {}).get("label", summ["dataset"]),
                    "Algorithm": summ["algorithm"],
                    "Clients": summ["num_clients"],
                    "Rounds": f"{summ['rounds_completed']} / {summ['rounds_planned']}",
                    "Final accuracy": fmt_num(summ["final_accuracy"], 2, " %"),
                    "Final loss": fmt_num(summ["final_loss"], 4),
                    "Duration": fmt_duration(summ["duration_sec"]),
                    "Started": summ["started_at"] or "N/A",
                })
            else:
                unavailable("No experiments yet.")

    live()
