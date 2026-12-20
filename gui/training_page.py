"""Module 5 - Training control center."""

from __future__ import annotations

import time

import streamlit as st

from backend import dataset_manager, metrics_manager, training_manager
from backend.config_manager import DATASETS, describe_settings
from gui import charts
from gui.clients_page import client_card
from gui.components import (
    page_header, section, kpi, status_badge, unavailable, kv_card, fmt_num, fmt_duration, esc,
    SUCCESS, WARNING, DANGER, INFO,
)
from gui.state import get_settings, focus_experiment
from gui.mpi_panel import mpi_status_panel, comm_charts, mpi_info


def render():
    page_header(
        "Execution",
        "Training Control Center",
        "Start and stop real APPFL federated training. Training runs in a separate background process; "
        "this page refreshes itself every 2 seconds while it runs.",
    )
    s = get_settings()
    running = training_manager.get_active_experiment()

    top_l, top_r = st.columns([1.25, 1])
    with top_l:
        section("Next experiment")
        kv_card("Configuration (edit on the Configuration page)", describe_settings(s))
    with top_r:
        section("Controls")
        box = st.container(border=True)
        with box:
            if not dataset_manager.is_downloaded(s.dataset):
                st.warning(f"{DATASETS[s.dataset]['label']} is not downloaded yet; it will be downloaded "
                           "automatically when training starts (internet connection required).")
            mpi_blocked = False
            if s.execution_mode == "mpi":
                info = mpi_info()
                mpi_blocked = not info.get("ready")
                if mpi_blocked:
                    st.error("MPI Distributed Training selected, but MPI is not available: "
                             f"{info.get('error') or 'mpiexec not found'}. See README_GUI.md (MPI setup).")
                else:
                    st.markdown(f'<div class="note" style="margin-bottom:.6rem">MPI mode · '
                                f'<code>mpiexec -n {s.num_clients + 1}</code> · {esc(info.get("library_version") or "")}</div>',
                                unsafe_allow_html=True)
            b1, b2 = st.columns(2)
            start = b1.button("Start Training", type="primary", width="stretch",
                              disabled=bool(running) or mpi_blocked, icon=":material/play_arrow:")
            stop = b2.button("Stop Training", width="stretch", disabled=not running,
                             icon=":material/stop:")
            if running:
                if st.button("Force stop (terminate process)", width="stretch",
                             help="Use only if a graceful stop does not finish."):
                    ok = training_manager.force_stop(running)
                    st.toast("Process terminated." if ok else "Could not terminate the process.")
                    time.sleep(0.5)
                    st.rerun()
            st.markdown(
                '<div class="note" style="margin-top:.6rem">Stop is graceful: the run halts before the next '
                'client starts local training, keeps all metrics recorded so far and saves the latest global '
                'model.</div>', unsafe_allow_html=True)

    if start:
        try:
            exp_id = training_manager.start_experiment(s)
            st.toast(f"Started {exp_id}", icon=":material/rocket_launch:")
            time.sleep(0.8)
            st.rerun()
        except Exception as exc:
            st.error(f"Could not start training: {exc}")
    if stop and running:
        training_manager.request_stop(running)
        st.toast("Stop requested - finishing the current client step ...", icon=":material/hourglass_top:")
        time.sleep(0.5)
        st.rerun()

    @st.fragment(run_every=2 if running else None)
    def monitor():
        exp_id = focus_experiment()
        if not exp_id:
            section("Experiment monitor")
            unavailable("No experiment yet. Configure your run and press Start Training.")
            return
        st_ = training_manager.get_status(exp_id)
        se = metrics_manager.read_settings(exp_id) or {}
        status = st_.get("status", "unknown")
        # When the run ends, rerun the full page so the buttons are re-enabled.
        was = st.session_state.get("_was_running")
        is_run = status in ("running", "starting")
        st.session_state["_was_running"] = is_run
        if was and not is_run:
            st.rerun()

        section("Experiment monitor")
        st.markdown(
            f'<div style="display:flex;gap:.8rem;align-items:center;margin-bottom:.6rem">'
            f'<b style="font-size:1.05rem">{esc(exp_id)}</b>{status_badge(status)}'
            f'<span style="color:#64748B">{esc(st_.get("phase", ""))}</span></div>',
            unsafe_allow_html=True,
        )
        total = int(st_.get("total_rounds") or se.get("num_rounds") or 1)
        cur = int(st_.get("current_round") or 0)
        g = st_.get("global", {}) or {}
        done_rounds = int(g.get("round") or 0)
        c = st.columns(5)
        with c[0]:
            kpi("Status", status.title(), st_.get("updated_at", "")[-8:] and f"updated {st_.get('updated_at', '')[-8:]}",
                {"completed": SUCCESS, "failed": DANGER, "stopped": WARNING}.get(status, INFO))
        with c[1]:
            kpi("Current round", f"{cur} / {total}", f"{done_rounds} aggregated")
        with c[2]:
            kpi("Experiment duration", fmt_duration(st_.get("elapsed_sec", 0)), "wall-clock", "#0EA5E9")
        with c[3]:
            kpi("Global accuracy", fmt_num(g.get("accuracy"), 2, " %"),
                f"round {g.get('round')}" if g.get("round") is not None else "not measured yet", SUCCESS)
        with c[4]:
            kpi("Global loss", fmt_num(g.get("loss"), 4),
                f"round {g.get('round')}" if g.get("round") is not None else "not measured yet", "#E11D48")
        st.progress(min(done_rounds / max(total, 1), 1.0),
                    text=f"Training progress: {done_rounds}/{total} communication rounds aggregated "
                         f"({done_rounds / max(total, 1) * 100:.0f}%)")
        if st_.get("error"):
            st.error(f"Training failed: {st_['error']} - see the log below for the full traceback.")

        gdf = metrics_manager.load_global_df(exp_id)
        if st_.get("mpi"):
            mpi_status_panel(st_, gdf)
        clients = st_.get("clients", {}) or {}
        if clients:
            section("Client status" + (" (MPI client ranks)" if st_.get("mpi") else ""))
            ids = sorted(clients, key=lambda x: int(x.replace("Client", "") or 0))
            cols = st.columns(min(len(ids), 5))
            for i, cid in enumerate(ids):
                with cols[i % len(cols)]:
                    client_card(i, cid, clients[cid], total)

        l, r = st.columns(2)
        with l:
            f = charts.global_accuracy_fig(gdf, 300)
            if f:
                st.plotly_chart(f, width="stretch", key="tr_acc")
            else:
                unavailable("Global accuracy: waiting for the first evaluation.")
        with r:
            f = charts.global_loss_fig(gdf, 300)
            if f:
                st.plotly_chart(f, width="stretch", key="tr_loss")
            else:
                unavailable("Global loss: waiting for the first evaluation.")

        if st_.get("mpi"):
            section("MPI communication")
            comm_charts(gdf, metrics_manager.load_client_df(exp_id), "tr")

        section("Live training log (newest first)")
        lines = (metrics_manager.tail_log(exp_id, 200) or "(log is empty)").splitlines()
        st.code("\n".join(reversed(lines)), language="log", height=360)

    monitor()
