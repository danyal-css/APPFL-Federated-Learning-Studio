"""Module 6 - Live visualization."""

from __future__ import annotations

import streamlit as st

from backend import metrics_manager, training_manager
from gui import charts
from gui.components import page_header, section, unavailable, status_badge
from gui.state import experiment_picker
from gui.mpi_panel import comm_charts


def _show(fig, key, missing):
    if fig is not None:
        st.plotly_chart(fig, width="stretch", key=key)
    else:
        unavailable(missing)


def render():
    page_header(
        "Analytics",
        "Live Visualization",
        "Interactive charts built only from metrics recorded during real APPFL training. "
        "Charts of a running experiment update automatically.",
    )
    exp_id = experiment_picker("viz_exp")
    if not exp_id:
        unavailable("No experiments recorded yet - start one in the Training Control Center.")
        return
    live = training_manager.is_running(exp_id)

    @st.fragment(run_every=3 if live else None)
    def body():
        st_ = training_manager.get_status(exp_id)
        st.markdown(status_badge(st_.get("status")) + f"&nbsp; round {st_.get('current_round', 0)}/"
                    f"{st_.get('total_rounds', '?')}", unsafe_allow_html=True)
        gdf = metrics_manager.load_global_df(exp_id)
        cdf = metrics_manager.load_client_df(exp_id)
        events = metrics_manager.read_events(exp_id)

        section("1 · Global model")
        l, r = st.columns(2)
        with l:
            _show(charts.global_accuracy_fig(gdf), "v_acc", "Global accuracy unavailable for this experiment.")
        with r:
            _show(charts.global_loss_fig(gdf), "v_loss", "Global loss unavailable for this experiment.")

        section("2 · Client-wise performance")
        t1, t2, t3, t4 = st.tabs(["Local validation accuracy", "Local validation loss", "Train loss", "Final comparison"])
        with t1:
            _show(charts.client_metric_fig(cdf, "local_val_accuracy", "Local model accuracy per client (test split, before aggregation)", "Accuracy (%)"),
                  "v_c_acc", "Client validation metrics unavailable (client local validation was disabled or no round finished).")
        with t2:
            _show(charts.client_metric_fig(cdf, "local_val_loss", "Local model loss per client (test split, before aggregation)", "Loss"),
                  "v_c_loss", "Client validation loss unavailable.")
        with t3:
            _show(charts.client_metric_fig(cdf, "train_loss", "Mean training loss per client (local steps of each round)", "Loss"),
                  "v_c_tl", "Client training loss unavailable.")
        with t4:
            _show(charts.client_final_bar(cdf), "v_c_bar", "Client comparison unavailable.")

        section("3 · Training progress")
        l, r = st.columns([1, 3])
        with l:
            g = st_.get("global", {}) or {}
            st.plotly_chart(charts.progress_donut(int(g.get("round") or 0), st_.get("total_rounds", 1)),
                            width="stretch", key="v_donut")
        with r:
            _show(charts.training_timeline_fig(events), "v_tl", "Timeline unavailable - no client training recorded yet.")

        section("4 · Communication round history")
        l, r = st.columns([1.4, 1])
        with l:
            _show(charts.round_history_fig(gdf), "v_rh", "Round history unavailable.")
        with r:
            if len(gdf):
                show = gdf.rename(columns={"round": "Round", "global_loss": "Global loss",
                                           "global_accuracy": "Global acc. (%)",
                                           "round_time_sec": "Round time (s)", "elapsed_sec": "Elapsed (s)"})
                st.dataframe(show, width="stretch", hide_index=True, height=330)
            else:
                unavailable("No rounds recorded.")

        if st_.get("mpi") or "upload_time_avg_sec" in gdf and gdf["upload_time_avg_sec"].notna().any():
            section("5 · MPI communication")
            comm_charts(gdf, cdf, "viz")

    body()
