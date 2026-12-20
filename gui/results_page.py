"""Module 7 - Results and reports."""

from __future__ import annotations

import io
import zipfile

import streamlit as st

from backend import metrics_manager, training_manager
from backend.config_manager import DATASETS
from backend.paths import RUNS_DIR
from gui import charts
from gui.components import (
    page_header, section, kpi, unavailable, status_badge, fmt_num, fmt_duration, SUCCESS, DANGER, WARNING, INFO,
)
from gui.state import experiment_picker
from gui.mpi_panel import comm_charts, rank_table


def render():
    page_header(
        "Outputs",
        "Results & Reports",
        "Experiment summaries, exports (CSV, PDF, checkpoints, logs) and the full experiment history.",
    )
    exp_id = experiment_picker("res_exp")
    if not exp_id:
        unavailable("No experiments recorded yet.")
        return
    training_manager.get_status(exp_id)  # refreshes a stale 'running' status
    summ = metrics_manager.experiment_summary(exp_id)

    st.markdown(status_badge(summ["status"]), unsafe_allow_html=True)
    c = st.columns(5)
    with c[0]:
        kpi("Experiment ID", exp_id.split("_")[0], exp_id)
    with c[1]:
        kpi("Dataset", DATASETS.get(summ["dataset"], {}).get("label", summ["dataset"]), summ.get("model") or "", "#0EA5E9")
    with c[2]:
        kpi("Algorithm", summ["algorithm"], f"{summ['num_clients']} clients", "#8B5CF6")
    with c[3]:
        kpi("Communication rounds", f"{summ['rounds_completed']} / {summ['rounds_planned']}", "completed / planned", "#F59E0B")
    with c[4]:
        kpi("Training duration", fmt_duration(summ["duration_sec"]), f"{fmt_num(summ['duration_sec'], 1)} s")
    c = st.columns(4)
    with c[0]:
        kpi("Final accuracy", fmt_num(summ["final_accuracy"], 2, " %"), "global model, test set", SUCCESS)
    with c[1]:
        kpi("Final loss", fmt_num(summ["final_loss"], 4), "global model, test set", "#E11D48")
    with c[2]:
        kpi("Best accuracy", fmt_num(summ["best_accuracy"], 2, " %"), "over all rounds", SUCCESS)
    with c[3]:
        kpi("Status", summ["status"].title(), summ.get("finished_at") or "",
            {"completed": SUCCESS, "failed": DANGER, "stopped": WARNING}.get(summ["status"], INFO))
    if summ.get("error"):
        st.error(summ["error"])
    if summ.get("execution_mode") == "mpi":
        section("MPI distributed execution")
        c = st.columns(4)
        with c[0]:
            kpi("Execution mode", "MPI", f"{summ.get('mpi_world_size')} processes · {summ.get('mpi_library') or ''}"[:60])
        with c[1]:
            kpi("Total communication time", fmt_num(summ.get("comm_time_total_sec"), 3, " s"),
                "uploads + downloads, all rounds", "#0EA5E9")
        with c[2]:
            kpi("Data exchanged over MPI", fmt_num(summ.get("mpi_mb_exchanged"), 1, " MB"), "broadcasts + updates", SUCCESS)
        with c[3]:
            kpi("Client updates received", summ.get("mpi_updates") or 0, "verified MPI source ranks", "#8B5CF6")
        st.dataframe(rank_table(training_manager.get_status(exp_id)), width="stretch", hide_index=True)
        comm_charts(metrics_manager.load_global_df(exp_id), metrics_manager.load_client_df(exp_id), "res")

    section("Exports")
    gpath, cpath = metrics_manager.global_csv(exp_id), metrics_manager.client_csv(exp_id)
    c = st.columns(5)
    with c[0]:
        st.download_button("Global metrics CSV", gpath.read_bytes() if gpath.exists() else b"",
                           file_name=gpath.name, mime="text/csv", width="stretch",
                           disabled=not gpath.exists(), icon=":material/table:")
    with c[1]:
        st.download_button("Client metrics CSV", cpath.read_bytes() if cpath.exists() else b"",
                           file_name=cpath.name, mime="text/csv", width="stretch",
                           disabled=not cpath.exists(), icon=":material/group:")
    with c[2]:
        log = metrics_manager.full_log(exp_id)
        st.download_button("Training log", log.encode("utf-8"), file_name=f"{exp_id}.log",
                           mime="text/plain", width="stretch", disabled=not log, icon=":material/description:")
    with c[3]:
        rp = metrics_manager.report_path(exp_id)
        if st.button("Generate PDF report", width="stretch", icon=":material/picture_as_pdf:",
                     disabled=training_manager.is_running(exp_id)):
            with st.spinner("Building PDF ..."):
                try:
                    metrics_manager.generate_pdf_report(exp_id)
                    st.toast("PDF report created")
                except Exception as exc:
                    st.error(f"PDF export failed: {exc}")
        if rp.exists():
            st.download_button("Download PDF", rp.read_bytes(), file_name=rp.name, mime="application/pdf",
                               width="stretch", key="pdf_dl")
    with c[4]:
        ckpts = metrics_manager.checkpoint_files(exp_id)
        if ckpts:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                for p in ckpts:
                    z.write(p, p.name)
                for cfg in (RUNS_DIR / exp_id).glob("*_config.yaml"):
                    z.write(cfg, f"configs/{cfg.name}")
            st.download_button("Model checkpoints", buf.getvalue(), file_name=f"{exp_id}_checkpoints.zip",
                               mime="application/zip", width="stretch", icon=":material/save:")
            st.caption(", ".join(p.name for p in ckpts))
        else:
            st.button("No checkpoints", disabled=True, width="stretch")

    l, r = st.columns(2)
    gdf = metrics_manager.load_global_df(exp_id)
    with l:
        f = charts.global_accuracy_fig(gdf, 300)
        if f:
            st.plotly_chart(f, width="stretch", key="r_acc")
        else:
            unavailable("Accuracy unavailable.")
    with r:
        cdf = metrics_manager.load_client_df(exp_id)
        if len(cdf):
            st.dataframe(cdf, width="stretch", hide_index=True, height=300)
        else:
            unavailable("No client metrics recorded.")

    with st.expander("Experiment configuration (settings.json and generated APPFL YAML)"):
        st.json(metrics_manager.read_settings(exp_id) or {})
        for cfg in sorted((RUNS_DIR / exp_id).glob("*_config.yaml")):
            st.markdown(f"**{cfg.name}**")
            st.code(cfg.read_text(encoding="utf-8"), language="yaml")

    section("Experiment history")
    hist = metrics_manager.history_df()
    if len(hist):
        show = hist[["experiment_id", "name", "status", "execution_mode", "dataset", "algorithm", "num_clients",
                     "rounds_completed", "rounds_planned", "final_accuracy", "final_loss",
                     "best_accuracy", "duration_sec", "started_at"]]
        st.dataframe(show, width="stretch", hide_index=True,
                     column_config={
                         "final_accuracy": st.column_config.ProgressColumn("Final acc. (%)", min_value=0, max_value=100, format="%.2f"),
                         "best_accuracy": st.column_config.NumberColumn("Best acc. (%)", format="%.2f"),
                         "final_loss": st.column_config.NumberColumn("Final loss", format="%.4f"),
                         "duration_sec": st.column_config.NumberColumn("Duration (s)", format="%.1f"),
                     })
        st.download_button("Download history CSV", show.to_csv(index=False).encode("utf-8"),
                           file_name="experiment_history.csv", mime="text/csv")
        picks = st.multiselect("Compare experiments", list(hist["experiment_id"]),
                               default=list(hist["experiment_id"])[:3])
        curves = {p: metrics_manager.load_global_df(p) for p in picks}
        f = charts.experiments_compare_fig(curves)
        if f:
            st.plotly_chart(f, width="stretch", key="r_cmp")
    else:
        unavailable("No history yet.")
