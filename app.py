
"""
APPFL Federated Learning Studio
================================

Streamlit front-end for the APPFL federated learning framework.

    streamlit run app.py

Then open http://localhost:8501
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(
    page_title="APPFL Federated Learning Studio",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="expanded",
)

from backend.paths import ensure_output_dirs  # noqa: E402
from backend import training_manager, metrics_manager  # noqa: E402
from gui.components import inject_css, esc, fmt_num  # noqa: E402
from gui import (  # noqa: E402
    dashboard, dataset_page, clients_page, configuration_page,
    training_page, visualization_page, results_page,
)

ensure_output_dirs()
inject_css()


# --------------------------------------------------
# MPI Diagnostics Page
# --------------------------------------------------

def mpi_diagnostics():
    import subprocess

    st.title("MPI Diagnostics")
    st.write("Check MPI installation and distributed execution on Streamlit Cloud.")

    st.info("Click the button below to execute the MPI diagnostic script.")

    if st.button("Run MPI Test", type="primary"):
        with st.spinner("Running MPI test..."):
            try:
                result = subprocess.run(
                    [sys.executable, str(ROOT / "mpi_check.py")],
                    capture_output=True,
                    text=True,
                    timeout=90,
                    cwd=str(ROOT),
                )

                st.subheader("Test Output")
                st.code(result.stdout or "No output received.")

                if result.stderr:
                    st.subheader("Error Output")
                    st.code(result.stderr)

                if result.returncode == 0:
                    st.success("MPI diagnostic script finished successfully.")
                else:
                    st.error(
                        f"MPI diagnostic script failed. "
                        f"Return code: {result.returncode}"
                    )

            except subprocess.TimeoutExpired:
                st.error("MPI test timed out after 90 seconds.")

            except Exception as e:
                st.error(f"MPI diagnostic error: {e}")


# --------------------------------------------------
# Navigation Pages
# --------------------------------------------------

pages = {
    "Overview": [
        st.Page(
            dashboard.render,
            title="Dashboard",
            icon=":material/space_dashboard:",
            url_path="dashboard",
            default=True,
        ),
    ],
    "Setup": [
        st.Page(
            dataset_page.render,
            title="Datasets",
            icon=":material/dataset:",
            url_path="datasets",
        ),
        st.Page(
            clients_page.render,
            title="Clients",
            icon=":material/devices:",
            url_path="clients",
        ),
        st.Page(
            configuration_page.render,
            title="Configuration",
            icon=":material/tune:",
            url_path="configuration",
        ),
    ],
    "Run": [
        st.Page(
            training_page.render,
            title="Training Control Center",
            icon=":material/rocket_launch:",
            url_path="training",
        ),
        st.Page(
            visualization_page.render,
            title="Live Visualization",
            icon=":material/monitoring:",
            url_path="visualization",
        ),
        st.Page(
            results_page.render,
            title="Results & Reports",
            icon=":material/assessment:",
            url_path="results",
        ),
    ],
    "System": [
        st.Page(
            mpi_diagnostics,
            title="MPI Diagnostics",
            icon=":material/terminal:",
            url_path="mpi-diagnostics",
        ),
    ],
}

nav = st.navigation(pages, position="hidden")


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:
    st.markdown(
        """<div class="sb-brand"><div class="sb-logo">FL</div>
        <div><div class="sb-title">APPFL Federated<br>Learning Studio</div>
        <div class="sb-sub">Powered by APPFL 1.12</div></div></div>""",
        unsafe_allow_html=True,
    )

    for group, group_pages in pages.items():
        st.markdown(
            f'<div class="sb-group">{group}</div>',
            unsafe_allow_html=True,
        )

        for pg in group_pages:
            st.page_link(pg, label=pg.title, icon=pg.icon)


@st.fragment(run_every=3)
def sidebar_status():
    active = training_manager.get_active_experiment()

    if active:
        s = training_manager.get_status(active)
        g = s.get("global", {}) or {}

        st.markdown(
            f"""<div class="sb-run"><b>● Training running</b><br>{esc(active)}<br>
            Round {s.get('current_round', 0)}/{s.get('total_rounds', '?')} ·
            global acc {fmt_num(g.get('accuracy'), 2, '%')}</div>""",
            unsafe_allow_html=True,
        )
    else:
        n = len(metrics_manager.list_experiments())

        st.markdown(
            f'<div class="sb-run"><b>No training running</b><br>{n} experiment(s) in history</div>',
            unsafe_allow_html=True,
        )


with st.sidebar:
    sidebar_status()

    st.markdown(
        '<div style="font-size:.72rem;opacity:.6;margin-top:1rem">© danyal-css · '
        'APPFL-Federated-Learning-Studio<br>Built on APPFL (Argonne National Laboratory, MIT License)</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# Run Selected Page
# --------------------------------------------------

nav.run()
