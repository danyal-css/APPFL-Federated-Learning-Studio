"""Module 3 - Client management."""

from __future__ import annotations

import streamlit as st

from backend import dataset_manager, metrics_manager, training_manager
from backend.config_manager import CLIENT_COUNTS, DATASETS, PARTITION_STRATEGIES
from gui import charts
from gui.components import (
    page_header, section, state_badge, status_badge, unavailable, fmt_num, esc, client_color,
)
from gui.state import get_settings, save_settings, focus_experiment


@st.cache_data(show_spinner=False)
def _preview(ds, n, strategy, seed, alpha):
    return dataset_manager.partition_preview(ds, n, strategy, seed, alpha)


def client_card(i: int, cid: str, c: dict, total_rounds: int):
    m = c.get("last_metrics") or {}
    rounds_done = c.get("rounds_done", 0) or 0
    state = c.get("state", "Idle")
    pct = 0.0
    if total_rounds:
        pct = rounds_done / total_rounds
        if state == "Training":
            pct = (rounds_done + 0.5) / total_rounds
    samples = c.get("samples")
    rows = [
        ("Local samples", f"{samples:,}" if isinstance(samples, int) else "N/A"),
        ("Rounds completed", f"{rounds_done} / {total_rounds}"),
        ("Train loss", fmt_num(m.get("train_loss"), 4)),
        ("Train accuracy", fmt_num(m.get("train_accuracy"), 2, " %")),
        ("Local val. loss", fmt_num(m.get("local_val_loss"), 4)),
        ("Local val. accuracy", fmt_num(m.get("local_val_accuracy"), 2, " %")),
        ("Last local training", fmt_num(m.get("train_time_sec"), 2, " s")),
    ]
    if c.get("rank") is not None:  # MPI mode: real rank / process information
        rows = [("MPI rank", f"{c.get('rank')} (pid {c.get('pid', '?')})")] + rows + [
            ("Model download (bcast)", fmt_num(m.get("download_time_sec") and m["download_time_sec"] * 1000, 1, " ms")),
            ("Update upload (send)", fmt_num(m.get("upload_time_sec") and m["upload_time_sec"] * 1000, 1, " ms")),
            ("Update size", fmt_num(m.get("bytes_sent") and m["bytes_sent"] / 2**20, 2, " MB")),
        ]
    body = "".join(f'<div class="client-row"><span>{esc(k)}</span><b>{esc(v)}</b></div>' for k, v in rows)
    st.markdown(
        f"""<div class="card client-card" style="border-top:4px solid {client_color(i)}">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <span class="cid">{esc(cid)}</span>{state_badge(state)}</div>
        <div class="bar"><div style="width:{min(pct, 1) * 100:.0f}%"></div></div>
        <div style="font-size:.74rem;color:#64748B;margin-bottom:.35rem">Training progress {min(pct, 1) * 100:.0f}%</div>
        {body}</div>""",
        unsafe_allow_html=True,
    )


def render():
    page_header(
        "Participants",
        "Client Management",
        "Choose how many APPFL ClientAgents take part and how the training data is split among them. "
        "Client cards show the real state reported by the running backend.",
    )
    s = get_settings()
    running = training_manager.get_active_experiment()

    section("Client configuration")
    c1, c2, c3 = st.columns([1, 1.4, 1])
    with c1:
        n = st.segmented_control("Number of clients", CLIENT_COUNTS, default=s.num_clients
                                 if s.num_clients in CLIENT_COUNTS else 2, key="nclients",
                                 disabled=bool(running))
    with c2:
        strat = st.selectbox("Data partition strategy (APPFL)", list(PARTITION_STRATEGIES),
                             index=list(PARTITION_STRATEGIES).index(s.partition_strategy),
                             format_func=lambda k: PARTITION_STRATEGIES[k], disabled=bool(running))
    with c3:
        alpha = st.number_input("Dirichlet alpha", 0.05, 100.0, float(s.dirichlet_alpha), 0.05,
                                disabled=strat != "dirichlet_noniid" or bool(running),
                                help="Concentration of the class mix per client (alpha2 in APPFL). Smaller = more skewed.")
    if n and (n != s.num_clients or strat != s.partition_strategy or alpha != s.dirichlet_alpha):
        s.num_clients, s.partition_strategy, s.dirichlet_alpha = int(n), strat, float(alpha)
        save_settings(s)
    if running:
        st.info("A training run is in progress - client settings are locked until it finishes.")

    @st.fragment(run_every=2 if running else None)
    def live_cards():
        exp_id = focus_experiment()
        st_ = training_manager.get_status(exp_id) if exp_id else {}
        clients = st_.get("clients", {}) or {}
        if exp_id and clients:
            se = metrics_manager.read_settings(exp_id) or {}
            section(f"Client status - {exp_id}")
            st.markdown(status_badge(st_.get("status")) + f'&nbsp;&nbsp;<span style="color:#64748B">{esc(st_.get("phase", ""))}</span>',
                        unsafe_allow_html=True)
            ids = sorted(clients, key=lambda x: int(x.replace("Client", "") or 0))
            cols = st.columns(min(len(ids), 5))
            for i, cid in enumerate(ids):
                with cols[i % len(cols)]:
                    client_card(i, cid, clients[cid], st_.get("total_rounds", 0))
            counts = [clients[c].get("label_counts") for c in ids]
            if all(counts):
                ds = se.get("dataset", "mnist")
                st.plotly_chart(charts.label_distribution_fig(counts, DATASETS[ds]["class_names"], ids),
                                width="stretch", key="live_dist")
                st.caption("Partition actually received by each ClientAgent in this experiment "
                           f"({se.get('partition_strategy')}).")
        else:
            section("Configured clients")
            cols = st.columns(s.num_clients)
            for i in range(s.num_clients):
                with cols[i]:
                    client_card(i, f"Client{i + 1}", {"state": "Idle"}, s.num_rounds)
            st.caption("No experiment has run yet: local metrics are unavailable until training starts.")

    live_cards()

    section("Partition preview")
    st.caption("Runs APPFL's own partition function (appfl.misc.data) on the training set with the current "
               "settings - the same split the clients will receive.")
    if not dataset_manager.is_downloaded(s.dataset):
        unavailable(f"{DATASETS[s.dataset]['label']} is not downloaded yet - download it on the Datasets page.")
        return
    if st.button("Compute partition preview", key="pp"):
        with st.spinner("Partitioning with APPFL ..."):
            try:
                st.session_state["pp_result"] = (
                    (s.dataset, s.num_clients, s.partition_strategy, s.seed, s.dirichlet_alpha),
                    _preview(s.dataset, s.num_clients, s.partition_strategy, s.seed, s.dirichlet_alpha),
                )
            except Exception as exc:
                st.error(f"Partition failed: {exc}")
    res = st.session_state.get("pp_result")
    if res and res[0] == (s.dataset, s.num_clients, s.partition_strategy, s.seed, s.dirichlet_alpha):
        counts = res[1]
        names = [f"Client{i + 1}" for i in range(len(counts))]
        st.plotly_chart(charts.label_distribution_fig(counts, DATASETS[s.dataset]["class_names"], names),
                        width="stretch", key="pp_fig")
        st.dataframe({n_: {"samples": sum(c)} for n_, c in zip(names, counts)}, width="stretch")
