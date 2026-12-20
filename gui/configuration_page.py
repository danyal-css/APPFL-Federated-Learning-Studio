"""Module 4 - Algorithm configuration."""

from __future__ import annotations

import streamlit as st
from omegaconf import OmegaConf

from backend import training_manager
from backend.config_manager import (
    ALGORITHMS, CLIENT_COUNTS, DATASETS, EXECUTION_MODES, OPTIMIZERS, PARTITION_STRATEGIES,
    algorithm_support, build_appfl_configs, default_settings, describe_settings,
    _server_yaml, _client_yaml,
)
from backend.paths import PROJECT_ROOT
from gui.components import page_header, section, kv_card, esc
from gui.state import get_settings, save_settings
from gui.mpi_panel import mpi_availability_card


@st.cache_data(show_spinner=False)
def _support():
    return algorithm_support()


def render():
    page_header(
        "Experiment setup",
        "Algorithm Configuration",
        "Every option maps to a key of the original APPFL YAML configs in examples/resources/configs. "
        "Defaults are read from those files.",
    )
    s = get_settings()
    support = _support()
    running = training_manager.get_active_experiment()
    if running:
        st.info(f"Experiment {running} is running - changes apply to the next run.")

    section("Execution mode")
    em_l, em_r = st.columns([1.2, 1])
    with em_l:
        modes = list(EXECUTION_MODES)
        mode_sel = st.radio(
            "Execution mode", modes, index=modes.index(s.execution_mode) if s.execution_mode in modes else 0,
            format_func=lambda m: EXECUTION_MODES[m], horizontal=True, label_visibility="collapsed",
            disabled=bool(running),
        )
        if mode_sel == "mpi":
            st.markdown(
                f'<div class="note"><b>MPI Distributed Training</b> - launches <code>mpiexec -n '
                f'{s.num_clients + 1}</code>: rank 0 is the central FL server (APPFL ServerAgent, FedAvg '
                f'aggregation, global evaluation); ranks 1..{s.num_clients} are independent client processes '
                'that each load and train on their own MNIST partition. Models travel through mpi4py: '
                '<code>bcast</code> server→clients, <code>send/recv</code> clients→server.</div>',
                unsafe_allow_html=True)
        else:
            st.markdown('<div class="note"><b>APPFL Serial Simulation</b> - one process runs the server and all '
                        'clients one after another (examples/serial/run_serial.py).</div>', unsafe_allow_html=True)
    with em_r:
        if mode_sel == "mpi":
            mpi_availability_card()
    if mode_sel != s.execution_mode:
        s.execution_mode = mode_sel
        if mode_sel == "mpi" and s.num_clients == 2:
            s.num_clients = 3  # project setting: 1 server + 3 clients
        save_settings(s)
        st.rerun()

    section("Federated algorithm")
    algo_names = list(ALGORITHMS)
    cols = st.columns(len(algo_names))
    for i, a in enumerate(algo_names):
        sup = support[a]["supported"]
        with cols[i]:
            active = a == s.algorithm
            st.markdown(
                f'<div class="card" style="padding:.75rem .8rem;{"border:2px solid #4F46E5;" if active else ""}">'
                f'<div style="font-weight:800">{esc(a)}{" ✓" if active else ""}</div>'
                f'<div style="font-size:.72rem;color:{"#059669" if sup else "#DC2626"};font-weight:700">'
                f'{"Supported by installed APPFL" if sup else esc(support[a]["reason"])}</div>'
                f'<div style="font-size:.72rem;color:#64748B;margin-top:.2rem">{"Core" if ALGORITHMS[a]["core"] else "Additional"}'
                f' · {esc(ALGORITHMS[a]["aggregator"])}</div></div>',
                unsafe_allow_html=True,
            )
    enabled = [a for a in algo_names if support[a]["supported"]]
    algo = st.radio("Algorithm", enabled, index=enabled.index(s.algorithm) if s.algorithm in enabled else 0,
                    horizontal=True, label_visibility="collapsed")
    st.caption(ALGORITHMS[algo]["description"])
    if algo != s.algorithm:
        # pull algorithm-specific defaults from that algorithm's YAML
        d = default_settings(s.dataset, algo)
        s.algorithm = algo
        s.server_learning_rate = d.server_learning_rate
        s.server_momentum = d.server_momentum
        s.fedprox_mu = d.fedprox_mu
        save_settings(s)
        st.rerun()

    with st.form("cfg"):
        section("Data & model")
        c = st.columns(4)
        ds = c[0].selectbox("Dataset", list(DATASETS), index=list(DATASETS).index(s.dataset),
                            format_func=lambda k: DATASETS[k]["label"])
        models = list(DATASETS[ds]["models"])
        model = c[1].selectbox("Model (examples/resources/model)", models,
                               index=models.index(s.model) if s.model in models else 0)
        n = c[2].selectbox("Number of clients", CLIENT_COUNTS,
                           index=CLIENT_COUNTS.index(s.num_clients) if s.num_clients in CLIENT_COUNTS else 0)
        part = c[3].selectbox("Partition strategy", list(PARTITION_STRATEGIES),
                              index=list(PARTITION_STRATEGIES).index(s.partition_strategy))

        section("Federated training")
        c = st.columns(4)
        rounds = c[0].number_input("Communication rounds (num_global_epochs)", 1, 500, int(s.num_rounds))
        mode = c[1].selectbox("Local training mode", ["step", "epoch"], index=0 if s.mode == "step" else 1,
                              help="APPFL VanillaTrainer: a fixed number of local steps (mini-batches) or full local epochs.")
        steps = c[2].number_input("Local steps (step mode)", 1, 10000, int(s.local_steps))
        epochs = c[3].number_input("Local epochs (epoch mode)", 1, 100, int(s.local_epochs))
        c = st.columns(4)
        bs = c[0].selectbox("Batch size", [16, 32, 64, 128, 256],
                            index=[16, 32, 64, 128, 256].index(s.batch_size) if s.batch_size in [16, 32, 64, 128, 256] else 2)
        lr = c[1].number_input("Client learning rate", 1e-5, 1.0, float(s.learning_rate), format="%.5f")
        opt = c[2].selectbox("Client optimizer (torch.optim)", OPTIMIZERS,
                             index=OPTIMIZERS.index(s.optimizer) if s.optimizer in OPTIMIZERS else 0)
        wmode = c[3].selectbox("Client weights mode", ["equal", "sample_size"],
                               index=0 if s.client_weights_mode == "equal" else 1,
                               help="aggregator_kwargs.client_weights_mode")

        section(f"{algo} parameters")
        c = st.columns(4)
        server_lr, momentum, mu = s.server_learning_rate, s.server_momentum, s.fedprox_mu
        if algo == "FedProx":
            mu = c[0].number_input("Proximal coefficient mu", 0.0, 10.0, float(s.fedprox_mu), 0.001, format="%.4f")
        if s.server_learning_rate is not None and algo in ("FedAdam", "FedYogi", "FedAdagrad"):
            server_lr = c[0].number_input("Server learning rate", 1e-5, 10.0, float(s.server_learning_rate), format="%.5f")
        if s.server_momentum is not None and algo in ("FedAvgM",):
            momentum = c[0].number_input("Server momentum", 0.0, 0.999, float(s.server_momentum), 0.05)
        if algo == "FedAvg":
            c[0].markdown('<div class="note">FedAvg has no extra hyper-parameters.</div>', unsafe_allow_html=True)

        section("Evaluation & output")
        c = st.columns(4)
        val = c[0].toggle("Client local validation", s.client_validation,
                          help="train_configs.do_validation - each client evaluates its local model after training.")
        ckpt = c[1].toggle("Save global model checkpoints", s.save_checkpoint)
        seed = c[2].number_input("Random seed", 0, 10**6, int(s.seed))
        devices = ["cpu"]
        try:
            import torch

            if torch.cuda.is_available():
                devices.append("cuda")
        except Exception:
            pass
        dev = c[3].selectbox("Device", devices, index=devices.index(s.device) if s.device in devices else 0,
                             help="CUDA is listed only when PyTorch detects a GPU.")
        name = st.text_input("Experiment name (optional)", s.experiment_name, max_chars=60)
        b1, b2, _ = st.columns([1, 1, 3])
        saved = b1.form_submit_button("Save configuration", type="primary", width="stretch")
        reset = b2.form_submit_button("Reset to YAML defaults", width="stretch")

    if saved:
        if model not in DATASETS[ds]["models"]:
            model = DATASETS[ds]["default_model"]
        s.dataset, s.model, s.num_clients, s.partition_strategy = ds, model, int(n), part
        s.num_rounds, s.mode, s.local_steps, s.local_epochs = int(rounds), mode, int(steps), int(epochs)
        s.batch_size, s.learning_rate, s.optimizer, s.client_weights_mode = int(bs), float(lr), opt, wmode
        s.server_learning_rate, s.server_momentum, s.fedprox_mu = server_lr, momentum, float(mu)
        s.client_validation, s.save_checkpoint, s.seed, s.device = bool(val), bool(ckpt), int(seed), dev
        s.experiment_name = name.strip()
        save_settings(s)
        st.success("Configuration saved.")
        st.rerun()
    if reset:
        d = default_settings(s.dataset, s.algorithm)
        save_settings(d)
        st.success("Defaults restored from the original YAML files.")
        st.rerun()

    left, right = st.columns([1, 1.3])
    with left:
        section("Current configuration")
        kv_card("Summary", describe_settings(s))
        st.caption("Base YAML: " + str(_server_yaml(s.dataset, s.algorithm).relative_to(PROJECT_ROOT)).replace("\\", "/")
                   + " + " + str(_client_yaml(s.dataset).relative_to(PROJECT_ROOT)).replace("\\", "/"))
    with right:
        section("Generated APPFL configuration")
        try:
            server_cfg, client_cfgs = build_appfl_configs(s, "<experiment folder>")
            t1, t2 = st.tabs(["Server (ServerAgent)", "Client1 (ClientAgent)"])
            with t1:
                st.code(OmegaConf.to_yaml(server_cfg), language="yaml", height=420)
            with t2:
                st.code(OmegaConf.to_yaml(client_cfgs[0]), language="yaml", height=420)
        except Exception as exc:
            st.error(f"Configuration error: {exc}")
