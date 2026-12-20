"""Module 2 - Dataset management."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from backend import dataset_manager
from backend.config_manager import DATASETS
from gui.components import (
    page_header, section, kpi, unavailable, kv_card, style_fig, PRIMARY, SUCCESS, WARNING, esc,
)
from gui.state import get_settings, save_settings


@st.cache_data(show_spinner=False)
def _stats(name: str, _marker: bool):
    return dataset_manager.stats(name)


@st.cache_data(show_spinner=False)
def _samples(name: str, _marker: bool):
    return dataset_manager.sample_images(name, 16)


def render():
    page_header(
        "Data",
        "Dataset Management",
        "Datasets supported by the repository's APPFL loaders (examples/resources/dataset). "
        "All figures below are read from the downloaded files.",
    )
    settings = get_settings()
    names = list(DATASETS)
    sel = st.radio(
        "Dataset", names, index=names.index(settings.dataset), horizontal=True,
        format_func=lambda n: DATASETS[n]["label"], key="ds_radio",
    )
    info = DATASETS[sel]
    downloaded = dataset_manager.is_downloaded(sel)

    c = st.columns(4)
    with c[0]:
        kpi("Dataset", info["label"], f"loader: {info['loader_fn']}()")
    with c[1]:
        kpi("Classes", info["num_classes"], "classification")
    with c[2]:
        kpi("Input dimensions", " x ".join(map(str, info["input_shape"])), "channels x height x width", "#0EA5E9")
    with c[3]:
        size = dataset_manager.disk_size_mb(sel)
        kpi("Download status", "Downloaded" if downloaded else "Not downloaded",
            f"{size:.0f} MB on disk" if size else "examples/datasets/RawData",
            SUCCESS if downloaded else WARNING)

    left, right = st.columns([1.1, 1])
    with left:
        section("Description")
        st.markdown(f'<div class="card">{esc(info["description"])}<br><br>'
                    f'<span style="color:#64748B;font-size:.85rem">Loader file: '
                    f'<code>examples/{info["loader_path"][2:]}</code> · Models: '
                    f'{", ".join(info["models"])}</span></div>', unsafe_allow_html=True)
    with right:
        section("Actions")
        b1, b2 = st.columns(2)
        with b1:
            if st.button(("Re-check" if downloaded else "Download") + f" {info['label']}",
                         type="primary", width="stretch", key=f"dl_{sel}"):
                with st.spinner(f"Downloading {info['label']} with torchvision ..."):
                    try:
                        dataset_manager.download(sel)
                        st.cache_data.clear()
                        st.success(f"{info['label']} is available.")
                    except Exception as exc:
                        st.error(f"Download failed: {type(exc).__name__}: {exc}. "
                                 "Check your internet connection / proxy and retry.")
        with b2:
            if st.button("Use for training", width="stretch", key=f"use_{sel}",
                         disabled=settings.dataset == sel):
                settings.dataset = sel
                settings.model = info["default_model"]
                save_settings(settings)
                st.rerun()
        st.caption(f"Selected for training: **{DATASETS[settings.dataset]['label']}**. "
                   "Datasets are also downloaded automatically when training starts.")

    if not downloaded:
        section("Dataset statistics")
        unavailable("Statistics unavailable - the dataset has not been downloaded yet.")
        return

    try:
        stt = _stats(sel, downloaded)
    except Exception as exc:
        st.error(f"Could not read dataset files: {exc}")
        return

    section("Dataset statistics")
    c = st.columns(4)
    with c[0]:
        kpi("Training samples", f"{stt['train_samples']:,}", "partitioned across clients")
    with c[1]:
        kpi("Test samples", f"{stt['test_samples']:,}", "global model evaluation", "#0EA5E9")
    with c[2]:
        kpi("Total samples", f"{stt['train_samples'] + stt['test_samples']:,}", "", "#8B5CF6")
    with c[3]:
        kpi("Raw image shape", " x ".join(map(str, stt["raw_image_shape"])), "as stored (H x W[ x C])", "#F59E0B")

    left, right = st.columns([1.4, 1])
    with left:
        classes = info["class_names"]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=classes, y=stt["train_label_counts"], name="Train", marker_color=PRIMARY))
        fig.add_trace(go.Bar(x=classes, y=stt["test_label_counts"], name="Test", marker_color="#22D3EE"))
        fig.update_layout(title="Class distribution", barmode="group", hovermode="closest")
        fig.update_yaxes(title="Samples")
        st.plotly_chart(style_fig(fig, 360), width="stretch")
    with right:
        st.markdown('<div class="section-title">Random training samples</div>', unsafe_allow_html=True)
        imgs = _samples(sel, downloaded)
        cols = st.columns(4)
        for i, (img, lab) in enumerate(imgs):
            with cols[i % 4]:
                st.image(img, caption=classes[lab], width="stretch", clamp=True)
    kv_card("Facts", {
        "torchvision class": f"torchvision.datasets.{info['torchvision_class']}",
        "Storage folder": "examples/datasets/RawData",
        "Classes": ", ".join(stt["classes"][:10]),
    })
