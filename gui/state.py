"""Session state helpers shared by all pages."""

from __future__ import annotations

import json
from typing import Optional

import streamlit as st

from backend.config_manager import ExperimentSettings, default_settings
from backend.paths import OUTPUTS_DIR
from backend import metrics_manager, training_manager

_SETTINGS_FILE = OUTPUTS_DIR / "studio_settings.json"


def get_settings() -> ExperimentSettings:
    if "settings" not in st.session_state:
        s = None
        if _SETTINGS_FILE.exists():
            try:
                s = ExperimentSettings.from_dict(json.loads(_SETTINGS_FILE.read_text(encoding="utf-8")))
            except Exception:
                s = None
        st.session_state["settings"] = (s or default_settings()).to_dict()
    return ExperimentSettings.from_dict(st.session_state["settings"])


def save_settings(s: ExperimentSettings) -> None:
    st.session_state["settings"] = s.to_dict()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    _SETTINGS_FILE.write_text(json.dumps(s.to_dict(), indent=2), encoding="utf-8")


def active_experiment() -> Optional[str]:
    return training_manager.get_active_experiment()


def latest_experiment() -> Optional[str]:
    ids = metrics_manager.list_experiments()
    return ids[0] if ids else None


def focus_experiment() -> Optional[str]:
    """The running experiment, otherwise the most recent one."""
    return active_experiment() or latest_experiment()


def experiment_label(exp_id: str) -> str:
    st_ = metrics_manager.read_status(exp_id) or {}
    se = metrics_manager.read_settings(exp_id) or {}
    name = se.get("experiment_name")
    tag = f" - {name}" if name else ""
    return f"{exp_id}{tag}  [{st_.get('status', '?')}]"


def experiment_picker(key: str, label: str = "Experiment") -> Optional[str]:
    ids = metrics_manager.list_experiments()
    if not ids:
        return None
    default = focus_experiment()
    idx = ids.index(default) if default in ids else 0
    return st.selectbox(label, ids, index=idx, key=key, format_func=experiment_label)
