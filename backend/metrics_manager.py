"""
Metrics, experiment history and report generation.

Everything here reads what the runner actually wrote to disk; nothing is
estimated or synthesised.
"""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

from backend.paths import (
    RUNS_DIR,
    LOGS_DIR,
    METRICS_DIR,
    CHECKPOINTS_DIR,
    REPORTS_DIR,
    ensure_output_dirs,
)

GLOBAL_FIELDS = [
    "round", "global_loss", "global_accuracy", "round_time_sec", "elapsed_sec",
    # MPI mode only (empty in serial mode)
    "comm_time_sec", "broadcast_time_sec", "download_time_avg_sec", "upload_time_avg_sec",
    "upload_time_max_sec", "aggregation_time_sec", "bytes_uploaded", "bytes_broadcast",
]
CLIENT_FIELDS = [
    "round", "client", "train_time_sec", "train_loss", "train_accuracy",
    "local_val_loss", "local_val_accuracy", "local_steps", "train_loss_appfl",
    # MPI mode only
    "rank", "download_time_sec", "upload_time_sec", "bytes_sent", "mpi_source_verified",
]
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
def global_csv(exp_id: str) -> Path:
    return METRICS_DIR / f"{exp_id}_global_metrics.csv"


def client_csv(exp_id: str) -> Path:
    return METRICS_DIR / f"{exp_id}_client_metrics.csv"


def log_path(exp_id: str) -> Path:
    return LOGS_DIR / f"{exp_id}.log"


def report_path(exp_id: str) -> Path:
    return REPORTS_DIR / f"{exp_id}_report.pdf"


def checkpoint_files(exp_id: str) -> List[Path]:
    d = CHECKPOINTS_DIR / exp_id
    return sorted(d.glob("*.pt")) if d.exists() else []


# ---------------------------------------------------------------------------
# writing (called by the runner)
# ---------------------------------------------------------------------------
def _write_csv(path: Path, fields: List[str], rows: List[Dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})
    tmp.replace(path)


def write_metrics_csv(exp_id: str, global_rows: List[Dict], client_rows: List[Dict]):
    ensure_output_dirs()
    _write_csv(global_csv(exp_id), GLOBAL_FIELDS, global_rows)
    _write_csv(client_csv(exp_id), CLIENT_FIELDS, client_rows)


def write_summary(exp_id: str) -> Dict:
    s = experiment_summary(exp_id)
    with open(RUNS_DIR / exp_id / "summary.json", "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2)
    return s


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------
def _read_json(p: Path) -> Optional[Dict]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_status(exp_id: str) -> Optional[Dict]:
    return _read_json(RUNS_DIR / exp_id / "status.json")


def read_settings(exp_id: str) -> Optional[Dict]:
    return _read_json(RUNS_DIR / exp_id / "settings.json")


def read_events(exp_id: str) -> List[Dict]:
    p = RUNS_DIR / exp_id / "events.jsonl"
    out = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def load_global_df(exp_id: str):
    import pandas as pd

    p = global_csv(exp_id)
    if not p.exists():
        return pd.DataFrame(columns=GLOBAL_FIELDS)
    try:
        return pd.read_csv(p)
    except Exception:
        return pd.DataFrame(columns=GLOBAL_FIELDS)


def load_client_df(exp_id: str):
    import pandas as pd

    p = client_csv(exp_id)
    if not p.exists():
        return pd.DataFrame(columns=CLIENT_FIELDS)
    try:
        return pd.read_csv(p)
    except Exception:
        return pd.DataFrame(columns=CLIENT_FIELDS)


def tail_log(exp_id: str, max_lines: int = 300) -> str:
    p = log_path(exp_id)
    if not p.exists():
        return ""
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()[-max_lines:]
    return _ANSI.sub("", "".join(lines))


def full_log(exp_id: str) -> str:
    p = log_path(exp_id)
    if not p.exists():
        return ""
    return _ANSI.sub("", p.read_text(encoding="utf-8", errors="replace"))


def list_experiments() -> List[str]:
    if not RUNS_DIR.exists():
        return []
    ids = [d.name for d in RUNS_DIR.iterdir() if d.is_dir() and (d / "settings.json").exists()]
    return sorted(ids, reverse=True)  # ids start with a timestamp


def _num(v):
    try:
        if v is None or v == "":
            return None
        f = float(v)
        return f if f == f else None
    except Exception:
        return None


def experiment_summary(exp_id: str) -> Dict:
    st = read_status(exp_id) or {}
    se = read_settings(exp_id) or {}
    gdf = load_global_df(exp_id)
    trained = gdf[gdf["round"] > 0] if len(gdf) else gdf
    final_acc = final_loss = best_acc = None
    if len(trained):
        final_acc = _num(trained.iloc[-1]["global_accuracy"])
        final_loss = _num(trained.iloc[-1]["global_loss"])
        best_acc = _num(trained["global_accuracy"].max())
    init_acc = _num(gdf.iloc[0]["global_accuracy"]) if len(gdf) and gdf.iloc[0]["round"] == 0 else None
    mpi = st.get("mpi") or {}
    comm_total = None
    if len(trained) and "comm_time_sec" in trained and trained["comm_time_sec"].notna().any():
        cdf = load_client_df(exp_id)
        comm_total = float(cdf["upload_time_sec"].fillna(0).sum() + cdf["download_time_sec"].fillna(0).sum())
    tot = mpi.get("comm_totals") or {}
    return {
        "execution_mode": se.get("execution_mode", "serial"),
        "mpi_world_size": mpi.get("world_size"),
        "mpi_library": mpi.get("library_version"),
        "comm_time_total_sec": comm_total,
        "mpi_mb_exchanged": ((tot.get("bytes_uploaded", 0) + tot.get("bytes_broadcast", 0)) / 2**20) if tot else None,
        "mpi_updates": int(load_client_df(exp_id)["upload_time_sec"].notna().sum()) if mpi else None,
        "experiment_id": exp_id,
        "name": se.get("experiment_name") or "",
        "status": st.get("status", "unknown"),
        "dataset": se.get("dataset"),
        "model": se.get("model"),
        "algorithm": se.get("algorithm"),
        "num_clients": se.get("num_clients"),
        "rounds_planned": se.get("num_rounds"),
        "rounds_completed": int(trained["round"].max()) if len(trained) else 0,
        "initial_accuracy": init_acc,
        "final_accuracy": final_acc,
        "final_loss": final_loss,
        "best_accuracy": best_acc,
        "duration_sec": st.get("elapsed_sec"),
        "started_at": st.get("started_at"),
        "finished_at": st.get("finished_at"),
        "error": st.get("error"),
    }


def history_df():
    import pandas as pd

    rows = [experiment_summary(e) for e in list_experiments()]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# PDF report
# ---------------------------------------------------------------------------
def _chart_png(gdf, cdf) -> Optional[bytes]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    if gdf is None or not len(gdf):
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150)
    axes[0].plot(gdf["round"], gdf["global_accuracy"], marker="o", color="#4F46E5")
    axes[0].set_title("Global test accuracy (%)")
    axes[0].set_xlabel("Communication round")
    axes[0].grid(alpha=0.3)
    axes[1].plot(gdf["round"], gdf["global_loss"], marker="o", color="#E11D48")
    axes[1].set_title("Global test loss")
    axes[1].set_xlabel("Communication round")
    axes[1].grid(alpha=0.3)
    from matplotlib.ticker import MaxNLocator

    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def generate_pdf_report(exp_id: str) -> Path:
    """Build a PDF summary of one experiment with ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether,
    )

    from backend.config_manager import DATASETS, ExperimentSettings, describe_settings

    ensure_output_dirs()
    summ = experiment_summary(exp_id)
    se = read_settings(exp_id) or {}
    gdf = load_global_df(exp_id)
    cdf = load_client_df(exp_id)
    out = report_path(exp_id)

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Title"], textColor=colors.HexColor("#1E1B4B"))
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=colors.HexColor("#4338CA"))
    body = styles["BodyText"]

    def fmt(v, nd=4, suffix=""):
        return "n/a" if v is None else f"{v:.{nd}f}{suffix}"

    def table(data, widths=None):
        t = Table(data, colWidths=widths, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF2FF")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1E1B4B")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        return t

    story = [
        Paragraph("APPFL Federated Learning Studio", h1),
        Paragraph(f"Experiment report - <b>{exp_id}</b>", body),
        Spacer(1, 0.4 * cm),
        Paragraph("Summary", h2),
        table([
            ["Field", "Value"],
            ["Experiment ID", exp_id],
            ["Execution mode", "MPI distributed training" if summ["execution_mode"] == "mpi" else "APPFL serial simulation"],
            ["Status", str(summ["status"])],
            ["Dataset", DATASETS.get(summ["dataset"], {}).get("label", str(summ["dataset"]))],
            ["Algorithm", str(summ["algorithm"])],
            ["Clients", str(summ["num_clients"])],
            ["Rounds (completed / planned)", f"{summ['rounds_completed']} / {summ['rounds_planned']}"],
            ["Initial global accuracy", fmt(summ["initial_accuracy"], 2, " %")],
            ["Final global accuracy", fmt(summ["final_accuracy"], 2, " %")],
            ["Best global accuracy", fmt(summ["best_accuracy"], 2, " %")],
            ["Final global loss", fmt(summ["final_loss"])],
            ["Training duration", fmt(summ["duration_sec"], 1, " s")],
            ["Started / finished", f"{summ['started_at']} / {summ['finished_at']}"],
        ], [6 * cm, 10 * cm]),
    ]
    if summ.get("error"):
        story += [Spacer(1, 0.2 * cm), Paragraph(f"<b>Error:</b> {summ['error']}", body)]

    if se:
        desc = describe_settings(ExperimentSettings.from_dict(se))
        story += [Spacer(1, 0.3 * cm), Paragraph("Configuration", h2, ), table([["Setting", "Value"]] + [[k, v] for k, v in desc.items()],
                        [6 * cm, 10 * cm])]

    if summ["execution_mode"] == "mpi":
        st_ = read_status(exp_id) or {}
        mpi = st_.get("mpi") or {}
        rows = [["MPI rank", "Role", "Process id", "Host", "Local samples"]]
        srv = mpi.get("server", {})
        rows.append([0, "Server (FedAvg aggregation)", srv.get("pid"), srv.get("host"), "-"])
        for cid, c in sorted((st_.get("clients") or {}).items(), key=lambda x: x[1].get("rank", 0)):
            rows.append([c.get("rank"), f"Client ({cid})", c.get("pid"), c.get("host"), c.get("samples")])
        story += [Spacer(1, 0.3 * cm), KeepTogether([Paragraph("MPI execution", h2), Paragraph(
            f"World size {mpi.get('world_size')} - {mpi.get('library_version')}. Global model sent with "
            "comm.bcast from rank 0; client updates sent with comm.send to rank 0. Total communication time "
            f"{fmt(summ.get('comm_time_total_sec'), 3, ' s')}, data exchanged "
            f"{fmt(summ.get('mpi_mb_exchanged'), 1, ' MB')}.", body), table(rows)])]
        if len(gdf) and "upload_time_avg_sec" in gdf:
            d = gdf[gdf["round"] > 0]
            rows = [["Round", "Bcast (ms)", "Avg download (ms)", "Avg upload (ms)", "Max upload (ms)", "Aggregation (ms)"]]
            for _, r in d.iterrows():
                ms = lambda v: fmt(None if _num(v) is None else _num(v) * 1000, 1)  # noqa: E731
                rows.append([int(r["round"]), ms(r.get("broadcast_time_sec")), ms(r.get("download_time_avg_sec")),
                             ms(r.get("upload_time_avg_sec")), ms(r.get("upload_time_max_sec")),
                             ms(r.get("aggregation_time_sec"))])
            story += [Spacer(1, 0.3 * cm), KeepTogether([Paragraph("MPI communication per round", h2), table(rows)])]

    png = _chart_png(gdf, cdf)
    if png:
        story += [Spacer(1, 0.3 * cm), KeepTogether([Paragraph("Global model performance", h2),
                  Image(io.BytesIO(png), width=17 * cm, height=6.1 * cm)])]

    if len(gdf):
        rows = [["Round", "Global loss", "Global acc. (%)", "Round time (s)"]]
        for _, r in gdf.iterrows():
            rows.append([int(r["round"]), fmt(_num(r["global_loss"])),
                         fmt(_num(r["global_accuracy"]), 2), fmt(_num(r["round_time_sec"]), 1)])
        story += [Spacer(1, 0.3 * cm), Paragraph("Per-round global metrics", h2), table(rows)]

    if len(cdf):
        last = cdf.sort_values("round").groupby("client").tail(1)
        rows = [["Client", "Round", "Train loss*", "Train acc. (%)", "Local val loss", "Local val acc. (%)", "Train time (s)"]]
        for _, r in last.iterrows():
            rows.append([r["client"], int(r["round"]), fmt(_num(r["train_loss"])),
                         fmt(_num(r["train_accuracy"]), 2), fmt(_num(r["local_val_loss"])),
                         fmt(_num(r["local_val_accuracy"]), 2), fmt(_num(r["train_time_sec"]), 1)])
        story += [Spacer(1, 0.3 * cm), Paragraph("Final client metrics", h2), table(rows),
                  Paragraph("<font size=7>* Train loss = mean mini-batch loss over the local steps; train "
                            "accuracy as reported by the APPFL trainer. Local validation = client's local model on the test split "
                            "before aggregation.</font>", body)]

    story += [Spacer(1, 0.5 * cm), Paragraph(
        "<font size=7>Generated by APPFL Federated Learning Studio "
        "(github.com/danyal-css/APPFL-Federated-Learning-Studio), built on the APPFL "
        "framework (Argonne National Laboratory, MIT License).</font>", body)]

    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                            title=f"APPFL Studio report {exp_id}")
    doc.build(story)
    return out
