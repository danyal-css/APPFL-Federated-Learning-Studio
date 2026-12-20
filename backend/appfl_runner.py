"""
APPFL experiment runner (executed in a separate Python process).

This is an instrumented version of the original
``examples/serial/run_serial.py``: it uses the real ``appfl.agent.ServerAgent``
and ``appfl.agent.ClientAgent`` with exactly the same call sequence
(get_client_configs -> load_config -> get_parameters(serial_run=True) ->
set_sample_size -> [train -> get_parameters -> global_update]* -> load_parameters),
and additionally

* evaluates the aggregated global model every round with
  ``ServerAgent.server_validate()`` on the held-out test split,
* records the metrics that APPFL's trainers log for each client,
* writes progress to ``status.json`` / ``events.jsonl`` for the GUI,
* honours a ``STOP`` file so the GUI can stop the run safely between steps,
* saves the global model checkpoint and CSV metrics.

Usage (normally started by ``backend.training_manager``)::

    python backend/appfl_runner.py --run-dir outputs/runs/<experiment_id>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

# Make the Studio package importable when launched as a script.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend.paths import EXAMPLES_DIR, CHECKPOINTS_DIR, ensure_output_dirs  # noqa: E402
from backend.config_manager import ExperimentSettings, build_appfl_configs  # noqa: E402
from backend import metrics_manager  # noqa: E402


class StopRequested(Exception):
    pass


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _clean(v):
    """Make values JSON-serialisable (numpy/torch scalars, NaN)."""
    try:
        import numpy as np

        if isinstance(v, np.generic):
            v = v.item()
    except Exception:
        pass
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        try:
            v = v.item()
        except Exception:
            pass
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return str(v)


class RunState:
    """Owns status.json and events.jsonl for one experiment."""

    def __init__(self, run_dir: Path, settings: ExperimentSettings):
        self.run_dir = run_dir
        self.events_path = run_dir / "events.jsonl"
        self.status_path = run_dir / "status.json"
        self.stop_path = run_dir / "STOP"
        self.t0 = time.time()
        self.status = {
            "experiment_id": run_dir.name,
            "status": "running",
            "phase": "Starting",
            "pid": os.getpid(),
            "started_at": _now(),
            "finished_at": None,
            "elapsed_sec": 0.0,
            "current_round": 0,
            "total_rounds": settings.num_rounds,
            "num_clients": settings.num_clients,
            "dataset": settings.dataset,
            "algorithm": settings.algorithm,
            "clients": {},
            "global": {},
            "error": None,
        }
        self.write_status()

    # -- persistence --------------------------------------------------------
    def write_status(self):
        self.status["elapsed_sec"] = round(time.time() - self.t0, 2)
        self.status["updated_at"] = _now()
        tmp = self.status_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_clean(self.status), f, indent=2)
        os.replace(tmp, self.status_path)

    def event(self, etype: str, **data):
        rec = {"time": _now(), "elapsed_sec": round(time.time() - self.t0, 3), "type": etype}
        rec.update(_clean(data))
        with open(self.events_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        msg = " ".join(f"{k}={v}" for k, v in data.items() if k not in ("metrics", "label_counts"))
        print(f"[STUDIO] {etype} {msg}", flush=True)

    def phase(self, text: str):
        self.status["phase"] = text
        self.write_status()
        print(f"[STUDIO] phase: {text}", flush=True)

    def client(self, cid: str, **fields):
        c = self.status["clients"].setdefault(cid, {})
        c.update(_clean(fields))
        self.write_status()

    def check_stop(self):
        if self.stop_path.exists():
            raise StopRequested()


def _install_metric_hook(client_agent, run: RunState):
    """
    Capture the rows APPFL's trainer writes through its logger
    (``ClientAgentFileLogger.log_content``) without changing APPFL.
    """
    logger = client_agent.logger
    original = logger.log_content
    rows = []

    def hooked(contents):
        original(contents)
        titles = getattr(logger, "titles", None)
        if isinstance(contents, list) and titles and len(titles) == len(contents):
            rows.append({t: _clean(c) for t, c in zip(titles, contents)})

    logger.log_content = hooked
    return rows


def _label_counts(dataset, num_classes: int):
    try:
        import torch

        labels = getattr(dataset, "data_label", None)
        if labels is None:
            return None
        labels = torch.as_tensor(labels).long().flatten()
        return torch.bincount(labels, minlength=num_classes).tolist()
    except Exception:
        return None


def run(run_dir: Path) -> int:
    ensure_output_dirs()
    settings = ExperimentSettings.from_dict(
        json.loads((run_dir / "settings.json").read_text(encoding="utf-8"))
    )
    run = RunState(run_dir, settings)
    exp_id = run_dir.name
    global_rows, client_rows = [], []
    server_agent = None
    best_acc, last_state = None, None
    ckpt_dir = CHECKPOINTS_DIR / exp_id

    try:
        # The APPFL example configs use paths relative to examples/, and the
        # dataset loaders download to <cwd>/datasets/RawData - same as run_serial.py.
        os.chdir(EXAMPLES_DIR)
        run.phase("Importing APPFL")
        import torch
        from omegaconf import OmegaConf
        import appfl
        from appfl.agent import ClientAgent, ServerAgent
        from backend.config_manager import DATASETS

        torch.set_num_threads(max(1, (os.cpu_count() or 2)))
        run.event(
            "environment",
            appfl_version=getattr(appfl, "__version__", "unknown"),
            torch_version=torch.__version__,
            cuda_available=torch.cuda.is_available(),
            python=sys.version.split()[0],
            platform=sys.platform,
        )
        num_classes = DATASETS[settings.dataset]["num_classes"]

        server_cfg, client_cfgs = build_appfl_configs(settings, str(run_dir))
        OmegaConf.save(server_cfg, str(run_dir / "server_config.yaml"))
        for c in client_cfgs:
            OmegaConf.save(c, str(run_dir / f"{c.client_id}_config.yaml"))
        run.event("configs_saved", files=[p.name for p in run_dir.glob("*_config.yaml")])

        # 1) Server ------------------------------------------------------
        run.phase("Initializing APPFL ServerAgent (and loading test data)")
        server_agent = ServerAgent(server_agent_config=server_cfg)
        run.event(
            "server_ready",
            aggregator=server_cfg.server_configs.aggregator,
            scheduler=server_cfg.server_configs.scheduler,
            num_params=int(sum(p.numel() for p in server_agent.model.parameters())),
        )
        run.check_stop()

        # 2) Clients -----------------------------------------------------
        client_agents, metric_rows = [], {}
        for i, ccfg in enumerate(client_cfgs):
            cid = str(ccfg.client_id)
            run.client(cid, state="Loading data", progress=0.0)
            run.phase(f"Initializing {cid} (loading & partitioning {settings.dataset})")
            agent = ClientAgent(client_agent_config=ccfg)
            client_agents.append(agent)
            n = agent.get_sample_size()
            counts = _label_counts(agent.train_dataset, num_classes)
            run.client(cid, state="Ready", samples=n, label_counts=counts, rounds_done=0)
            run.event("client_ready", client=cid, samples=n, label_counts=counts)
            run.check_stop()

        # 3) Same handshake as run_serial.py --------------------------------
        run.phase("Distributing configuration and initial global model")
        client_config_from_server = server_agent.get_client_configs()
        for agent in client_agents:
            agent.load_config(client_config_from_server)
            metric_rows[agent.get_id()] = _install_metric_hook(agent, run)
        init_global_model = server_agent.get_parameters(serial_run=True)
        for agent in client_agents:
            agent.load_parameters(init_global_model)
        for agent in client_agents:
            server_agent.set_sample_size(
                client_id=agent.get_id(), sample_size=agent.get_sample_size()
            )

        # Baseline: initial global model on the test set (round 0)
        run.phase("Evaluating initial global model")
        res = server_agent.server_validate()
        if res is not None:
            loss0, acc0 = res
            row = {"round": 0, "global_loss": loss0, "global_accuracy": acc0,
                   "round_time_sec": 0.0, "elapsed_sec": round(time.time() - run.t0, 2)}
            global_rows.append(row)
            run.status["global"] = {"accuracy": acc0, "loss": loss0, "round": 0}
            run.event("global_eval", **row)

        # 4) Federated training loop ---------------------------------------
        rnd = 0
        while not server_agent.training_finished():
            rnd += 1
            r_start = time.time()
            run.status["current_round"] = rnd
            run.phase(f"Round {rnd}/{settings.num_rounds}: local training")
            run.event("round_start", round=rnd)
            for agent in client_agents:
                run.client(agent.get_id(), state="Waiting", progress=0.0)
            futures = []
            for idx, agent in enumerate(client_agents):
                cid = agent.get_id()
                run.check_stop()
                run.client(cid, state="Training", progress=0.0)
                run.event("client_train_start", round=rnd, client=cid)
                t = time.time()
                n_before = len(metric_rows[cid])
                agent.train()  # real local training (APPFL trainer)
                train_time = time.time() - t
                local_model = agent.get_parameters()
                if isinstance(local_model, tuple):
                    local_model, metadata = local_model[0], local_model[1]
                else:
                    metadata = {}
                logged = [r for r in metric_rows[cid][n_before:] if r.get("Pre Val?", "N") != "Y"]
                last = logged[-1] if logged else {}
                m = {
                    "round": rnd,
                    "client": cid,
                    "train_time_sec": round(train_time, 3),
                    "train_loss": last.get("Train Loss"),
                    "train_accuracy": last.get("Train Accuracy"),
                    "local_val_loss": metadata.get("val_loss", last.get("Val Loss")),
                    "local_val_accuracy": metadata.get("val_accuracy", last.get("Val Accuracy")),
                    "local_steps": metadata.get("current_local_steps"),
                }
                # APPFL's VanillaTrainer (step mode) divides the summed step losses
                # by len(train_dataloader) instead of the number of steps taken.
                # Keep the raw value and add the exact mean loss per step.
                m["train_loss_appfl"] = m["train_loss"]
                if settings.mode == "step" and isinstance(m["train_loss"], (int, float)):
                    nb = len(agent.trainer.train_dataloader)
                    steps = int(m["local_steps"] or settings.local_steps)
                    if steps > 0:
                        m["train_loss"] = m["train_loss"] * nb / steps
                for k in ("local_val_loss", "local_val_accuracy"):
                    if isinstance(m[k], list):  # epoch mode returns per-epoch lists
                        m[k] = m[k][-1] if m[k] else None
                    if m[k] == "":
                        m[k] = None
                client_rows.append(m)
                # "Send" local model to the server (real APPFL aggregation path)
                fut = server_agent.global_update(
                    client_id=cid, local_model=local_model, blocking=False, **metadata
                )
                futures.append(fut)
                run.client(
                    cid, state="Update sent", progress=1.0, last_metrics=m,
                    rounds_done=rnd,
                )
                run.event("client_update", **m)
                run.status["phase"] = (
                    f"Round {rnd}/{settings.num_rounds}: {idx + 1}/{len(client_agents)} "
                    "client updates received"
                )
                run.write_status()

            run.phase(f"Round {rnd}/{settings.num_rounds}: server aggregation")
            new_global = None
            for agent, fut in zip(client_agents, futures):
                g = fut.result() if hasattr(fut, "result") else fut
                if isinstance(g, tuple):
                    g = g[0]
                agent.load_parameters(g)
                new_global = g
                run.client(agent.get_id(), state="Synced")
            run.event("aggregation_done", round=rnd,
                      aggregator=server_cfg.server_configs.aggregator,
                      num_updates=len(futures))

            # Evaluate the aggregated global model on the held-out test split
            if new_global is not None:
                server_agent.model.load_state_dict(new_global, strict=False)
                last_state = {k: v.detach().cpu().clone() for k, v in server_agent.model.state_dict().items()}
            res = server_agent.server_validate()
            gl, ga = (res if res is not None else (None, None))
            row = {
                "round": rnd,
                "global_loss": gl,
                "global_accuracy": ga,
                "round_time_sec": round(time.time() - r_start, 3),
                "elapsed_sec": round(time.time() - run.t0, 2),
            }
            global_rows.append(row)
            run.status["global"] = {"accuracy": ga, "loss": gl, "round": rnd}
            run.event("global_eval", **row)
            metrics_manager.write_metrics_csv(exp_id, global_rows, client_rows)

            if settings.save_checkpoint and last_state is not None:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                if ga is not None and (best_acc is None or ga > best_acc):
                    best_acc = ga
                    torch.save(last_state, ckpt_dir / "global_model_best.pt")

        if settings.save_checkpoint and last_state is not None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(last_state, ckpt_dir / "global_model_final.pt")
        run.status["status"] = "completed"
        run.status["phase"] = "Training completed"
        for agent in client_agents:
            run.client(agent.get_id(), state="Completed")
        run.event("completed", rounds=rnd)
        rc = 0
    except StopRequested:
        run.status["status"] = "stopped"
        run.status["phase"] = "Stopped by user"
        for cid in run.status["clients"]:
            run.status["clients"][cid]["state"] = "Stopped"
        if settings.save_checkpoint and last_state is not None:
            import torch

            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(last_state, ckpt_dir / "global_model_last.pt")
        run.event("stopped", round=run.status["current_round"])
        rc = 0
    except Exception as exc:  # report the real traceback to the GUI
        tb = traceback.format_exc()
        print(tb, flush=True)
        run.status["status"] = "failed"
        run.status["phase"] = "Failed"
        run.status["error"] = f"{type(exc).__name__}: {exc}"
        run.event("error", error=run.status["error"], traceback=tb)
        rc = 1
    finally:
        try:
            if server_agent is not None:
                server_agent.clean_up()
        except Exception:
            pass
        run.status["finished_at"] = _now()
        run.write_status()
        try:
            metrics_manager.write_metrics_csv(exp_id, global_rows, client_rows)
            metrics_manager.write_summary(exp_id)
        except Exception:
            traceback.print_exc()
    return rc


def main():
    ap = argparse.ArgumentParser(description="APPFL Federated Learning Studio runner")
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    run_dir = Path(args.run_dir).resolve()
    sys.exit(run(run_dir))


if __name__ == "__main__":
    main()
