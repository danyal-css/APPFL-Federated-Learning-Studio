"""
Federated Learning via MPI - one server rank and N client ranks.

Launched by the GUI (or by hand) with mpiexec, e.g. on Windows / Microsoft MPI::

    mpiexec -n 4 python backend\\mpi_runner.py --run-dir outputs\\runs\\<id>
    mpiexec -n 4 python backend\\mpi_runner.py --rounds 2          (no GUI)

Rank 0 is the central FL server, ranks 1..N are independent FL clients.
Every rank is a separate operating-system process; all model exchange goes
through mpi4py on ``MPI.COMM_WORLD``:

=================  ===========================================  =====================
step               MPI operation                                direction
=================  ===========================================  =====================
rank discovery     ``comm.gather`` (rank, host, pid, samples)   clients -> server
FL configuration   ``comm.bcast``                               server  -> clients
global model       ``comm.bcast`` (serialised state_dict)       server  -> clients
client status      ``comm.send`` tag STATUS                     client  -> server
local update       ``comm.send`` tag UPDATE (state_dict+metrics) client -> server
errors             ``comm.send`` tag ERROR, then ``Abort``      client  -> server
=================  ===========================================  =====================

The learning itself is done by APPFL: every client rank builds its own
``appfl.agent.ClientAgent`` (loads *its own* MNIST partition and trains it
locally), and the server rank builds ``appfl.agent.ServerAgent`` whose
``FedAvgAggregator`` aggregates the received updates (``global_update``) and
whose ``server_validate`` evaluates the global model on the test set.

Communication time is measured with wall-clock timestamps carried inside the
messages (valid when all ranks run on the same machine, the normal Windows
setup; on a cluster the clocks must be synchronised):

* upload time   = server receive completed - client send started
* download time = client receive completed - server broadcast started
* broadcast time (server) = duration of ``comm.bcast`` at the root
"""

from __future__ import annotations

import argparse
import io
import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from mpi4py import MPI  # noqa: E402  (initialises MPI)

from backend.paths import EXAMPLES_DIR, CHECKPOINTS_DIR, RUNS_DIR, ensure_output_dirs  # noqa: E402
from backend.config_manager import ExperimentSettings, build_appfl_configs, DATASETS  # noqa: E402
from backend.appfl_runner import (  # noqa: E402
    RunState, _clean, _install_metric_hook, _label_counts,
)
from backend import metrics_manager  # noqa: E402

TAG_STATUS, TAG_UPDATE, TAG_ERROR = 11, 12, 13
SERVER = 0


def _ser(state_dict) -> bytes:
    import torch

    buf = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in state_dict.items()}, buf)
    return buf.getvalue()


def _de(blob: bytes):
    import torch

    return torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)


def _log(rank: int, msg: str):
    # one write() per line so lines of different ranks do not interleave
    sys.stdout.write(f"[MPI rank {rank}] {msg}\n")
    sys.stdout.flush()


def _identity(comm) -> dict:
    return {
        "rank": comm.Get_rank(),
        "host": socket.gethostname(),
        "processor_name": MPI.Get_processor_name(),
        "pid": os.getpid(),
    }


# ---------------------------------------------------------------------------
# server (rank 0)
# ---------------------------------------------------------------------------
def run_server(comm, run_dir: Path, settings: ExperimentSettings) -> int:
    import torch
    from omegaconf import OmegaConf
    import appfl
    from appfl.agent import ServerAgent

    size = comm.Get_size()
    n_clients = size - 1
    run = RunState(run_dir, settings)
    exp_id = run_dir.name
    ident = _identity(comm)
    run.status.update({
        "execution_mode": "mpi",
        "num_clients": n_clients,
        "mpi": {
            "world_size": size,
            "library_version": MPI.Get_library_version().strip().splitlines()[0],
            "mpi_version": "%d.%d" % MPI.Get_version(),
            "server": {**ident, "state": "Starting"},
            "clients": {},
            "comm_totals": {"bytes_uploaded": 0, "bytes_broadcast": 0,
                            "upload_time_sec": 0.0, "broadcast_time_sec": 0.0},
        },
    })
    for r in range(1, size):
        run.status["clients"][f"Client{r}"] = {"state": "Starting process", "rank": r}
    run.write_status()
    run.event("mpi_world", world_size=size, server=ident,
              library_version=run.status["mpi"]["library_version"])

    def server_state(text):
        run.status["mpi"]["server"]["state"] = text
        run.phase(text)

    global_rows, client_rows = [], []
    best_acc, last_state = None, None
    ckpt_dir = CHECKPOINTS_DIR / exp_id
    server_agent = None
    stopped = False
    try:
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // size))
        server_cfg, client_cfgs = build_appfl_configs(settings, str(run_dir))
        OmegaConf.save(server_cfg, str(run_dir / "server_config.yaml"))
        run.event("environment", appfl_version=getattr(appfl, "__version__", "?"),
                  torch_version=torch.__version__, cuda_available=torch.cuda.is_available(),
                  python=sys.version.split()[0], platform=sys.platform)

        # 1) server agent - also downloads MNIST once, before clients read it
        server_state("Rank 0: initializing APPFL ServerAgent (FedAvg) and test data")
        server_agent = ServerAgent(server_agent_config=server_cfg)
        run.event("server_ready", rank=0, aggregator=server_cfg.server_configs.aggregator,
                  num_params=int(sum(p.numel() for p in server_agent.model.parameters())))
        comm.Barrier()  # dataset is on disk -> clients may load it

        # 2) rank discovery (MPI gather)
        server_state("Rank 0: waiting for client ranks to load their local data (MPI gather)")
        hellos = comm.gather(None, root=SERVER)
        for h in hellos[1:]:
            cid = h["client_id"]
            run.status["mpi"]["clients"][cid] = {k: h[k] for k in ("rank", "host", "processor_name", "pid")}
            run.client(cid, state="Ready", rank=h["rank"], pid=h["pid"], host=h["host"],
                       samples=h["samples"], label_counts=h["label_counts"], rounds_done=0)
            run.event("client_ready", client=cid, rank=h["rank"], pid=h["pid"],
                      host=h["host"], samples=h["samples"], label_counts=h["label_counts"],
                      load_time_sec=h["load_time_sec"])
            server_agent.set_sample_size(client_id=cid, sample_size=h["samples"])
        pids = {h["pid"] for h in hellos[1:]} | {os.getpid()}
        run.event("mpi_ranks_verified", distinct_processes=len(pids), world_size=size,
                  pids=sorted(pids))

        # 3) shared client configuration (MPI bcast)
        cfg = OmegaConf.to_container(server_agent.get_client_configs(), resolve=True)
        comm.bcast(cfg, root=SERVER)

        # baseline
        server_state("Rank 0: evaluating initial global model")
        res = server_agent.server_validate()
        if res is not None:
            row = {"round": 0, "global_loss": res[0], "global_accuracy": res[1],
                   "round_time_sec": 0.0, "elapsed_sec": round(time.time() - run.t0, 2)}
            global_rows.append(row)
            run.status["global"] = {"accuracy": res[1], "loss": res[0], "round": 0}
            run.event("global_eval", **row)

        global_state = server_agent.get_parameters(serial_run=True)
        if isinstance(global_state, tuple):
            global_state = global_state[0]
        rnd = 0
        while True:
            finished = server_agent.training_finished()
            stop = run.stop_path.exists()
            cmd = "DONE" if (finished or stop) else "TRAIN"
            if cmd == "TRAIN":
                rnd += 1
                run.status["current_round"] = rnd
                run.event("round_start", round=rnd)
            # ---- broadcast global model ----------------------------------
            blob = _ser(global_state)
            server_state(f"Round {rnd}/{settings.num_rounds}: broadcasting global model "
                         f"({len(blob) / 2**20:.2f} MB) to {n_clients} ranks"
                         if cmd == "TRAIN" else "Broadcasting final global model")
            t_b = time.time()
            comm.bcast({"cmd": cmd, "round": rnd, "t_send": t_b, "model": blob}, root=SERVER)
            bcast_time = time.time() - t_b
            tot = run.status["mpi"]["comm_totals"]
            tot["bytes_broadcast"] += len(blob) * n_clients
            tot["broadcast_time_sec"] += bcast_time
            run.event("mpi_bcast", round=rnd, cmd=cmd, bytes=len(blob),
                      recipients=n_clients, bcast_time_sec=round(bcast_time, 4))
            if cmd == "DONE":
                stopped = stop and not finished
                break

            r_start = t_b
            for i in range(1, size):
                run.status["clients"][f"Client{i}"]["state"] = "Receiving model"
            server_state(f"Round {rnd}/{settings.num_rounds}: clients training locally "
                         f"(waiting for MPI updates)")
            # ---- receive updates ------------------------------------------
            received, futures, round_upload = 0, {}, []
            t_last = None
            while received < n_clients:
                st = MPI.Status()
                msg = comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=st)
                t_rx = time.time()
                src, tag = st.Get_source(), st.Get_tag()
                cid = f"Client{src}"
                if tag == TAG_ERROR:
                    raise RuntimeError(f"Client rank {src} failed: {msg.get('error')}\n{msg.get('traceback', '')}")
                if tag == TAG_STATUS:
                    run.client(cid, state=msg["state"], round_download_time_sec=msg.get("download_time_sec"))
                    if msg.get("download_time_sec") is not None:
                        run.event("mpi_model_received", round=rnd, client=cid, rank=src,
                                  download_time_sec=round(msg["download_time_sec"], 4))
                    continue
                # TAG_UPDATE
                upload = t_rx - msg["t_send"]
                nbytes = len(msg["model"])
                local_model = _de(msg["model"])
                metadata = msg.get("metadata", {}) or {}
                fut = server_agent.global_update(client_id=cid, local_model=local_model,
                                                 blocking=False, **metadata)
                futures[cid] = fut
                received += 1
                t_last = time.time()
                m = dict(msg["metrics"])
                m.update({"rank": src, "upload_time_sec": round(upload, 4),
                          "bytes_sent": nbytes, "mpi_source_verified": src == msg["rank"]})
                client_rows.append(m)
                round_upload.append(upload)
                tot["bytes_uploaded"] += nbytes
                tot["upload_time_sec"] += upload
                run.client(cid, state="Update received", progress=1.0, last_metrics=m, rounds_done=rnd)
                run.event("mpi_update_received", **m)
                run.status["phase"] = (f"Round {rnd}/{settings.num_rounds}: {received}/{n_clients} "
                                       "MPI updates received")
                run.write_status()

            # ---- FedAvg aggregation (APPFL) -------------------------------
            server_state(f"Round {rnd}/{settings.num_rounds}: FedAvg aggregation")
            new_global = None
            for cid, fut in futures.items():
                g = fut.result() if hasattr(fut, "result") else fut
                new_global = g[0] if isinstance(g, tuple) else g
            agg_time = time.time() - t_last
            run.event("aggregation_done", round=rnd, aggregator=server_cfg.server_configs.aggregator,
                      num_updates=len(futures), aggregation_time_sec=round(agg_time, 4))
            server_agent.model.load_state_dict(new_global, strict=False)
            global_state = {k: v.detach().cpu().clone() for k, v in server_agent.model.state_dict().items()}
            last_state = global_state
            server_state(f"Round {rnd}/{settings.num_rounds}: evaluating global model")
            res = server_agent.server_validate()
            gl, ga = res if res is not None else (None, None)
            row = {
                "round": rnd, "global_loss": gl, "global_accuracy": ga,
                "round_time_sec": round(time.time() - r_start, 3),
                "elapsed_sec": round(time.time() - run.t0, 2),
                "broadcast_time_sec": round(bcast_time, 4),
                "upload_time_avg_sec": round(sum(round_upload) / len(round_upload), 4),
                "upload_time_max_sec": round(max(round_upload), 4),
                "aggregation_time_sec": round(agg_time, 4),
                "bytes_uploaded": sum(r["bytes_sent"] for r in client_rows if r["round"] == rnd),
                "bytes_broadcast": len(blob) * n_clients,
            }
            # download times reported by the clients for this round's broadcast
            downs = [r.get("download_time_sec") for r in client_rows
                     if r["round"] == rnd and r.get("download_time_sec") is not None]
            row["download_time_avg_sec"] = round(sum(downs) / len(downs), 4) if downs else None
            row["comm_time_sec"] = round(row["upload_time_avg_sec"] + (row["download_time_avg_sec"] or 0.0), 4)
            global_rows.append(row)
            run.status["global"] = {"accuracy": ga, "loss": gl, "round": rnd}
            run.status["mpi"]["last_round_comm"] = row
            for i in range(1, size):
                run.status["clients"][f"Client{i}"]["state"] = "Synced"
            run.event("global_eval", **row)
            metrics_manager.write_metrics_csv(exp_id, global_rows, client_rows)
            if settings.save_checkpoint:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                if ga is not None and (best_acc is None or ga > best_acc):
                    best_acc = ga
                    torch.save(global_state, ckpt_dir / "global_model_best.pt")

        if settings.save_checkpoint and last_state is not None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(last_state, ckpt_dir / ("global_model_last.pt" if stopped else "global_model_final.pt"))
        comm.Barrier()  # all client ranks finished cleanly
        run.status["status"] = "stopped" if stopped else "completed"
        run.status["phase"] = "Stopped by user" if stopped else "MPI training completed"
        run.status["mpi"]["server"]["state"] = "Finished"
        for cid in run.status["clients"]:
            run.status["clients"][cid]["state"] = "Stopped" if stopped else "Completed"
        run.event("stopped" if stopped else "completed", rounds=rnd)
        rc = 0
    except Exception as exc:
        tb = traceback.format_exc()
        print(tb, flush=True)
        run.status.update(status="failed", phase="Failed", error=f"{type(exc).__name__}: {exc}")
        run.event("error", error=run.status["error"], traceback=tb)
        rc = 1
    finally:
        try:
            if server_agent is not None:
                server_agent.clean_up()
        except Exception:
            pass
        from datetime import datetime

        run.status["finished_at"] = datetime.now().isoformat(timespec="seconds")
        run.write_status()
        try:
            metrics_manager.write_metrics_csv(exp_id, global_rows, client_rows)
            metrics_manager.write_summary(exp_id)
        except Exception:
            traceback.print_exc()
    if rc != 0:
        comm.Abort(1)
    return rc


# ---------------------------------------------------------------------------
# client (rank >= 1)
# ---------------------------------------------------------------------------
def run_client(comm, run_dir: Path, settings: ExperimentSettings) -> int:
    import torch
    from omegaconf import OmegaConf
    from appfl.agent import ClientAgent

    rank, size = comm.Get_rank(), comm.Get_size()
    cid = f"Client{rank}"
    try:
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // size))
        _, client_cfgs = build_appfl_configs(settings, str(run_dir))
        ccfg = client_cfgs[rank - 1]  # data partition index = rank - 1
        assert str(ccfg.client_id) == cid
        comm.Barrier()  # wait until the server has the dataset on disk

        t0 = time.time()
        _log(rank, f"{cid}: loading its own MNIST partition {rank - 1}/{size - 1} (pid {os.getpid()})")
        agent = ClientAgent(client_agent_config=ccfg)
        n = agent.get_sample_size()
        hello = {**_identity(comm), "client_id": cid, "samples": n,
                 "label_counts": _label_counts(agent.train_dataset, DATASETS[settings.dataset]["num_classes"]),
                 "load_time_sec": round(time.time() - t0, 2)}
        comm.gather(hello, root=SERVER)
        _log(rank, f"{cid}: {n} local samples, registered with server rank 0")

        cfg = comm.bcast(None, root=SERVER)
        agent.load_config(OmegaConf.create(cfg))
        rows = _install_metric_hook(agent, None)

        while True:
            msg = comm.bcast(None, root=SERVER)
            t_rx = time.time()
            download = t_rx - msg["t_send"]
            agent.load_parameters(_de(msg["model"]))
            if msg["cmd"] == "DONE":
                _log(rank, f"{cid}: received final global model, finishing")
                break
            rnd = msg["round"]
            comm.send({"state": "Training", "download_time_sec": download}, dest=SERVER, tag=TAG_STATUS)
            _log(rank, f"{cid}: round {rnd} - global model received via MPI bcast "
                       f"({len(msg['model']) / 2**20:.2f} MB, {download * 1000:.1f} ms); local training")
            n_before = len(rows)
            t = time.time()
            agent.train()
            train_time = time.time() - t
            local = agent.get_parameters()
            local, metadata = (local[0], local[1]) if isinstance(local, tuple) else (local, {})
            logged = [r for r in rows[n_before:] if r.get("Pre Val?", "N") != "Y"]
            last = logged[-1] if logged else {}
            m = {
                "round": rnd, "client": cid, "train_time_sec": round(train_time, 3),
                "train_loss": last.get("Train Loss"), "train_accuracy": last.get("Train Accuracy"),
                "local_val_loss": metadata.get("val_loss", last.get("Val Loss")),
                "local_val_accuracy": metadata.get("val_accuracy", last.get("Val Accuracy")),
                "local_steps": metadata.get("current_local_steps"),
                "download_time_sec": round(download, 4),
            }
            m["train_loss_appfl"] = m["train_loss"]
            if settings.mode == "step" and isinstance(m["train_loss"], (int, float)):
                steps = int(m["local_steps"] or settings.local_steps)
                if steps > 0:
                    m["train_loss"] = m["train_loss"] * len(agent.trainer.train_dataloader) / steps
            for k in ("local_val_loss", "local_val_accuracy"):
                if isinstance(m[k], list):
                    m[k] = m[k][-1] if m[k] else None
            comm.send({"state": "Uploading update"}, dest=SERVER, tag=TAG_STATUS)
            payload = {"rank": rank, "client": cid, "round": rnd, "metrics": _clean(m),
                       "metadata": _clean(metadata), "model": _ser(local), "t_send": time.time()}
            comm.send(payload, dest=SERVER, tag=TAG_UPDATE)
            _log(rank, f"{cid}: round {rnd} - local update sent to rank 0 via MPI send "
                       f"({len(payload['model']) / 2**20:.2f} MB); train {train_time:.2f}s, "
                       f"local val acc {m['local_val_accuracy']}")
        comm.Barrier()
        return 0
    except Exception as exc:
        tb = traceback.format_exc()
        print(tb, flush=True)
        try:
            comm.send({"error": f"{type(exc).__name__}: {exc}", "traceback": tb}, dest=SERVER, tag=TAG_ERROR)
            time.sleep(3)
        finally:
            comm.Abort(1)
        return 1


def _prepare_run_dir(args) -> Path:
    """Create a run folder for command-line use (no GUI)."""
    from backend.config_manager import default_settings
    from datetime import datetime

    s = default_settings(args.dataset, args.algorithm)
    s.execution_mode = "mpi"
    s.num_clients = MPI.COMM_WORLD.Get_size() - 1
    s.num_rounds = args.rounds
    s.local_steps = args.local_steps
    s.partition_strategy = args.partition
    s.experiment_name = "mpi command line"
    exp_id = datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{s.dataset}_{s.algorithm.lower()}_{s.num_clients}c_mpi"
    run_dir = RUNS_DIR / exp_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "settings.json").write_text(json.dumps(s.to_dict(), indent=2), encoding="utf-8")
    return run_dir


def main():
    ap = argparse.ArgumentParser(description="APPFL Studio - Federated Learning via MPI")
    ap.add_argument("--run-dir", help="experiment folder prepared by the GUI")
    ap.add_argument("--rounds", type=int, default=2, help="(no --run-dir) communication rounds")
    ap.add_argument("--local-steps", type=int, default=100)
    ap.add_argument("--dataset", default="mnist")
    ap.add_argument("--algorithm", default="FedAvg")
    ap.add_argument("--partition", default="class_noniid")
    args = ap.parse_args()

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    if size < 2:
        print("Federated Learning via MPI needs at least 2 processes: mpiexec -n 4 ...", flush=True)
        sys.exit(2)
    ensure_output_dirs()
    run_dir = None
    if rank == SERVER:
        run_dir = Path(args.run_dir).resolve() if args.run_dir else _prepare_run_dir(args)
    run_dir = Path(comm.bcast(str(run_dir) if run_dir else None, root=SERVER))
    settings = ExperimentSettings.from_dict(json.loads((run_dir / "settings.json").read_text(encoding="utf-8")))
    if settings.num_clients != size - 1:
        if rank == SERVER:
            print(f"settings.num_clients={settings.num_clients} but world size={size}; "
                  f"using {size - 1} clients", flush=True)
        settings.num_clients = size - 1
    os.chdir(EXAMPLES_DIR)  # APPFL example paths are relative to examples/
    _log(rank, f"started pid={os.getpid()} host={socket.gethostname()} world={size} "
               f"role={'SERVER' if rank == SERVER else 'CLIENT'}")
    rc = run_server(comm, run_dir, settings) if rank == SERVER else run_client(comm, run_dir, settings)
    if rank == SERVER:
        _log(rank, f"finished rc={rc}; results in {run_dir}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
