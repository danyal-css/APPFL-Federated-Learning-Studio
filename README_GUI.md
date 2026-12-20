# APPFL Federated Learning Studio — User Guide

**APPFL Federated Learning Studio** is a web-based (Streamlit) application for running and analysing
federated learning experiments with the real [APPFL](https://github.com/APPFL/APPFL) framework.

- Repository: <https://github.com/danyal-css/APPFL-Federated-Learning-Studio> (owner: **danyal-css**)
- Framework: APPFL 1.12.0 — Argonne National Laboratory, MIT License (see `LICENSE`, `CITATION.cff`)
- Local URL: <http://localhost:8501>
- PDC project: **Federated Learning via MPI** — see [section 8 (MPI Distributed Training)](#8-federated-learning-via-mpi-mpi-distributed-training)

---

## 1. Overview

The Studio is a graphical front-end for APPFL. It does **not** re-implement federated learning: every
experiment is executed by APPFL's own `ServerAgent` and `ClientAgent` classes, the repository's dataset
loaders, models, loss/metric files and aggregators — the same building blocks as
`examples/serial/run_serial.py`. Every number in the interface (accuracy, loss, sample counts, timings)
is measured during a real run and read from disk; anything not measured is shown as **N/A / unavailable**.

## 2. Features

| Module | What you can do |
|---|---|
| **Dashboard** | Total/active clients, dataset, algorithm, training status, round x/y, global accuracy & loss, live server–client architecture diagram, latest experiment card |
| **Datasets** | MNIST and CIFAR-10: classes, input dimensions, train/test sample counts, description, download status, one-click download, class distribution, sample images |
| **Clients** | 2 / 3 / 5 clients, partition strategy (IID, class non-IID, Dirichlet non-IID), per-client cards (ID, status, progress, local samples, local metrics), real per-client class distribution, partition preview using APPFL's partition functions |
| **Execution mode** | **APPFL Serial Simulation** (one process) or **MPI Distributed Training** (1 MPI server rank + N client ranks, real mpi4py communication) |
| **Configuration** | FedAvg, FedAdam, FedProx (+ FedAvgM, FedYogi, FedAdagrad); rounds, local steps or epochs, batch size, learning rate, optimizer, client weighting, server LR / momentum / FedProx μ, seed, device; preview of the generated APPFL YAML |
| **Training Control Center** | Start / Stop / Force-stop, status, current round, progress bar, client status cards, live charts, live log, duration |
| **Live Visualization** | Global accuracy & loss vs rounds, client-wise comparison (local accuracy/loss/train loss, final bar chart), training progress donut, client training timeline, communication round history |
| **Results & Reports** | Experiment ID, dataset, algorithm, clients, rounds, final/best accuracy, final loss, duration, status; download CSV metrics, PDF report, model checkpoints, logs; experiment history and comparison |

## 3. Architecture

```
APPFL-Federated-Learning-Studio/
├── app.py                    # Streamlit entry point (navigation, sidebar, theme)
├── run_app.bat               # Windows launcher (GUI)
├── run_mpi_experiment.bat    # Windows: MPI experiment from the command line (no GUI)
├── requirements-gui.txt      # GUI dependencies (installed into appfl_env)
├── README_GUI.md             # this guide
├── .streamlit/config.toml    # theme + port 8501
├── gui/                      # one file per GUI module
│   ├── components.py         #   design system: CSS, cards, badges, chart theme
│   ├── charts.py             #   Plotly figures (only from recorded metrics)
│   ├── state.py              #   session state / experiment selection
│   ├── dashboard.py          #   Module 1
│   ├── dataset_page.py       #   Module 2
│   ├── clients_page.py       #   Module 3
│   ├── configuration_page.py #   Module 4
│   ├── mpi_panel.py          #   MPI server/rank/communication views
│   ├── training_page.py      #   Module 5
│   ├── visualization_page.py #   Module 6
│   └── results_page.py       #   Module 7
├── backend/
│   ├── appfl_runner.py       # serial mode: runs ONE experiment in a separate process (real APPFL)
│   ├── mpi_runner.py         # MPI mode: rank 0 = FL server, ranks 1..N = FL clients (mpi4py)
│   ├── mpi_utils.py          # finds mpiexec (MS-MPI / MPICH / Open MPI), probes mpi4py
│   ├── training_manager.py   # start / monitor / stop the runner subprocess
│   ├── config_manager.py     # builds APPFL configs from the original YAML files
│   ├── metrics_manager.py    # CSV metrics, history, PDF reports, logs
│   ├── dataset_manager.py    # dataset facts, download, partition preview
│   ├── studio_val_data.py    # test split for ServerAgent.server_validate()
│   └── paths.py              # Windows/Linux-safe paths
├── outputs/                  # created at runtime
│   ├── runs/<id>/            #   settings.json, status.json, events.jsonl, generated APPFL YAML, APPFL logs
│   ├── logs/<id>.log         #   full training log
│   ├── metrics/<id>_*.csv    #   global and client metrics
│   ├── checkpoints/<id>/     #   global_model_best.pt / _final.pt (/_last.pt if stopped)
│   └── reports/<id>_report.pdf
├── tests_studio/             # tests for the Studio
└── examples/ docs/ simulation/ src/ tests/   # original APPFL repository (unchanged)
```

### How a training run works

```
 Streamlit UI  ──Start──▶ training_manager ──spawns──▶  python backend/appfl_runner.py   (cwd = examples/)
      ▲                                                      │
      │ reads every 2 s                                      ├─ ServerAgent(server_config)          ← original YAML + your settings
      │                                                      ├─ ClientAgent × N (data loaded & partitioned by APPFL)
 outputs/runs/<id>/status.json  ◀── writes ──────────────────├─ get_client_configs / load_config / get_parameters(serial_run=True)
 outputs/runs/<id>/events.jsonl                              ├─ for each round:  client.train() → get_parameters()
 outputs/metrics/*.csv                                       │                   → server.global_update()  (aggregation)
 outputs/logs/<id>.log                                       │                   → clients load the new global model
                                                             │                   → server.server_validate() on the test set
      Stop ──▶ writes outputs/runs/<id>/STOP ───────────────▶└─ checked before every client step → clean stop
```

* Training runs in a **separate process**, so the GUI never freezes and you can refresh or close the
  browser tab — training continues and the UI reconnects to it.
* **Global accuracy / loss** = the aggregated global model evaluated on the dataset's test split with
  APPFL's `ServerAgent.server_validate()` (configured through the documented `val_data_configs` option).
  Round 0 is the initial (untrained) model.
* **Client local validation** = each client's local model (after local training, before aggregation)
  evaluated by APPFL's trainer (`do_validation`). With non-IID data these values are lower than the
  global accuracy — that is expected.
* **Train loss** = mean mini-batch loss over the local steps of the round. (In step mode APPFL's
  `VanillaTrainer` logs the summed loss divided by the number of batches in an epoch; that raw value is kept
  in the CSV column `train_loss_appfl`.)

## 4. Technology stack

Python · APPFL 1.12.0 · PyTorch (CPU) · torchvision · Streamlit · Plotly · Pandas · OmegaConf (APPFL YAML)
· ReportLab (PDF) · Matplotlib (PDF charts) · psutil (process control)

## 5. Installation (Windows 10/11)

You already have a working environment at `C:\Users\Hp\Downloads\APPFL-main\appfl_env` with APPFL 1.12.0,
PyTorch CPU and mpi4py/MS-MPI. **Do not create a new environment** — only add the GUI packages.

1. Extract `APPFL_GUI_Federated_Learning.zip`. Either
   * extract it **over** `C:\Users\Hp\Downloads\APPFL-main` (your `appfl_env` folder stays where it is), or
   * extract it anywhere else — `run_app.bat` will still find `C:\Users\Hp\Downloads\APPFL-main\appfl_env`.
2. Open **Command Prompt** (CMD) and run:

```bat
cd /d C:\Users\Hp\Downloads\APPFL-main
appfl_env\Scripts\activate
pip install -r requirements-gui.txt
```

3. Check torchvision (needed by the MNIST/CIFAR-10 loaders, already used by `run_serial.py`):

```bat
python -c "import torchvision; print(torchvision.__version__)"
```

If that fails, install the **CPU** build matching your PyTorch so pip does not replace PyTorch:

```bat
pip install torchvision --index-url https://download.pytorch.org/whl/cpu
```

4. (Optional) Verify everything:

```bat
python -c "import appfl, torch, streamlit, plotly; print('APPFL OK', torch.__version__)"
python -m pytest tests_studio -q
```

> Your APPFL installation is used as-is. If APPFL was installed in editable mode from this folder
> (`pip install -e .`), the `src/` folder in the ZIP is the same APPFL 1.12.0 source.

## 6. Starting the application

**Option A — double-click** `run_app.bat`. It goes to the project folder, activates `appfl_env`
(project folder first, then `C:\Users\Hp\Downloads\APPFL-main\appfl_env`, or the folder in the `APPFL_VENV`
variable), checks Streamlit/APPFL/PyTorch, prints the URL and launches the app.

**Option B — manual (CMD):**

```bat
cd /d C:\Users\Hp\Downloads\APPFL-main
appfl_env\Scripts\activate
streamlit run app.py
```

Then open <http://localhost:8501>. Keep the CMD window open; press `Ctrl+C` in it to stop the server.

## 7. Using the Studio

1. **Datasets** — select MNIST (or CIFAR-10) and press *Download* (or let the first training run download
   it). Files are stored in `examples\datasets\RawData`, exactly where the APPFL loaders expect them.
   MNIST is ~55 MB, CIFAR-10 ~170 MB.
2. **Clients** — choose 2, 3 or 5 clients and the partition strategy. *Compute partition preview* shows
   the exact split APPFL will produce.
3. **Configuration** — pick the algorithm (only algorithms whose APPFL classes exist in your installation
   are enabled), adjust rounds, local steps/epochs, batch size, learning rate etc. and press
   *Save configuration*. *Reset to YAML defaults* reloads the values of the original YAML files.
   The right-hand panel shows the exact APPFL server and client configuration that will be used.
4. **Training Control Center** — press **Start Training**. Status, round, progress, client cards, charts and
   log refresh automatically. **Stop Training** stops after the current client step and keeps all results;
   **Force stop** terminates the process immediately.
5. **Live Visualization** — interactive charts for any experiment (live while running).
6. **Results & Reports** — download CSV metrics, generate/download the PDF report, model checkpoints
   (`.pt` state dicts + the generated YAML) and the training log; compare experiments in the history.

### Algorithms

| GUI name | APPFL implementation | Base YAML |
|---|---|---|
| FedAvg | `FedAvgAggregator` + `VanillaTrainer` | `configs/<dataset>/server_fedavg.yaml` |
| FedAdam | `FedAdamAggregator` + `VanillaTrainer` | `configs/<dataset>/server_fedadam.yaml` |
| FedProx | `FedAvgAggregator` + `FedProxTrainer` (μ) | `configs/mnist/server_fedprox.yaml` (CIFAR-10: fedavg YAML + FedProxTrainer) |
| FedAvgM / FedYogi / FedAdagrad | `FedAvgMAggregator` / `FedYogiAggregator` / `FedAdagradAggregator` | `server_fedavgm/fedyogi/fedadagrad.yaml` |

Client data settings come from `configs/<dataset>/client_1.yaml`.

### Load a checkpoint in Python

```python
import torch, sys
sys.path.insert(0, "examples/resources/model")
from cnn import CNN
model = CNN(num_channel=1, num_classes=10, num_pixel=28)
model.load_state_dict(torch.load(r"outputs\checkpoints\<experiment_id>\global_model_final.pt"))
```

## 8. Federated Learning via MPI (MPI Distributed Training)

### 8.1 What it does

Select **Configuration → Execution mode → MPI Distributed Training** (default: 3 clients). Pressing
*Start Training* then runs

```
mpiexec -n 4 <appfl_env>\Scripts\python.exe backend\mpi_runner.py --run-dir outputs\runs\<id>
```

which starts **4 independent operating-system processes** that communicate only through MPI:

| MPI rank | Role | What it does |
|---|---|---|
| 0 | **Central FL server** | APPFL `ServerAgent` (FedAvg aggregation via `FedAvgAggregator`), evaluates the global model on the MNIST test set, writes status/metrics for the GUI |
| 1 | **Client 1** | APPFL `ClientAgent`: loads **its own** MNIST partition (index 0) and trains locally |
| 2 | **Client 2** | same, partition 1 |
| 3 | **Client 3** | same, partition 2 |

### 8.2 MPI communication protocol (mpi4py, `MPI.COMM_WORLD`)

```
 rank 0 (server)                                  ranks 1..3 (clients)
 ───────────────                                  ────────────────────
 ServerAgent()  (downloads MNIST once)
 comm.Barrier()  ───────────────────────────────▶ comm.Barrier()      (data on disk)
                                                  ClientAgent()       (load own partition)
 comm.gather()   ◀─────────────────────────────── rank, host, pid, #samples, label counts
 comm.bcast(client configuration) ──────────────▶ agent.load_config()
 ┌ for each communication round ───────────────────────────────────────────────────┐
 │ comm.bcast({cmd: TRAIN, global model}) ──────▶ load global model                 │
 │ comm.recv(ANY_SOURCE, tag STATUS) ◀────────── comm.send(status, tag STATUS)      │
 │                                               agent.train()  (local training)    │
 │ comm.recv(ANY_SOURCE, tag UPDATE) ◀────────── comm.send(local model + metrics)   │
 │ ServerAgent.global_update() x N  → FedAvg                                        │
 │ ServerAgent.server_validate()    → global accuracy / loss                        │
 └──────────────────────────────────────────────────────────────────────────────────┘
 comm.bcast({cmd: DONE, final model}) ──────────▶ exit loop
 comm.Barrier() ─────────────────────────────────▶ comm.Barrier()
```

* Models are serialised `state_dict`s (2.22 MB for the MNIST CNN) sent as MPI messages.
* The server checks `MPI.Status.Get_source()` of every update against the rank written in the message
  (`mpi_source_verified` column), and records the PIDs of all ranks (`mpi_ranks_verified` event) to prove
  they are separate processes.
* A failing client sends an ERROR message to rank 0 and calls `MPI.Abort`, so no process hangs.
* **Stop Training** works between rounds: rank 0 broadcasts `DONE` instead of the next round, all ranks
  exit cleanly and the latest global model is saved. **Force stop** terminates `mpiexec` and every rank PID.

### 8.3 Recorded metrics

| Metric | Where | How it is measured |
|---|---|---|
| Global accuracy / loss | per round | `ServerAgent.server_validate()` on 10,000 test images at rank 0 |
| Broadcast time | per round | duration of `comm.bcast` at the root (rank 0) |
| Download time | per client & round | client receive completed − server broadcast started |
| Upload time | per client & round | server receive completed − client send started (includes waiting while rank 0 is busy with the previous update) |
| Aggregation time | per round | last update received → FedAvg global model ready |
| Bytes exchanged | per round | size of every broadcast and update message |
| Client training metrics | per client & round | local training time, train loss/accuracy, local validation loss/accuracy (APPFL trainer) |

Upload/download times use wall-clock timestamps carried inside the messages; they are exact when all ranks
run on one computer (the normal Windows setup). On a multi-machine cluster the clocks must be synchronised.

Columns appear in `outputs\metrics\<id>_global_metrics.csv` and `<id>_client_metrics.csv`; the PDF report
gets an "MPI execution" section (ranks, PIDs, per-round communication table).

### 8.4 GUI in MPI mode

* **Configuration:** execution mode selector plus an *MPI runtime* card (mpi4py version, MPI library,
  mpiexec path). *Start Training* is disabled with an explanation when MPI is not available.
* **Training Control Center:** MPI server card (rank 0, PID, host, world size, current activity), a rank table
  (rank, role, PID, host, state), communication KPIs (broadcast, download, upload, aggregation, MB
  exchanged), client cards with MPI rank, download/upload time and update size, communication charts and
  the live log including the `[MPI rank N]` lines of every process.
* **Live Visualization:** section *5 · MPI communication*.
* **Results & Reports:** execution mode, total communication time, data exchanged, verified updates,
  rank table, communication charts and the PDF report.
* **Dashboard:** the architecture diagram labels the server and clients with their MPI ranks.

### 8.5 Windows commands (Microsoft MPI 10.1 + mpi4py)

Check MPI (once):

```bat
cd /d C:\Users\Hp\Downloads\APPFL-main
appfl_env\Scripts\activate
python -c "from mpi4py import MPI; print(MPI.Get_library_version())"
mpiexec -n 4 python -m mpi4py.bench helloworld
```

You should see `Hello, World! I am process 0 of 4` … `process 3 of 4`.

**With the GUI:** `run_app.bat` → Configuration → *MPI Distributed Training* → Save → Training Control
Center → *Start Training*.

**Without the GUI** (results still appear in the GUI's Results page):

```bat
run_mpi_experiment.bat
run_mpi_experiment.bat 3 5 100
run_mpi_experiment.bat check
```

(arguments: clients, rounds, local steps). Or directly:

```bat
mpiexec -n 4 python backend\mpi_runner.py --rounds 2 --local-steps 100
```

If `mpiexec` is not on PATH, use the full path:
`"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe" -n 4 python backend\mpi_runner.py --rounds 2`,
or set `APPFL_MPIEXEC` to that path (the GUI also checks `MSMPI_BIN` and the default MS-MPI folder).

### 8.6 MPI test results (cloud machine, CPU only, MPICH 5.0.2 + mpi4py 4.1.2)

Microsoft MPI only runs on Windows, so the cloud tests used **MPICH** through the same mpi4py code.
The Studio code has no MS-MPI-specific parts apart from locating `mpiexec.exe`.

| Run | Processes | Rounds | Local steps | Final global acc. | Final loss | Total comm. time | Duration |
|---|---|---|---|---|---|---|---|
| Required test: 1 server + 3 clients, FedAvg (backend) | 4 (PIDs 495-498) | 2 | 100 | **75.69 %** | 0.8755 | 0.97 s | 44 s |
| Started from the GUI (MPI mode) | 4 (PIDs 751-754) | 3 | 100 | **79.11 %** | 0.7329 | 1.95 s | 59 s |
| `mpiexec -n 4 python backend/mpi_runner.py` (command line) | 4 | 2 | 30 | 67.41 % | 1.3547 | 0.67 s | 37 s |
| Graceful stop from rank 0 after round 2 of 6 | 4 | 2 of 6 | 50 | (stopped) | — | — | — |
| pytest `test_real_mpi_training_1_server_3_clients` | 4 | 2 | 20 | passed | — | — | — |

Details of the required test (`20261219-223537_mnist_fedavg_3c_mpi`, files in `docs_studio/evidence/`):
initial accuracy 15.93 % → 58.43 % (round 1) → 75.69 % (round 2); client partitions 24,955 / 18,182 /
16,863 samples (class non-IID); every round 3 updates of 2.22 MB received with verified source ranks
1, 2, 3; broadcast 2–4 ms at rank 0, client download 2–5 ms, upload 1–476 ms, FedAvg aggregation ~3 ms;
local training 5–6 s per client per round.

### 8.7 Tested vs. not tested

| Item | Status |
|---|---|
| mpi4py point-to-point (`send`/`recv`) and collectives (`bcast`, `gather`, `Barrier`) between 4 separate processes | **Tested** (MPICH, Linux) |
| 1 server + 3 clients, MNIST, FedAvg, ≥ 2 rounds, global evaluation, metrics, CSV, PDF, checkpoints | **Tested** |
| GUI: mode selector, start, live MPI monitoring, results page, PDF | **Tested** (headless browser) |
| Graceful stop in MPI mode | **Tested** |
| Microsoft MPI 10.1.12498.52 on Windows 10/11 | **Not tested here** – same mpi4py API; run `run_mpi_experiment.bat check` and `run_mpi_experiment.bat` on your PC |
| `run_app.bat` / `run_mpi_experiment.bat` | Written for Windows CMD, **not executed here** |
| Force stop with MS-MPI (`smpd` process tree) | Implemented (kills mpiexec and every recorded rank PID), **not tested on Windows** |
| Multi-computer MPI cluster | Not tested (needs `mpiexec -hosts …` and a shared project folder; timing needs synchronised clocks) |

## 9. Verified results – serial mode (cloud test machine, CPU only)

All runs below were executed through the Studio backend with real APPFL training on MNIST (CNN, Adam,
lr 0.001, batch 64). Global accuracy/loss = aggregated model on the 10,000-image test set.

| Experiment | Clients | Partition | Rounds | Local work | Final global acc. | Final global loss | Duration |
|---|---|---|---|---|---|---|---|
| FedAvg (started from the GUI button) | 2 | class non-IID | 10 | 100 steps | **96.70 %** (best 96.89 %) | 0.1012 | 116 s |
| FedAvg (backend smoke test) | 2 | class non-IID | 3 | 50 steps | 83.55 % | 0.4645 | 43 s |
| FedProx μ=0.01 (stopped from the GUI after round 2) | 3 | Dirichlet | 2 of 6 | 60 steps | 70.95 % | 0.7694 | 46 s |
| FedAdam (server lr 0.1) | 5 | class non-IID | 3 | 50 steps | 57.49 % | 8.7481 | 73 s |
| FedAvg, epoch mode | 2 | IID | 2 | 1 epoch | 98.88 % | 0.0345 | 49 s |
| FedProx μ=0.01 | 5 | Dirichlet | 2 | 40 steps | 69.95 % | 1.0613 | 49 s |
| FedAvgM | 3 | class non-IID | 2 | 40 steps | 66.60 % | 5.1024 | 39 s |
| FedYogi | 2 | class non-IID | 2 | 40 steps | 50.39 % | 1.4359 | 36 s |
| FedAdagrad | 2 | class non-IID | 2 | 40 steps | 52.77 % | 2.1734 | 35 s |
| FedAvg, SGD lr 0.05, sample-size weighting | 3 | class non-IID | 2 | 40 steps | 65.02 % | 1.0253 | 39 s |

Short runs (2–3 rounds) are functional tests of each configuration, not tuned benchmarks.

Initial (untrained) model accuracy was 15.93 % in every run (same seed). For reference, the original
`examples/serial/run_serial.py` (2 clients, 10 rounds) reached 96.75 % on the same machine.
FedAdam with the YAML default server learning rate (0.1) is unstable on strongly non-IID data within
3 rounds (high loss); lowering the server learning rate on the Configuration page helps.

## 10. Troubleshooting

| Problem | Solution |
|---|---|
| `run_app.bat` says the virtual environment was not found | `set APPFL_VENV=C:\path\to\appfl_env` then run `run_app.bat` again, or start manually (section 6). |
| `Streamlit is not installed` | `appfl_env\Scripts\activate` then `pip install -r requirements-gui.txt`. |
| Port 8501 already in use | `streamlit run app.py --server.port 8502` and open <http://localhost:8502>. |
| Training status *Failed* | Open the log on the Training page or *Results → Training log*; the full Python traceback is there. |
| Dataset download fails | Check internet/proxy; or copy the MNIST `raw` folder to `examples\datasets\RawData\MNIST\raw` (CIFAR-10: `examples\datasets\RawData\cifar-10-batches-py`). |
| `UnicodeEncodeError` in logs | Already handled: the runner is started with UTF-8 output (`PYTHONIOENCODING=utf-8`). |
| Training is slow | Use MNIST + CNN, fewer local steps, fewer rounds. CIFAR-10 + ResNet18 is very slow on CPU. |
| Stop does not react | The graceful stop waits for the current client step; use *Force stop* if needed. |
| MPI mode: "MPI is not available" | Install Microsoft MPI (msmpisetup.exe), reopen CMD, check `mpiexec -n 4 python -m mpi4py.bench helloworld`. Set `APPFL_MPIEXEC` if mpiexec.exe is elsewhere. |
| MPI mode: run fails at start-up | The log (Training page / Results → Training log) contains the traceback of the failing rank, prefixed `[MPI rank N]`. |
| MPI mode: Windows firewall asks about `smpd.exe` / `python.exe` | Allow on private networks (MS-MPI uses local sockets even on one PC). |
| Windows Defender / firewall prompt | Allow Python on private networks (Streamlit serves on localhost only). |

## 11. Known limitations

* Two execution modes: serial simulation and MPI distributed training. gRPC and Ray deployments of APPFL
  remain available through the original scripts in `examples/grpc` and `examples/ray` (not driven by the GUI).
  MS-MPI/mpi4py are only needed for MPI mode.
* MPI mode runs all ranks on the local computer; with 3 clients + server on a 4-core CPU each process uses
  one PyTorch thread. The rank 0 server receives updates one at a time, so the measured upload time of a
  later client includes the time rank 0 spends handling the previous update.
* Only synchronous algorithms are offered (the serial runner cannot simulate asynchronous ones).
* *Training progress* of a client is reported per round (waiting → training → update sent → synced);
  APPFL does not expose per-batch progress.
* One experiment at a time.
* CIFAR-10 could not be downloaded in the cloud test environment (download host blocked by its network
  policy), so CIFAR-10 training was not executed there; its configuration is covered by automated tests.
* Cloud tests ran on Linux with PyTorch 2.16.0 (CPU execution). The Windows launcher and Windows process
  handling were written for Windows 10/11 but could only be executed on your machine.

## 12. Credits & license

* **APPFL** — Argonne National Laboratory and contributors, MIT License. Please cite APPFL as listed in
  `README.md` and `CITATION.cff` when you use this software in research.
* **APPFL Federated Learning Studio** (GUI, backend integration, documentation) —
  [danyal-css](https://github.com/danyal-css), distributed under the same MIT License.
