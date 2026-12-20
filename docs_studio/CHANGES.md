# Changes made for APPFL Federated Learning Studio

## New files
- `app.py` — Streamlit entry point
- `run_app.bat` — Windows launcher
- `requirements-gui.txt` — GUI dependencies
- `README_GUI.md` — user guide
- `.streamlit/config.toml` — theme and port
- `gui/` — `__init__.py`, `components.py`, `charts.py`, `state.py`, `dashboard.py`, `dataset_page.py`,
  `clients_page.py`, `configuration_page.py`, `training_page.py`, `visualization_page.py`, `results_page.py`
- `backend/` — `__init__.py`, `paths.py`, `config_manager.py`, `appfl_runner.py`, `training_manager.py`,
  `metrics_manager.py`, `dataset_manager.py`, `studio_val_data.py`
- `tests_studio/test_studio.py` — 42 fast tests + 1 end-to-end training test
- `outputs/` — empty runtime folders (`runs`, `logs`, `metrics`, `checkpoints`, `reports`)
- `docs_studio/` — screenshots, evidence of the verified runs, this file, GitHub publishing guide

## Phase 2 – Federated Learning via MPI
New files:
- `backend/mpi_runner.py` – MPI program: rank 0 = FL server (APPFL ServerAgent, FedAvg, global evaluation),
  ranks 1..N = FL clients (APPFL ClientAgent, own MNIST partition); mpi4py `gather`/`bcast`/`send`/`recv`
- `backend/mpi_utils.py` – locates mpiexec (MS-MPI `MSMPI_BIN`, PATH, default folder, `APPFL_MPIEXEC`), probes mpi4py
- `gui/mpi_panel.py` – MPI server card, rank table, communication KPIs and charts
- `run_mpi_experiment.bat` – command-line MPI experiment / MPI hello check on Windows
- `docs_studio/evidence/mpi/` – logs, CSVs, status/events and PDF reports of the verified MPI runs
- `docs_studio/screenshots/08_…13_*.png` – MPI mode screenshots

Changed Studio files: `backend/config_manager.py` (execution_mode setting, per-client APPFL log file),
`backend/training_manager.py` (mpiexec launch, force-stop of all rank PIDs), `backend/metrics_manager.py`
(communication columns, MPI summary and PDF section), `backend/paths.py`, `gui/configuration_page.py`
(execution mode selector), `gui/training_page.py`, `gui/clients_page.py`, `gui/visualization_page.py`,
`gui/results_page.py`, `gui/dashboard.py`, `run_app.bat` (MPI check), `tests_studio/test_studio.py`
(+3 MPI tests), `README_GUI.md` (section 8), `README.md`.
The serial mode (`backend/appfl_runner.py`) is unchanged in behaviour.

## Modified original files
- `README.md` — Studio title/description added at the top; the original APPFL content, citations and badges are unchanged below it
- `setup.py` — one extra `project_urls` entry pointing to the Studio repository (package name, version, authors and dependencies unchanged)
- `.gitignore` — added entries for `appfl_env/`, datasets and runtime outputs

## Unchanged
- `src/appfl/` (the APPFL framework), `examples/`, `docs/`, `simulation/`, `tests/`, `LICENSE`, `CITATION.cff`, `pyproject.toml`
