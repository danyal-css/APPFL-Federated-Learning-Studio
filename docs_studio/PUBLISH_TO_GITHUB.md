# Publishing to GitHub as `danyal-css/APPFL-Federated-Learning-Studio`

Nothing has been pushed or published. To publish the project under your account:

1. Sign in to GitHub as **danyal-css** and create an **empty** repository named
   `APPFL-Federated-Learning-Studio` (no README / license / .gitignore — they are already in the project).
2. In CMD, inside the extracted project folder:

```bat
cd /d C:\Users\Hp\Downloads\APPFL-Federated-Learning-Studio
git init
git add .
git commit -m "APPFL Federated Learning Studio: Streamlit GUI on top of APPFL 1.12.0"
git branch -M main
git remote add origin https://github.com/danyal-css/APPFL-Federated-Learning-Studio.git
git push -u origin main
```

`.gitignore` already excludes `appfl_env/`, downloaded datasets and the runtime `outputs/` folders.

Suggested repository description:
> Professional Streamlit GUI for real federated learning experiments with APPFL (FedAvg, FedAdam, FedProx) — live charts, client monitoring, CSV/PDF exports.

Suggested topics: `federated-learning`, `appfl`, `pytorch`, `streamlit`, `fedavg`, `fedprox`, `fedadam`, `machine-learning`.

Keep `LICENSE` (MIT, Argonne National Laboratory) and `CITATION.cff` unchanged: APPFL is credited to its
original authors; your repository adds the GUI application on top of it.
