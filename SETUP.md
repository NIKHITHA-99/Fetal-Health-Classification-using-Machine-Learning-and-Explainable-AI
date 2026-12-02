# Setup from scratch — Fetal Health CTG Classifier

This project is pre-trained and pre-computed: the models, evaluation results, and every
number shown in the UI are already saved in `models/` and `artifacts/`. You do **not** need
to retrain anything or download any dataset to run the app. Follow the steps below in
order.

Estimated time: 15–20 minutes on a normal internet connection.

---

## 0. What you need before starting

| Tool | Version | Check with | Get it from |
|---|---|---|---|
| Python | **3.12** (not 3.13/3.14) | `python3.12 --version` | [python.org](https://www.python.org/downloads/) |
| Node.js | 20 or newer | `node -v` | [nodejs.org](https://nodejs.org/) |
| npm | comes with Node | `npm -v` | — |
| Docker Desktop | any recent version | `docker --version` | [docker.com](https://www.docker.com/products/docker-desktop/) — **only needed for the Docker option (Path A below)** |
| Ollama | any recent version | `ollama --version` | [ollama.com](https://ollama.com/download) — **only needed for the chat-assistant feature** |

On **macOS**, XGBoost also needs the OpenMP runtime:
```bash
brew install libomp
```
(Skip this on Windows/Linux — it's a macOS-only requirement.)

If `python3.12` isn't found, install Python 3.12 specifically (not whatever `python3`
already points to — this project was built and pinned against 3.12).

---

## 1. Unzip the project

Unzip it wherever you like, then open a terminal **inside the unzipped folder**:

```bash
cd path/to/fetal-health-ctg
```

Everything below assumes you are in this folder.

---

## 2. Get the raw dataset (optional — only for retraining)

The zip does **not** include `data/raw/fetal_health.csv` (it's excluded on purpose — it's
not needed to run the app, since the train/test split is already saved in
`data/processed/`). Skip this step entirely unless you specifically want to re-run the
training pipeline in `src/`.

If you do want it: download `fetal_health.csv` from the Kaggle *"Fetal Health
Classification"* dataset and place it at `data/raw/fetal_health.csv`.

---

## 3. Choose how to run it

Two independent paths — pick **one**. Docker is simpler if it's already installed;
otherwise use the manual path.

### Path A — Docker (recommended, fewer moving parts)

```bash
docker compose up --build
```

Wait about 30–60 seconds for this line to appear in the logs:
```
fetal-health-backend  | INFO:     InferenceEngine ready (model=ensemble_softmax, ...)
```

Then open **http://localhost:5173** in your browser. That's it — skip to Step 5.

To stop it later: `Ctrl+C`, then `docker compose down`.

> If `docker compose` isn't recognized, try `docker-compose` (older Docker installs use
> the hyphenated command).

### Path B — Manual (Python + Node directly)

**3B.1 — Backend: create a virtual environment and install dependencies**

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**3B.2 — Start the backend** (keep this terminal open):

```bash
cd backend
python -m uvicorn main:app --reload --port 8000
```

Wait for:
```
INFO:     InferenceEngine ready (model=ensemble_softmax, ...)
INFO:     CounterfactualService ready (...)
INFO:     Application startup complete.
```

This takes ~5–10 seconds. Leave this terminal running.

**3B.3 — Frontend: open a second terminal**, go back to the project root, and run:

```bash
cd path/to/fetal-health-ctg/frontend
npm install
npm run dev
```

Wait for:
```
➜  Local:   http://localhost:5173/
```

**3B.4 — Open the app**: go to **http://localhost:5173** in your browser. Leave both
terminals running while you use it.

---

## 4. (Optional) Enable the chat assistant

One page — "Ask about this result" on the Predict page — uses a **local** AI model to
explain predictions in plain language. It needs Ollama running with one model pulled.
Everything else in the app works fine without this step; skip it if you don't need chat.

```bash
ollama pull llama3.1:8b
ollama serve
```

(`ollama serve` may already be running in the background after installing Ollama — if
`ollama pull` succeeds without complaint, you're set.)

If you're running the app via **Docker** (Path A), no extra config is needed — it already
knows how to reach Ollama on your host machine.

If Ollama isn't running, the chat panel shows an amber notice and the rest of the app
keeps working normally.

---

## 5. Verify it's working

With the app running (either path), open a **new terminal**, go to the project root, and
run:

```bash
# Path A (Docker):
BASE_URL='http://localhost:8000' bash scripts/verify.sh

# Path B (manual): same command, backend is already on 8000
bash scripts/verify.sh
```

You should see:
```
Result: 13/13 PASS
```

If any check fails, re-read the terminal output from Step 3 for errors before continuing.

---

## 6. Using the app

- **Predict** — pick a preset case (Normal / Suspect / Pathological) or enter custom
  values. See the live prediction, SHAP explanation, counterfactual suggestions ("what
  would change this prediction"), and — if Ollama is running — ask the chat assistant
  about the result.
- **Batch** — upload a CSV of readings for bulk prediction.
- **Explainability** — global SHAP feature importance across the whole test set.
- **Model Metrics** — how all ten model configurations compare.
- **Calibration** — how well the model's confidence matches reality, and the
  refer-to-specialist threshold.

---

## Troubleshooting

**`python3.12: command not found`**
Python 3.12 isn't installed, or isn't on your PATH under that name. Install it from
python.org, or on macOS: `brew install python@3.12`.

**`xgboost` fails to import on macOS** (`Library not loaded: libomp.dylib`)
Run `brew install libomp`, then retry.

**Port 5173 or 8000 already in use**
Something else is using that port. Find and stop it:
```bash
lsof -i :5173          # or :8000
kill <PID>
```

**Backend starts but predictions fail / 500 errors**
Make sure you started the backend from **inside** the `backend/` folder, not the project
root — it needs `../src`, `../models`, `../artifacts` at fixed relative paths.

**`npm install` fails or is very slow**
Delete `frontend/node_modules` and `frontend/package-lock.json` if present, then retry
`npm install`. Make sure Node is version 20+.

**Docker: "Cannot connect to the Docker daemon"**
Docker Desktop isn't running. Open the Docker Desktop application and wait for it to
finish starting, then retry.

**Chat assistant always shows "Ollama isn't running"**
- Confirm Ollama is actually running: `curl http://localhost:11434/api/tags`
- Confirm the model is pulled: `ollama list` should include `llama3.1:8b`
- If using Docker, this should work automatically; if using Path B, make sure
  `ollama serve` is running before asking a question.

---

## What NOT to do

- Don't run anything in `src/` (`data.py`, `train_base.py`, `ensemble.py`, etc.) unless
  you deliberately want to retrain — it overwrites the pre-trained models and every
  number the report and UI are built from.
- Don't delete or edit files in `models/` or `artifacts/` — the whole app reads from them.

---

## Project structure (for reference)

```
fetal-health-ctg/
├── backend/        FastAPI inference API (port 8000)
├── frontend/        React + Vite UI (port 5173)
├── models/          Pre-trained model files (already included)
├── artifacts/       Pre-computed metrics, plots, reports (already included)
├── data/processed/  Pre-split train/test data (already included)
├── src/             Training pipeline — do not run unless retraining
├── docs/            Full documentation: API reference, results, screenshots
├── scripts/         verify.sh (health check) and chat safety tests
└── docker-compose.yml
```

Full technical documentation — architecture diagrams, complete results tables, API
reference — is in [`README.md`](README.md) and [`docs/`](docs/).
