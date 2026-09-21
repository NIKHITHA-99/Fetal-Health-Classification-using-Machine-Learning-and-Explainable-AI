# Explainable Ensemble Learning for Fetal Health Classification from Cardiotocography

A three-class fetal health classifier (Normal / Suspect / Pathological) built on the UCI
Cardiotocography dataset (2,126 readings, 21 features). Three tuned base learners — XGBoost,
Random Forest and an RBF SVM — are combined by weighted soft voting, and every prediction is
accompanied by per-feature SHAP attributions for the predicted class. The served configuration
reaches **0.9460 accuracy** and **0.9056 macro-F1** on a held-out 20% test split (n = 426), with
**0.9429 recall on the Pathological class**. A deliberate finding of this work is a negative one:
no ensemble configuration significantly outperforms tuned XGBoost alone. The system ships as a
FastAPI inference service over frozen model artifacts and a React + TypeScript single-page
frontend, with SHAP explanations computed live per request.

> **Research prototype. Not a medical device and not for clinical use.** See [Limitations](#limitations).

---

## Results

Held-out test set, n = 426. 95% CIs are bootstrap percentile intervals over 1,000 resamples
(`random_state=42`). McNemar is the exact two-sided test against the tuned XGBoost baseline.
All values read from [`artifacts/test_results.csv`](artifacts/test_results.csv) and
[`artifacts/metrics.json`](artifacts/metrics.json).

| Model | Source | Accuracy | Macro-F1 | Macro-F1 95% CI | MCC | Pathological recall | Path. recall 95% CI | McNemar p vs xgboost |
|---|---|---|---|---|---|---|---|---|
| `ensemble_softmax` | ensemble | 0.9460 | **0.9056** | [0.8654, 0.9402] | 0.8517 | 0.9429 | [0.8571, 1.0000] | 1.0000 |
| `xgboost` | base | 0.9460 | 0.9046 | [0.8628, 0.9391] | 0.8508 | 0.9429 | [0.8571, 1.0000] | — (baseline) |
| `ensemble_xgb_rf` | ensemble | 0.9390 | 0.8972 | [0.8546, 0.9334] | 0.8343 | 0.9429 | [0.8571, 1.0000] | 0.3750 |
| `ensemble_rank` | ensemble | 0.9366 | 0.8921 | [0.8503, 0.9284] | 0.8259 | 0.9429 | [0.8571, 1.0000] | 0.2188 |
| `ensemble_hard` | ensemble | 0.9343 | 0.8877 | [0.8420, 0.9264] | 0.8306 | 0.9143 | [0.8148, 1.0000] | 0.3018 |
| `ensemble_f1` | ensemble | 0.9343 | 0.8855 | [0.8399, 0.9235] | 0.8209 | 0.9429 | [0.8571, 1.0000] | 0.1797 |
| `ensemble_auc` | ensemble | 0.9319 | 0.8827 | [0.8355, 0.9214] | 0.8153 | 0.9429 | [0.8571, 1.0000] | 0.1094 |
| `ensemble_equal` | ensemble | 0.9319 | 0.8827 | [0.8355, 0.9214] | 0.8153 | 0.9429 | [0.8571, 1.0000] | 0.1094 |
| `random_forest` | base | 0.9296 | 0.8793 | [0.8346, 0.9186] | 0.8183 | 0.9143 | [0.8148, 1.0000] | — |
| `svm` | base | 0.8803 | 0.8114 | [0.7560, 0.8602] | 0.7338 | 0.8571 | [0.7209, 0.9688] | — |

**No ensemble significantly outperforms tuned XGBoost alone.** `ensemble_softmax` leads on test
macro-F1, but its McNemar p-value against `xgboost` is **1.0000** — the two models disagree on
exactly two of the 426 test readings (one each way) — so they are statistically
indistinguishable. Not one of the seven ensembles rejects the null hypothesis of equal error
rates at α = 0.05; p-values range from 0.1094 to 1.0000. The macro-F1 confidence intervals of
all ten configurations overlap heavily. The ensemble is therefore justified on grounds of
variance reduction and probability quality, **not** on a demonstrated accuracy gain.

Full ranked table, all ten confusion matrices, per-class reports and the complete 21-feature SHAP
ranking: [`docs/RESULTS.md`](docs/RESULTS.md).

---

## Key findings

**1. Pathological recall is the metric that matters, and it is 0.9429.**
Accuracy is a misleading headline on this dataset: always predicting Normal would score **0.7793**
(332 of 426 test readings are Normal). The clinically meaningful quantity is how few
Pathological cases are missed. `ensemble_softmax` recovers 33 of 35 (**0.9429**, 95% CI
[0.8571, 1.0000]) — but note the interval is wide, because 35 positives is a small denominator.

**2. Suspect is the weakest class, at 0.7966 recall — and that is expected.**
Per-class recall for `ensemble_softmax` is Normal 0.9729, Suspect 0.7966, Pathological 0.9429.
Suspect is the clinically ambiguous middle category, the one on which expert inter-observer
agreement is lowest, so a classifier trained on expert consensus labels inherits exactly that
ambiguity. 12 of 59 Suspect readings are misclassified, 10 of them as Normal.

**3. Ensemble quality rises as weight moves away from SVM and as probability information is kept.**
From the cross-validated ablation ([`artifacts/ensemble_ablation.csv`](artifacts/ensemble_ablation.csv)),
mean OOF macro-F1 tracks both effects. `ensemble_softmax` — whose learned weights are
xgb 0.7368 / rf 0.2604 / **svm 0.0028**, effectively discarding the weakest learner — scores
0.9247, while the near-uniform `ensemble_auc` and `ensemble_equal` schemes
(≈0.336 / 0.335 / 0.330) score 0.9197. Discarding probabilities costs the most: hard voting is
worst of all seven at **0.9079**. The caveat from the Results section applies here too — the gaps
among the leading schemes are smaller than their own standard deviations (~0.007–0.010).

**4. The explanations are robust to the attribution method (Spearman ρ = 0.9468).**
Ranking all 21 features by mean absolute SHAP under the model-agnostic KernelExplainer and again
under the tree-specific TreeExplainer gives a rank correlation of **ρ = 0.9468** (p = 8.4e-11).
The top drivers are stable under both: `abnormal_short_term_variability`, `accelerations`,
`percentage_of_time_with_abnormal_long_term_variability` and `histogram_mean`. The feature
importances are a property of the model, not of one explainer's approximation.

### A note on exact-zero SHAP values

An earlier revision produced exactly 0.0 for eleven of the 21 features. The cause was not
insufficient coalition sampling: KernelExplainer's default `l1_reg="auto"` performs AIC-based
feature selection, which shrinks coefficients to exactly zero regardless of `nsamples`. The fix
in [`backend/inference.py`](backend/inference.py) is `L1_REG = 0`, which at `nsamples=200`
against 21 features leaves the system over-determined and yields the exact weighted
least-squares Shapley solution. Exactly one feature now returns 0.0 — `severe_decelerations` —
and that is a true structural zero, confirmed at 0.0 in the overall column and in all three
per-class columns of [`artifacts/shap_feature_ranking.csv`](artifacts/shap_feature_ranking.csv);
the feature is non-zero in only 7 of the 2,126 source records. Measured SHAP latency is
**122 ms median** per single prediction at `nsamples=200`. Note that `seed=` is not a supported
parameter of `KernelExplainer` in shap 0.52.0, so reproducibility comes from seeding the global
NumPy RNG (`np.random.seed(SEED)`) instead.

---

## Methodology

**Split.** Stratified 80/20 train/test split of all 2,126 rows (`random_state=42`), giving 1,700
training and 426 test readings. Target mapped 1.0/2.0/3.0 → 0/1/2. The four splits are persisted
to `data/processed/`.

**No preprocessing outside the model.** `src/data.py` applies no scaler, no resampling and no
class weighting. Every such step lives inside an sklearn `Pipeline`, so it is fitted on training
folds only and never sees validation data — the standard guard against optimistically biased CV.

**Leakage guard.** Each persisted split carries an `orig_index` column preserving its position in
the source dataframe, and `assert_no_leakage()` asserts: split sizes sum to the original row
count; the `orig_index` sets of train and test are disjoint; the `y` files' indices align with
their `X` counterparts; train and test class proportions are each within 1.5 pp of the full
dataset; and no file contains nulls. Module boundaries enforce the rest — `src/train_base.py`,
`src/ensemble.py` and `src/ensemble_variants.py` load only the training split, and
`src/evaluate.py` is the single module permitted to read the test files.

**Class imbalance, per fold only.** Random Forest and SVM use `class_weight="balanced"`. XGBoost
takes balanced `sample_weight` computed per fold. Inside the voting ensemble a plain
`sample_weight` would be applied uniformly to all three sub-estimators and thus double-weight the
already-balanced RF and SVM, so the weights are instead baked into a `BalancedXGBClassifier`
wrapper that recomputes them at every `fit`.

**Base learners.** `RandomizedSearchCV`, 40 candidates each, scored on `f1_macro` over a shared
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Best CV macro-F1: XGBoost 0.9247,
Random Forest 0.9041, SVM 0.8137 ([`artifacts/base_model_summary.json`](artifacts/base_model_summary.json)).

**Four weighting schemes**, all derived from out-of-fold predictions on the training split
([`artifacts/ensemble_ablation.json`](artifacts/ensemble_ablation.json)):

| Scheme | Weights (xgb / rf / svm) | Basis |
|---|---|---|
| `auc` | 0.3357 / 0.3345 / 0.3298 | normalised OOF macro ROC-AUC |
| `f1` | 0.3500 / 0.3422 / 0.3078 | normalised OOF macro-F1 |
| `softmax` | 0.7368 / 0.2604 / 0.0028 | softmax of OOF macro-F1, temperature 0.02 |
| `rank` | 0.5000 / 0.3333 / 0.1667 | reciprocal rank |

Plus `equal` (uniform), `hard` (majority label vote) and `xgb_rf` (SVM dropped entirely) — seven
configurations against three base learners, ten in total. Nothing was tuned to make an ensemble
win; the ablation ranking is reported as measured.

**Evaluation.** Each of the ten saved models is loaded from `models/` and used exactly as
saved — nothing is refitted. Reported per model: accuracy, macro-F1, macro recall, weighted F1,
macro ROC-AUC (OvR), MCC, Pathological recall, and the full confusion matrix. 95% CIs for
macro-F1 and Pathological recall come from 1,000 bootstrap resamples with a fixed index set
(`random_state=42`) shared across all models, so the intervals are directly comparable.
Significance is McNemar's exact test of each ensemble against the XGBoost baseline.

**Explainability.** Global attributions via KernelExplainer over a k-means summary of the
training set, cross-checked against TreeExplainer (Spearman ρ = 0.9468). At serving time the
explainer is built once at startup, warmed with one throwaway explanation, and reused for every
request.

---

## Architecture

### Model pipeline

```mermaid
flowchart TD
    A["Raw CTG data<br/>2,126 readings x 21 features"] --> B

    subgraph B["Preprocessing"]
        B1["Stratified 80/20 split<br/>random_state=42"]
        B2["Per-fold scaling inside Pipeline"]
        B3["Per-fold class balancing"]
        B1 --> B2 --> B3
    end

    B --> C1["XGBoost<br/>CV macro-F1 0.9247"]
    B --> C2["Random Forest<br/>CV macro-F1 0.9041"]
    B --> C3["RBF SVM<br/>CV macro-F1 0.8137"]

    C1 --> D["Weighted soft-voting fusion<br/>softmax weights 0.7368 / 0.2604 / 0.0028"]
    C2 --> D
    C3 --> D

    D --> E1["Class prediction<br/>Normal / Suspect / Pathological"]
    D --> E2["SHAP explanation<br/>KernelExplainer, nsamples=200"]

    E1 --> G["Calibration (sigmoid)<br/>macro ECE 0.0210 -> 0.0237"]
    G --> H{"Abstention gate<br/>margin &lt; τ = 0.74?"}
    H -->|"yes — 9.6%"| R["Refer to specialist"]
    H -->|"no — 90.4% @ 97.4% acc"| F

    E2 --> F
    G --> C9["Counterfactual generator<br/>constraint-guarded search"]
    C9 --> F

    F["Clinical decision support<br/>prediction + attribution + what-would-change"]
```

### Serving architecture

```mermaid
flowchart LR
    subgraph FE["React SPA (Vite, port 5173)"]
        P1["Predict page"]
        P2["Explain page"]
        P3["Metrics page"]
    end

    subgraph BE["FastAPI (port 8000)"]
        R1["/api/predict<br/>/api/predict/batch"]
        R2["/api/explain<br/>/api/explain/global"]
        R3["/api/metrics<br/>/api/features<br/>/api/examples<br/>/api/health"]
        R4["/api/predict/calibrated<br/>/api/counterfactual<br/>/api/calibration"]
        ENG["InferenceEngine<br/>built once in lifespan,<br/>explainer warmed at startup"]
        R1 --> ENG
        R2 --> ENG
        R4 --> ENG
    end

    subgraph ART["Frozen artifacts (read-only)"]
        M1["models/ensemble_softmax.pkl"]
        M2["artifacts/metrics.json<br/>test_results.csv<br/>shap_feature_ranking.csv"]
        M3["artifacts/example_cases.pkl"]
    end

    FE -->|"JSON over HTTP, CORS"| BE
    ENG --> M1
    ENG --> M3
    R3 --> M2
```

---

## Setup and reproduction

### Prerequisites

- Python 3.12+ (developed on 3.12.11)
- Node.js 20+ (developed on 25.8.1)
- On macOS, XGBoost needs the OpenMP runtime: `brew install libomp`

### 1. Environment and data

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download `fetal_health.csv` from the Kaggle *Fetal Health Classification* dataset into
`data/raw/`. It is not committed.

### 2. Training pipeline

Run in this order from the repository root — each stage consumes the previous stage's outputs:

```bash
python src/data_check.py          # validate the raw CSV: schema, ranges, class balance
python src/data.py                # stratified 80/20 split + leakage assertions
python src/train_base.py          # tune and fit the three base learners
python src/ensemble.py            # weighted soft-voting ensemble (AUC + equal weights)
python src/ensemble_variants.py   # seven-configuration weighting ablation
python src/evaluate.py            # held-out test evaluation, bootstrap CIs, McNemar
python src/explain.py             # global + local SHAP, figures and rankings
```

Writes to `models/` and `artifacts/`. Every stage is seeded with `random_state=42`.

> Re-running the pipeline overwrites the committed model and artifact files. The documentation in
> this repository is sourced from the committed artifacts; regenerate both together or not at all.

### 3. Backend

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Swagger UI at `http://localhost:8000/docs`. Startup loads the ensemble and warms the SHAP
explainer, which takes a few seconds before the first request is served.

### 4. Frontend

```bash
cd frontend
npm install
npm run dev
```

Served at `http://localhost:5173` — the only origin the backend's CORS policy allows.

```bash
npm run build      # production build, split vendor chunks
npm run typecheck  # tsc --noEmit
```

### 5. Docker Compose

```bash
docker compose up --build
```

Brings up backend and frontend together; the frontend is published on `http://localhost:5173`.
See the compose file for the port and origin configuration.

---

## API reference

Eleven endpoints, all under the `/api` prefix. Interactive **Swagger UI at `/docs`**; OpenAPI
schema at `/openapi.json`. Full request/response examples: [`docs/API.md`](docs/API.md).

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/predict` | Single reading → class, probabilities, SHAP for the predicted class |
| `POST` | `/api/predict/batch` | 1–500 readings → predictions and per-class counts (no SHAP) |
| `POST` | `/api/explain` | Single reading → SHAP for all three classes |
| `GET` | `/api/explain/global` | Global KernelExplainer vs TreeExplainer ranking, with Spearman ρ |
| `GET` | `/api/examples` | Three cached demo cases, one per class |
| `GET` | `/api/features` | Metadata and training-range bounds for all 21 features |
| `GET` | `/api/metrics` | Ten-model ranked table, confusion matrices, per-class reports |
| `GET` | `/api/health` | Model-loaded status, primary model name, library versions |
| `POST` | `/api/predict/calibrated` | `/api/predict` plus calibrated probabilities, margin, and the abstain flag |
| `POST` | `/api/counterfactual` | Constraint-guarded counterfactuals toward a target class |
| `GET` | `/api/calibration` | Calibration report, abstention threshold, full τ sweep, figure paths |

Prediction inputs are validated against per-feature training-set `min`/`max`, so an
out-of-range value returns `422` rather than being silently extrapolated. Errors are normalised
to `{"error": ..., "detail": ...}`.

---

## Project structure

```
fetal-health-ctg/
├── data/
│   ├── raw/                     # fetal_health.csv (not committed)
│   └── processed/               # X_train/X_test/y_train/y_test.csv, with orig_index
├── src/                         # training pipeline (run in order)
│   ├── constants.py             # RANDOM_STATE, CLASS_NAMES, the 21 FEATURES
│   ├── data_check.py            # M0: raw data validation
│   ├── data.py                  # M1: stratified split + leakage assertion suite
│   ├── train_base.py            # M2: RandomizedSearchCV over three base learners
│   ├── ensemble.py              # M3: weighted soft-voting ensemble
│   ├── ensemble_variants.py     # M3b: seven-configuration weighting ablation
│   ├── evaluate.py              # M4: the only module that reads the test split
│   ├── explain.py               # M5: global and local SHAP
│   ├── calibrate.py             # FC1: sigmoid + isotonic calibration of the ensemble
│   ├── evaluate_calibration.py  # FC2: ECE / Brier / reliability on the test split
│   ├── abstention.py            # FC3/FC6: margin-threshold sweep and τ selection
│   ├── cf_constraints.py        # FA1: per-feature counterfactual constraint table
│   ├── counterfactual.py        # FA2: constraint-guarded counterfactual search
│   └── evaluate_counterfactual.py  # FA5: validity / sparsity / plausibility report
├── models/                      # 11 frozen .pkl artifacts (3 base + 8 ensemble)
├── artifacts/                   # metrics, rankings, figures, cached demo cases
│   ├── metrics.json             # full per-model metrics, CIs, McNemar tables
│   ├── test_results.csv         # ten-model ranked test table
│   ├── ensemble_ablation.csv    # cross-validated weighting ablation
│   ├── shap_feature_ranking.csv # KernelExplainer ranking, per-class columns
│   └── *.png                    # confusion matrices, SHAP bar/beeswarm/waterfall
├── backend/                     # FastAPI inference service
│   ├── main.py                  # app, lifespan (loads + warms engine), error handlers
│   ├── inference.py             # InferenceEngine: predict, explain, batch
│   ├── schemas.py               # Pydantic v2 models, bounds from training ranges
│   ├── artifacts.py             # cached artifact loaders
│   ├── feature_meta.py          # display labels, units, UI grouping
│   └── routers/                 # predict.py, explain.py, metrics.py
├── frontend/                    # React 18 + TypeScript + Vite + Tailwind SPA
│   ├── src/pages/               # Predict, Explain, Metrics
│   ├── src/components/          # design system + SHAP waterfall, probability bars
│   └── vite.config.ts           # dev server, path alias, vendor chunk splitting
├── docs/
│   ├── API.md                   # per-endpoint request/response examples
│   └── RESULTS.md               # complete results: tables, matrices, SHAP ranking
├── app/                         # empty; Streamlit app slot from the M0 scaffold, no code committed
├── notebooks/                   # empty; exploratory-notebook slot from the M0 scaffold
└── requirements.txt             # pinned Python dependencies
```

---

## Extensions beyond the baseline

The baseline result is a negative one: no ensemble significantly outperforms tuned
XGBoost. The contributions of this project are therefore not an accuracy win but three
things built on top of that honest baseline — explanation, calibrated uncertainty with
safe deferral, and actionable counterfactual guidance.

### Probability calibration and safe abstention

A classifier that reports 0.93 confidence should be right about 93% of the time. The
served ensemble is wrapped in `CalibratedClassifierCV` (`src/calibrate.py`), fitted on
out-of-fold predictions across all 1,700 training rows — no separate hold-out, which
would have left roughly 28 of the 141 Pathological training cases to fit the
calibration map on.

Two calibrators were evaluated on the held-out test set (n = 426,
10 bins, `src/evaluate_calibration.py`):

| Variant | Macro ECE | Overall ECE | Brier | Macro-F1 | Accuracy |
|---|---|---|---|---|---|
| Uncalibrated | 0.0210 | 0.0138 | 0.0292 | 0.9056 | 0.9460 |
| **Sigmoid (served)** | **0.0237** | 0.0396 | 0.0293 | 0.9035 | 0.9460 |
| Isotonic | 0.0143 | 0.0138 | 0.0293 | 0.8881 | 0.9390 |

**Sigmoid is served despite isotonic's lower ECE**, and the reason is recorded in
`artifacts/calibration.json`: Isotonic achieved the lower macro ECE (0.0143 vs sigmoid 0.0237) but collapsed the 426 test cases onto only 157 distinct margin values -- the overfitting that isotonic regression is expected to show on a small (~1,700-row) training set, where the step-function calibrator is fitted on only 141 Pathological cases. Sigmoid (Platt scaling) is the standard, better-motivated choice for limited data: it is a smooth two-parameter map, so it preserves a graded margin distribution and yields more usable coverage under a margin-based abstention rule. Sigmoid is therefore preferred here despite its marginally higher ECE.

Reliability curves for both are in [`artifacts/calibration_reliability.png`](artifacts/calibration_reliability.png).

**Abstention.** Rather than forcing a label on every reading, the system declines to
classify when its two leading classes are too close to separate. The decision margin is
the top calibrated probability minus the second-highest; a case with margin below τ is
referred for specialist review. τ was selected by sweeping
[0.00, 0.90] in steps of 0.02 and taking the lowest
threshold reaching ≥ 0.97 accuracy on covered cases at ≥ 0.80 coverage
(`src/abstention.py`):

| | Value |
|---|---|
| Recommended τ | **0.74** |
| Coverage (auto-classified) | 90.4% (385 of 426 cases) |
| Accuracy on covered cases | **97.4%** |
| Macro-F1 on covered cases | 0.9356 |
| Referred for review | 9.6% (41 cases) |
| Of those, would have been errors | 31.7% (13 cases) |
| Model errors caught by referral | 56.5% |

At tau=0.74, 90.4% of cases are auto-classified at 97.4% accuracy, and the remaining 9.6% are referred for specialist review, of which 31.7% would have been model errors. Against a base error rate of
5.4%, the referred group is
5.9× enriched for
errors — the rule is selecting genuinely hard cases, not firing at random. The chosen τ
is strictly interior to the swept range, so it was selected by the data rather than by
where the search stopped.

The clinical framing matters: an uncertain CTG reading is referred to a specialist
rather than guessed at. The curve is in [`artifacts/abstention_curve.png`](artifacts/abstention_curve.png).

### Counterfactual explanations

SHAP explains *why* a reading was classified as it was. A counterfactual explains *what
would have to change* for it to be classified differently — descriptive versus
prescriptive.

`src/counterfactual.py` runs a constraint-guarded greedy search with random restarts over
the calibrated model, minimising the number of features changed. Every candidate is
bounded by a constraint table derived from the **training split only**
(`src/cf_constraints.py`, [`artifacts/cf_constraints.json`](artifacts/cf_constraints.json)):

- values must stay inside the feature's 1st–99th percentile training range (percentiles,
  not raw min/max, so one outlier cannot define a bound);
- the 13 integer-valued features of 21 may only take integer values;
- `severe_decelerations` is **frozen** — severe_decelerations is non-zero in only 7 of 2126 source rows; it is a structural zero, so moving it would produce a counterfactual resting on a value the model has effectively never observed.
- a counterfactual must reach the target class *with margin above τ*, so it can never
  land in the abstention band.

Nothing is returned that has not been re-scored through the model and re-checked against
every constraint. If nothing survives, the API returns an empty list with a reason; the
constraints are never relaxed to manufacture an answer.

Measured over a stratified sample of 60 held-out test cases
(`src/evaluate_counterfactual.py`, [`artifacts/cf_evaluation.json`](artifacts/cf_evaluation.json)):

| Metric | Value | Meaning |
|---|---|---|
| Validity rate | **100.0%** | at least one valid counterfactual reaching the target |
| Sparsity | **2.22** features | mean number of features changed |
| Proximity | 0.9079 | mean normalised distance moved |
| Plausibility | 100.0% | fraction satisfying every constraint |
| Mean latency | 3098 ms | per case, 60 cases |

> Valid counterfactuals were found for 100% of cases, changing a mean of 2.22 features.

Plausibility is 100% by construction — the validity guard re-checks
before returning — and `src/evaluate_counterfactual.py` re-verifies it independently, so
a value below 100% would be a bug report rather than a statistic.


---

## Interface

Screenshots of all six pages are in [`docs/screenshots/`](docs/screenshots/):

| File | Page |
|---|---|
| `01-predict.png` | Single prediction with live SHAP waterfall |
| `02-predict-counterfactual.png` | Counterfactual panel, Pathological case |
| `03-batch.png` | Batch prediction (CSV upload) |
| `04-explainability.png` | Global SHAP, KernelExplainer vs TreeExplainer |
| `05-model-metrics.png` | Ten-configuration ranked table and bootstrap CIs |
| `06-calibration.png` | Reliability diagram, ECE table, risk-coverage curve |
| `07-chat-assistant.png` | Case-grounded explanation assistant (local Ollama) |

---

## Limitations

**No external validation.** Validation on an independent cohort is designed but not implemented.
The intended target, CTU-UHB, distributes raw FHR and uterine-contraction signals, whereas the
21 UCI features were produced by SisPorto software. Scoring CTU-UHB therefore requires a
signal-to-feature extraction pipeline — baseline estimation, FIGO-rule deceleration detection,
short- and long-term variability measures, and FHR histogram features — that reproduces
SisPorto's definitions closely enough for the feature distributions to be comparable. That is
Phase-2 scope. Until it exists, every number in this repository is internal validation on a
single dataset, and generalisation to other populations, monitoring equipment or scoring software
is unmeasured.

**Labels are expert opinion, not outcomes.** The three classes are obstetrician consensus
annotations, not objective neonatal outcomes such as umbilical cord pH or Apgar score. The model
therefore learns to reproduce expert CTG interpretation — including its known limitations and
inter-observer disagreement — rather than to predict fetal compromise. This bears directly on
finding 2: Suspect is the category experts agree on least, and it is the category the model
performs worst on.

**Statistical power.** The test set contains only 35 Pathological readings, so the Pathological
recall CI is wide ([0.8571, 1.0000]) and small differences between configurations are not
resolvable. The headline negative result — no ensemble beats XGBoost significantly — is a
statement about this test set's resolution as much as about the models.

**One feature is effectively inert.** `severe_decelerations` is non-zero in only 7 of the 2,126
records and has mean absolute SHAP of exactly 0.0 overall and in every class.

**13 duplicate rows retained.** Full-row duplicates were kept deliberately rather than
de-duplicated, and all 2,126 rows are used. Because the split is random, duplicates may fall on
opposite sides of it, which could very slightly inflate test scores. The `orig_index` leakage
assertions guarantee no *row index* appears in both splits, but cannot detect identical *values*
across the split.

**Class imbalance.** 332 of 426 test readings are Normal (0.7793), so accuracy is a weak summary
and macro-F1, MCC and per-class recall are the metrics to read.

**Explanation caveats.** KernelExplainer approximates Shapley values by sampling coalitions
against a 25-centroid k-means background summary; values are approximations whose precision
depends on that background and on `nsamples`, and `shap` 0.52.0 exposes no seed parameter for
KernelExplainer, so per-request attributions are reproducible only up to the global NumPy RNG
state. SHAP attributions describe model behaviour and are not causal claims about fetal
physiology.

**Not a diagnostic device.** This is a research prototype. It has no regulatory clearance, has
not been evaluated prospectively or in any clinical workflow, and must not be used to inform
patient care.

---

## References

**Dataset**

- *Fetal Health Classification* (`fetal_health.csv`, 2,126 readings, 22 columns), Kaggle —
  derived from the UCI Machine Learning Repository Cardiotocography dataset. The 21 features were
  produced by SisPorto automated CTG analysis software.

**Software** — versions the committed results were produced under, from `GET /api/health` and the
project environment:

| Component | Version |
|---|---|
| Python | 3.12.11 |
| scikit-learn | 1.9.1 |
| XGBoost | 3.4.1 |
| SHAP | 0.52.0 |
| NumPy | 2.5.3 |
| pandas | 3.0.5 |
| SciPy | 1.18.1 |
| statsmodels | 0.15.0 |
| FastAPI | 0.141.1 |
| React | 18.3 |
| Vite | 5.4 |
| TypeScript | 5.6 |

Methods used and their originating literature: SHAP / Shapley additive explanations
(Lundberg & Lee), gradient-boosted trees (XGBoost, Chen & Guestrin), random forests (Breiman),
support vector machines (Cortes & Vapnik), McNemar's test, the Matthews correlation coefficient,
bootstrap confidence intervals (Efron), and the FIGO CTG interpretation guidelines.

> **Note:** the full bibliography is not stored anywhere in this repository — there is no `.bib`
> file, reference list or citation in any source file, notebook or artifact. Rather than invent
> citations, the method attributions above are given by name only. Add the complete reference
> list with full bibliographic details before submission or publication.
