# API reference

FastAPI backend serving the frozen `ensemble_softmax` weighted soft-voting ensemble.
All eight endpoints are mounted under the `/api` prefix.

- **Base URL (local):** `http://localhost:8000`
- **Interactive docs (Swagger UI):** `http://localhost:8000/docs`
- **OpenAPI schema:** `http://localhost:8000/openapi.json`
- **API version:** `1.0.0`
- **CORS:** allows `http://localhost:5173` only (the Vite dev origin)

The examples below are verbatim captures from a running server, abbreviated only where a
long array is elided with an explicit marker.

## Endpoint summary

| # | Method | Path | Purpose |
|---|---|---|---|
| 1 | `POST` | `/api/predict` | Single-reading prediction + SHAP for the predicted class |
| 2 | `POST` | `/api/predict/batch` | Up to 500 readings, class counts, no SHAP |
| 3 | `POST` | `/api/explain` | SHAP for all three classes |
| 4 | `GET` | `/api/explain/global` | Global KernelExplainer vs TreeExplainer ranking + Spearman ρ |
| 5 | `GET` | `/api/examples` | Three cached demo cases |
| 6 | `GET` | `/api/features` | Metadata + train-range bounds for all 21 features |
| 7 | `GET` | `/api/metrics` | Ten-model ranked table, confusion matrices, per-class reports |
| 8 | `GET` | `/api/health` | Model-loaded status and library versions |

### Input contract

Every prediction endpoint takes the same 21 features, keyed by their raw dataset names
(note `baseline value` contains a space). Bounds are generated from the **training-split**
min/max per feature, so an out-of-range value is rejected with `422` rather than silently
extrapolated. Retrieve the live bounds from `GET /api/features`.

---

## 1. `POST /api/predict`

Single CTG reading. Returns the predicted class, calibrated class probabilities, and one
SHAP value per feature **for the predicted class only**.

**Request** — the cached Pathological demo case:

```json
{
  "baseline value": 151.0,
  "accelerations": 0.0,
  "fetal_movement": 0.002,
  "uterine_contractions": 0.0,
  "light_decelerations": 0.0,
  "severe_decelerations": 0.0,
  "prolongued_decelerations": 0.0,
  "abnormal_short_term_variability": 81.0,
  "mean_value_of_short_term_variability": 0.4,
  "percentage_of_time_with_abnormal_long_term_variability": 29.0,
  "mean_value_of_long_term_variability": 6.4,
  "histogram_width": 30.0,
  "histogram_min": 130.0,
  "histogram_max": 160.0,
  "histogram_number_of_peaks": 2.0,
  "histogram_number_of_zeroes": 0.0,
  "histogram_mode": 152.0,
  "histogram_mean": 151.0,
  "histogram_median": 153.0,
  "histogram_variance": 1.0,
  "histogram_tendency": 1.0
}
```

**Response** `200` (21 SHAP entries, first 4 shown):

```json
{
  "predicted_class": 2,
  "predicted_label": "Pathological",
  "probabilities": {
    "Normal": 0.004135736924043523,
    "Suspect": 0.06120146171442086,
    "Pathological": 0.9346627841848267
  },
  "confidence": 0.9346627841848267,
  "shap_values": [
    {
      "feature": "baseline value",
      "value": 151.0,
      "shap_value": 0.014047130145016688
    },
    {
      "feature": "accelerations",
      "value": 0.0,
      "shap_value": 0.06410445558022479
    },
    {
      "feature": "fetal_movement",
      "value": 0.002,
      "shap_value": 0.018412328694551307
    },
    {
      "feature": "uterine_contractions",
      "value": 0.0,
      "shap_value": 0.09522692891244931
    },
    "... 17 more features elided ..."
  ],
  "base_value": 0.05319861094452984,
  "inference_time_ms": 121.278
}
```

`base_value` is the explainer's expected value for the predicted class; SHAP values for that
class sum with it to the model output. `inference_time_ms` covers prediction plus the full
KernelExplainer pass at `nsamples=200`.

---

## 2. `POST /api/predict/batch`

Between 1 and 500 readings in one call. No SHAP — this path is for throughput.

**Request** — the same reading twice, to keep the example short:

```json
{
  "samples": [
    "<21-feature object>",
    "<21-feature object>"
  ]
}
```

**Response** `200`:

```json
{
  "n": 2,
  "predictions": [
    {
      "index": 0,
      "predicted_class": 2,
      "predicted_label": "Pathological",
      "probabilities": {
        "Normal": 0.004135736924043523,
        "Suspect": 0.06120146171442086,
        "Pathological": 0.9346627841848267
      },
      "confidence": 0.9346627841848267
    },
    {
      "index": 1,
      "predicted_class": 2,
      "predicted_label": "Pathological",
      "probabilities": {
        "Normal": 0.004135736924043523,
        "Suspect": 0.06120146171442086,
        "Pathological": 0.9346627841848267
      },
      "confidence": 0.9346627841848267
    }
  ],
  "class_summary": {
    "Normal": 0,
    "Suspect": 0,
    "Pathological": 2
  },
  "inference_time_ms": 14.848
}
```

`class_summary` counts predictions per class across the batch. Exceeding 500 samples returns `422`.

---

## 3. `POST /api/explain`

Same input as `/api/predict`, but returns SHAP for **all three classes** so the UI can toggle
between them without re-running the explainer.

**Request:** identical to §1.

**Response** `200` (one of three class blocks, 2 of 21 features shown):

```json
{
  "predicted_class": 2,
  "predicted_label": "Pathological",
  "probabilities": {
    "Normal": 0.004135736924043523,
    "Suspect": 0.06120146171442086,
    "Pathological": 0.9346627841848267
  },
  "per_class": [
    {
      "class_label": "Normal",
      "base_value": 0.7704552356559098,
      "shap_values": [
        {
          "feature": "baseline value",
          "value": 151.0,
          "shap_value": -0.039318082207735076
        },
        {
          "feature": "accelerations",
          "value": 0.0,
          "shap_value": -0.17054175413916547
        },
        "... 19 more features elided ..."
      ]
    },
    "... 2 more class blocks elided ..."
  ],
  "inference_time_ms": 120.143
}
```

---

## 4. `GET /api/explain/global`

Precomputed global feature importance under two independent SHAP algorithms, plus their
rank correlation. Reads `artifacts/` — no model call, so this is fast.

**Response** `200` (rankings truncated):

```json
{
  "kernel_ranking": [
    {
      "feature": "abnormal_short_term_variability",
      "overall_mean_abs_shap": 0.0660414614015368,
      "mean_abs_shap_Normal": 0.0947058081089923,
      "mean_abs_shap_Suspect": 0.0812929214662484,
      "mean_abs_shap_Pathological": 0.0221256546293698
    },
    {
      "feature": "accelerations",
      "overall_mean_abs_shap": 0.0577677326098728,
      "mean_abs_shap_Normal": 0.0853680308454224,
      "mean_abs_shap_Suspect": 0.073702538343302,
      "mean_abs_shap_Pathological": 0.014232628640894
    },
    "... 19 more features elided ..."
  ],
  "tree_ranking": [
    {
      "feature": "abnormal_short_term_variability",
      "overall_mean_abs_shap": 0.9953328,
      "mean_abs_shap_Normal": 1.2304193,
      "mean_abs_shap_Suspect": 0.5211911,
      "mean_abs_shap_Pathological": 1.234388
    },
    {
      "feature": "percentage_of_time_with_abnormal_long_term_variability",
      "overall_mean_abs_shap": 0.6678453,
      "mean_abs_shap_Normal": 0.4039312,
      "mean_abs_shap_Suspect": 1.0192953,
      "mean_abs_shap_Pathological": 0.58030933
    },
    "... 19 more features elided ..."
  ],
  "top10_comparison": [
    {
      "rank": "1",
      "kernel": "abnormal_short_term_variability",
      "tree": "abnormal_short_term_variability"
    },
    {
      "rank": "2",
      "kernel": "accelerations",
      "tree": "percentage_of_time_with_abnormal_long_term_variability"
    },
    {
      "rank": "3",
      "kernel": "percentage_of_time_with_abnormal_long_term_variability",
      "tree": "accelerations"
    },
    "... 7 more rows elided ..."
  ],
  "spearman_rho": 0.9467532467532468,
  "spearman_p_value": 8.442873280491453e-11
}
```

Spearman ρ = **0.9468** (p = 8.443e-11) over all 21 features:
the model-agnostic KernelExplainer and the tree-specific TreeExplainer agree closely on
ordering, so the explanation is not an artefact of one attribution method.

---

## 5. `GET /api/examples`

Three cached demo readings — one per class — with their true and predicted labels. These back
the frontend's preset buttons and the backend's startup warm-up.

**Response** `200` (first of three cases, 3 of 21 features shown):

```json
{
  "examples": [
    {
      "name": "Normal",
      "feature_values": {
        "baseline value": 132.0,
        "accelerations": 0.005,
        "fetal_movement": 0.0,
        "...": "18 more features elided"
      },
      "true_label": "Normal",
      "predicted_label": "Normal",
      "probabilities": {
        "Normal": 0.999213549295882,
        "Suspect": 0.0007713897459145993,
        "Pathological": 1.5059262780672513e-05
      }
    },
    "... 2 more cases elided ..."
  ]
}
```

---

## 6. `GET /api/features`

Metadata for all 21 features: display label, description, unit, UI group, and the training-set
`min` / `max` / `median`. The frontend builds its entire input form from this, and the `min`/`max`
are the same bounds the request validator enforces.

**Response** `200` (2 of 21 features shown):

```json
{
  "groups": [
    "Baseline & Movement",
    "Decelerations & Variability",
    "FHR Histogram"
  ],
  "features": [
    {
      "name": "baseline value",
      "label": "Baseline FHR",
      "description": "Baseline fetal heart rate, the average heart rate between contractions.",
      "unit": "bpm",
      "min": 106.0,
      "max": 160.0,
      "median": 133.0,
      "group": "Baseline & Movement"
    },
    {
      "name": "accelerations",
      "label": "Accelerations",
      "description": "Number of transient increases in fetal heart rate per second, a reassuring sign.",
      "unit": "per second",
      "min": 0.0,
      "max": 0.018,
      "median": 0.002,
      "group": "Baseline & Movement"
    },
    "... 19 more features elided ..."
  ]
}
```

---

## 7. `GET /api/metrics`

The full evaluation record: ten-model ranked table, confusion matrices for all ten, and
per-class reports for the three headline models. Served straight from `artifacts/metrics.json`.

**Response** `200` (heavily truncated — see `docs/RESULTS.md` for the whole thing):

```json
{
  "n_test": 426,
  "baseline": "xgboost",
  "ranked_table": [
    {
      "model": "ensemble_softmax",
      "source": "ensemble",
      "accuracy": 0.9460093896713616,
      "macro_f1": 0.9056462463688428,
      "macro_recall": 0.9041196262045762,
      "weighted_f1": 0.9455195498923884,
      "macro_roc_auc_ovr": 0.9831132856882102,
      "mcc": 0.8517170609180806,
      "pathological_recall": 0.9428571428571428,
      "macro_f1_ci_low": 0.8654078828355155,
      "macro_f1_ci_high": 0.9402097608671746,
      "pathological_recall_ci_low": 0.8571428571428571,
      "pathological_recall_ci_high": 1.0,
      "mcnemar_p_vs_xgboost": 1.0
    },
    "... 9 more model rows elided ..."
  ],
  "confusion_matrices": {
    "ensemble_softmax": [
      [
        323,
        8,
        1
      ],
      [
        10,
        47,
        2
      ],
      [
        1,
        1,
        33
      ]
    ],
    "...": "9 more matrices elided"
  },
  "classification_reports": {
    "ensemble_softmax": {
      "Normal": {
        "precision": 0.9671,
        "recall": 0.9729,
        "f1_score": 0.97,
        "support": 332
      },
      "Suspect": {
        "precision": 0.8393,
        "recall": 0.7966,
        "f1_score": 0.8174,
        "support": 59
      },
      "Pathological": {
        "precision": 0.9167,
        "recall": 0.9429,
        "f1_score": 0.9296,
        "support": 35
      },
      "accuracy": 0.946
    },
    "...": "2 more reports elided"
  }
}
```

---

## 8. `GET /api/health`

Liveness plus the exact library versions the predictions were produced under. `status` is
`"loading"` until the lifespan handler has built and warmed the engine.

**Response** `200`:

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "ensemble_softmax",
  "classes": [
    "Normal",
    "Suspect",
    "Pathological"
  ],
  "versions": {
    "fastapi": "0.141.1",
    "scikit-learn": "1.9.1",
    "xgboost": "3.4.1",
    "shap": "0.52.0",
    "numpy": "2.5.3"
  }
}
```

---

## Errors

Three handlers in `backend/main.py` normalise every failure to the same shape:

```json
{
  "error": "validation_error",
  "detail": "<description>"
}
```

| Status | `error` | Raised when |
|---|---|---|
| 422 | `validation_error` | Missing/extra feature, wrong type, or a value outside the training range |
| 4xx | `http_error` | Unmatched route or other Starlette HTTP exception |
| 500 | `internal_error` | Unhandled server-side exception |

**Example** — `baseline value` pushed above its training maximum:

`HTTP 422`

```json
{
  "error": "validation_error",
  "detail": "[{'type': 'less_than_equal', 'loc': ('body', 'baseline value'), 'msg': 'Input should be less than or equal to 160', 'input': 9999.0, 'ctx': {'le': 160.0}}] ...(truncated)"
}
```

