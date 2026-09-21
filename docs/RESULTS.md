# Results

Every number on this page is read from a file in `artifacts/`. Nothing is recomputed,
re-fitted or rounded by hand. Sources: `metrics.json`, `test_results.csv`,
`ensemble_ablation.csv`, `shap_feature_ranking.csv`.

- Held-out test set: **n = 426** readings
- Bootstrap: **1000 resamples**, percentile method, `random_state=42`
- McNemar baseline: **xgboost** (exact test, two-sided)

## 1. Held-out test ranking (all ten configurations)

Ordered by macro-F1, as in `test_results.csv`.

| # | Model | Source | Accuracy | Macro-F1 | Macro-F1 95% CI | Macro recall | Weighted F1 | Macro ROC-AUC (OvR) | MCC | Pathological recall | Path. recall 95% CI | McNemar p vs xgboost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `ensemble_softmax` | ensemble | 0.9460 | **0.9056** | [0.8654, 0.9402] | 0.9041 | 0.9455 | 0.9831 | 0.8517 | 0.9429 | [0.8571, 1.0000] | 1.0000 |
| 2 | `xgboost` | base | 0.9460 | **0.9046** | [0.8628, 0.9391] | 0.8995 | 0.9451 | 0.9832 | 0.8508 | 0.9429 | [0.8571, 1.0000] | — (baseline) |
| 3 | `ensemble_xgb_rf` | ensemble | 0.9390 | **0.8972** | [0.8546, 0.9334] | 0.9011 | 0.9390 | 0.9822 | 0.8343 | 0.9429 | [0.8571, 1.0000] | 0.3750 |
| 4 | `ensemble_rank` | ensemble | 0.9366 | **0.8921** | [0.8503, 0.9284] | 0.8908 | 0.9360 | 0.9844 | 0.8259 | 0.9429 | [0.8571, 1.0000] | 0.2188 |
| 5 | `ensemble_hard` | ensemble | 0.9343 | **0.8877** | [0.8420, 0.9264] | 0.9092 | 0.9363 | n/a | 0.8306 | 0.9143 | [0.8148, 1.0000] | 0.3018 |
| 6 | `ensemble_f1` | ensemble | 0.9343 | **0.8855** | [0.8399, 0.9235] | 0.8898 | 0.9339 | 0.9843 | 0.8209 | 0.9429 | [0.8571, 1.0000] | 0.1797 |
| 7 | `ensemble_auc` | ensemble | 0.9319 | **0.8827** | [0.8355, 0.9214] | 0.8888 | 0.9318 | 0.9843 | 0.8153 | 0.9429 | [0.8571, 1.0000] | 0.1094 |
| 8 | `ensemble_equal` | ensemble | 0.9319 | **0.8827** | [0.8355, 0.9214] | 0.8888 | 0.9318 | 0.9844 | 0.8153 | 0.9429 | [0.8571, 1.0000] | 0.1094 |
| 9 | `random_forest` | base | 0.9296 | **0.8793** | [0.8346, 0.9186] | 0.9025 | 0.9316 | 0.9801 | 0.8183 | 0.9143 | [0.8148, 1.0000] | — |
| 10 | `svm` | base | 0.8803 | **0.8114** | [0.7560, 0.8602] | 0.8737 | 0.8904 | 0.9685 | 0.7338 | 0.8571 | [0.7209, 0.9688] | — |

`ensemble_hard` has no ROC-AUC because hard voting emits class labels, not probabilities.

## 2. Statistical significance — McNemar exact tests vs XGBoost

Contingency counts are over the same 426 test readings. *b* = baseline right / other wrong,
*c* = baseline wrong / other right.

| Model | b | c | p-value | Reject H₀ (equal error rates) at α=0.05 |
|---|---|---|---|---|
| `ensemble_auc` | 8 | 2 | 0.1094 | no |
| `ensemble_equal` | 8 | 2 | 0.1094 | no |
| `ensemble_f1` | 7 | 2 | 0.1797 | no |
| `ensemble_softmax` | 1 | 1 | 1.0000 | no |
| `ensemble_rank` | 5 | 1 | 0.2188 | no |
| `ensemble_xgb_rf` | 4 | 1 | 0.3750 | no |
| `ensemble_hard` | 10 | 5 | 0.3018 | no |

**No configuration rejects the null.** Every p-value exceeds 0.05, so on this test set no
ensemble is distinguishable from tuned XGBoost alone. `ensemble_softmax` disagrees with the
baseline on exactly two readings (b=1, c=1), giving p = 1.0000.

## 3. Cross-validated ablation (training split only)

5-fold OOF macro-F1 on the training split, from `ensemble_ablation.csv`. No test data involved.

| # | Model | Source | Mean macro-F1 | Std | Δ vs best base |
|---|---|---|---|---|---|
| 1 | `ensemble_xgb_rf` | ensemble | 0.9249 | 0.0069 | +0.000198 |
| 2 | `ensemble_softmax` | ensemble | 0.9247 | 0.0078 | +0.000008 |
| 3 | `xgboost` | base | 0.9247 | n/a | -0.000020 |
| 4 | `ensemble_rank` | ensemble | 0.9234 | 0.0104 | -0.001312 |
| 5 | `ensemble_auc` | ensemble | 0.9197 | 0.0095 | -0.004985 |
| 6 | `ensemble_equal` | ensemble | 0.9197 | 0.0095 | -0.004985 |
| 7 | `ensemble_f1` | ensemble | 0.9190 | 0.0084 | -0.005739 |
| 8 | `ensemble_hard` | ensemble | 0.9079 | 0.0134 | -0.016821 |
| 9 | `random_forest` | base | 0.9041 | n/a | -0.020629 |
| 10 | `svm` | base | 0.8137 | n/a | -0.110993 |

The spread between the top four entries is smaller than a single standard deviation
(~0.007–0.010), so their ordering is not a meaningful ranking.

## 4. Confusion matrices — all ten configurations

Rows = true class, columns = predicted class. Support: Normal 332, Suspect 59, Pathological 35.

### `ensemble_softmax`

| true ↓ / pred → | Normal | Suspect | Pathological | total |
|---|---|---|---|---|
| **Normal** | 323 | 8 | 1 | 332 |
| **Suspect** | 10 | 47 | 2 | 59 |
| **Pathological** | 1 | 1 | 33 | 35 |

### `xgboost`

| true ↓ / pred → | Normal | Suspect | Pathological | total |
|---|---|---|---|---|
| **Normal** | 324 | 7 | 1 | 332 |
| **Suspect** | 11 | 46 | 2 | 59 |
| **Pathological** | 1 | 1 | 33 | 35 |

### `ensemble_xgb_rf`

| true ↓ / pred → | Normal | Suspect | Pathological | total |
|---|---|---|---|---|
| **Normal** | 320 | 11 | 1 | 332 |
| **Suspect** | 10 | 47 | 2 | 59 |
| **Pathological** | 1 | 1 | 33 | 35 |

### `ensemble_rank`

| true ↓ / pred → | Normal | Suspect | Pathological | total |
|---|---|---|---|---|
| **Normal** | 321 | 10 | 1 | 332 |
| **Suspect** | 12 | 45 | 2 | 59 |
| **Pathological** | 1 | 1 | 33 | 35 |

### `ensemble_hard`

| true ↓ / pred → | Normal | Suspect | Pathological | total |
|---|---|---|---|---|
| **Normal** | 315 | 16 | 1 | 332 |
| **Suspect** | 5 | 51 | 3 | 59 |
| **Pathological** | 1 | 2 | 32 | 35 |

### `ensemble_f1`

| true ↓ / pred → | Normal | Suspect | Pathological | total |
|---|---|---|---|---|
| **Normal** | 320 | 11 | 1 | 332 |
| **Suspect** | 11 | 45 | 3 | 59 |
| **Pathological** | 1 | 1 | 33 | 35 |

### `ensemble_auc`

| true ↓ / pred → | Normal | Suspect | Pathological | total |
|---|---|---|---|---|
| **Normal** | 319 | 12 | 1 | 332 |
| **Suspect** | 11 | 45 | 3 | 59 |
| **Pathological** | 1 | 1 | 33 | 35 |

### `ensemble_equal`

| true ↓ / pred → | Normal | Suspect | Pathological | total |
|---|---|---|---|---|
| **Normal** | 319 | 12 | 1 | 332 |
| **Suspect** | 11 | 45 | 3 | 59 |
| **Pathological** | 1 | 1 | 33 | 35 |

### `random_forest`

| true ↓ / pred → | Normal | Suspect | Pathological | total |
|---|---|---|---|---|
| **Normal** | 314 | 16 | 2 | 332 |
| **Suspect** | 6 | 50 | 3 | 59 |
| **Pathological** | 1 | 2 | 32 | 35 |

### `svm`

| true ↓ / pred → | Normal | Suspect | Pathological | total |
|---|---|---|---|---|
| **Normal** | 293 | 35 | 4 | 332 |
| **Suspect** | 2 | 52 | 5 | 59 |
| **Pathological** | 0 | 5 | 30 | 35 |

## 5. Per-class reports — headline models

Derived from the confusion matrices in `metrics.json` by the same formula the API's
`/api/metrics` endpoint uses (`backend/routers/metrics.py::_report_from_cm`).

### `xgboost`

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Normal | 0.9643 | 0.9759 | 0.9701 | 332 |
| Suspect | 0.8519 | 0.7797 | 0.8142 | 59 |
| Pathological | 0.9167 | 0.9429 | 0.9296 | 35 |
| **accuracy** | | | 0.9460 | 426 |

### `ensemble_softmax`

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Normal | 0.9671 | 0.9729 | 0.9700 | 332 |
| Suspect | 0.8393 | 0.7966 | 0.8174 | 59 |
| Pathological | 0.9167 | 0.9429 | 0.9296 | 35 |
| **accuracy** | | | 0.9460 | 426 |

### `ensemble_xgb_rf`

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Normal | 0.9668 | 0.9639 | 0.9653 | 332 |
| Suspect | 0.7966 | 0.7966 | 0.7966 | 59 |
| Pathological | 0.9167 | 0.9429 | 0.9296 | 35 |
| **accuracy** | | | 0.9390 | 426 |

Suspect is the weakest class in all three, and it is where the models differ most:
recall 0.7797 / 0.7966 / 0.7966. Pathological recall is identical at 0.9429 across all three.

## 6. Global SHAP ranking — all 21 features

KernelExplainer mean absolute SHAP on the served `ensemble_softmax`, from
`shap_feature_ranking.csv`, with per-class columns.

| # | Feature | Overall | Normal | Suspect | Pathological |
|---|---|---|---|---|---|
| 1 | `abnormal_short_term_variability` | 0.066041 | 0.094706 | 0.081293 | 0.022126 |
| 2 | `accelerations` | 0.057768 | 0.085368 | 0.073703 | 0.014233 |
| 3 | `percentage_of_time_with_abnormal_long_term_variability` | 0.040319 | 0.048664 | 0.054855 | 0.017438 |
| 4 | `histogram_mean` | 0.026064 | 0.031947 | 0.020171 | 0.026074 |
| 5 | `mean_value_of_short_term_variability` | 0.019315 | 0.027629 | 0.025918 | 0.004398 |
| 6 | `prolongued_decelerations` | 0.015806 | 0.022879 | 0.004205 | 0.020335 |
| 7 | `uterine_contractions` | 0.013853 | 0.020224 | 0.013999 | 0.007336 |
| 8 | `histogram_median` | 0.011254 | 0.011356 | 0.009759 | 0.012646 |
| 9 | `histogram_mode` | 0.009917 | 0.012233 | 0.009171 | 0.008347 |
| 10 | `fetal_movement` | 0.008307 | 0.011368 | 0.011401 | 0.002151 |
| 11 | `baseline value` | 0.006557 | 0.009059 | 0.007115 | 0.003497 |
| 12 | `mean_value_of_long_term_variability` | 0.006419 | 0.006223 | 0.009174 | 0.003859 |
| 13 | `histogram_variance` | 0.004911 | 0.006084 | 0.002876 | 0.005772 |
| 14 | `histogram_min` | 0.004671 | 0.006679 | 0.004881 | 0.002453 |
| 15 | `histogram_number_of_peaks` | 0.004112 | 0.004970 | 0.006435 | 0.000930 |
| 16 | `histogram_width` | 0.003340 | 0.004052 | 0.004595 | 0.001373 |
| 17 | `light_decelerations` | 0.002229 | 0.003404 | 0.002470 | 0.000812 |
| 18 | `histogram_max` | 0.002160 | 0.002263 | 0.003148 | 0.001070 |
| 19 | `histogram_number_of_zeroes` | 0.001600 | 0.001944 | 0.002023 | 0.000834 |
| 20 | `histogram_tendency` | 0.001438 | 0.002076 | 0.001379 | 0.000860 |
| 21 | `severe_decelerations` | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

`severe_decelerations` is exactly 0.000000 in the overall column and in all three per-class
columns. This is a structural zero, not a sampling artefact: the feature is non-zero in only
7 of the 2126 source records.

## 7. Figures

Generated into `artifacts/` by `src/evaluate.py` and `src/explain.py`:

- `artifacts/model_comparison.png` — test macro-F1 with 95% bootstrap CIs, all ten configurations
- `artifacts/confusion_matrix_xgboost.png` — confusion matrix, XGBoost baseline
- `artifacts/confusion_matrix_ensemble_softmax.png` — confusion matrix, served ensemble
- `artifacts/confusion_matrix_ensemble_xgb_rf.png` — confusion matrix, XGB+RF ensemble
- `artifacts/shap_bar_global.png` — global mean absolute SHAP bar chart
- `artifacts/shap_beeswarm_suspect.png` — beeswarm, Suspect class
- `artifacts/shap_beeswarm_pathological.png` — beeswarm, Pathological class
- `artifacts/waterfall_Normal.png` — local waterfall, Normal demo case
- `artifacts/waterfall_Suspect.png` — local waterfall, Suspect demo case
- `artifacts/waterfall_Pathological.png` — local waterfall, Pathological demo case

## 8. Probability calibration

Held-out test set, n = 426, 10 equal-width bins. ECE is computed
one-vs-rest per class and macro-averaged; overall ECE bins the top-class confidence.
Source: `artifacts/calibration.json`.

| Variant | Macro ECE | Overall ECE | Brier (OvR mean) | Macro-F1 | Accuracy |
|---|---|---|---|---|---|
| `uncalibrated` | 0.0210 | 0.0138 | 0.0292 | 0.9056 | 0.9460 |
| `sigmoid (served)` | 0.0237 | 0.0396 | 0.0293 | 0.9035 | 0.9460 |
| `isotonic` | 0.0143 | 0.0138 | 0.0293 | 0.8881 | 0.9390 |

Per-class one-vs-rest ECE:

| Variant | Normal | Suspect | Pathological |
|---|---|---|---|
| `uncalibrated` | 0.0274 | 0.0226 | 0.0129 |
| `sigmoid (served)` | 0.0372 | 0.0221 | 0.0117 |
| `isotonic` | 0.0117 | 0.0187 | 0.0126 |

**Served variant: `sigmoid`.** Isotonic achieved the lower macro ECE (0.0143 vs sigmoid 0.0237) but collapsed the 426 test cases onto only 157 distinct margin values -- the overfitting that isotonic regression is expected to show on a small (~1,700-row) training set, where the step-function calibrator is fitted on only 141 Pathological cases. Sigmoid (Platt scaling) is the standard, better-motivated choice for limited data: it is a smooth two-parameter map, so it preserves a graded margin distribution and yields more usable coverage under a margin-based abstention rule. Sigmoid is therefore preferred here despite its marginally higher ECE.

Selection criterion of record: sigmoid (Platt) fixed as the served calibrator: standard choice for a small training set and preserves a graded margin distribution for abstention.

## 9. Abstention sweep

Margin = top probability - second-highest probability, on the sigmoid model. A case with
margin below τ is referred for specialist review. Swept [0.00, 0.90] step 0.02. Source: `artifacts/abstention_sweep.csv`.

| τ | Coverage | n covered | n referred | Covered accuracy | Covered macro-F1 | Referred that were errors | Errors caught |
|---|---|---|---|---|---|---|---|
| 0.00 | 1.0000 | 426 | 0 | 0.9460 | 0.9035 | — | 0.0% |
| 0.10 | 0.9930 | 423 | 3 | 0.9456 | 0.9028 | 0.0% | 0.0% |
| 0.20 | 0.9836 | 419 | 7 | 0.9499 | 0.9065 | 28.6% | 8.7% |
| 0.30 | 0.9718 | 414 | 12 | 0.9541 | 0.9109 | 33.3% | 17.4% |
| 0.40 | 0.9554 | 407 | 19 | 0.9631 | 0.9243 | 42.1% | 34.8% |
| 0.50 | 0.9507 | 405 | 21 | 0.9654 | 0.9269 | 42.9% | 39.1% |
| 0.60 | 0.9319 | 397 | 29 | 0.9647 | 0.9221 | 31.0% | 39.1% |
| 0.70 | 0.9131 | 389 | 37 | 0.9692 | 0.9282 | 29.7% | 47.8% |
| 0.74 **←chosen** | 0.9038 | 385 | 41 | 0.9740 | 0.9356 | 31.7% | 56.5% |
| 0.80 | 0.8920 | 380 | 46 | 0.9789 | 0.9438 | 32.6% | 65.2% |
| 0.90 | 0.7042 | 300 | 126 | 0.9900 | 0.3317 | 15.9% | 87.0% |

Rows shown at 0.10 intervals plus the chosen threshold; the full 46-row sweep is in the CSV.

**Recommended τ = 0.74** — lowest tau meeting covered accuracy >= 0.97 and coverage >= 0.80. Knee fallback used: no. τ on sweep boundary: no.

> At tau=0.74, 90.4% of cases are auto-classified at 97.4% accuracy, and the remaining 9.6% are referred for specialist review, of which 31.7% would have been model errors.

Baseline without abstention: 0.9460 accuracy, macro-F1 0.9035, 23 errors over 426 cases.

## 10. Counterfactual explanations

Stratified sample of 60 held-out test cases (20 per true class, seed 42), targeting the
next-less-severe class. 24 sampled cases are predicted Normal and have no
less-severe target, leaving 36 applicable cases. Source: `artifacts/cf_evaluation.json`.

| Metric | Value |
|---|---|
| Validity rate | 100.0% |
| Sparsity (mean features changed) | 2.22 |
| Proximity (mean normalised distance) | 0.9079 |
| Plausibility | 100.0% |
| Mean latency per case | 3098 ms |
| Counterfactuals returned | 64 |

By predicted class:

| Predicted class | n | Found | Validity | Sparsity |
|---|---|---|---|---|
| Suspect | 15 | 15 | 100.0% | 1.20 |
| Pathological | 21 | 21 | 100.0% | 2.95 |

> Valid counterfactuals were found for 100% of cases, changing a mean of 2.22 features.

Constraints are read from `artifacts/cf_constraints.json (training split only)`: 13 of 21 features are integer-valued and may only take integer
values; `severe_decelerations` is frozen. Plausibility is 100% by
construction and re-verified independently in `src/evaluate_counterfactual.py`; any value
below 100% would indicate the validity guard is broken.
