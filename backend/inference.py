"""Inference + SHAP logic, initialised once at startup.

The InferenceEngine holds the primary model (ensemble_softmax) and a
KernelExplainer built over a kmeans summary of the training set. It is created
in main.py's lifespan and reused for every request -- models and the explainer
are never rebuilt per call.
"""

import time
import warnings

warnings.filterwarnings(
    "ignore", message="The `probability` parameter was deprecated", category=FutureWarning
)
warnings.filterwarnings(
    "ignore", message="X does not have valid feature names", category=UserWarning
)

import numpy as np
import pandas as pd
import shap

from artifacts import load_model, load_x_train
from constants import CLASS_NAMES, FEATURES

PRIMARY_MODEL = "ensemble_softmax"
N_BACKGROUND = 25
NSAMPLES = 100


class InferenceEngine:
    def __init__(self, model_name: str = PRIMARY_MODEL):
        self.model_name = model_name
        self.model = load_model(model_name)
        background = shap.kmeans(load_x_train(), N_BACKGROUND)
        self.explainer = shap.KernelExplainer(self.model.predict_proba, background)
        self.expected_value = np.array(self.explainer.expected_value, dtype=float)
        self.class_names = CLASS_NAMES
        self.features = FEATURES

    # ---- helpers ----
    def _frame(self, rows: list[dict]) -> pd.DataFrame:
        return pd.DataFrame(rows, columns=FEATURES)

    def _shap(self, X: pd.DataFrame) -> np.ndarray:
        """Return SHAP array of shape (n, n_features, n_classes)."""
        arr = np.array(self.explainer.shap_values(X, nsamples=NSAMPLES, silent=True))
        return arr

    # ---- public API ----
    def predict_one(self, row: dict) -> dict:
        t0 = time.perf_counter()
        X = self._frame([row])
        proba = self.model.predict_proba(X)[0]
        pred = int(np.argmax(proba))
        shap_arr = self._shap(X)[0]  # (n_features, n_classes)
        elapsed = (time.perf_counter() - t0) * 1000.0

        shap_items = [
            {"feature": f, "value": float(row[f]), "shap_value": float(shap_arr[i, pred])}
            for i, f in enumerate(FEATURES)
        ]
        return {
            "predicted_class": pred,
            "predicted_label": CLASS_NAMES[pred],
            "probabilities": {CLASS_NAMES[c]: float(proba[c]) for c in range(len(CLASS_NAMES))},
            "confidence": float(proba[pred]),
            "shap_values": shap_items,
            "base_value": float(self.expected_value[pred]),
            "inference_time_ms": round(elapsed, 3),
        }

    def explain_one(self, row: dict) -> dict:
        t0 = time.perf_counter()
        X = self._frame([row])
        proba = self.model.predict_proba(X)[0]
        pred = int(np.argmax(proba))
        shap_arr = self._shap(X)[0]  # (n_features, n_classes)
        elapsed = (time.perf_counter() - t0) * 1000.0

        per_class = []
        for c, name in enumerate(CLASS_NAMES):
            items = [
                {"feature": f, "value": float(row[f]), "shap_value": float(shap_arr[i, c])}
                for i, f in enumerate(FEATURES)
            ]
            per_class.append({
                "class_label": name,
                "base_value": float(self.expected_value[c]),
                "shap_values": items,
            })
        return {
            "predicted_class": pred,
            "predicted_label": CLASS_NAMES[pred],
            "probabilities": {CLASS_NAMES[c]: float(proba[c]) for c in range(len(CLASS_NAMES))},
            "per_class": per_class,
            "inference_time_ms": round(elapsed, 3),
        }

    def predict_batch(self, rows: list[dict]) -> dict:
        t0 = time.perf_counter()
        X = self._frame(rows)
        proba = self.model.predict_proba(X)
        preds = np.argmax(proba, axis=1)
        elapsed = (time.perf_counter() - t0) * 1000.0

        predictions = []
        summary = {name: 0 for name in CLASS_NAMES}
        for i, p in enumerate(preds):
            p = int(p)
            summary[CLASS_NAMES[p]] += 1
            predictions.append({
                "index": i,
                "predicted_class": p,
                "predicted_label": CLASS_NAMES[p],
                "probabilities": {CLASS_NAMES[c]: float(proba[i, c]) for c in range(len(CLASS_NAMES))},
                "confidence": float(proba[i, p]),
            })
        return {
            "n": len(rows),
            "predictions": predictions,
            "class_summary": summary,
            "inference_time_ms": round(elapsed, 3),
        }
