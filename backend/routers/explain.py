"""Explainability and demo/metadata endpoints."""

from fastapi import APIRouter, Request
from scipy.stats import spearmanr

import artifacts
from constants import FEATURES
from feature_meta import FEATURE_META, GROUP_ORDER
from schemas import (
    CTGFeatures,
    ExampleCase,
    ExamplesResponse,
    ExplainResponse,
    FeatureMeta,
    FeaturesResponse,
    GlobalExplainResponse,
    features_to_row,
)

router = APIRouter(tags=["explain"])


@router.post("/explain", response_model=ExplainResponse)
def explain(features: CTGFeatures, request: Request) -> ExplainResponse:
    """SHAP values for all three classes so the UI can toggle between them."""
    engine = request.app.state.engine
    result = engine.explain_one(features_to_row(features))
    return ExplainResponse(**result)


@router.get("/explain/global", response_model=GlobalExplainResponse)
def explain_global() -> GlobalExplainResponse:
    """Global feature ranking (KernelExplainer) vs TreeExplainer, with Spearman rho."""
    kernel = artifacts.shap_ranking()
    tree = artifacts.tree_ranking()

    kern_imp = {r["feature"]: r["overall_mean_abs_shap"] for r in kernel}
    tree_imp = {r["feature"]: r["overall_mean_abs_shap"] for r in tree}
    kv = [kern_imp[f] for f in FEATURES]
    tv = [tree_imp[f] for f in FEATURES]
    rho, pval = spearmanr(kv, tv)

    kern_order = [r["feature"] for r in kernel]
    tree_order = [r["feature"] for r in tree]
    top10 = [
        {"rank": str(i + 1), "kernel": kern_order[i], "tree": tree_order[i]}
        for i in range(10)
    ]
    return GlobalExplainResponse(
        kernel_ranking=kernel,
        tree_ranking=tree,
        top10_comparison=top10,
        spearman_rho=float(rho),
        spearman_p_value=float(pval),
    )


@router.get("/examples", response_model=ExamplesResponse)
def examples() -> ExamplesResponse:
    """Three cached demo cases (Normal / Suspect / Pathological)."""
    cases = artifacts.example_cases()
    out = []
    for name in ["Normal", "Suspect", "Pathological"]:
        if name not in cases:
            continue
        c = cases[name]
        out.append(ExampleCase(
            name=name,
            feature_values={f: float(v) for f, v in c["feature_values"].items()},
            true_label=c["true_label"],
            predicted_label=c["predicted_label"],
            probabilities={k: float(v) for k, v in c["probabilities"].items()},
        ))
    return ExamplesResponse(examples=out)


@router.get("/features", response_model=FeaturesResponse)
def features() -> FeaturesResponse:
    """Metadata for all 21 features so the frontend can build its form."""
    stats = artifacts.feature_stats()
    items = []
    for feat in FEATURES:
        m = FEATURE_META[feat]
        s = stats[feat]
        items.append(FeatureMeta(
            name=feat,
            label=m["label"],
            description=m["description"],
            unit=m["unit"],
            min=s["min"],
            max=s["max"],
            median=s["median"],
            group=m["group"],
        ))
    return FeaturesResponse(groups=GROUP_ORDER, features=items)
