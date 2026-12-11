"""SHAP global & per-prediction explainability plus evaluation diagnostic plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.pipeline import Pipeline

from data.schemas import FeatureContribution


def _clean_feature_names(pipeline: Pipeline, n_cols: int) -> list[str]:
    pre = pipeline.named_steps.get("preprocess")
    if pre is not None and hasattr(pre, "get_feature_names_out"):
        raw = pre.get_feature_names_out()
        return [str(n).split("__", 1)[-1] for n in raw]
    return [f"feature_{i}" for i in range(n_cols)]


def _transform(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    pre = pipeline.named_steps.get("preprocess")
    mat = pre.transform(X) if pre is not None else X.to_numpy(dtype=float)
    return mat.toarray() if hasattr(mat, "toarray") else np.asarray(mat, dtype=float)


def _extract_positive_shap(raw_vals: Any, n_rows: int, n_cols: int) -> np.ndarray:
    if isinstance(raw_vals, list):
        arr = np.asarray(raw_vals[-1], dtype=float)
    else:
        arr = np.asarray(raw_vals, dtype=float)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape != (n_rows, n_cols):
        arr = arr.reshape(n_rows, n_cols)
    return arr


def _compute_shap_matrix(
    pipeline: Pipeline,
    X_explain: pd.DataFrame,
    X_background: pd.DataFrame | None = None,
) -> tuple[np.ndarray, list[str]]:
    model = pipeline.named_steps["model"]
    X_proc = _transform(pipeline, X_explain)
    names = _clean_feature_names(pipeline, X_proc.shape[1])

    if isinstance(model, LogisticRegression):
        bg = _transform(pipeline, X_background) if X_background is not None else X_proc
        explainer = shap.LinearExplainer(model, bg)
        raw_vals = explainer.shap_values(X_proc)
        return _extract_positive_shap(raw_vals, X_proc.shape[0], X_proc.shape[1]), names

    try:
        explainer = shap.TreeExplainer(model)
        raw_vals = explainer.shap_values(X_proc)
        return _extract_positive_shap(raw_vals, X_proc.shape[0], X_proc.shape[1]), names
    except Exception:
        bg = (
            _transform(pipeline, X_background.iloc[:50])
            if X_background is not None
            else X_proc[:20]
        )
        explainer = shap.KernelExplainer(lambda z: model.predict_proba(z)[:, 1], bg)
        raw_vals = explainer.shap_values(X_proc, silent=True)
        return _extract_positive_shap(raw_vals, X_proc.shape[0], X_proc.shape[1]), names


def compute_global_shap(
    pipeline: Pipeline,
    X_sample: pd.DataFrame,
    out_plot_path: Path | None = None,
) -> dict[str, float]:
    """Compute mean(|SHAP|) global feature importance and optionally save a bar plot."""
    sample = X_sample.iloc[: min(200, len(X_sample))]
    shap_mat, names = _compute_shap_matrix(pipeline, sample, X_background=sample)
    mean_abs = np.mean(np.abs(shap_mat), axis=0)
    importance = {
        name: round(float(val), 6)
        for name, val in sorted(
            zip(names, mean_abs, strict=True), key=lambda kv: kv[1], reverse=True
        )
    }

    if out_plot_path is not None:
        out_plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 4))
        items = list(importance.items())[:10][::-1]
        ax.barh([k for k, _ in items], [v for _, v in items], color="#38bdf8")
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title("Global Feature Importance (SHAP)")
        fig.tight_layout()
        fig.savefig(out_plot_path, dpi=120)
        plt.close(fig)

    return importance


def compute_top_shap_drivers(
    pipeline: Pipeline,
    row_df: pd.DataFrame,
    top_k: int = 3,
) -> list[FeatureContribution]:
    """Return top-k positive/negative SHAP drivers for a single prediction row."""
    shap_mat, names = _compute_shap_matrix(pipeline, row_df)
    row_vals = shap_mat[0]
    transformed = _transform(pipeline, row_df)[0]

    # Map original input values when available, else transformed value
    raw_row = row_df.iloc[0].to_dict()
    indexed = sorted(
        range(len(names)),
        key=lambda i: abs(float(row_vals[i])),
        reverse=True,
    )[:top_k]

    drivers: list[FeatureContribution] = []
    for idx in indexed:
        fname = names[idx]
        sval = float(row_vals[idx])
        orig_val = raw_row[fname] if fname in raw_row else round(float(transformed[idx]), 4)
        drivers.append(
            FeatureContribution(
                feature=fname,
                value=orig_val,
                shap_value=round(sval, 6),
                direction="positive" if sval >= 0 else "negative",
            )
        )
    return drivers


def save_diagnostic_plots(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    out_dir: Path,
) -> dict[str, Path]:
    """Generate confusion matrix and ROC curve PNGs for MLflow logging."""
    out_dir.mkdir(parents=True, exist_ok=True)
    preds = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]

    cm_path = out_dir / "confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, preds, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Holdout Confusion Matrix")
    fig.tight_layout()
    fig.savefig(cm_path, dpi=120)
    plt.close(fig)

    roc_path = out_dir / "roc_curve.png"
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, proba, ax=ax)
    ax.set_title("Holdout ROC Curve")
    fig.tight_layout()
    fig.savefig(roc_path, dpi=120)
    plt.close(fig)

    return {"confusion_matrix": cm_path, "roc_curve": roc_path}
