"""Automated data quality gate executed before training or batch scoring."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlpipe.config import get_settings

from .schemas import DataValidationReport


class DataValidationError(ValueError):
    """Raised when input data fails schema, null-rate, range, or balance checks."""

    def __init__(self, report: DataValidationReport):
        self.report = report
        super().__init__("; ".join(report.errors))


def dataframe_sha256(df: pd.DataFrame) -> str:
    """Deterministic SHA-256 digest of a DataFrame's CSV representation."""
    payload = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_dataframe(
    df: pd.DataFrame,
    require_target: bool = True,
    report_path: Path | None = None,
    raise_on_error: bool = True,
    min_rows: int | None = None,
) -> DataValidationReport:
    """Validate schema, null rates, numeric ranges, categorical domain, and class balance."""
    cfg = get_settings()
    vcfg = cfg.data.validation
    expected_cols = list(cfg.data.features) + ([cfg.data.target] if require_target else [])
    default_min = vcfg.min_rows if require_target else 1
    effective_min_rows = min_rows if min_rows is not None else default_min

    errors: list[str] = []
    warnings: list[str] = []
    null_rates: dict[str, float] = {}
    out_of_range_counts: dict[str, int] = {}
    invalid_segments: list[str] = []
    positive_rate: float | None = None

    if len(df) < effective_min_rows:
        errors.append(f"Row count {len(df)} is below minimum threshold {effective_min_rows}")

    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")

    extra_cols = [c for c in df.columns if c not in expected_cols]
    if extra_cols:
        warnings.append(f"Unexpected extra columns present: {extra_cols}")

    for col in [c for c in expected_cols if c in df.columns]:
        null_rate = float(df[col].isna().mean()) if len(df) > 0 else 1.0
        null_rates[col] = round(null_rate, 6)
        if null_rate > vcfg.max_null_rate:
            errors.append(
                f"Column '{col}' null rate {null_rate:.4f} exceeds max {vcfg.max_null_rate:.4f}"
            )

    for col in [c for c in cfg.data.numeric_features if c in df.columns]:
        series = pd.to_numeric(df[col], errors="coerce")
        non_numeric_nans = int(series.isna().sum() - df[col].isna().sum())
        if non_numeric_nans > 0:
            errors.append(f"Column '{col}' has {non_numeric_nans} non-numeric values")
        finite_vals = series.dropna()
        inf_count = int(np.isinf(finite_vals.to_numpy(dtype=float)).sum())
        if inf_count > 0:
            errors.append(f"Column '{col}' contains {inf_count} infinite values")
            finite_vals = finite_vals[np.isfinite(finite_vals)]

        oob = int(((finite_vals < vcfg.numeric_min) | (finite_vals > vcfg.numeric_max)).sum())
        out_of_range_counts[col] = oob
        if oob > 0:
            errors.append(
                f"Column '{col}' has {oob} values outside [{vcfg.numeric_min}, {vcfg.numeric_max}]"
            )

    cat_col = cfg.data.categorical_features[0]
    if cat_col in df.columns:
        observed = set(df[cat_col].dropna().astype(str).unique())
        allowed = set(cfg.data.segments)
        bad = sorted(observed - allowed)
        if bad:
            invalid_segments = bad
            errors.append(f"Column '{cat_col}' contains unknown categories: {bad}")

    target_col = cfg.data.target
    if require_target and target_col in df.columns:
        target_series = df[target_col].dropna()
        unique_targets = set(target_series.unique())
        if not unique_targets.issubset({0, 1}):
            errors.append(f"Target '{target_col}' has invalid labels: {sorted(unique_targets)}")
        elif len(target_series) > 0:
            positive_rate = float(target_series.mean())
            if not (vcfg.min_class_ratio <= positive_rate <= vcfg.max_class_ratio):
                errors.append(
                    f"Target positive rate {positive_rate:.4f} outside "
                    f"[{vcfg.min_class_ratio:.2f}, {vcfg.max_class_ratio:.2f}]"
                )

    report = DataValidationReport(
        passed=len(errors) == 0,
        n_rows=int(len(df)),
        n_columns=int(df.shape[1]),
        positive_rate=round(positive_rate, 6) if positive_rate is not None else None,
        null_rates=null_rates,
        out_of_range_counts=out_of_range_counts,
        invalid_segments=invalid_segments,
        errors=errors,
        warnings=warnings,
        dataset_sha256=dataframe_sha256(df),
    )

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")

    if not report.passed and raise_on_error:
        raise DataValidationError(report)

    return report
