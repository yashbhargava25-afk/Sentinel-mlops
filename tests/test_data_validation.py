"""Data generation, split determinism, schema, and data quality gate tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.generator import generate_dataset, split_dataset
from data.schemas import PredictionRequest
from data.validation import DataValidationError, validate_dataframe
from mlpipe.config import get_settings


def test_dataset_generation_is_deterministic(workspace_dir):
    a = generate_dataset(n_samples=300, seed=7)
    b = generate_dataset(n_samples=300, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_split_is_deterministic_and_stratified(workspace_dir):
    df = generate_dataset(n_samples=600, seed=3)
    Xtr1, Xte1, ytr1, yte1 = split_dataset(df, test_size=0.25, seed=99)
    Xtr2, Xte2, ytr2, yte2 = split_dataset(df, test_size=0.25, seed=99)

    assert list(Xte1.index) == list(Xte2.index)
    assert len(Xte1) == 150
    assert abs(ytr1.mean() - yte1.mean()) < 0.05


def test_validation_passes_on_clean_data(workspace_dir, tmp_path):
    df = generate_dataset(n_samples=300, seed=11)
    report_file = tmp_path / "val_report.json"
    report = validate_dataframe(df, require_target=True, report_path=report_file)
    assert report.passed is True
    assert report_file.exists()
    assert report.dataset_sha256 is not None


def test_validation_fails_on_null_spike_and_out_of_range(workspace_dir, tmp_path):
    df = generate_dataset(n_samples=200, seed=12).copy()
    df.loc[:50, "num_0"] = np.nan
    df.loc[60, "num_1"] = 999.0  # outside [-20, 20]
    report_file = tmp_path / "bad_report.json"
    with pytest.raises(DataValidationError) as exc_info:
        validate_dataframe(df, require_target=True, report_path=report_file)
    assert exc_info.value.report.passed is False
    assert report_file.exists()
    assert any("null rate" in e for e in exc_info.value.report.errors)
    assert any("outside" in e for e in exc_info.value.report.errors)


def test_validation_fails_on_class_imbalance_and_bad_segment(workspace_dir):
    cfg = get_settings()
    df = generate_dataset(n_samples=200, seed=13).copy()
    df[cfg.data.target] = 0
    df.loc[0, cfg.data.target] = 1  # 0.5% positive rate < 10%
    df.loc[0, "segment"] = "Z"

    with pytest.raises(DataValidationError) as exc_info:
        validate_dataframe(df, require_target=True)
    errs = " | ".join(exc_info.value.report.errors)
    assert "unknown categories" in errs
    assert "positive rate" in errs


def test_prediction_request_rejects_non_finite_and_invalid_segment(workspace_dir):
    with pytest.raises(ValueError):
        PredictionRequest(
            num_0=float("nan"), num_1=0.0, num_2=0.0, num_3=0.0, num_4=0.0, num_5=0.0, segment="A"
        )
    with pytest.raises(ValueError):
        PredictionRequest(
            num_0=0.0, num_1=0.0, num_2=0.0, num_3=0.0, num_4=0.0, num_5=0.0, segment="Z"
        )
