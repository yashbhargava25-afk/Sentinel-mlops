"""Pydantic schemas for inference requests, responses, and validation reports."""

from __future__ import annotations

import math
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field, field_validator

from mlpipe.config import get_settings


class PredictionRequest(BaseModel):
    """Schema for a single prediction request validated at the API edge."""

    num_0: float = Field(..., description="Numeric feature 0")
    num_1: float = Field(..., description="Numeric feature 1")
    num_2: float = Field(..., description="Numeric feature 2")
    num_3: float = Field(..., description="Numeric feature 3")
    num_4: float = Field(..., description="Numeric feature 4")
    num_5: float = Field(..., description="Numeric feature 5")
    segment: Literal["A", "B", "C", "D"] = Field(
        ..., description="Categorical segment: one of A, B, C, D"
    )

    @field_validator("num_0", "num_1", "num_2", "num_3", "num_4", "num_5")
    @classmethod
    def _must_be_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Feature value must be a finite float (not NaN or Inf)")
        return float(v)

    def to_frame(self) -> pd.DataFrame:
        features = get_settings().data.features
        return pd.DataFrame([{f: getattr(self, f) for f in features}])[features]

    model_config = {
        "json_schema_extra": {
            "example": {
                "num_0": 0.5,
                "num_1": -1.2,
                "num_2": 0.3,
                "num_3": 2.1,
                "num_4": -0.7,
                "num_5": 1.0,
                "segment": "A",
            }
        }
    }


class BatchPredictionRequest(BaseModel):
    """Schema for JSON batch prediction scoring."""

    records: list[PredictionRequest] = Field(..., min_length=1, max_length=1000)


class FeatureContribution(BaseModel):
    """Single-feature SHAP contribution for explainable predictions."""

    feature: str
    value: Any
    shap_value: float
    direction: Literal["positive", "negative"]


class ShadowResult(BaseModel):
    """Shadow model prediction captured alongside the primary response."""

    model_version: str
    model_alias: str
    prediction: int
    probability: float


class PredictionResponse(BaseModel):
    """Schema for an explainable, OOD-aware prediction response."""

    request_id: str
    prediction: int
    probability: float
    raw_probability: float
    model_version: str
    model_alias: str
    is_ood: bool = False
    ood_score: float = 0.0
    confidence_penalty_applied: bool = False
    top_drivers: list[FeatureContribution] = Field(default_factory=list)
    shadow_prediction: ShadowResult | None = None
    latency_ms: float


class BatchPredictionResponse(BaseModel):
    """Schema for batch prediction output."""

    request_id: str
    count: int
    model_version: str
    model_alias: str
    ood_count: int
    latency_ms: float
    predictions: list[PredictionResponse]


class ModelAliasSummary(BaseModel):
    """Metadata summary for a registered model alias (@champion or @challenger)."""

    alias: str
    version: str
    estimator: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    sha256_verified: bool = False
    manifest_sha256: str | None = None


class ModelInfoResponse(BaseModel):
    """Active registry metadata exposed by GET /api/v1/model/info."""

    registered_model_name: str
    champion: ModelAliasSummary | None = None
    challenger: ModelAliasSummary | None = None
    canary_weight: float
    shadow_mode: bool
    feature_schema: dict[str, Any]


class DataValidationReport(BaseModel):
    """Structured output of the automated data quality gate."""

    passed: bool
    n_rows: int
    n_columns: int
    positive_rate: float | None = None
    null_rates: dict[str, float] = Field(default_factory=dict)
    out_of_range_counts: dict[str, int] = Field(default_factory=dict)
    invalid_segments: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    dataset_sha256: str | None = None
