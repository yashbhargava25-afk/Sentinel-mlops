"""Centralised, YAML-backed configuration validated via Pydantic settings."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_default_config_path() -> Path | None:
    env_path = os.environ.get("MLPIPE_CONFIG_PATH")
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p

    cwd_cfg = Path.cwd() / "configs" / "config.yaml"
    if cwd_cfg.exists():
        return cwd_cfg

    # Source-tree fallback (only when running directly from a checkout)
    repo_cfg = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"
    if repo_cfg.exists():
        return repo_cfg
    return None


class AppConfig(BaseModel):
    name: str = "sentinel-mlops"
    version: str = "0.2.0"
    random_seed: int = 42


class PathsConfig(BaseModel):
    data_dir: Path = Path("data")
    models_dir: Path = Path("models")
    tracking_dir: Path = Path("artifacts/tracking")
    artifacts_dir: Path = Path("artifacts")
    inference_store_path: Path = Path("artifacts/inference_store.db")
    audit_log_path: Path = Path("artifacts/security_audit.jsonl")
    drift_alerts_path: Path = Path("artifacts/drift_alerts.jsonl")


class DataValidationConfig(BaseModel):
    min_rows: int = 100
    max_null_rate: float = 0.05
    numeric_min: float = -20.0
    numeric_max: float = 20.0
    min_class_ratio: float = 0.10
    max_class_ratio: float = 0.90


class DataConfig(BaseModel):
    n_samples: int = 4000
    test_size: float = 0.2
    numeric_features: list[str] = Field(default_factory=lambda: [f"num_{i}" for i in range(6)])
    categorical_features: list[str] = Field(default_factory=lambda: ["segment"])
    target: str = "target"
    segments: list[str] = Field(default_factory=lambda: ["A", "B", "C", "D"])
    validation: DataValidationConfig = Field(default_factory=DataValidationConfig)

    @property
    def features(self) -> list[str]:
        return list(self.numeric_features) + list(self.categorical_features)


class PromotionGatesConfig(BaseModel):
    min_roc_auc: float = 0.75
    min_f1: float = 0.65
    min_improvement: float = 0.0
    max_inference_latency_ms: float = 50.0
    max_model_size_mb: float = 100.0


class TrainingConfig(BaseModel):
    experiment_name: str = "mlpipe-benchmark"
    registered_model_name: str = "mlpipe-classifier"
    cv_folds: int = 3
    n_trials: int = 8
    tuner: str = "optuna"
    primary_metric: str = "roc_auc"
    promotion_gates: PromotionGatesConfig = Field(default_factory=PromotionGatesConfig)
    candidates: dict[str, dict[str, Any]] = Field(
        default_factory=lambda: {
            "logistic_regression": {"enabled": True, "C": [0.1, 1.0, 10.0], "max_iter": 1000},
            "random_forest": {
                "enabled": True,
                "n_estimators": [100, 200],
                "max_depth": [6, 10],
                "min_samples_split": [2, 5],
            },
            "hist_gradient_boosting": {
                "enabled": True,
                "max_iter": [100, 200],
                "max_depth": [4, 6],
                "learning_rate": [0.05, 0.1],
            },
            "xgboost": {
                "enabled": True,
                "n_estimators": [150, 250],
                "max_depth": [3, 5],
                "learning_rate": [0.05, 0.1],
                "subsample": [0.85, 1.0],
            },
        }
    )


class ServingConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = False
    decision_threshold: float = 0.5
    champion_alias: str = "champion"
    challenger_alias: str = "challenger"
    previous_alias: str = "previous"
    canary_weight: float = 0.10
    shadow_mode: bool = True
    max_batch_size: int = 1000
    ood_confidence_penalty: float = 0.5


class MonitoringConfig(BaseModel):
    n_bins: int = 10
    psi_moderate_threshold: float = 0.10
    psi_significant_threshold: float = 0.25
    ks_alpha: float = 0.05
    js_threshold: float = 0.10
    prediction_psi_threshold: float = 0.20
    min_inference_samples: int = 50
    inference_window_size: int = 500
    retrain_on_drift: bool = True
    drift_check_interval_seconds: int = 60


class SecurityConfig(BaseModel):
    auth_enabled: bool = True
    api_key_header: str = "X-API-Key"
    admin_api_key: str = "mlpipe-admin-dev-key"
    operator_api_key: str = "mlpipe-operator-dev-key"
    jwt_secret: str = "mlpipe-dev-jwt-secret-change-in-prod"
    jwt_algorithm: str = "HS256"
    rate_limit_requests: int = 120
    rate_limit_window_seconds: int = 60
    ood_contamination: float = 0.02
    verify_artifact_hashes: bool = True


class Settings(BaseSettings):
    """Top-level settings merging configs/config.yaml with MLPIPE_* env overrides."""

    model_config = SettingsConfigDict(
        env_prefix="MLPIPE_",
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore",
    )

    app_dir: Path = Field(default_factory=Path.cwd)
    tracking_uri: str | None = None
    retrain_webhook_url: str | None = None

    # Flat env-override convenience fields (for container/test ergonomics)
    data_dir: Path | None = None
    models_dir: Path | None = None
    tracking_dir: Path | None = None
    artifacts_dir: Path | None = None
    inference_store_path: Path | None = None
    audit_log_path: Path | None = None
    drift_alerts_path: Path | None = None
    random_seed: int | None = None
    n_samples: int | None = None
    min_roc_auc: float | None = None
    host: str | None = None
    port: int | None = None
    reload: bool | None = None
    canary_weight: float | None = None
    shadow_mode: bool | None = None
    auth_enabled: bool | None = None
    admin_api_key: str | None = None
    operator_api_key: str | None = None
    jwt_secret: str | None = None

    app: AppConfig = Field(default_factory=AppConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)

    @model_validator(mode="before")
    @classmethod
    def _load_yaml_defaults(cls, values: dict[str, Any]) -> dict[str, Any]:
        cfg_path = _find_default_config_path()
        if cfg_path is not None:
            raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            for section in (
                "app",
                "paths",
                "data",
                "training",
                "serving",
                "monitoring",
                "security",
            ):
                if section in raw and section not in values:
                    values[section] = raw[section]
        return values

    @model_validator(mode="after")
    def _apply_overrides_and_resolve_paths(self) -> Settings:
        if self.random_seed is not None:
            self.app.random_seed = self.random_seed
        if self.n_samples is not None:
            self.data.n_samples = self.n_samples
        if self.min_roc_auc is not None:
            self.training.promotion_gates.min_roc_auc = self.min_roc_auc
        if self.host is not None:
            self.serving.host = self.host
        if self.port is not None:
            self.serving.port = self.port
        if self.reload is not None:
            self.serving.reload = self.reload
        if self.canary_weight is not None:
            self.serving.canary_weight = self.canary_weight
        if self.shadow_mode is not None:
            self.serving.shadow_mode = self.shadow_mode
        if self.auth_enabled is not None:
            self.security.auth_enabled = self.auth_enabled
        if self.admin_api_key is not None:
            self.security.admin_api_key = self.admin_api_key
        if self.operator_api_key is not None:
            self.security.operator_api_key = self.operator_api_key
        if self.jwt_secret is not None:
            self.security.jwt_secret = self.jwt_secret

        for field_name in (
            "data_dir",
            "models_dir",
            "tracking_dir",
            "artifacts_dir",
            "inference_store_path",
            "audit_log_path",
            "drift_alerts_path",
        ):
            override = getattr(self, field_name)
            p = Path(override) if override is not None else getattr(self.paths, field_name)
            if not p.is_absolute():
                p = (self.app_dir / p).resolve()
            setattr(self.paths, field_name, p)
            setattr(self, field_name, p)

        return self

    @property
    def dataset_path(self) -> Path:
        return self.paths.data_dir / "dataset.csv"

    @property
    def resolved_tracking_uri(self) -> str:
        if self.tracking_uri:
            return self.tracking_uri
        db_path = (self.paths.tracking_dir / "mlflow.db").resolve()
        return f"sqlite:///{db_path.as_posix()}"

    @property
    def resolved_artifact_root(self) -> str:
        return (self.paths.tracking_dir / "mlruns").resolve().as_uri()

    def ensure_dirs(self) -> None:
        for d in (
            self.paths.data_dir,
            self.paths.models_dir,
            self.paths.tracking_dir,
            self.paths.artifacts_dir,
            self.paths.inference_store_path.parent,
            self.paths.audit_log_path.parent,
            self.paths.drift_alerts_path.parent,
        ):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reload_settings() -> Settings:
    get_settings.cache_clear()
    global settings
    settings = get_settings()
    return settings


settings = get_settings()
