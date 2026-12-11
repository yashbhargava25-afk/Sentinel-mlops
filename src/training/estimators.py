"""Multi-model benchmarking and hyperparameter tuning (Optuna + GridSearchCV fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from mlpipe.config import get_settings

from .features import build_preprocessor

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class CandidateResult:
    name: str
    estimator_class: str
    pipeline: Pipeline
    params: dict[str, Any]
    cv_score: float
    trials: list[dict[str, Any]]


def _make_estimator(candidate_name: str, params: dict[str, Any], seed: int) -> tuple[str, Any]:
    if candidate_name == "logistic_regression":
        est = LogisticRegression(
            C=float(params.get("C", 1.0)),
            max_iter=int(params.get("max_iter", 1000)),
            random_state=seed,
        )
        return "sklearn.LogisticRegression", est

    if candidate_name == "random_forest":
        est = RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 150)),
            max_depth=int(params.get("max_depth", 8)),
            min_samples_split=int(params.get("min_samples_split", 2)),
            random_state=seed,
            n_jobs=-1,
        )
        return "sklearn.RandomForestClassifier", est

    if candidate_name == "hist_gradient_boosting":
        est = HistGradientBoostingClassifier(
            max_iter=int(params.get("max_iter", 150)),
            max_depth=int(params.get("max_depth", 5)),
            learning_rate=float(params.get("learning_rate", 0.1)),
            random_state=seed,
        )
        return "sklearn.HistGradientBoostingClassifier", est

    if candidate_name == "xgboost":
        from xgboost import XGBClassifier

        est = XGBClassifier(
            n_estimators=int(params.get("n_estimators", 200)),
            max_depth=int(params.get("max_depth", 4)),
            learning_rate=float(params.get("learning_rate", 0.1)),
            subsample=float(params.get("subsample", 0.9)),
            random_state=seed,
            eval_metric="logloss",
            tree_method="hist",
        )
        return "xgboost.XGBClassifier", est

    raise ValueError(f"Unknown candidate estimator: {candidate_name}")


def _sample_optuna_params(
    trial: optuna.Trial,
    candidate_name: str,
    spec: dict[str, Any],
) -> dict[str, Any]:
    if candidate_name == "logistic_regression":
        c_choices = [float(x) for x in spec.get("C", [0.1, 1.0, 10.0])]
        return {
            "C": trial.suggest_float("C", min(c_choices), max(c_choices), log=True),
            "max_iter": int(spec.get("max_iter", 1000)),
        }
    if candidate_name == "random_forest":
        n_est = [int(x) for x in spec.get("n_estimators", [100, 200])]
        depths = [int(x) for x in spec.get("max_depth", [6, 10])]
        splits = [int(x) for x in spec.get("min_samples_split", [2, 5])]
        return {
            "n_estimators": trial.suggest_int("n_estimators", min(n_est), max(n_est), step=50),
            "max_depth": trial.suggest_int("max_depth", min(depths), max(depths)),
            "min_samples_split": trial.suggest_int("min_samples_split", min(splits), max(splits)),
        }
    if candidate_name == "hist_gradient_boosting":
        iters = [int(x) for x in spec.get("max_iter", [100, 200])]
        depths = [int(x) for x in spec.get("max_depth", [4, 6])]
        lrs = [float(x) for x in spec.get("learning_rate", [0.05, 0.1])]
        return {
            "max_iter": trial.suggest_int("max_iter", min(iters), max(iters), step=50),
            "max_depth": trial.suggest_int("max_depth", min(depths), max(depths)),
            "learning_rate": trial.suggest_float("learning_rate", min(lrs), max(lrs), log=True),
        }
    if candidate_name == "xgboost":
        n_est = [int(x) for x in spec.get("n_estimators", [150, 250])]
        depths = [int(x) for x in spec.get("max_depth", [3, 5])]
        lrs = [float(x) for x in spec.get("learning_rate", [0.05, 0.1])]
        subs = [float(x) for x in spec.get("subsample", [0.85, 1.0])]
        return {
            "n_estimators": trial.suggest_int("n_estimators", min(n_est), max(n_est), step=50),
            "max_depth": trial.suggest_int("max_depth", min(depths), max(depths)),
            "learning_rate": trial.suggest_float("learning_rate", min(lrs), max(lrs), log=True),
            "subsample": trial.suggest_float("subsample", min(subs), max(subs)),
        }
    return {}


def _is_candidate_available(candidate_name: str, spec: dict[str, Any]) -> bool:
    if not spec.get("enabled", True):
        return False
    if candidate_name == "xgboost":
        try:
            import xgboost  # noqa: F401

            return True
        except ImportError:
            return False
    return True


def benchmark_candidates(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials_override: int | None = None,
) -> list[CandidateResult]:
    """Tune and benchmark enabled candidate algorithms, sorted best-first by CV ROC-AUC."""
    cfg = get_settings()
    seed = cfg.app.random_seed
    cv_folds = cfg.training.cv_folds
    n_trials = n_trials_override or cfg.training.n_trials
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    results: list[CandidateResult] = []
    for candidate_name, spec in cfg.training.candidates.items():
        if not _is_candidate_available(candidate_name, spec):
            continue

        trial_records: list[dict[str, Any]] = []

        def objective(
            trial: optuna.Trial,
            cname: str = candidate_name,
            cspec: dict = spec,
            records: list[dict[str, Any]] = trial_records,
        ) -> float:
            params = _sample_optuna_params(trial, cname, cspec)
            _, est = _make_estimator(cname, params, seed)
            pipe = Pipeline(steps=[("preprocess", build_preprocessor()), ("model", est)])
            scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
            mean_score = float(np.mean(scores))
            records.append(
                {
                    "trial_number": trial.number,
                    "params": params,
                    "cv_roc_auc": round(mean_score, 6),
                }
            )
            return mean_score

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=seed),
        )
        study.optimize(objective, n_trials=max(1, n_trials), show_progress_bar=False)

        best_params = dict(study.best_params)
        if candidate_name == "logistic_regression":
            best_params.setdefault("max_iter", int(spec.get("max_iter", 1000)))

        est_class, best_est = _make_estimator(candidate_name, best_params, seed)
        best_pipe = Pipeline(steps=[("preprocess", build_preprocessor()), ("model", best_est)])
        best_pipe.fit(X_train, y_train)

        results.append(
            CandidateResult(
                name=candidate_name,
                estimator_class=est_class,
                pipeline=best_pipe,
                params=best_params,
                cv_score=float(study.best_value),
                trials=trial_records,
            )
        )

    results.sort(key=lambda r: r.cv_score, reverse=True)
    return results
