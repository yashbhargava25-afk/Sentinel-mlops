"""Champion/Challenger promotion gates and atomic rollback controls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mlpipe.config import get_settings
from monitoring.baseline import save_baseline
from security.audit import get_audit_logger

from .registry import get_version_for_alias, load_model_by_alias, set_alias


@dataclass
class PromotionDecision:
    promoted: bool
    challenger_version: str
    previous_champion_version: str | None
    new_champion_version: str | None
    reasons: list[str]


def evaluate_promotion_gates(
    challenger_version: str,
    challenger_metrics: dict[str, Any],
    X_train_ref=None,
    holdout_scores=None,
    actor: str = "promotion-gate",
) -> PromotionDecision:
    """Promote @challenger -> @champion iff quality, latency, size, and improvement gates pass."""
    cfg = get_settings()
    gates = cfg.training.promotion_gates
    reasons: list[str] = []

    roc_auc = float(challenger_metrics.get("roc_auc", 0.0))
    f1 = float(challenger_metrics.get("f1", 0.0))
    latency_ms = float(challenger_metrics.get("inference_latency_ms", 0.0))
    size_mb = float(challenger_metrics.get("model_size_mb", 0.0))

    if roc_auc < gates.min_roc_auc:
        reasons.append(f"roc_auc {roc_auc:.4f} < min_roc_auc {gates.min_roc_auc:.4f}")
    if f1 < gates.min_f1:
        reasons.append(f"f1 {f1:.4f} < min_f1 {gates.min_f1:.4f}")
    if latency_ms > gates.max_inference_latency_ms:
        reasons.append(
            f"latency {latency_ms:.2f}ms > max {gates.max_inference_latency_ms:.2f}ms"
        )
    if size_mb > gates.max_model_size_mb:
        reasons.append(f"size {size_mb:.2f}MB > max_model_size_mb {gates.max_model_size_mb:.2f}MB")

    prev_champ_ver = get_version_for_alias(cfg.serving.champion_alias)
    if prev_champ_ver is not None and not reasons:
        champ_bundle = load_model_by_alias(cfg.serving.champion_alias)
        champ_auc = float(champ_bundle.metrics.get(cfg.training.primary_metric, 0.0))
        cand_auc = float(challenger_metrics.get(cfg.training.primary_metric, 0.0))
        if cand_auc < champ_auc + gates.min_improvement:
            reasons.append(
                f"challenger {cfg.training.primary_metric}={cand_auc:.4f} did not beat "
                f"@champion v{prev_champ_ver} ({champ_auc:.4f} + {gates.min_improvement:.4f})"
            )

    if reasons:
        get_audit_logger().log_event(
            "PROMOTION_REJECTED",
            actor=actor,
            role="system",
            outcome="rejected",
            details={
                "challenger_version": challenger_version,
                "champion_version": prev_champ_ver,
                "reasons": reasons,
            },
        )
        return PromotionDecision(
            promoted=False,
            challenger_version=challenger_version,
            previous_champion_version=prev_champ_ver,
            new_champion_version=prev_champ_ver,
            reasons=reasons,
        )

    # Record previous champion for instant rollback
    if prev_champ_ver is not None and prev_champ_ver != challenger_version:
        set_alias(prev_champ_ver, cfg.serving.previous_alias)

    set_alias(challenger_version, cfg.serving.champion_alias)

    # Refresh global baseline pointer to match active @champion
    if X_train_ref is not None:
        save_baseline(X_train_ref, prediction_scores=holdout_scores)

    get_audit_logger().log_event(
        "CHAMPION_PROMOTED",
        actor=actor,
        role="system",
        outcome="promoted",
        details={
            "new_champion": challenger_version,
            "previous_champion": prev_champ_ver,
            "roc_auc": roc_auc,
            "f1": f1,
        },
    )
    return PromotionDecision(
        promoted=True,
        challenger_version=challenger_version,
        previous_champion_version=prev_champ_ver,
        new_champion_version=challenger_version,
        reasons=["All quality, operational, and champion-comparison gates passed"],
    )


def promote_version(version: str, actor: str = "operator") -> dict[str, Any]:
    """Manually promote a registered version to @champion, preserving @previous."""
    cfg = get_settings()
    prev = get_version_for_alias(cfg.serving.champion_alias)
    if prev is not None and prev != version:
        set_alias(prev, cfg.serving.previous_alias)
    set_alias(version, cfg.serving.champion_alias)
    get_audit_logger().log_event(
        "MANUAL_PROMOTE",
        actor=actor,
        role="admin",
        outcome="promoted",
        details={"new_champion": version, "previous_champion": prev},
    )
    return {"champion_version": version, "previous_version": prev}


def rollback_champion(target_version: str | None = None, actor: str = "operator") -> dict[str, Any]:
    """Roll @champion back to @previous (or a specified registered version)."""
    cfg = get_settings()
    current = get_version_for_alias(cfg.serving.champion_alias)
    target = target_version or get_version_for_alias(cfg.serving.previous_alias)
    if target is None:
        raise ValueError("No @previous champion version available to roll back to.")
    if target == current:
        raise ValueError(f"@champion is already pointing to v{target}.")

    set_alias(target, cfg.serving.champion_alias)
    if current is not None:
        set_alias(current, cfg.serving.previous_alias)

    get_audit_logger().log_event(
        "CHAMPION_ROLLBACK",
        actor=actor,
        role="admin",
        outcome="rolled_back",
        details={"rolled_back_from": current, "restored_champion": target},
    )
    return {"rolled_back_from": current, "champion_version": target}
