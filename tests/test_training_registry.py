"""Training benchmarking, MLflow @champion/@challenger promotion gates, and rollback tests."""

from __future__ import annotations

from mlpipe.config import get_settings
from training.promotion import evaluate_promotion_gates, promote_version, rollback_champion
from training.registry import get_version_for_alias, load_model_by_alias


def test_training_benchmarks_multiple_candidates_and_promotes_champion(trained):
    assert trained["promoted_to_champion"] is True
    assert trained["champion_version"] is not None
    assert len(trained["benchmark"]) >= 3
    m = trained["metrics"]
    assert m["roc_auc"] >= 0.80
    assert m["pr_auc"] >= 0.70
    assert m["f1"] >= 0.70


def test_mlflow_aliases_and_sha256_bundle_load(trained):
    cfg = get_settings()
    champ_ver = get_version_for_alias(cfg.serving.champion_alias)
    assert champ_ver == trained["champion_version"]

    bundle = load_model_by_alias(cfg.serving.champion_alias)
    assert bundle.sha256_verified is True
    assert bundle.baseline_path.exists()
    assert (bundle.bundle_dir / "manifest.sha256.json").exists()


def test_promotion_gate_blocks_inferior_challenger(trained):
    champ_ver = trained["champion_version"]
    decision = evaluate_promotion_gates(
        challenger_version="999",
        challenger_metrics={
            "roc_auc": 0.76,  # passes min_roc_auc (0.75) but loses to @champion (~0.98)
            "f1": 0.70,
            "inference_latency_ms": 2.0,
            "model_size_mb": 1.0,
        },
    )
    assert decision.promoted is False
    assert decision.new_champion_version == champ_ver
    assert any("did not beat @champion" in r for r in decision.reasons)


def test_promotion_gate_blocks_high_latency(trained):
    decision = evaluate_promotion_gates(
        challenger_version="998",
        challenger_metrics={
            "roc_auc": 0.999,
            "f1": 0.99,
            "inference_latency_ms": 500.0,
            "model_size_mb": 1.0,
        },
    )
    assert decision.promoted is False
    assert any("latency" in r for r in decision.reasons)


def test_manual_promote_and_rollback(trained):
    from training.train import run_training

    # Register a second model version (even if not better, we can test explicit promote & rollback)
    second = run_training(n_trials_override=1, verbose=False)
    v1 = trained["champion_version"]
    v2 = second["challenger_version"]
    assert v2 != v1

    promote_version(v2, actor="test")
    assert get_version_for_alias("champion") == v2

    rb = rollback_champion(actor="test")
    assert rb["champion_version"] == v1
    assert get_version_for_alias("champion") == v1
