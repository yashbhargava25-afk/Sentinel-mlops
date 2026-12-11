"""Unified CLI for training, serving, drift-checking, promotion, rollback, and JWT issuance."""

from __future__ import annotations

import argparse
import json
import sys


def _cmd_train(args: argparse.Namespace) -> int:
    from training.train import run_training

    run_training(n_trials_override=args.trials, verbose=True)
    return 0


def _cmd_serve(_args: argparse.Namespace) -> int:
    from serving.serve import main as serve_main

    serve_main()
    return 0


def _cmd_drift_check(args: argparse.Namespace) -> int:
    from data.generator import generate_shifted_dataset, load_dataset
    from mlpipe.config import get_settings
    from monitoring.retrainer import evaluate_and_trigger_retrain
    from training.registry import load_model_by_alias

    cfg = get_settings()
    champ = load_model_by_alias(cfg.serving.champion_alias)
    if args.simulate_drift:
        batch = generate_shifted_dataset(n_samples=300, shift=3.5, scale=1.3, seed=777)
    else:
        batch = load_dataset().sample(
            n=min(300, cfg.data.n_samples), random_state=cfg.app.random_seed
        )

    scores = champ.pipeline.predict_proba(batch[cfg.data.features])[:, 1].tolist()
    result = evaluate_and_trigger_retrain(
        new_batch=batch,
        predicted_scores=scores,
        baseline_path=champ.baseline_path,
        force_retrain=args.force_retrain,
        actor="cli-drift-check",
    )
    print(json.dumps(result, indent=2, default=str))
    return 0


def _cmd_promote(args: argparse.Namespace) -> int:
    from training.promotion import promote_version

    res = promote_version(args.version.lstrip("v"), actor="cli")
    print(json.dumps(res, indent=2))
    return 0


def _cmd_rollback(args: argparse.Namespace) -> int:
    from training.promotion import rollback_champion

    target = args.version.lstrip("v") if args.version else None
    res = rollback_champion(target_version=target, actor="cli")
    print(json.dumps(res, indent=2))
    return 0


def _cmd_issue_token(args: argparse.Namespace) -> int:
    from security.auth import create_jwt_token

    token = create_jwt_token(subject=args.subject, role=args.role, expires_minutes=args.minutes)
    print(token)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mlpipe", description="Sentinel MLOps CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Run validation, tuning, MLflow tracking, and promotion")
    p_train.add_argument(
        "--trials", type=int, default=None, help="Override Optuna trials per candidate"
    )

    sub.add_parser("serve", help="Launch FastAPI serving & dashboard microservice")

    p_drift = sub.add_parser("drift-check", help="Run multi-metric drift check & optional retrain")
    p_drift.add_argument(
        "--simulate-drift", action="store_true", help="Inject synthetic feature/category shift"
    )
    p_drift.add_argument(
        "--force-retrain", action="store_true", help="Force retraining regardless of drift"
    )

    p_prom = sub.add_parser("promote", help="Manually promote a model version to @champion")
    p_prom.add_argument("version", help="Version number (e.g. 2 or v2)")

    p_roll = sub.add_parser("rollback", help="Roll @champion back to @previous or target version")
    p_roll.add_argument("--version", default=None, help="Optional explicit target version")

    p_tok = sub.add_parser("issue-token", help="Generate a signed JWT for RBAC API endpoints")
    p_tok.add_argument("--subject", default="operator-cli")
    p_tok.add_argument("--role", choices=["viewer", "operator", "admin"], default="operator")
    p_tok.add_argument("--minutes", type=int, default=60)

    return parser


_HANDLERS = {
    "train": _cmd_train,
    "serve": _cmd_serve,
    "drift-check": _cmd_drift_check,
    "promote": _cmd_promote,
    "rollback": _cmd_rollback,
    "issue-token": _cmd_issue_token,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return _HANDLERS[args.command](args)


def train_entrypoint() -> None:
    sys.exit(main(["train"]))


def serve_entrypoint() -> None:
    sys.exit(main(["serve"]))


def drift_entrypoint() -> None:
    sys.exit(main(["drift-check", "--simulate-drift"]))


if __name__ == "__main__":
    sys.exit(main())
