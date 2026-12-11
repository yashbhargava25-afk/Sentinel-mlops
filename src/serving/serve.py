"""Uvicorn launcher for the FastAPI serving microservice."""

from __future__ import annotations

import os

import uvicorn

from mlpipe.config import get_settings


def _parse_bool(val: str | None, default: bool) -> bool:
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def main() -> None:
    cfg = get_settings().serving
    host = os.environ.get("MLPIPE_HOST", cfg.host)
    port = int(os.environ.get("MLPIPE_PORT", str(cfg.port)))
    reload_flag = _parse_bool(os.environ.get("MLPIPE_RELOAD"), cfg.reload)
    uvicorn.run("serving.api:app", host=host, port=port, reload=reload_flag)


if __name__ == "__main__":
    main()
