"""Thread-safe MLflow alias model loader supporting hot-reload, canary, and shadow routing."""

from __future__ import annotations

import random
import threading

from mlpipe.config import get_settings
from monitoring.metrics import ACTIVE_MODEL_INFO
from training.registry import ModelBundle, load_model_by_alias


class ModelRegistryCache:
    """In-memory cache for @champion and optional @challenger bundles."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.champion: ModelBundle | None = None
        self.challenger: ModelBundle | None = None
        self._loaded = False

    def clear(self) -> None:
        with self._lock:
            self.champion = None
            self.challenger = None
            self._loaded = False

    def reload(self) -> tuple[ModelBundle | None, ModelBundle | None]:
        cfg = get_settings()
        with self._lock:
            champ: ModelBundle | None = None
            chal: ModelBundle | None = None
            try:
                champ = load_model_by_alias(cfg.serving.champion_alias)
            except FileNotFoundError:
                champ = None

            try:
                chal = load_model_by_alias(cfg.serving.challenger_alias)
            except FileNotFoundError:
                chal = None

            if champ is not None and chal is not None and chal.version == champ.version:
                # Only keep distinct challenger when it differs from champion
                chal = None

            self.champion = champ
            self.challenger = chal
            self._loaded = True

            if champ is not None:
                ACTIVE_MODEL_INFO.labels(
                    alias=cfg.serving.champion_alias,
                    version=champ.version,
                    estimator=str(champ.metrics.get("estimator", "unknown")),
                ).set(1)
            if chal is not None:
                ACTIVE_MODEL_INFO.labels(
                    alias=cfg.serving.challenger_alias,
                    version=chal.version,
                    estimator=str(chal.metrics.get("estimator", "unknown")),
                ).set(1)

            return self.champion, self.challenger

    def ensure_loaded(self) -> ModelBundle:
        with self._lock:
            if not self._loaded or self.champion is None:
                self.reload()
            if self.champion is None:
                raise FileNotFoundError("No @champion model registered yet. Run training first.")
            return self.champion

    def select_primary_and_shadow(
        self,
        rng: random.Random | None = None,
    ) -> tuple[ModelBundle, ModelBundle | None]:
        """Select primary bundle (champion or canary challenger) and optional shadow bundle."""
        cfg = get_settings().serving
        with self._lock:
            champ = self.ensure_loaded()
            chal = self.challenger
            if chal is None:
                return champ, None

            if cfg.shadow_mode:
                # Shadow mode always serves @champion to client and runs @challenger silently
                return champ, chal

            r = (rng or random).random()
            if cfg.canary_weight > 0.0 and r < cfg.canary_weight:
                return chal, champ
            return champ, None
