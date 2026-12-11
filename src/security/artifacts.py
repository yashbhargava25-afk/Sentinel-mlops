"""Cryptographic SHA-256 artifact integrity verification and tamper detection."""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ArtifactIntegrityError(RuntimeError):
    """Raised when a model or dataset artifact fails SHA-256 verification."""


def compute_bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def create_manifest(
    base_dir: Path,
    artifact_files: list[Path],
    extra: dict[str, Any] | None = None,
    manifest_name: str = "manifest.sha256.json",
) -> tuple[Path, str]:
    """Write a SHA-256 manifest for artifact_files under base_dir; return (path, digest)."""
    hashes: dict[str, str] = {}
    for file_path in artifact_files:
        rel = file_path.relative_to(base_dir).as_posix()
        hashes[rel] = compute_file_sha256(file_path)

    payload = {
        "algorithm": "sha256",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": hashes,
        "metadata": extra or {},
    }
    raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    manifest_path = base_dir / manifest_name
    manifest_path.write_bytes(raw)
    return manifest_path, compute_bytes_sha256(raw)


def verify_manifest(
    base_dir: Path,
    manifest_name: str = "manifest.sha256.json",
) -> tuple[bool, str]:
    """Verify every artifact recorded in the manifest against its SHA-256 hash.

    Raises ArtifactIntegrityError on missing manifest, missing file, or hash mismatch.
    Returns (True, manifest_sha256).
    """
    manifest_path = base_dir / manifest_name
    if not manifest_path.exists():
        raise ArtifactIntegrityError(f"Missing integrity manifest: {manifest_path}")

    raw = manifest_path.read_bytes()
    manifest_digest = compute_bytes_sha256(raw)
    try:
        payload = json.loads(raw.decode("utf-8"))
        files: dict[str, str] = payload["files"]
    except Exception as exc:
        raise ArtifactIntegrityError(f"Corrupt integrity manifest: {exc}") from exc

    if not files:
        raise ArtifactIntegrityError("Integrity manifest contains no files")

    for rel, expected_digest in files.items():
        target = (base_dir / rel).resolve()
        if base_dir.resolve() not in target.parents:
            raise ArtifactIntegrityError(f"Unsafe manifest path traversal detected: {rel}")
        if not target.exists():
            raise ArtifactIntegrityError(f"Missing artifact file listed in manifest: {rel}")
        actual_digest = compute_file_sha256(target)
        if not hmac.compare_digest(actual_digest, expected_digest):
            raise ArtifactIntegrityError(
                f"SHA-256 tamper detected for '{rel}': "
                f"expected {expected_digest}, got {actual_digest}"
            )

    return True, manifest_digest
