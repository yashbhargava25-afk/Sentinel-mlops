"""ML security: artifact hashing, OOD guardrails, RBAC auth, rate limiting, and audit trail."""

from .artifacts import (
    ArtifactIntegrityError,
    compute_bytes_sha256,
    compute_file_sha256,
    create_manifest,
    verify_manifest,
)
from .audit import SecurityAuditLogger, get_audit_logger
from .auth import AuthContext, AuthError, create_jwt_token, require_role
from .ood import OODDetector, OODResult
from .rate_limit import SlidingWindowRateLimiter, get_rate_limiter

__all__ = [
    "ArtifactIntegrityError",
    "AuthContext",
    "AuthError",
    "OODDetector",
    "OODResult",
    "SecurityAuditLogger",
    "SlidingWindowRateLimiter",
    "compute_bytes_sha256",
    "compute_file_sha256",
    "create_jwt_token",
    "create_manifest",
    "get_audit_logger",
    "get_rate_limiter",
    "require_role",
    "verify_manifest",
]
