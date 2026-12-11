"""API Key and JWT RBAC authentication dependencies for FastAPI endpoints."""

from __future__ import annotations

import hmac
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal

import jwt
from fastapi import HTTPException, Request, status

from mlpipe.config import get_settings

from .audit import get_audit_logger

Role = Literal["viewer", "operator", "admin"]
_ROLE_RANK: dict[str, int] = {"viewer": 1, "operator": 2, "admin": 3}


class AuthError(HTTPException):
    """HTTP authentication/authorization failure."""


@dataclass
class AuthContext:
    actor: str
    role: Role
    method: str


def create_jwt_token(
    subject: str,
    role: Role = "operator",
    expires_minutes: int = 60,
) -> str:
    cfg = get_settings().security
    now = datetime.now(timezone.utc)
    payload = {
        "sub": subject,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=expires_minutes)).timestamp()),
    }
    return jwt.encode(payload, cfg.jwt_secret, algorithm=cfg.jwt_algorithm)


def authenticate_request(request: Request) -> AuthContext:
    cfg = get_settings().security
    if not cfg.auth_enabled:
        return AuthContext(actor="dev-bypass", role="admin", method="disabled")

    client_ip = request.client.host if request.client else "unknown"
    api_key = request.headers.get(cfg.api_key_header)
    auth_header = request.headers.get("Authorization", "")

    if api_key:
        if hmac.compare_digest(api_key, cfg.admin_api_key):
            return AuthContext(actor="api-key-admin", role="admin", method="api_key")
        if hmac.compare_digest(api_key, cfg.operator_api_key):
            return AuthContext(actor="api-key-operator", role="operator", method="api_key")
        get_audit_logger().log_event(
            "AUTH_FAILURE",
            actor="unknown",
            role="none",
            client_ip=client_ip,
            outcome="denied",
            details={"reason": "invalid_api_key", "path": request.url.path},
        )
        raise AuthError(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
        )

    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        try:
            decoded = jwt.decode(token, cfg.jwt_secret, algorithms=[cfg.jwt_algorithm])
            role = decoded.get("role", "viewer")
            if role not in _ROLE_RANK:
                raise ValueError(f"Unsupported role: {role}")
            return AuthContext(
                actor=str(decoded.get("sub", "jwt-user")),
                role=role,
                method="jwt",
            )
        except Exception as exc:
            get_audit_logger().log_event(
                "AUTH_FAILURE",
                actor="unknown",
                role="none",
                client_ip=client_ip,
                outcome="denied",
                details={"reason": f"invalid_jwt: {exc}", "path": request.url.path},
            )
            raise AuthError(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired bearer token",
            ) from exc

    get_audit_logger().log_event(
        "AUTH_FAILURE",
        actor="anonymous",
        role="none",
        client_ip=client_ip,
        outcome="denied",
        details={"reason": "missing_credentials", "path": request.url.path},
    )
    raise AuthError(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required (provide X-API-Key or Bearer token)",
    )


def require_role(min_role: Role):
    """FastAPI dependency enforcing minimum RBAC role."""

    def _dependency(request: Request) -> AuthContext:
        ctx = authenticate_request(request)
        if _ROLE_RANK[ctx.role] < _ROLE_RANK[min_role]:
            client_ip = request.client.host if request.client else "unknown"
            get_audit_logger().log_event(
                "AUTH_FORBIDDEN",
                actor=ctx.actor,
                role=ctx.role,
                client_ip=client_ip,
                outcome="denied",
                details={"required_role": min_role, "path": request.url.path},
            )
            raise AuthError(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient permissions: '{min_role}' role required",
            )
        return ctx

    return _dependency
