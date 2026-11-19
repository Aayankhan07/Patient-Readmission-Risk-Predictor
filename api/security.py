"""Authentication and authorisation for the serving API (P1 item 7).

Two modes, chosen by ``AUTH_MODE``:

- ``disabled`` (default): local development and the demo. Requests are
  attributed to a named local principal so the audit log still records *who*
  scored an encounter, and the mode is reported by ``/health``.
- ``jwt``: every protected request must carry a bearer token. Tokens are
  verified against a JWKS document (OIDC) or a shared secret, with issuer,
  audience and algorithm pinned. The clinician role is required for scoring and
  audit access.

Nothing here is a substitute for a real identity provider: the deployment
configures ``JWKS_URL``/``JWT_ISSUER``/``JWT_AUDIENCE`` and the token is issued
upstream. No client secret is stored by this service.
"""

import os
import threading
from dataclasses import dataclass, field
from typing import Literal

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

AuthMode = Literal["disabled", "jwt"]

#: Roles that may score patients and read the audit trail.
CLINICAL_ROLES = frozenset({"clinician", "clinical_admin", "admin"})

_bearer = HTTPBearer(auto_error=False, description="Bearer JWT from the identity provider")
_jwks_lock = threading.Lock()
_jwks_client = None
_warned_disabled = False


@dataclass(frozen=True)
class Principal:
    """The authenticated caller of a request."""

    subject: str
    role: str
    claims: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def is_clinician(self) -> bool:
        return self.role in CLINICAL_ROLES


def auth_mode() -> AuthMode:
    """Returns the configured authentication mode."""
    mode = os.environ.get("AUTH_MODE", "disabled").strip().lower()
    return "jwt" if mode == "jwt" else "disabled"


def _jwks_url() -> str | None:
    explicit = os.environ.get("JWKS_URL")
    if explicit:
        return explicit
    issuer = os.environ.get("JWT_ISSUER")
    if issuer:
        return f"{issuer.rstrip('/')}/.well-known/jwks.json"
    return None


def _jwks() -> "object":  # pragma: no cover - exercised against a real IdP
    global _jwks_client
    with _jwks_lock:
        if _jwks_client is None:
            import jwt

            url = _jwks_url()
            if not url:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="AUTH_MODE=jwt requires JWKS_URL or JWT_ISSUER.",
                )
            _jwks_client = jwt.PyJWKClient(url, cache_keys=True, lifespan=300)
        return _jwks_client


def _signing_key(token: str) -> str:
    """Returns the verification key: a shared secret, or the token's JWKS key."""
    secret = os.environ.get("JWT_SECRET")
    if secret:
        return secret
    client = _jwks()
    return client.get_signing_key_from_jwt(token).key  # type: ignore[attr-defined]


def _roles_from_claims(claims: dict) -> list[str]:
    """Collects roles from the common claim shapes (flat, realm_access, scope)."""
    roles: list[str] = []

    raw_role = claims.get("role")
    if isinstance(raw_role, str):
        roles.append(raw_role)
    raw_roles = claims.get("roles")
    if isinstance(raw_roles, list):
        roles.extend(str(role) for role in raw_roles)
    if isinstance(raw_roles, str):
        roles.extend(part for part in raw_roles.replace(",", " ").split() if part)

    realm = claims.get("realm_access")
    if isinstance(realm, dict) and isinstance(realm.get("roles"), list):
        roles.extend(str(role) for role in realm["roles"])

    scope = claims.get("scope")
    if isinstance(scope, str):
        roles.extend(part for part in scope.split() if part)
    if isinstance(claims.get("scp"), list):
        roles.extend(str(role) for role in claims["scp"])

    return roles


def decode_token(token: str) -> Principal:
    """Verifies a JWT and returns the principal it represents."""
    import jwt

    try:
        key = _signing_key(token)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token signing key could not be resolved.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    secret = os.environ.get("JWT_SECRET")
    algorithms = ["HS256"] if secret else ["RS256", "ES256"]

    options = {"require": ["exp", "sub"]}
    kwargs = {
        "key": key,
        "algorithms": algorithms,
        "options": options,
        "leeway": int(os.environ.get("JWT_LEEWAY_SECONDS", "30")),
    }
    issuer = os.environ.get("JWT_ISSUER")
    if issuer:
        kwargs["issuer"] = issuer
    audience = os.environ.get("JWT_AUDIENCE")
    if audience:
        kwargs["audience"] = audience

    try:
        claims = jwt.decode(token, **kwargs)
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token is invalid.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    roles = _roles_from_claims(claims)
    required = os.environ.get("JWT_REQUIRED_ROLE", "clinician")
    if required not in roles:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Token does not carry the '{required}' role.",
        )

    return Principal(
        subject=str(claims.get("sub")),
        role=required,
        claims=claims,
    )


def current_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> Principal:
    """FastAPI dependency resolving the caller, enforcing auth when enabled."""
    global _warned_disabled

    if auth_mode() == "disabled":
        if not _warned_disabled:
            import logging

            logging.getLogger("prrp.auth").warning(
                "AUTH_MODE=disabled: requests are attributed to 'local-dev'. "
                "Set AUTH_MODE=jwt with JWKS_URL/JWT_ISSUER before exposing this service.",
            )
            _warned_disabled = True
        return Principal(subject="local-dev", role="clinician")

    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="A bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return decode_token(credentials.credentials)


def require_clinician(principal: Principal = Depends(current_principal)) -> Principal:
    """Dependency for clinical endpoints (scoring, audit read)."""
    if not principal.is_clinician:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="A clinical role is required for this endpoint.",
        )
    return principal
