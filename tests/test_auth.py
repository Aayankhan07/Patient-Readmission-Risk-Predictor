"""Auth tests: token verification, role enforcement and the disabled mode."""

import time

import jwt
import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from api.security import current_principal, decode_token

SECRET = "test-secret-value-do-not-use-in-production"


def token(**overrides):
    payload = {
        "sub": "clinician-42",
        "role": "clinician",
        "exp": int(time.time()) + 300,
        "iss": "https://issuer.test",
        "aud": "prrp",
    }
    payload.update(overrides)
    return jwt.encode(payload, SECRET, algorithm="HS256")


@pytest.fixture(autouse=True)
def jwt_environment(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "jwt")
    monkeypatch.setenv("JWT_SECRET", SECRET)
    monkeypatch.setenv("JWT_ISSUER", "https://issuer.test")
    monkeypatch.setenv("JWT_AUDIENCE", "prrp")
    monkeypatch.setenv("JWT_REQUIRED_ROLE", "clinician")


def test_valid_token_yields_clinician_principal():
    principal = decode_token(token())
    assert principal.subject == "clinician-42"
    assert principal.is_clinician


def test_missing_token_is_401():
    with pytest.raises(HTTPException) as error:
        current_principal(None)
    assert error.value.status_code == 401


def test_expired_token_is_401():
    with pytest.raises(HTTPException) as error:
        decode_token(token(exp=int(time.time()) - 60))
    assert error.value.status_code == 401
    assert "expired" in error.value.detail.lower()


def test_wrong_role_is_403():
    with pytest.raises(HTTPException) as error:
        decode_token(token(role="viewer"))
    assert error.value.status_code == 403


def test_wrong_issuer_is_401():
    with pytest.raises(HTTPException) as error:
        decode_token(token(iss="https://evil.test"))
    assert error.value.status_code == 401


def test_signature_from_another_key_is_401():
    forged = jwt.encode(
        {"sub": "x", "role": "clinician", "exp": int(time.time()) + 300},
        "another-secret",
        algorithm="HS256",
    )
    with pytest.raises(HTTPException) as error:
        decode_token(forged)
    assert error.value.status_code == 401


def test_roles_from_scope_claim_are_accepted():
    principal = decode_token(token(role=None, scope="read clinician"))
    assert principal.is_clinician


def test_bearer_credentials_are_read(monkeypatch):
    credentials = HTTPAuthorizationCredentials(
        scheme="Bearer",
        credentials=token(),
    )
    principal = current_principal(credentials)
    assert principal.subject == "clinician-42"


def test_disabled_mode_attributes_local_principal(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "disabled")
    principal = current_principal(None)
    assert principal.subject == "local-dev"
    assert principal.is_clinician
