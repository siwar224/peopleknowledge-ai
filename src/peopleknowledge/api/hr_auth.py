"""Verify short-lived integration tokens signed by the HR backend."""

from typing import Annotated

import jwt
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key
from fastapi import Depends, HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from ..config import Settings, get_settings

_bearer = HTTPBearer(scheme_name="HRBackendToken", bearerFormat="JWT", auto_error=False)
_MAX_TOKEN_LIFETIME_SECONDS = 300


class HRTokenClaims(BaseModel):
    model_config = ConfigDict(strict=True)

    sub: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
    iat: int
    exp: int
    document_scopes: list[Annotated[str, StringConstraints(min_length=1, max_length=128)]] = Field(
        max_length=64
    )
    contract_type: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)] | None = None


def require_hr_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Security(_bearer)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HRTokenClaims:
    if credentials is None or len(credentials.credentials) > 8192:
        raise HTTPException(
            status_code=401, detail="Valid HR bearer token required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        inline_key = (settings.hr_jwt_public_key or "").strip()
        if inline_key and settings.hr_jwt_public_key_path is not None:
            raise ValueError("Set a public key or a path, not both.")
        if inline_key:
            public_pem = inline_key.replace(r"\n", "\n").encode("utf-8")
        elif settings.hr_jwt_public_key_path is not None:
            public_pem = settings.hr_jwt_public_key_path.read_bytes()
        else:
            raise ValueError("No verification key configured.")
        key = load_pem_public_key(public_pem)
        if not isinstance(key, RSAPublicKey) or key.key_size < 2048:
            raise ValueError("Expected a public RSA key of at least 2048 bits.")
    except (OSError, ValueError, UnsupportedAlgorithm) as error:
        raise HTTPException(
            status_code=503, detail="HR token verification is unavailable."
        ) from error

    try:
        payload = jwt.decode(
            credentials.credentials,
            key,
            algorithms=["RS256"],
            issuer=settings.hr_jwt_issuer,
            audience=settings.hr_jwt_audience,
            options={"require": ["iss", "aud", "sub", "iat", "exp"], "strict_aud": True},
        )
        claims = HRTokenClaims.model_validate(payload)
        if not 0 < claims.exp - claims.iat <= _MAX_TOKEN_LIFETIME_SECONDS:
            raise ValueError("Invalid token lifetime.")
    except (jwt.InvalidTokenError, TypeError, ValueError, OverflowError) as error:
        raise HTTPException(
            status_code=401, detail="Valid HR bearer token required.",
            headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
        ) from error
    return claims
