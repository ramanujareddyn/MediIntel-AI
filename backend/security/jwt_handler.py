from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict

try:  # pragma: no cover - optional dependency
    from jose import jwt as jose_jwt  # type: ignore
except Exception:  # pragma: no cover
    jose_jwt = None


JWT_SECRET = os.environ.get("MEDITEL_JWT_SECRET", "mediintel-dev-secret")
JWT_ALGORITHM = "HS256"


def _b64_encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("utf-8").rstrip("=")


def _b64_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode((value + padding).encode("utf-8"))


def _sign(message: bytes) -> bytes:
    return hmac.new(JWT_SECRET.encode("utf-8"), message, hashlib.sha256).digest()


def _encode_fallback(payload: Dict[str, Any]) -> str:
    header = {"alg": JWT_ALGORITHM, "typ": "JWT"}
    header_segment = _b64_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_segment = _b64_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_segment}.{payload_segment}".encode("utf-8")
    signature_segment = _b64_encode(_sign(signing_input))
    return f"{header_segment}.{payload_segment}.{signature_segment}"


def _decode_fallback(token: str) -> Dict[str, Any]:
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Invalid JWT token")

    header_segment, payload_segment, signature_segment = parts
    signing_input = f"{header_segment}.{payload_segment}".encode("utf-8")
    expected_signature = _sign(signing_input)
    if not hmac.compare_digest(expected_signature, _b64_decode(signature_segment)):
        raise ValueError("Invalid JWT signature")

    payload = json.loads(_b64_decode(payload_segment).decode("utf-8"))
    exp = payload.get("exp")
    if exp is not None and int(exp) < int(time.time()):
        raise ValueError("Token expired")
    return payload


def create_access_token(
    subject: str,
    *,
    role: str = "",
    hospital: str = "",
    expires_minutes: int = 480,
    extra_claims: Dict[str, Any] | None = None,
) -> str:
    now = int(time.time())
    payload: Dict[str, Any] = {
        "sub": str(subject),
        "role": str(role),
        "hospital": str(hospital),
        "iat": now,
        "exp": now + int(expires_minutes) * 60,
    }
    if extra_claims:
        payload.update(extra_claims)

    if jose_jwt is not None:
        return jose_jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)

    return _encode_fallback(payload)


def decode_access_token(token: str) -> Dict[str, Any]:
    if jose_jwt is not None:
        payload = jose_jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        exp = payload.get("exp")
        if exp is not None and int(exp) < int(time.time()):
            raise ValueError("Token expired")
        return payload

    return _decode_fallback(token)

