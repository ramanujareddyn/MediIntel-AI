from __future__ import annotations

import base64
import hashlib
import hmac
import os
from typing import Tuple

try:  # pragma: no cover - optional dependency
    from passlib.context import CryptContext  # type: ignore

    _PWD_CONTEXT = CryptContext(schemes=["bcrypt"], deprecated="auto")
except Exception:  # pragma: no cover
    CryptContext = None  # type: ignore
    _PWD_CONTEXT = None


PBKDF2_ITERATIONS = 210_000
PBKDF2_ALGORITHM = "sha256"


def _b64_encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("utf-8").rstrip("=")


def _b64_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode((value + padding).encode("utf-8"))


def _pbkdf2_hash(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        PBKDF2_ALGORITHM,
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${_b64_encode(salt)}${_b64_encode(digest)}"


def _parse_pbkdf2(value: str) -> Tuple[int, bytes, bytes] | None:
    try:
        scheme, iterations, salt_b64, hash_b64 = value.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return None
        return int(iterations), _b64_decode(salt_b64), _b64_decode(hash_b64)
    except Exception:
        return None


def hash_password(password: str) -> str:
    if _PWD_CONTEXT is not None:
        try:
            return _PWD_CONTEXT.hash(password)
        except Exception:
            pass
    return _pbkdf2_hash(password)


def verify_password(password: str, hashed_password: str) -> bool:
    if not hashed_password:
        return False

    if _PWD_CONTEXT is not None and hashed_password.startswith("$2"):
        try:
            return bool(_PWD_CONTEXT.verify(password, hashed_password))
        except Exception:
            pass

    parsed = _parse_pbkdf2(hashed_password)
    if parsed is None:
        return False

    iterations, salt, expected_hash = parsed
    candidate_hash = hashlib.pbkdf2_hmac(
        PBKDF2_ALGORITHM,
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(candidate_hash, expected_hash)
