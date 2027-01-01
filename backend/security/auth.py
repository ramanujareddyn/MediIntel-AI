from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Dict

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.security.audit import log_audit
from backend.security.jwt_handler import create_access_token, decode_access_token
from backend.security.password import hash_password, verify_password
from backend.security.roles import ROLE_PERMISSIONS, get_permission_matrix, has_permission


_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class User:
    username: str
    password_hash: str
    role: str
    hospital: str

    def public_profile(self) -> Dict[str, Any]:
        return {
            "username": self.username,
            "role": self.role,
            "hospital": self.hospital,
            "permissions": ROLE_PERMISSIONS.get(self.role, {}),
        }


@lru_cache(maxsize=1)
def _user_store() -> Dict[str, User]:
    users = [
        User(
            username="admin",
            password_hash=hash_password("admin123"),
            role="Administrator",
            hospital="ABC Hospital",
        ),
        User(
            username="doctor01",
            password_hash=hash_password("doctor123"),
            role="Doctor",
            hospital="ABC Hospital",
        ),
        User(
            username="nurse01",
            password_hash=hash_password("nurse123"),
            role="Nurse",
            hospital="ABC Hospital",
        ),
        User(
            username="researcher01",
            password_hash=hash_password("research123"),
            role="Researcher",
            hospital="MediIntel Research",
        ),
    ]
    return {user.username.lower(): user for user in users}


def get_user(username: str) -> User | None:
    return _user_store().get(str(username or "").strip().lower())


def authenticate_user(username: str, password: str) -> User | None:
    user = get_user(username)
    if not user:
        return None
    if not verify_password(password, user.password_hash):
        return None
    return user


def create_login_token(user: User) -> str:
    # Enterprise-grade: shorter session lifetime to reduce risk of token misuse.
    return create_access_token(
        user.username,
        role=user.role,
        hospital=user.hospital,
        expires_minutes=120,
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> User:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = decode_access_token(credentials.credentials)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    username = str(payload.get("sub") or "").strip()
    if not username:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = get_user(username)
    if user is None:
        role = str(payload.get("role") or "").strip()
        hospital = str(payload.get("hospital") or "").strip()
        user = User(
            username=username,
            password_hash="",
            role=role or "Researcher",
            hospital=hospital or "Unknown",
        )
    return user


def require_permission(permission: str):
    def dependency(current_user: User = Depends(get_current_user)) -> User:
        if not has_permission(current_user.role, permission):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"{current_user.role} does not have {permission} permission",
            )
        return current_user

    return dependency


def get_user_permissions(role: str) -> Dict[str, bool]:
    return dict(ROLE_PERMISSIONS.get(str(role or "").strip().title(), {}))
