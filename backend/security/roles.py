from __future__ import annotations

from typing import Any, Dict, List


ROLE_PERMISSIONS: Dict[str, Dict[str, bool]] = {
    "Doctor": {
        "upload": True,
        "analytics": True,
        "admin": False,
        "audit": False,
        "trial_match": True,
    },
    "Nurse": {
        "upload": True,
        "analytics": False,
        "admin": False,
        "audit": False,
        "trial_match": False,
    },
    "Administrator": {
        "upload": True,
        "analytics": True,
        "admin": True,
        "audit": True,
        "trial_match": True,
    },
    "Researcher": {
        "upload": False,
        "analytics": True,
        "admin": False,
        "audit": False,
        "trial_match": True,
    },
}


def _normalize_role(role: Any) -> str:
    return str(role or "").strip().title()


def has_permission(role: Any, permission: str) -> bool:
    normalized_role = _normalize_role(role)
    return bool(ROLE_PERMISSIONS.get(normalized_role, {}).get(permission, False))


def get_permission_matrix() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for role, permissions in ROLE_PERMISSIONS.items():
        rows.append(
            {
                "role": role,
                "upload": permissions.get("upload", False),
                "analytics": permissions.get("analytics", False),
                "admin": permissions.get("admin", False),
                "audit": permissions.get("audit", False),
                "trial_match": permissions.get("trial_match", False),
            }
        )
    return rows
