from __future__ import annotations

from datetime import datetime, timedelta
import sqlite3
from typing import Any, Dict, List, Mapping

from backend.database import DB_PATH
from backend.security.jwt_handler import create_access_token, decode_access_token
from backend.security.roles import get_permission_matrix


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_audit_table() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT,
                action TEXT,
                patient_id TEXT,
                file_name TEXT,
                role TEXT,
                hospital TEXT,
                status TEXT,
                details TEXT,
                ip_address TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


ensure_audit_table()


def _parse_timestamp(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None

    try:
        return datetime.fromisoformat(text)
    except Exception:
        return None


def log_audit(
    *,
    username: str,
    action: str,
    patient_id: str = "",
    file_name: str = "",
    role: str = "",
    hospital: str = "",
    status: str = "success",
    details: str = "",
    ip_address: str = "",
) -> None:
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO audit_logs
            (
                username,
                action,
                patient_id,
                file_name,
                role,
                hospital,
                status,
                details,
                ip_address,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(username or ""),
                str(action or ""),
                str(patient_id or ""),
                str(file_name or ""),
                str(role or ""),
                str(hospital or ""),
                str(status or ""),
                str(details or ""),
                str(ip_address or ""),
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
        conn.commit()


def get_audit_logs(limit: int = 20) -> List[Dict[str, Any]]:
    try:
        limit_value = max(1, min(int(limit), 100))
    except Exception:
        limit_value = 20

    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                username,
                action,
                patient_id,
                file_name,
                role,
                hospital,
                status,
                details,
                ip_address,
                created_at
            FROM audit_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit_value,),
        ).fetchall()

    return [dict(row) for row in rows]


def _count_recent_logins(window_minutes: int = 30) -> int:
    threshold = datetime.now() - timedelta(minutes=window_minutes)
    users: set[str] = set()

    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT username, created_at
            FROM audit_logs
            WHERE action = 'Login Success'
            """,
        ).fetchall()

    for row in rows:
        timestamp = _parse_timestamp(row["created_at"])
        if timestamp is None or timestamp < threshold:
            continue
        username = str(row["username"] or "").strip()
        if username:
            users.add(username)

    return len(users)


def _count_today(action_name: str) -> int:
    today = datetime.now().date().isoformat()
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT COUNT(*)
            FROM audit_logs
            WHERE action = ?
              AND created_at LIKE ?
            """,
            (action_name, f"{today}%"),
        ).fetchone()

    return int(row[0] if row and row[0] is not None else 0)


def _role_distribution() -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT role, COUNT(*) AS count
            FROM audit_logs
            WHERE action = 'Login Success'
            GROUP BY role
            ORDER BY count DESC, role ASC
            """,
        ).fetchall()

    return [{"role": row["role"], "count": int(row["count"])} for row in rows]


def get_security_status(current_user: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    jwt_health = "Healthy"
    try:
        token = create_access_token("healthcheck", role="Administrator", hospital="MediIntel")
        decode_access_token(token)
    except Exception:
        jwt_health = "Degraded"

    database_health = "Healthy"
    try:
        with _connect() as conn:
            conn.execute("SELECT 1").fetchone()
    except Exception:
        database_health = "Degraded"

    today = datetime.now().date().isoformat()
    users_online = _count_recent_logins()
    reports_today = _count_today("Uploaded report")
    failed_logins = _count_today("Login Failed")

    current_user_payload = {}
    if current_user is not None:
        current_user_payload = dict(current_user)

    return {
        "users_online": users_online,
        "reports_today": reports_today,
        "failed_logins": failed_logins,
        "jwt_status": jwt_health,
        "api_status": "Healthy",
        "database_status": database_health,
        "date": today,
        "role_distribution": _role_distribution(),
        "recent_activities": get_audit_logs(10),
        "permissions": get_permission_matrix(),
        "current_user": current_user_payload,
    }
