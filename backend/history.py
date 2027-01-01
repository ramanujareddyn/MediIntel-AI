"""Patient longitudinal history storage helpers."""

from __future__ import annotations

from datetime import datetime, timedelta
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

from backend.database import DB_PATH
from backend.storage import get_reports


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _normalize_patient_id(patient_id: Any) -> str:
    value = str(patient_id or "").strip()
    return value or "unknown"


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except Exception:
        return default


def _coerce_int(value: Any, default: int = 0) -> int:
    try:
        if value in (None, ""):
            return default
        return int(float(value))
    except Exception:
        return default


def _parse_datetime(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None

    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except Exception:
        return None


def _derive_report_date(raw_date: Any, last_seen_dt: datetime | None) -> tuple[str, datetime | None]:
    parsed = _parse_datetime(raw_date)
    if parsed is not None:
        return str(raw_date).strip(), parsed

    if last_seen_dt is None:
        last_seen_dt = datetime(1970, 1, 1)
    else:
        last_seen_dt = last_seen_dt + timedelta(minutes=1)

    return last_seen_dt.isoformat(timespec="seconds"), last_seen_dt


def ensure_patient_history_table() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS patient_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT,
                report_date TEXT,
                cholesterol REAL,
                glucose REAL,
                risk_score INTEGER,
                risk_level TEXT
            )
            """
        )
        conn.commit()

        cursor = conn.execute("SELECT COUNT(*) FROM patient_reports")
        count_row = cursor.fetchone()
        existing_rows = int(count_row[0] if count_row and count_row[0] is not None else 0)
        legacy_reports = get_reports()
        if not legacy_reports:
            return

        if existing_rows == 0:
            rows = []
            last_seen_dt = None
            for report in legacy_reports:
                entities = report.get("entities") or {}
                legacy_filename = str(report.get("filename") or "").strip()
                legacy_patient_id = report.get("patient_id")
                if legacy_patient_id:
                    patient_key = _normalize_patient_id(legacy_patient_id)
                else:
                    patient_key = _normalize_patient_id(Path(legacy_filename).stem)

                report_date, last_seen_dt = _derive_report_date(
                    report.get("created_at") or report.get("report_date"),
                    last_seen_dt,
                )

                rows.append(
                    (
                        patient_key,
                        report_date,
                        _coerce_float(entities.get("cholesterol", 0)),
                        _coerce_float(entities.get("glucose", 0)),
                        _coerce_int(report.get("risk_score", 0)),
                        str(report.get("risk_level", "Unknown")),
                    )
                )

            conn.executemany(
                """
                INSERT INTO patient_reports
                (
                    patient_id,
                    report_date,
                    cholesterol,
                    glucose,
                    risk_score,
                    risk_level
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
            return

        existing_history_rows = conn.execute(
            """
            SELECT id, report_date
            FROM patient_reports
            ORDER BY id ASC
            """
        ).fetchall()

        if not existing_history_rows:
            return

        updates = []
        last_seen_dt = None
        for report, row in zip(legacy_reports, existing_history_rows):
            current_date = str(row["report_date"] or "").strip()
            if current_date:
                parsed = _parse_datetime(current_date)
                if parsed is not None:
                    last_seen_dt = parsed
                continue

            report_date, last_seen_dt = _derive_report_date(
                report.get("created_at") or report.get("report_date"),
                last_seen_dt,
            )
            updates.append((report_date, row["id"]))

        if updates:
            conn.executemany(
                """
                UPDATE patient_reports
                SET report_date = ?
                WHERE id = ?
                """,
                updates,
            )
            conn.commit()


ensure_patient_history_table()


def save_report(
    patient_id: Any,
    date: str,
    cholesterol: float,
    glucose: float,
    risk_score: int,
    risk_level: str,
) -> None:
    patient_key = _normalize_patient_id(patient_id)

    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO patient_reports
            (
                patient_id,
                report_date,
                cholesterol,
                glucose,
                risk_score,
                risk_level
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                patient_key,
                str(date),
                float(cholesterol),
                float(glucose),
                int(risk_score),
                str(risk_level),
            ),
        )
        conn.commit()


def get_history(patient_id: Any) -> List[Dict[str, Any]]:
    patient_key = _normalize_patient_id(patient_id)

    with _connect() as conn:
        cursor = conn.execute(
            """
            SELECT
                report_date,
                cholesterol,
                glucose,
                risk_score,
                risk_level
            FROM patient_reports
            WHERE patient_id = ?
            ORDER BY report_date ASC, id ASC
            """,
            (patient_key,),
        )
        rows = cursor.fetchall()

    return [
        {
            "report_date": row["report_date"],
            "cholesterol": row["cholesterol"],
            "glucose": row["glucose"],
            "risk_score": row["risk_score"],
            "risk_level": row["risk_level"],
        }
        for row in rows
    ]


def get_patient_ids(limit: int = 100) -> List[str]:
    try:
        limit_value = max(1, min(int(limit), 1000))
    except Exception:
        limit_value = 100

    with _connect() as conn:
        cursor = conn.execute(
            """
            SELECT DISTINCT patient_id
            FROM patient_reports
            WHERE COALESCE(patient_id, '') <> ''
            ORDER BY patient_id ASC
            LIMIT ?
            """,
            (limit_value,),
        )
        rows = cursor.fetchall()

    return [str(row["patient_id"]) for row in rows]
