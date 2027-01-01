import os
import sqlite3

DB_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "data",
    "reports"
)
DB_PATH = os.path.join(DB_DIR, "reports.db")

os.makedirs(DB_DIR, exist_ok=True)

conn = sqlite3.connect(
    DB_PATH,
    check_same_thread=False
)

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT,
    risk_score INTEGER,
    risk_level TEXT,
    doctor_notes TEXT
)
""")

conn.commit()

cursor.execute("PRAGMA table_info(reports)")
columns = [row[1] for row in cursor.fetchall()]
if "doctor_notes" not in columns:
    cursor.execute(
        "ALTER TABLE reports ADD COLUMN doctor_notes TEXT"
    )
    conn.commit()

cursor.execute("""
CREATE TABLE IF NOT EXISTS medical_entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT,
    entity_text TEXT,
    canonical_name TEXT,
    label TEXT,
    entity_type TEXT,
    umls_id TEXT,
    confidence REAL,
    source TEXT,
    value TEXT
)
""")
conn.commit()

cursor.execute("""
CREATE TABLE IF NOT EXISTS agent_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id TEXT,
    filename TEXT,
    doctor_output TEXT,
    pharmacist_output TEXT,
    risk_output TEXT,
    evidence_output TEXT,
    auditor_output TEXT,
    diagnosis TEXT,
    medication_review TEXT,
    audit TEXT,
    consensus TEXT,
    risk_level TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
)
""")
conn.commit()

cursor.execute("PRAGMA table_info(agent_logs)")
agent_log_columns = [row[1] for row in cursor.fetchall()]
for column_name, column_type in [
    ("patient_id", "TEXT"),
    ("doctor_output", "TEXT"),
    ("pharmacist_output", "TEXT"),
    ("risk_output", "TEXT"),
    ("evidence_output", "TEXT"),
    ("auditor_output", "TEXT"),
    ("diagnosis", "TEXT"),
    ("medication_review", "TEXT"),
    ("audit", "TEXT"),
    ("consensus", "TEXT"),
    ("risk_level", "TEXT"),
    ("created_at", "TEXT"),
]:
    if column_name not in agent_log_columns:
        cursor.execute(
            f"ALTER TABLE agent_logs ADD COLUMN {column_name} {column_type}"
        )
        conn.commit()

def save_report_db(
    filename,
    risk_score,
    risk_level,
    doctor_notes=""
):

    cursor.execute(
        """
        INSERT INTO reports
        (
            filename,
            risk_score,
            risk_level,
            doctor_notes
        )
        VALUES (?, ?, ?, ?)
        """,
        (
            filename,
            risk_score,
            risk_level,
            doctor_notes
        )
    )

    conn.commit()
def get_reports_db():

    cursor.execute(
        """
        SELECT
            filename,
            risk_score,
            risk_level,
            doctor_notes
        FROM reports
        """
    )

    rows = cursor.fetchall()

    reports = []

    for row in rows:

        reports.append({
            "filename": row[0],
            "risk_score": row[1],
            "risk_level": row[2],
            "doctor_notes": row[3]
        })

    return reports


def save_medical_entities(filename, entities):

    if not entities:
        return 0

    rows = []
    for entity in entities:
        rows.append(
            (
                filename,
                entity.get("text", ""),
                entity.get("canonical_name", entity.get("text", "")),
                entity.get("label", ""),
                entity.get("type", ""),
                entity.get("umls_id"),
                float(entity.get("confidence", 0) or 0),
                entity.get("source", ""),
                entity.get("value"),
            )
        )

    cursor.executemany(
        """
        INSERT INTO medical_entities
        (
            filename,
            entity_text,
            canonical_name,
            label,
            entity_type,
            umls_id,
            confidence,
            source,
            value
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    return len(rows)


def save_agent_log(
    filename,
    diagnosis="",
    medication_review="",
    audit="",
    consensus="",
    risk_level="",
    patient_id="",
    doctor_output="",
    pharmacist_output="",
    risk_output="",
    evidence_output="",
    auditor_output="",
):

    doctor_text = doctor_output or diagnosis or ""
    pharmacist_text = pharmacist_output or medication_review or ""
    risk_text = risk_output or (f"Predicted risk level: {risk_level}" if risk_level else "")
    evidence_text = evidence_output or ""
    auditor_text = auditor_output or audit or ""

    cursor.execute(
        """
        INSERT INTO agent_logs
        (
            patient_id,
            filename,
            doctor_output,
            pharmacist_output,
            risk_output,
            evidence_output,
            auditor_output,
            diagnosis,
            medication_review,
            audit,
            consensus,
            risk_level
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(patient_id or "") or None,
            filename,
            doctor_text,
            pharmacist_text,
            risk_text,
            evidence_text,
            auditor_text,
            doctor_text,
            pharmacist_text,
            auditor_text,
            consensus,
            risk_level,
        )
    )
    conn.commit()


def get_agent_logs(limit=20):

    try:
        limit_value = max(1, min(int(limit), 100))
    except Exception:
        limit_value = 20

    cursor.execute(
        """
        SELECT
            id,
            patient_id,
            filename,
            doctor_output,
            pharmacist_output,
            risk_output,
            evidence_output,
            auditor_output,
            diagnosis,
            medication_review,
            audit,
            consensus,
            risk_level,
            created_at
        FROM agent_logs
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit_value,)
    )

    rows = cursor.fetchall()

    return [
        {
            "id": row[0],
            "patient_id": row[1],
            "filename": row[2],
            "doctor_output": row[3],
            "pharmacist_output": row[4],
            "risk_output": row[5],
            "evidence_output": row[6],
            "auditor_output": row[7],
            "diagnosis": row[8],
            "medication_review": row[9],
            "audit": row[10],
            "consensus": row[11],
            "risk_level": row[12],
            "created_at": row[13],
        }
        for row in rows
    ]


def get_agent_stats():

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM agent_logs
        """
    )
    cases_reviewed = cursor.fetchone()[0]

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM agent_logs
        WHERE risk_level='High'
        """
    )
    high_risk_cases = cursor.fetchone()[0]

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM agent_logs
        WHERE COALESCE(medication_review, '') <> ''
        """
    )
    medication_reviews = cursor.fetchone()[0]

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM agent_logs
        WHERE COALESCE(audit, '') <> ''
        """
    )
    audits_completed = cursor.fetchone()[0]

    return {
        "agent_cases_reviewed": cases_reviewed,
        "agent_high_risk_cases": high_risk_cases,
        "agent_medication_reviews": medication_reviews,
        "agent_audits_completed": audits_completed,
    }


def get_top_diseases(limit=5):

    cursor.execute(
        """
        SELECT
            COALESCE(canonical_name, entity_text) AS disease_name,
            COUNT(*) AS count
        FROM medical_entities
        WHERE LOWER(COALESCE(label, '')) = 'disease'
           OR LOWER(COALESCE(entity_type, '')) = 'disease'
        GROUP BY COALESCE(canonical_name, entity_text)
        ORDER BY count DESC, disease_name ASC
        LIMIT ?
        """,
        (int(limit),)
    )

    rows = cursor.fetchall()

    return [
        {
            "disease": row[0],
            "count": row[1],
        }
        for row in rows
    ]


def get_medical_entity_stats():

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM medical_entities
        """
    )
    total_entities = cursor.fetchone()[0]

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM medical_entities
        WHERE LOWER(COALESCE(entity_type, '')) = 'disease'
        """
    )
    disease_entities = cursor.fetchone()[0]

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM medical_entities
        WHERE LOWER(COALESCE(entity_type, '')) = 'symptom'
        """
    )
    symptom_entities = cursor.fetchone()[0]

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM medical_entities
        WHERE LOWER(COALESCE(entity_type, '')) = 'medication'
        """
    )
    medication_entities = cursor.fetchone()[0]

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM medical_entities
        WHERE COALESCE(umls_id, '') <> ''
        """
    )
    linked_entities = cursor.fetchone()[0]

    return {
        "medical_entity_total": total_entities,
        "medical_diseases": disease_entities,
        "medical_symptoms": symptom_entities,
        "medical_medications": medication_entities,
        "medical_linked_entities": linked_entities,
    }


def get_dashboard_stats():

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM reports
        """
    )

    total_reports = cursor.fetchone()[0]

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM reports
        WHERE risk_level='High'
        """
    )

    high_risk = cursor.fetchone()[0]

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM reports
        WHERE risk_level='Moderate'
        """
    )

    moderate_risk = cursor.fetchone()[0]

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM reports
        WHERE risk_level='Low'
        """
    )

    low_risk = cursor.fetchone()[0]

    medical_stats = get_medical_entity_stats()
    top_diseases = get_top_diseases()
    agent_stats = get_agent_stats()

    return {
        "total_reports": total_reports,
        "high_risk": high_risk,
        "moderate_risk": moderate_risk,
        "low_risk": low_risk,
        **medical_stats,
        **agent_stats,
        "top_diseases": top_diseases,
    }
