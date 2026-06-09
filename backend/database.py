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

    return {
        "total_reports": total_reports,
        "high_risk": high_risk,
        "moderate_risk": moderate_risk,
        "low_risk": low_risk
    }
