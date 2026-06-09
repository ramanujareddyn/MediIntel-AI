import json
import os

REPORT_FILE = "data/reports/history.json"


def _ensure_history_file():
    os.makedirs(
        os.path.dirname(REPORT_FILE),
        exist_ok=True
    )

    if not os.path.exists(REPORT_FILE):

        with open(REPORT_FILE, "w") as f:
            json.dump([], f)


def save_report(report):

    _ensure_history_file()

    with open(REPORT_FILE, "r") as f:
        try:
            reports = json.load(f)
        except json.JSONDecodeError:
            reports = []

    reports.append(report)

    with open(REPORT_FILE, "w") as f:
        json.dump(reports, f, indent=4)


def get_reports():

    _ensure_history_file()

    with open(REPORT_FILE, "r") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return []
