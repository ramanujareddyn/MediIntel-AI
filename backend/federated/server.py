from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np

from backend.database import DB_PATH
from backend.federated.aggregator import aggregate_models
from backend.federated.client import (
    CLASS_NAMES,
    build_training_batch,
    predict_with_model,
    train_local_model,
)
from backend.history import ensure_patient_history_table


STATE_FILE = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "reports"
    / "federated_state.json"
)

DEFAULT_ARCHITECTURE = [
    "Hospital A -> Local Training -> Weight Updates -> Aggregation Server",
    "Hospital B -> Local Training -> Weight Updates -> Aggregation Server",
    "Aggregation Server -> Global Model -> Federated Dashboard",
]


def _connect() -> sqlite3.Connection:
    ensure_patient_history_table()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _coerce_int(value: Any, default: int = 0) -> int:
    try:
        if value in (None, ""):
            return default
        return int(float(value))
    except Exception:
        return default


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except Exception:
        return default


def _sort_key(row: Dict[str, Any]) -> tuple[str, int]:
    report_date = str(row.get("report_date") or "").strip()
    row_id = _coerce_int(row.get("id"), 0)
    return report_date, row_id


def _normalize_patient_id(patient_id: Any, fallback: str) -> str:
    value = str(patient_id or "").strip()
    return value or fallback


def _fetch_patient_reports() -> List[Dict[str, Any]]:
    with _connect() as conn:
        cursor = conn.execute(
            """
            SELECT
                id,
                patient_id,
                report_date,
                cholesterol,
                glucose,
                risk_score,
                risk_level
            FROM patient_reports
            WHERE COALESCE(report_date, '') <> ''
            ORDER BY report_date ASC, id ASC
            """
        )
        rows = cursor.fetchall()

    return [
        {
            "id": int(row["id"]),
            "patient_id": row["patient_id"],
            "report_date": row["report_date"],
            "cholesterol": row["cholesterol"],
            "glucose": row["glucose"],
            "risk_score": row["risk_score"],
            "risk_level": row["risk_level"],
        }
        for row in rows
    ]


def _partition_records(
    records: Sequence[Dict[str, Any]],
    hospital_count: int,
) -> List[Dict[str, Any]]:
    hospital_total = max(1, int(hospital_count))
    buckets: list[list[Dict[str, Any]]] = [[] for _ in range(hospital_total)]

    for index, record in enumerate(records):
        fallback_id = f"patient-{index}"
        patient_key = _normalize_patient_id(record.get("patient_id"), fallback_id)
        digest = hashlib.sha256(patient_key.encode("utf-8")).hexdigest()
        bucket_index = int(digest, 16) % hospital_total
        buckets[bucket_index].append(record)

    hospitals: list[Dict[str, Any]] = []
    for index, bucket in enumerate(buckets, start=1):
        if not bucket:
            continue
        hospitals.append(
            {
                "hospital_id": f"Hospital {index}",
                "records": sorted(bucket, key=_sort_key),
            }
        )

    return hospitals


def _split_train_validation(
    records: Sequence[Dict[str, Any]],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    ordered = sorted(records, key=_sort_key)
    if len(ordered) <= 1:
        return list(ordered), []

    validation_count = max(1, int(round(len(ordered) * 0.2)))
    if validation_count >= len(ordered):
        validation_count = len(ordered) - 1

    return list(ordered[:-validation_count]), list(ordered[-validation_count:])


def _evaluate_model(
    records: Sequence[Dict[str, Any]],
    coef: Sequence[Sequence[float]],
    intercept: Sequence[float],
) -> Dict[str, Any]:
    batch = build_training_batch(records)
    X = batch["X_train"]
    y = batch["y_train"]

    if X.size == 0 or y.size == 0:
        return {
            "samples": 0,
            "accuracy": 0.0,
            "loss": 0.0,
        }

    probabilities, predictions = predict_with_model(X, coef, intercept)
    accuracy = float(np.mean(predictions == y)) if y.size else 0.0
    loss = float(
        -np.mean(
            np.log(probabilities[np.arange(len(y)), y] + 1e-9)
        )
    )

    return {
        "samples": int(len(y)),
        "accuracy": round(accuracy * 100.0, 2),
        "loss": round(loss, 4),
    }


def _label_mix(records: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts = {label: 0 for label in CLASS_NAMES}
    for row in records:
        normalized = str(row.get("risk_level") or "").strip().lower()
        label_key = normalized.capitalize()
        if label_key in counts:
            counts[label_key] += 1
        else:
            score = _coerce_int(row.get("risk_score"), 1)
            if score <= 0:
                counts["Low"] += 1
            elif score == 1:
                counts["Moderate"] += 1
            else:
                counts["High"] += 1

    return counts


def _default_state(message: str = "Awaiting federated training.") -> Dict[str, Any]:
    return {
        "status": "Idle",
        "message": message,
        "privacy_level": "High",
        "privacy_summary": "Raw patient data stays local. Only model weights are shared.",
        "rounds_completed": 0,
        "model_version": 0,
        "participating_hospitals": 0,
        "requested_hospitals": 0,
        "global_accuracy": 0.0,
        "global_loss": 0.0,
        "communication_cost_kb": 0.0,
        "total_training_samples": 0,
        "total_evaluation_samples": 0,
        "feature_names": ["cholesterol", "glucose", "risk_score"],
        "class_names": list(CLASS_NAMES),
        "global_model": {
            "coef_": [],
            "intercept_": [],
        },
        "hospital_updates": [],
        "round_history": [],
        "architecture": list(DEFAULT_ARCHITECTURE),
        "insights": [
            "Run a federated round to train local hospital models and aggregate them centrally."
        ],
    }


def _load_state() -> Dict[str, Any]:
    if not STATE_FILE.exists():
        return _default_state()

    try:
        with STATE_FILE.open("r", encoding="utf-8") as handle:
            state = json.load(handle)
    except Exception:
        return _default_state("Unable to load federated state.")

    if not isinstance(state, dict):
        return _default_state()

    merged = _default_state()
    merged.update(state)
    return merged


def _save_state(state: Dict[str, Any]) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with STATE_FILE.open("w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2)


def _build_round_summary(state: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "round": state.get("rounds_completed", 0),
        "global_accuracy": state.get("global_accuracy", 0.0),
        "model_version": state.get("model_version", 0),
        "participating_hospitals": state.get("participating_hospitals", 0),
        "communication_cost_kb": state.get("communication_cost_kb", 0.0),
        "training_samples": state.get("total_training_samples", 0),
        "evaluation_samples": state.get("total_evaluation_samples", 0),
        "timestamp": state.get("last_trained_at"),
    }


def run_federated_round(
    hospital_count: int = 2,
    epochs: int = 200,
    learning_rate: float = 0.5,
) -> Dict[str, Any]:
    hospital_total = max(1, min(int(hospital_count), 10))
    epoch_total = max(1, min(int(epochs), 2000))
    learning_rate = max(0.001, float(learning_rate))

    records = _fetch_patient_reports()
    if not records:
        state = _default_state("No patient reports available for federated training.")
        state.update(
            {
                "requested_hospitals": hospital_total,
                "insights": [
                    "Upload patient reports before running federated training."
                ],
            }
        )
        _save_state(state)
        return state

    hospitals = _partition_records(records, hospital_total)
    if not hospitals:
        state = _default_state("No trainable hospital partitions were created.")
        state.update({"requested_hospitals": hospital_total})
        _save_state(state)
        return state

    updates: list[Dict[str, Any]] = []
    validation_records: list[Dict[str, Any]] = []
    total_training_samples = 0
    communication_cost_bytes = 0

    for hospital in hospitals:
        hospital_id = hospital["hospital_id"]
        hospital_records = hospital["records"]
        train_records, val_records = _split_train_validation(hospital_records)
        if not train_records:
            continue

        training_batch = build_training_batch(train_records)
        local_model = train_local_model(
            {
                **training_batch,
                "epochs": epoch_total,
                "learning_rate": learning_rate,
            }
        )

        coef = np.asarray(local_model["coef_"], dtype=float)
        intercept = np.asarray(local_model["intercept_"], dtype=float)
        local_validation = _evaluate_model(val_records, coef, intercept)
        total_training_samples += int(local_model.get("sample_count", 0))
        validation_records.extend(val_records)
        communication_cost_bytes += int((coef.size + intercept.size) * 8)

        updates.append(
            {
                "hospital_id": hospital_id,
                "sample_count": int(local_model.get("sample_count", 0)),
                "train_accuracy": float(local_model.get("local_accuracy", 0.0)),
                "train_loss": float(local_model.get("local_loss", 0.0)),
                "validation_count": int(local_validation.get("samples", 0)),
                "validation_accuracy": float(local_validation.get("accuracy", 0.0)),
                "label_mix": _label_mix(hospital_records),
                "coef_": coef.tolist(),
                "intercept_": intercept.tolist(),
            }
        )

    if not updates:
        state = _default_state("Hospitals did not produce any trainable updates.")
        state.update({"requested_hospitals": hospital_total})
        _save_state(state)
        return state

    global_coef = aggregate_models(
        [update["coef_"] for update in updates],
        [update["sample_count"] for update in updates],
    )
    global_intercept = aggregate_models(
        [update["intercept_"] for update in updates],
        [update["sample_count"] for update in updates],
    )

    evaluation_records = validation_records if validation_records else records
    global_eval = _evaluate_model(
        evaluation_records,
        global_coef,
        global_intercept,
    )

    previous_state = _load_state()
    round_number = int(previous_state.get("rounds_completed", 0)) + 1
    model_version = int(previous_state.get("model_version", 0)) + 1
    round_history = list(previous_state.get("round_history", []) or [])

    state = {
        "status": "Trained",
        "message": "Federated round completed successfully.",
        "last_trained_at": datetime.now().isoformat(timespec="seconds"),
        "privacy_level": "High",
        "privacy_summary": "Raw patient data stays local. Only model weights are shared.",
        "rounds_completed": round_number,
        "model_version": model_version,
        "participating_hospitals": len(updates),
        "requested_hospitals": hospital_total,
        "global_accuracy": float(global_eval.get("accuracy", 0.0)),
        "global_loss": float(global_eval.get("loss", 0.0)),
        "communication_cost_kb": round(communication_cost_bytes / 1024.0, 2),
        "total_training_samples": total_training_samples,
        "total_evaluation_samples": int(global_eval.get("samples", 0)),
        "feature_names": list(training_batch.get("feature_names", [])),
        "class_names": list(CLASS_NAMES),
        "global_model": {
            "coef_": np.asarray(global_coef, dtype=float).tolist(),
            "intercept_": np.asarray(global_intercept, dtype=float).tolist(),
        },
        "hospital_updates": updates,
        "round_history": round_history + [
            {
                "round": round_number,
                "global_accuracy": float(global_eval.get("accuracy", 0.0)),
                "model_version": model_version,
                "participating_hospitals": len(updates),
                "communication_cost_kb": round(communication_cost_bytes / 1024.0, 2),
                "training_samples": total_training_samples,
                "evaluation_samples": int(global_eval.get("samples", 0)),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
        ],
        "architecture": list(DEFAULT_ARCHITECTURE),
        "insights": [
            "Raw patient data never leaves the hospital boundary.",
            "Model weights are averaged at the aggregation server.",
            "Validation uses local holdout data and pooled evaluation reports.",
        ],
    }

    _save_state(state)
    return state


def get_federated_status(
    auto_bootstrap: bool = True,
    hospital_count: int = 2,
) -> Dict[str, Any]:
    state = _load_state()
    if auto_bootstrap and state.get("rounds_completed", 0) == 0:
        records = _fetch_patient_reports()
        if records:
            return run_federated_round(hospital_count=hospital_count)
    return state
