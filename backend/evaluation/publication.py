from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from backend.evaluation.benchmark import MODEL_PATH, reference_evaluation_artifacts
from backend.evaluation.report import generate_research_report


DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "heart.csv"
PACKAGE_NAMES = [
    "fastapi",
    "streamlit",
    "scikit-learn",
    "pandas",
    "numpy",
    "plotly",
    "shap",
    "python-jose",
    "passlib",
    "xgboost",
    "fhir.resources",
]


def _safe_version(package_name: str) -> str | None:
    try:
        return metadata.version(package_name)
    except Exception:
        return None


def _file_checksum(path: Path) -> str | None:
    if not path.exists():
        return None

    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8192), b""):
                digest.update(chunk)
    except Exception:
        return None
    return digest.hexdigest()


def _safe_divide(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return float(numerator / denominator)


def _round_or_none(value: Any, digits: int = 4):
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except Exception:
        return None


def _as_int_array(values: Any) -> np.ndarray:
    array = np.asarray(values)
    if array.size == 0:
        return np.asarray([], dtype=int)
    return array.astype(int)


def _as_float_array(values: Any | None) -> np.ndarray | None:
    if values is None:
        return None
    array = np.asarray(values)
    if array.size == 0:
        return None
    return array.astype(float)


def _probability_like_scores(values: Sequence[Any] | None) -> np.ndarray | None:
    array = _as_float_array(values)
    if array is None:
        return None

    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return None

    if finite.min() < 0.0 or finite.max() > 1.0:
        transformed = 1.0 / (1.0 + np.exp(-np.clip(array, -20.0, 20.0)))
        return np.clip(transformed, 0.0, 1.0)

    return np.clip(array, 0.0, 1.0)


def _core_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    y_score: Sequence[Any] | None = None,
) -> Dict[str, Any]:
    y_true_arr = _as_int_array(y_true)
    y_pred_arr = _as_int_array(y_pred)
    y_score_arr = _as_float_array(y_score)
    probability_scores = _probability_like_scores(y_score)

    if y_true_arr.size == 0:
        return {
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "balanced_accuracy": None,
            "specificity": None,
            "mcc": None,
            "roc_auc": None,
            "brier_score": None,
            "support": 0,
            "positive_rate": None,
            "prevalence": None,
        }

    matrix = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    if matrix.shape == (2, 2):
        tn, fp, fn, tp = matrix.ravel()
    else:
        tn = int(matrix[0, 0])
        fp = fn = tp = 0

    metrics: Dict[str, Any] = {
        "accuracy": _round_or_none(accuracy_score(y_true_arr, y_pred_arr)),
        "precision": _round_or_none(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "recall": _round_or_none(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "f1": _round_or_none(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        "balanced_accuracy": _round_or_none(balanced_accuracy_score(y_true_arr, y_pred_arr)),
        "specificity": _round_or_none(_safe_divide(tn, tn + fp)),
        "mcc": _round_or_none(matthews_corrcoef(y_true_arr, y_pred_arr)),
        "support": int(y_true_arr.size),
        "positive_rate": _round_or_none(np.mean(y_pred_arr)),
        "prevalence": _round_or_none(np.mean(y_true_arr)),
    }

    if y_score_arr is not None and len(np.unique(y_true_arr)) > 1:
        try:
            metrics["roc_auc"] = _round_or_none(roc_auc_score(y_true_arr, y_score_arr))
        except Exception:
            metrics["roc_auc"] = None
        try:
            if probability_scores is not None:
                metrics["brier_score"] = _round_or_none(
                    brier_score_loss(y_true_arr, probability_scores)
                )
            else:
                metrics["brier_score"] = None
        except Exception:
            metrics["brier_score"] = None
    else:
        metrics["roc_auc"] = None
        metrics["brier_score"] = None

    return metrics


def _bootstrap_confidence_interval(values: Sequence[float]) -> Dict[str, Any] | None:
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return None

    if array.size == 1:
        value = _round_or_none(array[0])
        return {
            "mean": value,
            "ci_low": value,
            "ci_high": value,
            "std": 0.0,
            "count": 1,
        }

    return {
        "mean": _round_or_none(np.mean(array)),
        "ci_low": _round_or_none(np.percentile(array, 2.5)),
        "ci_high": _round_or_none(np.percentile(array, 97.5)),
        "std": _round_or_none(np.std(array, ddof=1)),
        "count": int(array.size),
    }


def bootstrap_confidence_intervals(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    y_score: Sequence[Any] | None = None,
    *,
    n_bootstrap: int = 400,
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    y_true_arr = _as_int_array(y_true)
    y_pred_arr = _as_int_array(y_pred)
    y_score_arr = _as_float_array(y_score)

    if y_true_arr.size == 0:
        return []

    rng = np.random.default_rng(random_state)
    bootstrap_values: Dict[str, List[float]] = {
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1": [],
        "balanced_accuracy": [],
        "specificity": [],
        "mcc": [],
        "roc_auc": [],
        "brier_score": [],
    }

    for _ in range(max(1, n_bootstrap)):
        indices = rng.integers(0, y_true_arr.size, y_true_arr.size)
        sample_true = y_true_arr[indices]
        sample_pred = y_pred_arr[indices]
        sample_score = y_score_arr[indices] if y_score_arr is not None else None

        if np.unique(sample_true).size == 0:
            continue

        sample_metrics = _core_metrics(sample_true, sample_pred, sample_score)
        for key in bootstrap_values:
            value = sample_metrics.get(key)
            if value is not None:
                bootstrap_values[key].append(float(value))

    full_metrics = _core_metrics(y_true_arr, y_pred_arr, y_score_arr)
    rows: List[Dict[str, Any]] = []
    for metric_name in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
        "specificity",
        "mcc",
        "roc_auc",
        "brier_score",
    ]:
        ci = _bootstrap_confidence_interval(bootstrap_values.get(metric_name, []))
        if ci is None:
            rows.append(
                {
                    "metric": metric_name,
                    "estimate": full_metrics.get(metric_name),
                    "ci_low": None,
                    "ci_high": None,
                    "std": None,
                    "bootstrap_samples": 0,
                }
            )
        else:
            rows.append(
                {
                    "metric": metric_name,
                    "estimate": full_metrics.get(metric_name),
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                    "std": ci["std"],
                    "bootstrap_samples": ci["count"],
                }
            )

    return rows


def _age_band(value: Any) -> str:
    try:
        age = int(float(value))
    except Exception:
        return "Unknown"

    if age < 40:
        return "<40"
    if age < 55:
        return "40-54"
    if age < 70:
        return "55-69"
    return "70+"


def _subgroup_row(
    subgroup: str,
    label: str,
    mask: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None,
) -> Dict[str, Any] | None:
    if mask.sum() == 0:
        return None

    metrics = _core_metrics(
        y_true[mask],
        y_pred[mask],
        y_score[mask] if y_score is not None else None,
    )
    return {
        "subgroup": subgroup,
        "label": label,
        "support": int(mask.sum()),
        **metrics,
    }


def analyze_subgroups() -> Dict[str, List[Dict[str, Any]]]:
    artifacts = reference_evaluation_artifacts()
    X_test = artifacts["X_test"].copy()
    y_true = _as_int_array(artifacts["y_test"])
    y_pred = _as_int_array(artifacts["y_pred"])
    y_score = _as_float_array(artifacts.get("y_score"))

    outputs: Dict[str, List[Dict[str, Any]]] = {
        "sex": [],
        "age_band": [],
    }

    if "sex" in X_test.columns:
        sex_values = sorted(pd.Series(X_test["sex"]).dropna().unique().tolist())
        for sex_value in sex_values:
            try:
                numeric_value = int(float(sex_value))
            except Exception:
                numeric_value = sex_value
            label = f"Code {numeric_value}"
            if str(numeric_value) == "0":
                label = "Sex Code 0"
            elif str(numeric_value) == "1":
                label = "Sex Code 1"

            mask = np.asarray(X_test["sex"] == sex_value)
            row = _subgroup_row("sex", label, mask, y_true, y_pred, y_score)
            if row is not None:
                outputs["sex"].append(row)

    if "age" in X_test.columns:
        age_groups = pd.cut(
            pd.to_numeric(X_test["age"], errors="coerce"),
            bins=[0, 40, 55, 70, 120],
            labels=["<40", "40-54", "55-69", "70+"],
            include_lowest=True,
            right=False,
        )
        for label in ["<40", "40-54", "55-69", "70+"]:
            mask = np.asarray(age_groups == label)
            row = _subgroup_row("age_band", label, mask, y_true, y_pred, y_score)
            if row is not None:
                outputs["age_band"].append(row)

    return outputs


def calibration_summary() -> Dict[str, Any]:
    artifacts = reference_evaluation_artifacts()
    y_true = _as_int_array(artifacts["y_test"])
    y_score = _as_float_array(artifacts.get("y_score"))
    probability_scores = _probability_like_scores(y_score)

    if probability_scores is None or y_true.size == 0 or len(np.unique(y_true)) < 2:
        return {
            "brier_score": None,
            "bins": [],
            "note": "Calibration requires probability estimates and both classes in the holdout set.",
        }

    n_bins = min(8, max(3, y_true.size // 10))
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true,
        probability_scores,
        n_bins=n_bins,
        strategy="uniform",
    )

    bins: List[Dict[str, Any]] = []
    for index, (predicted, observed) in enumerate(
        zip(mean_predicted_value, fraction_of_positives),
        start=1,
    ):
        bins.append(
            {
                "bin": index,
                "mean_predicted": _round_or_none(predicted),
                "fraction_positive": _round_or_none(observed),
                "calibration_gap": _round_or_none(observed - predicted),
            }
        )

    try:
        brier = _round_or_none(brier_score_loss(y_true, probability_scores))
    except Exception:
        brier = None

    return {
        "brier_score": brier,
        "bins": bins,
        "note": "Lower calibration gap and lower Brier score indicate better probability calibration.",
    }


def build_model_card(reference_report: Dict[str, Any], confidence_intervals: List[Dict[str, Any]]) -> Dict[str, Any]:
    model_metrics = reference_report.get("model_metrics", {}) or {}
    return {
        "model_name": "MediIntel-AI Heart Risk Classifier",
        "version": "day57-publication-pack",
        "intended_use": [
            "Clinical decision support for cardiovascular risk screening",
            "Research evaluation and benchmarking in a controlled demo setting",
        ],
        "out_of_scope": [
            "Autonomous diagnosis",
            "Emergency triage decisions",
            "Replacement for clinician judgment",
        ],
        "inputs": reference_report.get("dataset", {}).get("features", []),
        "output": "Binary heart disease risk prediction with explainability and clinical context",
        "training_data": {
            "source": "Local heart.csv dataset bundled with the project",
            "samples": reference_report.get("dataset", {}).get("samples", 0),
            "features": len(reference_report.get("dataset", {}).get("features", []) or []),
        },
        "evaluation_summary": {
            "accuracy": model_metrics.get("accuracy"),
            "precision": model_metrics.get("precision"),
            "recall": model_metrics.get("recall"),
            "f1": model_metrics.get("f1"),
            "roc_auc": model_metrics.get("roc_auc"),
            "confidence_intervals": confidence_intervals,
        },
        "limitations": [
            "Single-dataset evaluation limits external generalizability.",
            "Sex values are treated as the dataset's numeric code, which should be interpreted cautiously.",
            "Calibration and subgroup analysis are descriptive and do not replace prospective validation.",
        ],
        "ethical_considerations": [
            "Use as decision support only.",
            "Maintain clinician oversight for all recommendations.",
            "Validate locally before deployment in any clinical environment.",
        ],
    }


def build_dataset_card(reference_report: Dict[str, Any]) -> Dict[str, Any]:
    dataset = reference_report.get("dataset", {}) or {}
    data_frame = pd.read_csv(DATA_PATH)
    label_counts = data_frame["target"].value_counts().sort_index().to_dict()

    return {
        "name": dataset.get("name", "Heart Disease Dataset"),
        "samples": int(dataset.get("samples", len(data_frame))),
        "train_samples": int(dataset.get("train_samples", 0)),
        "test_samples": int(dataset.get("test_samples", 0)),
        "features": list(dataset.get("features", [])),
        "target_distribution": {
            "class_0": int(label_counts.get(0, 0)),
            "class_1": int(label_counts.get(1, 0)),
        },
        "notes": [
            "Columns are numeric and aligned to the bundled heart disease benchmark.",
            "Sensitive attributes are limited in this dataset; treat results as research-grade rather than clinically validated.",
        ],
        "data_checksum": _file_checksum(DATA_PATH),
    }


def build_reproducibility_manifest(reference_report: Dict[str, Any]) -> Dict[str, Any]:
    dataset = reference_report.get("dataset", {}) or {}
    package_versions = {
        name: _safe_version(name)
        for name in PACKAGE_NAMES
    }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "model_path": str(MODEL_PATH),
        "model_checksum": _file_checksum(MODEL_PATH),
        "data_path": str(DATA_PATH),
        "data_checksum": _file_checksum(DATA_PATH),
        "package_versions": package_versions,
        "evaluation_split": {
            "train_samples": dataset.get("train_samples", 0),
            "test_samples": dataset.get("test_samples", 0),
            "random_state": 42,
        },
    }


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    def cell(value: Any) -> str:
        if value is None:
            return "N/A"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)

    header_line = " | ".join(headers)
    separator_line = " | ".join(["---"] * len(headers))
    row_lines = [" | ".join(cell(value) for value in row) for row in rows]
    return "\n".join([header_line, separator_line, *row_lines])


def build_publication_markdown(package: Dict[str, Any]) -> str:
    report = package.get("research_report", {}) or {}
    model_card = package.get("model_card", {}) or {}
    dataset_card = package.get("dataset_card", {}) or {}
    reproducibility = package.get("reproducibility", {}) or {}
    confidence = package.get("confidence_intervals", []) or []
    subgroup = package.get("subgroup_analysis", {}) or {}
    calibration = package.get("calibration", {}) or {}

    lines: List[str] = []
    lines.append("# MediIntel-AI Publication Pack")
    lines.append("")
    lines.append("## Abstract")
    lines.append(
        report.get("summary")
        or "MediIntel-AI combines PDF extraction, medical NLP, graph retrieval, SHAP explanations, multi-agent reasoning, benchmarking, and secure clinical workflow support."
    )
    lines.append("")
    lines.append("## Experimental Results")
    lines.append(_markdown_table(
        ["Metric", "Estimate", "95% CI Low", "95% CI High"],
        [
            [
                row.get("metric"),
                row.get("estimate"),
                row.get("ci_low"),
                row.get("ci_high"),
            ]
            for row in confidence
        ],
    ))
    lines.append("")
    lines.append("## Subgroup Analysis")
    for subgroup_name, rows in subgroup.items():
        lines.append(f"### {subgroup_name.replace('_', ' ').title()}")
        if rows:
            lines.append(
                _markdown_table(
                    ["Label", "Support", "Accuracy", "F1", "ROC-AUC"],
                    [
                        [
                            row.get("label"),
                            row.get("support"),
                            row.get("accuracy"),
                            row.get("f1"),
                            row.get("roc_auc"),
                        ]
                        for row in rows
                    ],
                )
            )
        else:
            lines.append("No subgroup rows available.")
        lines.append("")

    lines.append("## Calibration")
    if calibration.get("bins"):
        lines.append(
            _markdown_table(
                ["Bin", "Predicted", "Observed", "Gap"],
                [
                    [
                        row.get("bin"),
                        row.get("mean_predicted"),
                        row.get("fraction_positive"),
                        row.get("calibration_gap"),
                    ]
                    for row in calibration.get("bins", [])
                ],
            )
        )
        lines.append("")
    if calibration.get("brier_score") is not None:
        lines.append(f"Brier score: {calibration['brier_score']:.4f}")
        lines.append("")

    lines.append("## Model Card")
    lines.append(f"Model: {model_card.get('model_name', 'Unknown')}")
    lines.append(f"Version: {model_card.get('version', 'Unknown')}")
    lines.append("")
    lines.append("### Intended Use")
    for item in model_card.get("intended_use", []) or []:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("### Limitations")
    for item in model_card.get("limitations", []) or []:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("### Ethical Considerations")
    for item in model_card.get("ethical_considerations", []) or []:
        lines.append(f"- {item}")
    lines.append("")

    lines.append("## Dataset Card")
    lines.append(f"Dataset: {dataset_card.get('name', 'Unknown')}")
    lines.append(f"Samples: {dataset_card.get('samples', 0)}")
    lines.append(f"Target distribution: {dataset_card.get('target_distribution', {})}")
    lines.append("")
    lines.append("### Notes")
    for item in dataset_card.get("notes", []) or []:
        lines.append(f"- {item}")
    lines.append("")

    lines.append("## Reproducibility")
    lines.append(f"Python: {reproducibility.get('python_version', 'Unknown')}")
    lines.append(f"Platform: {reproducibility.get('platform', 'Unknown')}")
    lines.append(f"Model checksum: {reproducibility.get('model_checksum', 'Unknown')}")
    lines.append(f"Data checksum: {reproducibility.get('data_checksum', 'Unknown')}")
    lines.append("")

    lines.append("## Discussion")
    lines.append(
        "These results should be interpreted as a publication-oriented research prototype. "
        "The pipeline is designed for explainable experimentation, reproducibility, and clinical workflow integration, "
        "but it still requires prospective, multi-site external validation before any real-world deployment."
    )

    return "\n".join(lines).strip() + "\n"


@lru_cache(maxsize=1)
def generate_publication_pack() -> Dict[str, Any]:
    research_report = generate_research_report()
    artifacts = reference_evaluation_artifacts()
    y_true = artifacts["y_test"]
    y_pred = artifacts["y_pred"]
    y_score = artifacts.get("y_score")

    confidence_intervals = bootstrap_confidence_intervals(
        y_true,
        y_pred,
        y_score,
        n_bootstrap=400,
    )
    subgroup_analysis = analyze_subgroups()
    calibration = calibration_summary()

    package = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": (
            "Day 57 adds publication-grade reproducibility, confidence intervals, "
            "subgroup analysis, calibration, and exportable model/dataset cards."
        ),
        "research_report": research_report,
        "confidence_intervals": confidence_intervals,
        "subgroup_analysis": subgroup_analysis,
        "calibration": calibration,
        "model_card": build_model_card(research_report, confidence_intervals),
        "dataset_card": build_dataset_card(research_report),
        "reproducibility": build_reproducibility_manifest(research_report),
    }
    package["markdown"] = build_publication_markdown(package)
    package["export_filename"] = "mediintel_publication_pack.md"
    package["json_export_filename"] = "mediintel_publication_pack.json"
    return package
