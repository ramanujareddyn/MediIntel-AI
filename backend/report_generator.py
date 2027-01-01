from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def _safe_str(value: Any, default: str = "N/A") -> str:
    if value is None:
        return default
    s = str(value).strip()
    return s if s else default


def _render_kv_block(rows: List[tuple[str, Any]]) -> List[Paragraph]:
    styles = getSampleStyleSheet()
    content: List[Paragraph] = []
    for k, v in rows:
        content.append(
            Paragraph(
                f"<b>{_safe_str(k, '')}:</b> {_safe_str(v, 'N/A')}",
                styles["BodyText"],
            )
        )
    return content


def _render_bullets(items: List[Any], prefix: str = "-") -> List[Paragraph]:
    styles = getSampleStyleSheet()
    if not items:
        return [Paragraph("None", styles["BodyText"])]

    out: List[Paragraph] = []
    for item in items:
        t = str(item).strip()
        if not t:
            continue
        out.append(Paragraph(f"{prefix} {t}", styles["BodyText"]))
    return out


def _embed_placeholder_logo(content: List[Any], styles: Dict[str, Any]) -> None:
    # ReportLab-safe: use a styled Paragraph block as a "logo placeholder".
    # (Avoid external image dependencies.)
    content.append(
        Paragraph(
            """
            <font size="12"><b>[ Hospital Logo ]</b></font>
            <br/>
            <font size="9" color="#475569">MediIntel-AI Hospital Network</font>
            """,
            styles["BodyText"],
        )
    )
    content.append(Spacer(1, 6))


def generate_pdf_report(
    filename: str,
    risk_score: Any,
    risk_level: str,
    recommendations: List[str],
    clinical_warnings: Optional[List[Any]] = None,
    *,
    # Optional richer context (kept keyword-only for backward compatibility)
    hospital_name: str = "MediIntel-AI Hospital",
    patient_info: Optional[Dict[str, Any]] = None,
    diagnosis: Optional[str] = None,
    confidence_score: Optional[Any] = None,
    shap_top_features: Optional[List[Dict[str, Any]]] = None,
    charts: Optional[Dict[str, Any]] = None,
    timeline: Optional[List[Dict[str, Any]]] = None,
    evidence: Optional[Dict[str, Any]] = None,
    clinical_consensus: Optional[str] = None,
    doctor_notes: Optional[Any] = None,
    clinical_explanation: Optional[List[str]] = None,
) -> bytes:
    """
    Generates a professional hospital-style PDF report.

    Backward compatible:
    - Existing callers can still use the original parameters only.
    - New fields are optional and keyword-only.
    """
    pdf_buffer = BytesIO()
    doc = SimpleDocTemplate(pdf_buffer, pagesize=letter)
    styles = getSampleStyleSheet()

    content: List[Any] = []

    # Header: Title + Logo placeholder
    content.append(Paragraph("MediIntel-AI Clinical Report", styles["Title"]))
    content.append(Spacer(1, 8))
    _embed_placeholder_logo(content, styles)
    content.append(Spacer(1, 10))

    # Source + Basic risk
    content.append(Paragraph(f"Source File: {_safe_str(filename)}", styles["BodyText"]))
    content.append(Spacer(1, 6))

    risk_rows = [
        ("Risk Score", risk_score),
        ("Risk Level", risk_level),
        ("Confidence", confidence_score if confidence_score is not None else "N/A"),
    ]
    content.extend(_render_kv_block(risk_rows))
    content.append(Spacer(1, 12))

    # Patient Info
    patient_info = patient_info or {}
    content.append(Paragraph("Patient Information", styles["Heading2"]))
    content.append(Spacer(1, 6))

    pi_rows = [
        ("Patient ID", patient_info.get("patient_id") or patient_info.get("id") or "Unknown"),
        ("Age", patient_info.get("age") or "Unknown"),
        ("Sex", patient_info.get("sex") or "Unknown"),
        ("Hospital", _safe_str(hospital_name)),
    ]
    content.extend(_render_kv_block(pi_rows))
    content.append(Spacer(1, 12))

    # Diagnosis
    content.append(Paragraph("Diagnosis", styles["Heading2"]))
    content.append(Spacer(1, 6))
    dx = diagnosis or f"{_safe_str(risk_level, 'Risk Assessment')} / Cardiovascular Risk Assessment"
    content.append(Paragraph(_safe_str(dx), styles["BodyText"]))
    content.append(Spacer(1, 12))

    # Recommendations
    content.append(Paragraph("Recommendations", styles["Heading2"]))
    content.append(Spacer(1, 6))
    content.extend(_render_bullets(recommendations or []))
    content.append(Spacer(1, 12))

    # Evidence
    content.append(Paragraph("Evidence", styles["Heading2"]))
    content.append(Spacer(1, 6))

    evidence = evidence or {}
    evidence_items = evidence.get("evidence_items") or evidence.get("medical_evidence") or []
    graph_rag_items = evidence.get("graph_rag") or evidence.get("graph_rag_items") or []

    if evidence_items:
        content.append(Paragraph("<b>Medical Evidence</b>", styles["BodyText"]))
        content.append(Spacer(1, 4))
        content.extend(_render_bullets([str(x) for x in evidence_items]))
        content.append(Spacer(1, 10))

    if graph_rag_items:
        content.append(Paragraph("<b>Graph-RAG Evidence</b>", styles["BodyText"]))
        content.append(Spacer(1, 4))
        content.extend(_render_bullets([str(x) for x in graph_rag_items]))
        content.append(Spacer(1, 10))

    if not evidence_items and not graph_rag_items:
        content.append(Paragraph("No evidence payload was provided by the pipeline.", styles["BodyText"]))

    content.append(Spacer(1, 12))

    # SHAP Explainability
    content.append(Paragraph("SHAP Explainability (Top Drivers)", styles["Heading2"]))
    content.append(Spacer(1, 6))

    shap_top_features = shap_top_features or []
    if shap_top_features:
        # Expect list of {"Feature":..., "Impact":...} or {"feature":...,"impact":...}
        rows = []
        for it in shap_top_features:
            if not isinstance(it, dict):
                continue
            feat = it.get("Feature", it.get("feature", None))
            impact = it.get("Impact", it.get("impact", None))
            rows.append((feat, impact))
        if rows:
            for feat, impact in rows[:12]:
                content.append(
                    Paragraph(
                        f"- {_safe_str(feat)}: {_safe_str(impact)}",
                        styles["BodyText"],
                    )
                )
        else:
            content.append(Paragraph("SHAP top features payload was empty/unusable.", styles["BodyText"]))
    else:
        # Fallback to bundled local asset if available (embed as text placeholder only;
        # ReportLab image embedding would require additional plumbing not guaranteed here)
        shap_img = Path("models/shap_summary.png")
        if shap_img.exists():
            content.append(
                Paragraph(
                    "<i>SHAP summary image is available, but was not embedded as an image in this PDF build.</i>",
                    styles["BodyText"],
                )
            )
        else:
            content.append(Paragraph("No SHAP data was provided by the pipeline.", styles["BodyText"]))

    content.append(Spacer(1, 12))

    # Charts
    content.append(Paragraph("Charts", styles["Heading2"]))
    content.append(Spacer(1, 6))
    charts = charts or {}
    if charts:
        # Render key chart metrics as KV text.
        for k in ["Cholesterol", "Glucose", "Average Cholesterol", "Average BP", "Risk Trend", "Risk Distribution"]:
            if k in charts:
                content.append(Paragraph(f"<b>{k}:</b> {_safe_str(charts.get(k))}", styles["BodyText"]))
        # Also show any remaining keys
        extra_keys = [kk for kk in charts.keys() if kk not in {"Cholesterol", "Glucose", "Average Cholesterol", "Average BP", "Risk Trend", "Risk Distribution"}]
        if extra_keys:
            content.append(Spacer(1, 6))
            content.append(Paragraph("Additional chart data:", styles["BodyText"]))
            for kk in extra_keys[:8]:
                content.append(Paragraph(f"- <b>{_safe_str(kk)}:</b> {_safe_str(charts.get(kk))}", styles["BodyText"]))
    else:
        content.append(Paragraph("Charts were not available for this report.", styles["BodyText"]))
    content.append(Spacer(1, 12))

    # Timeline
    content.append(Paragraph("Timeline", styles["Heading2"]))
    content.append(Spacer(1, 6))
    timeline = timeline or []
    if timeline:
        # Show up to 8 entries
        for ev in timeline[:8]:
            if not isinstance(ev, dict):
                continue
            label = ev.get("report_date_label") or ev.get("report_date") or "Unknown date"
            rl = ev.get("risk_level") or "Unknown"
            rs = ev.get("risk_score") or "N/A"
            content.append(Paragraph(f"- {label}: Risk={rl} (Score {rs})", styles["BodyText"]))
    else:
        content.append(Paragraph("No timeline history was provided for this report.", styles["BodyText"]))

    content.append(Spacer(1, 12))

    # Doctor Notes / Clinical Consensus
    content.append(Paragraph("Doctor Notes", styles["Heading2"]))
    content.append(Spacer(1, 6))

    consensus_text = (clinical_consensus or "").strip()
    if consensus_text:
        content.append(Paragraph(consensus_text[:4000], styles["BodyText"]))
        content.append(Spacer(1, 8))
    elif doctor_notes:
        content.append(Paragraph(_safe_str(doctor_notes, "Doctor notes unavailable")[:4000], styles["BodyText"]))
    else:
        content.append(Paragraph("No doctor notes/consensus transcript was provided.", styles["BodyText"]))

    if clinical_explanation:
        content.append(Spacer(1, 10))
        content.append(Paragraph("Additional Interpretation", styles["Heading2"]))
        content.append(Spacer(1, 6))
        content.extend(_render_bullets([str(x) for x in clinical_explanation][:30]))

    content.append(Spacer(1, 12))

    # Clinical Warnings
    content.append(Paragraph("Clinical Warnings", styles["Heading2"]))
    content.append(Spacer(1, 6))

    warnings = clinical_warnings or []
    if warnings:
        content.extend(_render_bullets(warnings))
    else:
        content.append(Paragraph("No medication safety warnings were detected.", styles["BodyText"]))

    doc.build(content)
    pdf_buffer.seek(0)
    return pdf_buffer.getvalue()
