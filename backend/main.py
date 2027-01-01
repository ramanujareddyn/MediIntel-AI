from time import perf_counter

import fitz
from datetime import datetime
from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from typing import Any, Dict, List
from backend.clinical_trials import match_trials, load_trials
from backend.evaluation import generate_publication_pack, generate_research_report
from backend.database import (
    save_report_db,
    get_reports_db,
    get_dashboard_stats,
    save_medical_entities,
    save_agent_log,
    get_agent_logs,
)
from backend.history import (
    save_report as save_patient_report,
    get_history,
    get_patient_ids,
)
from backend.analytics import (
    analyze_patient_history,
    build_population_analytics,
)
from backend.extractor import extract_medical_entities as extract_legacy_medical_entities
from backend.graph_builder import save_graph
from backend.graph_rag import build_graph_rag, graph_recommendation_strings
from backend.medical_nlp import (
    extract_medical_entities as extract_rich_medical_entities,
    summarize_medical_entities,
)
from backend.rag import search_medical_knowledge
from backend.recommender import generate_recommendations
from backend.recommendation_engine import clinical_reasoning
from backend.report_generator import generate_pdf_report
from backend.alerts import (
    early_warning,
    generate_alerts,
)
from backend.explainer import explain_prediction
from backend.explainer_text import generate_clinical_explanation
from backend.chatbot import clinical_chat
from backend.forecast import forecast_patient_history
from backend.storage import save_report
from backend.storage import get_reports
from backend.model import predict_heart_disease
from backend.simulator import simulate_patient
from backend.agents.consensus import generate_consensus
from backend.agents.orchestrator import run_agents
from backend.copilot import generate_clinical_response
from backend.federated.server import (
    get_federated_status,
    run_federated_round,
)
from backend.fhir.bundle import build_fhir_bundle_from_entities
from backend.security.audit import get_audit_logs, get_security_status, log_audit
from backend.security.auth import (
    User,
    authenticate_user,
    create_login_token,
    get_current_user,
    require_permission,
)
from backend.security.middleware import RateLimitMiddleware
from backend.security.roles import get_permission_matrix
from backend.treatment_pathway import generate_pathway

import csv
import io
import math
import statistics
from pydantic import BaseModel




import logging
from backend.logging_utils import get_logger, new_request_id, log_request, log_response

app = FastAPI()
app.add_middleware(RateLimitMiddleware, limit=100, window_seconds=60)

logger = get_logger("mediintel-api")


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    request_id = new_request_id()
    request.state.request_id = request_id
    log_request(logger, request_id, request)

    try:
        response = await call_next(request)
        log_response(logger, request_id, response.status_code)
        # expose request id for tracing
        response.headers["X-Request-ID"] = request_id
        return response
    except Exception:
        logger.exception(f"[{request_id}] unhandled exception during request")
        # Re-raise so the exception handlers below can format response
        raise


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    request_id = getattr(getattr(request, "state", None), "request_id", "") or ""
    return {
        "error": {
            "type": "http_error",
            "message": str(exc.detail),
            "request_id": request_id,
        }
    }


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    request_id = getattr(getattr(request, "state", None), "request_id", "") or ""
    logger.exception(f"[{request_id}] unhandled exception: {exc}")
    return {
        "error": {
            "type": "internal_error",
            "message": "An internal error occurred. Please contact support with the request id.",
            "request_id": request_id,
        }
    }


class HeartInput(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int


class ChatTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str
    entities: Dict[str, Any] = Field(default_factory=dict)
    medical_nlp: List[Dict[str, Any]] = Field(default_factory=list)
    graph_rag: List[Dict[str, Any]] = Field(default_factory=list)
    risk_level: str = "Unknown"
    recommendations: List[str] = Field(default_factory=list)
    clinical_summary: str = ""
    clinical_consensus: str = ""
    alerts: List[Dict[str, Any]] = Field(default_factory=list)
    clinical_warnings: List[str] = Field(default_factory=list)
    conversation_history: List[ChatTurn] = Field(default_factory=list)


class FederatedTrainRequest(BaseModel):
    hospital_count: int = Field(default=2, ge=1, le=10)
    epochs: int = Field(default=200, ge=1, le=2000)
    learning_rate: float = Field(default=0.5, gt=0)


class LoginRequest(BaseModel):
    username: str
    password: str


class ClinicalTrialMatchRequest(BaseModel):
    entities: Dict[str, Any] = Field(default_factory=dict)
    age: int = Field(default=45, ge=0, le=120)
    risk_level: str = "Unknown"

class EcgParseResponse(BaseModel):
    file_name: str
    sample_count: int
    sampling_rate_hz: float | None = None
    samples: List[float]
    derived_features: Dict[str, Any] = Field(default_factory=dict)

class EcgPredictRequest(BaseModel):
    samples: List[float]
    sampling_rate_hz: float | None = None

class EcgPredictResponse(BaseModel):
    classification: str
    confidence: float
    confidences: Dict[str, float] = Field(default_factory=dict)
    derived_features: Dict[str, Any] = Field(default_factory=dict)


def calculate_risk(entities):

    score = 0

    try:
        if float(entities.get("cholesterol", 0) or 0) > 200:
            score += 1
    except:
        pass

    try:
        if float(entities.get("glucose", 0) or 0) > 140:
            score += 1
    except:
        pass

    return score


def risk_level(score):

    if score == 0:
        return "Low"

    elif score == 1:
        return "Moderate"

    return "High"


def _resolve_patient_age(
    legacy_entities: Dict[str, Any],
    provided_age: Any = None,
) -> tuple[int, str]:
    try:
        if provided_age not in (None, ""):
            return max(0, int(float(provided_age))), "form"
    except Exception:
        pass

    for key in ("age", "patient_age", "age_years"):
        try:
            value = legacy_entities.get(key)
            if value not in (None, ""):
                return max(0, int(float(value))), "extracted"
        except Exception:
            continue

    return 45, "default"


def _build_medical_evidence(medical_nlp: List[Dict[str, Any]], legacy_entities: Dict[str, Any]):
    evidence: Dict[str, List[str]] = {}
    disease_terms: List[str] = []
    seen: set[str] = set()

    for entity in medical_nlp or []:
        entity_type = str(entity.get("type", "")).strip().lower()
        label = str(entity.get("label", "")).strip().lower()
        if entity_type != "disease" and label != "disease":
            continue

        disease_name = str(
            entity.get("canonical_name")
            or entity.get("text")
            or ""
        ).strip()
        normalized = disease_name.lower()
        if not disease_name or normalized in seen:
            continue
        seen.add(normalized)
        disease_terms.append(disease_name)

    for disease in legacy_entities.get("diseases", []) or []:
        disease_name = str(disease).strip()
        normalized = disease_name.lower()
        if not disease_name or normalized in seen:
            continue
        seen.add(normalized)
        disease_terms.append(disease_name)

    for disease_name in disease_terms:
        try:
            evidence[disease_name] = search_medical_knowledge(disease_name)
        except Exception:
            evidence[disease_name] = []

    return evidence


def _build_reasoning_entities(
    legacy_entities: Dict[str, Any],
    medical_nlp: List[Dict[str, Any]],
):
    reasoning_entities = dict(legacy_entities or {})

    disease_terms: list[str] = []
    medication_terms: list[str] = []
    seen_diseases: set[str] = set()
    seen_medications: set[str] = set()

    for disease in legacy_entities.get("diseases", []) or []:
        disease_name = str(disease).strip()
        normalized = disease_name.lower()
        if not disease_name or normalized in seen_diseases:
            continue
        seen_diseases.add(normalized)
        disease_terms.append(disease_name)

    for medication in legacy_entities.get("medications", []) or []:
        medication_name = str(medication).strip()
        normalized = medication_name.lower()
        if not medication_name or normalized in seen_medications:
            continue
        seen_medications.add(normalized)
        medication_terms.append(medication_name)

    for entity in medical_nlp or []:
        entity_type = str(entity.get("type", "")).strip().lower()
        label = str(entity.get("label", "")).strip().lower()
        canonical_name = str(
            entity.get("canonical_name")
            or entity.get("text")
            or ""
        ).strip()
        normalized = canonical_name.lower()

        if not canonical_name:
            continue

        if (entity_type == "disease" or label == "disease") and normalized not in seen_diseases:
            seen_diseases.add(normalized)
            disease_terms.append(canonical_name)

        if (entity_type == "medication" or label == "medication") and normalized not in seen_medications:
            seen_medications.add(normalized)
            medication_terms.append(canonical_name)

    reasoning_entities["diseases"] = disease_terms
    reasoning_entities["medications"] = medication_terms

    return reasoning_entities


@app.post("/upload-report")
async def upload_report(
    request: Request,
    file: UploadFile = File(...),
    patient_id: str = Form(""),
    patient_age: int | None = Form(None),
    current_user: User = Depends(require_permission("upload")),
):
    pipeline_start = perf_counter()

    pdf_start = perf_counter()
    contents = await file.read()
    pdf = fitz.open(
        stream=contents,
        filetype="pdf"
    )

    extracted_text = ""
    for page in pdf:
        extracted_text += page.get_text()
    pdf_processing_seconds = round(perf_counter() - pdf_start, 3)

    legacy_entities = extract_legacy_medical_entities(
        extracted_text
    )

    nlp_start = perf_counter()
    try:
        medical_nlp = extract_rich_medical_entities(
            extracted_text
        )
        medical_nlp_stats = summarize_medical_entities(
            medical_nlp
        )
    except Exception:
        medical_nlp = []
        medical_nlp_stats = {
            "total": 0,
            "counts_by_type": {},
            "counts_by_label": {},
            "linked_entities": 0,
        }
    medical_nlp_seconds = round(perf_counter() - nlp_start, 3)

    try:
        save_medical_entities(
            file.filename,
            medical_nlp
        )
    except Exception:
        pass

    graph_start = perf_counter()
    graph_status = save_graph(
        legacy_entities.get("diseases", []),
        legacy_entities.get("medications", []),
        symptoms=legacy_entities.get("symptoms", []),
        patient_id=file.filename,
        medical_nlp=medical_nlp,
    )

    graph_rag = build_graph_rag(
        legacy_entities.get("diseases", []),
        medical_nlp=medical_nlp,
    )

    medical_evidence = _build_medical_evidence(
        medical_nlp,
        legacy_entities
    )
    rag_retrieval_seconds = round(perf_counter() - graph_start, 3)

    prediction_start = perf_counter()
    score = calculate_risk(
        legacy_entities
    )

    level = risk_level(
        score
    )
    prediction_seconds = round(perf_counter() - prediction_start, 3)

    report_patient_id = str(patient_id or "").strip() or file.filename.rsplit(".", 1)[0]
    resolved_age, age_source = _resolve_patient_age(legacy_entities, patient_age)

    trial_matches = match_trials(legacy_entities, resolved_age)
    treatment_pathway = generate_pathway(
        level,
        entities=legacy_entities,
        trial_matches=trial_matches,
    )
    trial_context = {
        "patient_age": resolved_age,
        "age_source": age_source,
        "matched_trials": len(trial_matches),
        "available_trials": len(load_trials()),
        "diseases_considered": legacy_entities.get("diseases", []),
    }

    consensus = run_agents(
        legacy_entities,
        level,
    )

    consensus_bundle = generate_consensus(
        legacy_entities,
        level,
        return_bundle=True,
    )

    try:
        save_agent_log(
            filename=file.filename,
            patient_id=report_patient_id,
            doctor_output=consensus_bundle.get("doctor", ""),
            pharmacist_output=consensus_bundle.get("pharmacist", ""),
            risk_output=consensus_bundle.get("risk", ""),
            evidence_output=consensus_bundle.get("evidence", ""),
            auditor_output=consensus_bundle.get("auditor", ""),
            consensus=consensus,
            risk_level=level,
        )
    except Exception:
        pass

    recommendations = generate_recommendations(
        legacy_entities
    )
    recommendations.extend(
        graph_recommendation_strings(graph_rag)
    )
    recommendations = list(dict.fromkeys(recommendations))

    reasoning_entities = _build_reasoning_entities(
        legacy_entities,
        medical_nlp,
    )
    clinical_warnings = clinical_reasoning(
        reasoning_entities
    )

    try:
        explanation = explain_prediction(
            legacy_entities
        )
    except Exception as e:

        explanation = {
            "error": str(e)
        }

    llm_start = perf_counter()
    try:
        groq_clinical_summary = generate_clinical_response(
            entities=legacy_entities,
            risk_level=level,
            recommendations=recommendations,
            medical_nlp=medical_nlp,
            graph_rag=graph_rag,
            clinical_warnings=clinical_warnings,
        )
    except Exception:
        groq_clinical_summary = (
            f"Patient risk level: {level}. "
            f"Cholesterol: {legacy_entities.get('cholesterol') or 'Unknown'}. "
            f"Glucose: {legacy_entities.get('glucose') or 'Unknown'}. "
            "Recommendations: " + (", ".join(recommendations) if recommendations else "None")
            + (
                ". Clinical warnings: "
                + "; ".join(clinical_warnings)
                if clinical_warnings
                else ""
            )
        )
    llm_response_seconds = round(perf_counter() - llm_start, 3)

    clinical_explanation = (
        generate_clinical_explanation(
            legacy_entities,
            level
        )
    )

    alerts = generate_alerts(
        legacy_entities,
        level
    )

    report_date = datetime.now().isoformat(timespec="seconds")
    cholesterol_value = float(legacy_entities.get("cholesterol") or 0)
    glucose_value = float(legacy_entities.get("glucose") or 0)

    try:
        save_patient_report(
            report_patient_id,
            report_date,
            cholesterol_value,
            glucose_value,
            score,
            level,
        )
    except Exception:
        pass

    pdf_bytes = generate_pdf_report(
        file.filename,
        score,
        level,
        recommendations,
        clinical_warnings,
    )
    fhir_bundle = None
    try:
        # Convert selected extracted entities to a minimal FHIR Bundle.
        fhir_bundle = build_fhir_bundle_from_entities(
            patient_id=report_patient_id,
            patient_name=str(report_patient_id),
            entities=legacy_entities,
        )
    except Exception:
        fhir_bundle = None

    performance_metrics = {
        "pdf_processing_seconds": pdf_processing_seconds,
        "medical_nlp_seconds": medical_nlp_seconds,
        "rag_retrieval_seconds": rag_retrieval_seconds,
        "prediction_seconds": prediction_seconds,
        "llm_response_seconds": llm_response_seconds,
        "total_pipeline_seconds": round(perf_counter() - pipeline_start, 3),
    }

    current_user_profile = current_user.public_profile()

    report_data = {
        "filename": file.filename,
        "risk_score": score,
        "risk_level": level,
        "entities": legacy_entities,
        "medical_nlp": medical_nlp,
        "medical_nlp_stats": medical_nlp_stats,
        "medical_evidence": medical_evidence,
        "graph_status": graph_status,
        "graph_rag": graph_rag,
        "clinical_warnings": clinical_warnings,
        "clinical_agent_outputs": consensus_bundle.get("agent_outputs", {}),
        "patient_id": report_patient_id,
        "report_date": report_date,
        "user": current_user_profile["username"],
        "role": current_user_profile["role"],
        "hospital": current_user_profile["hospital"],
        "clinical_trials": trial_matches,
        "treatment_pathway": treatment_pathway,
        "trial_context": trial_context,
        "performance_metrics": performance_metrics,
        "fhir_bundle": fhir_bundle,
        "clinical_summary": groq_clinical_summary,
        "gemini_clinical_summary": groq_clinical_summary,
    }

    save_report_db(
        file.filename,
        score,
        level,
        "Pending Review"
    )
    save_report(report_data)

    try:
        client_ip = getattr(getattr(request, "client", None), "host", "") if request else ""
        log_audit(
            username=current_user.username,
            action="Uploaded report",
            patient_id=report_patient_id,
            file_name=file.filename,
            role=current_user.role,
            hospital=current_user.hospital,
            status="success",
            details=f"Risk level {level}, score {score}",
            ip_address=client_ip or "",
        )
    except Exception:
        pass

    return {
        "filename": file.filename,
        "entities": legacy_entities,
        "medical_nlp": medical_nlp,
        "medical_nlp_stats": medical_nlp_stats,
        "medical_evidence": medical_evidence,
        "graph_status": graph_status,
        "graph_rag": graph_rag,
        "risk_score": score,
        "risk_level": level,
        "recommendations": recommendations,
        "clinical_warnings": clinical_warnings,
        "explanation": explanation,
        "groq_clinical_summary": groq_clinical_summary,
        "gemini_clinical_summary": groq_clinical_summary,
        "clinical_explanation": clinical_explanation,
        "alerts": alerts,
        "clinical_consensus": consensus,
        "clinical_agent_outputs": consensus_bundle.get("agent_outputs", {}),
        "patient_id": report_patient_id,
        "report_date": report_date,
        "fhir_bundle": fhir_bundle,
        "clinical_trials": trial_matches,
        "treatment_pathway": treatment_pathway,
        "trial_context": trial_context,
        "performance_metrics": performance_metrics,
        "user": current_user_profile["username"],
        "role": current_user_profile["role"],
        "hospital": current_user_profile["hospital"],
    }




@app.get("/medical-search")
def medical_search(
    query: str,
    current_user: User = Depends(require_permission("analytics")),
):
    results = search_medical_knowledge(query)

    return {
        "query": query,
        "results": results,
    }
@app.post("/chat")
def chat(
    data: ChatRequest,
    current_user: User = Depends(require_permission("upload")),
):
    answer = clinical_chat(
        question=data.question,
        entities=data.entities,
        risk_level=data.risk_level,
        recommendations=data.recommendations,
        medical_nlp=data.medical_nlp,
        graph_rag=data.graph_rag,
        clinical_summary=data.clinical_summary,
        clinical_consensus=data.clinical_consensus,
        alerts=data.alerts,
        clinical_warnings=data.clinical_warnings,
        conversation_history=[turn.model_dump() for turn in data.conversation_history],
    )

    return {
        "answer": answer,
    }
@app.get("/history")
def history(
    current_user: User = Depends(require_permission("analytics")),
):
    return {"reports": get_reports_db()}


@app.get("/dashboard")
def dashboard(
    current_user: User = Depends(require_permission("analytics")),
):
    return get_dashboard_stats()


@app.get("/agent-logs")
def agent_logs(
    limit: int = 20,
    current_user: User = Depends(require_permission("admin")),
):
    return {"logs": get_agent_logs(limit)}


@app.get("/patient-ids")
def patient_ids(
    limit: int = 100,
    current_user: User = Depends(require_permission("analytics")),
):
    return {"patient_ids": get_patient_ids(limit)}


@app.get("/patient-history")
def patient_history(
    patient_id: str,
    current_user: User = Depends(require_permission("analytics")),
):
    history = get_history(patient_id)
    analytics = analyze_patient_history(history)

    return {
        "patient_id": patient_id,
        "history": history,
        "analytics": analytics,
    }


@app.get("/forecast")
def forecast(
    patient_id: str,
    current_user: User = Depends(require_permission("analytics")),
):
    history = get_history(patient_id)
    forecast_data = forecast_patient_history(history)
    warnings = early_warning(history)

    return {
        "patient_id": patient_id,
        "history_count": len(history),
        **forecast_data,
        "warnings": warnings,
    }


@app.get("/analytics")
def analytics(
    current_user: User = Depends(require_permission("analytics")),
):
    return build_population_analytics()


@app.get("/federated")
def federated_status(
    hospital_count: int = 2,
    current_user: User = Depends(require_permission("admin")),
):
    return get_federated_status(
        auto_bootstrap=True,
        hospital_count=hospital_count,
    )


@app.post("/federated/train")
def federated_train(
    data: FederatedTrainRequest,
    current_user: User = Depends(require_permission("admin")),
):
    return run_federated_round(
        hospital_count=data.hospital_count,
        epochs=data.epochs,
        learning_rate=data.learning_rate,
    )


@app.post("/predict")
def predict(
    data: HeartInput,
    current_user: User = Depends(require_permission("upload")),
):
    features = [
        data.age,
        data.sex,
        data.cp,
        data.trestbps,
        data.chol,
        data.fbs,
        data.restecg,
        data.thalach,
        data.exang,
        data.oldpeak,
        data.slope,
        data.ca,
        data.thal
    ]

    result = predict_heart_disease(features)

    return result


@app.post("/simulate")
def _extract_floats_from_text(text: str, limit: int = 5000) -> list[float]:
    import re
    # Extract numeric tokens (supports decimals and scientific notation)
    tokens = re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", text)
    out: list[float] = []
    for tok in tokens:
        try:
            out.append(float(tok))
        except Exception:
            continue
        if len(out) >= limit:
            break
    return out


def _parse_ecg_csv(content: bytes) -> tuple[list[float], dict[str, Any]]:
    import csv
    text = content.decode("utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(text))
    samples: list[float] = []
    sampling_rate_hz: float | None = None

    for row in reader:
        if not row:
            continue

        # Detect optional metadata fields
        if sampling_rate_hz is None:
            for k in row.keys():
                lk = str(k).strip().lower()
                if lk in {"sampling_rate_hz", "samplingrate", "fs", "sampling_rate"}:
                    try:
                        sampling_rate_hz = float(row.get(k) or 0) or None
                    except Exception:
                        sampling_rate_hz = None

        # Find first numeric column
        for k, v in row.items():
            if v is None:
                continue
            lk = str(k).strip().lower()
            if lk in {"time", "t", "timestamp"}:
                continue
            try:
                samples.append(float(str(v).strip()))
                break
            except Exception:
                continue

        if len(samples) >= 5000:
            break

    return samples, {"sampling_rate_hz": sampling_rate_hz}


def _parse_ecg_pdf(content: bytes) -> tuple[list[float], dict[str, Any]]:
    pdf = fitz.open(stream=content, filetype="pdf")
    extracted_text = ""
    for page in pdf:
        extracted_text += page.get_text() + "\n"

    samples = _extract_floats_from_text(extracted_text, limit=5000)
    return samples, {"sampling_rate_hz": None, "source": "pdf_text"}


def _infer_ecg_features(samples: list[float], sampling_rate_hz: float | None = None) -> dict[str, Any]:
    # Basic signal features for heuristic ECG classification
    if not samples:
        return {
            "heart_rate_bpm": None,
            "rr_intervals_ms": [],
            "rr_cv": None,
            "rr_std_ms": None,
            "tachy": None,
            "brady": None,
            "irregular": None,
        }

    # Normalize
    mean = float(statistics.fmean(samples))
    sig = [float(x) - mean for x in samples]

    # Rough peak detection: local maxima above threshold
    # Use adaptive threshold based on signal spread
    stdev = statistics.pstdev(sig) if len(sig) > 2 else 0.0
    threshold = 0.5 * stdev

    peaks: list[int] = []
    for i in range(1, len(sig) - 1):
        if sig[i] > sig[i - 1] and sig[i] > sig[i + 1] and sig[i] > threshold:
            peaks.append(i)

    # If too few peaks, relax threshold
    if len(peaks) < 3 and stdev > 0:
        threshold = 0.2 * stdev
        peaks = []
        for i in range(1, len(sig) - 1):
            if sig[i] > sig[i - 1] and sig[i] > sig[i + 1] and sig[i] > threshold:
                peaks.append(i)

    rr_intervals_ms: list[float] = []
    if sampling_rate_hz and sampling_rate_hz > 0 and len(peaks) >= 2:
        for a, b in zip(peaks[:-1], peaks[1:]):
            rr = (b - a) / float(sampling_rate_hz) * 1000.0
            rr_intervals_ms.append(rr)

    rr_cv = None
    rr_std_ms = None
    heart_rate_bpm = None
    irregular = None

    if rr_intervals_ms:
        rr_std_ms = float(statistics.pstdev(rr_intervals_ms)) if len(rr_intervals_ms) > 2 else 0.0
        rr_mean = float(statistics.fmean(rr_intervals_ms)) if rr_intervals_ms else 0.0
        if rr_mean > 0:
            rr_cv = rr_std_ms / rr_mean

        # HR estimation from mean RR
        if rr_mean > 0:
            heart_rate_bpm = 60000.0 / rr_mean

        # Irregularity heuristic: CV threshold
        irregular = bool(rr_cv is not None and rr_cv >= 0.2)

    tachy = bool(heart_rate_bpm is not None and heart_rate_bpm >= 100) if heart_rate_bpm is not None else None
    brady = bool(heart_rate_bpm is not None and heart_rate_bpm < 60) if heart_rate_bpm is not None else None

    return {
        "heart_rate_bpm": heart_rate_bpm,
        "rr_intervals_ms": rr_intervals_ms,
        "rr_cv": rr_cv,
        "rr_std_ms": rr_std_ms,
        "tachy": tachy,
        "brady": brady,
        "irregular": irregular,
        "peaks_detected": len(peaks),
        "peaks": peaks[:20],
    }


def _ecg_classify(samples: list[float], sampling_rate_hz: float | None = None) -> EcgPredictResponse:
    features = _infer_ecg_features(samples, sampling_rate_hz=sampling_rate_hz)

    hr = features.get("heart_rate_bpm")
    irregular = features.get("irregular")
    rr_cv = features.get("rr_cv")

    # Base confidences
    conf: dict[str, float] = {
        "Normal ECG": 0.05,
        "Tachycardia": 0.05,
        "Bradycardia": 0.05,
        "Atrial Fibrillation": 0.05,
        "Arrhythmia": 0.10,
    }

    if hr is not None:
        if hr >= 120:
            conf["Tachycardia"] += 0.55
            conf["Arrhythmia"] += 0.15
        elif hr >= 100:
            conf["Tachycardia"] += 0.38
            conf["Arrhythmia"] += 0.10
        elif hr < 50:
            conf["Bradycardia"] += 0.60
            conf["Arrhythmia"] += 0.10
        elif hr < 60:
            conf["Bradycardia"] += 0.35
            conf["Arrhythmia"] += 0.10

        if 60 <= hr <= 100:
            conf["Normal ECG"] += 0.55
            conf["Arrhythmia"] += 0.05

    if irregular:
        conf["Atrial Fibrillation"] += 0.55
        conf["Arrhythmia"] += 0.20
        conf["Normal ECG"] -= 0.10

    if rr_cv is not None:
        # Sharpen AF vs generic arrhythmia
        if rr_cv >= 0.35:
            conf["Atrial Fibrillation"] += 0.20
        elif rr_cv >= 0.2:
            conf["Atrial Fibrillation"] += 0.10

    # Generic fallback if signal seems unstable
    peaks = features.get("peaks_detected") or 0
    if peaks < 3:
        conf["Arrhythmia"] += 0.05

    # Clamp + normalize
    for k in list(conf.keys()):
        if conf[k] < 0:
            conf[k] = 0.0
    total = sum(conf.values())
    if total <= 0:
        conf = {k: 0.2 for k in conf.keys()}
        total = sum(conf.values())

    for k in conf:
        conf[k] = float(conf[k]) / float(total)

    classification = max(conf.keys(), key=lambda k: conf[k])

    # Confidence = probability mass of chosen class
    chosen_conf = float(conf[classification])

    # Ensure schema uses required fields
    return EcgPredictResponse(
        classification=classification,
        confidence=chosen_conf,
        confidences=conf,
        derived_features=features,
    )


@app.post("/ecg/parse")
async def ecg_parse(
    file: UploadFile = File(...),
    current_user: User = Depends(require_permission("upload")),
):
    content = await file.read()
    fname = file.filename or "ecg_upload"
    lower = (fname or "").lower()

    if lower.endswith(".csv"):
        samples, meta = _parse_ecg_csv(content)
        return EcgParseResponse(
            file_name=fname,
            sample_count=len(samples),
            sampling_rate_hz=meta.get("sampling_rate_hz"),
            samples=samples,
            derived_features={},
        )

    if lower.endswith(".pdf"):
        samples, meta = _parse_ecg_pdf(content)
        return EcgParseResponse(
            file_name=fname,
            sample_count=len(samples),
            sampling_rate_hz=meta.get("sampling_rate_hz"),
            samples=samples,
            derived_features={"source": meta.get("source", "pdf")},
        )

    # Attempt: treat as text-based PDF from unknown extension
    try:
        samples, meta = _parse_ecg_pdf(content)
        if samples:
            return EcgParseResponse(
                file_name=fname,
                sample_count=len(samples),
                sampling_rate_hz=meta.get("sampling_rate_hz"),
                samples=samples,
                derived_features={"source": meta.get("source", "pdf")},
            )
    except Exception:
        pass

    raise HTTPException(status_code=400, detail="Unsupported ECG file. Upload a CSV or PDF containing numeric waveform samples.")


@app.post("/ecg/predict")
async def ecg_predict(
    data: EcgPredictRequest,
    current_user: User = Depends(require_permission("upload")),
):
    if not data.samples:
        raise HTTPException(status_code=400, detail="No ECG samples provided for prediction.")

    resp = _ecg_classify(data.samples, sampling_rate_hz=data.sampling_rate_hz)
    return resp.model_dump()


@app.post("/simulate")
def simulate(
    patient_data: Dict[str, Any] = Body(...),
    current_user: User = Depends(require_permission("upload")),
):
    return simulate_patient(patient_data)


@app.post("/login")
def login(data: LoginRequest, request: Request):
    client_ip = getattr(getattr(request, "client", None), "host", "") or ""
    user = authenticate_user(data.username, data.password)

    if user is None:
        try:
            log_audit(
                username=data.username,
                action="Login Failed",
                status="failed",
                details="Invalid credentials",
                ip_address=client_ip,
            )
        except Exception:
            pass
        raise HTTPException(status_code=401, detail="Invalid username or password")

    token = create_login_token(user)
    try:
        log_audit(
            username=user.username,
            action="Login Success",
            role=user.role,
            hospital=user.hospital,
            status="success",
            details="Authenticated via JWT",
            ip_address=client_ip,
        )
    except Exception:
        pass

    profile = user.public_profile()
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": profile,
        "permissions": profile.get("permissions", {}),
        "session": {
            "username": user.username,
            "role": user.role,
            "hospital": user.hospital,
            "status": "Active",
        },
    }


@app.get("/session")
def session(current_user: User = Depends(get_current_user)):
    profile = current_user.public_profile()
    return {
        "user": profile,
        "permissions": profile.get("permissions", {}),
        "session": {
            "username": current_user.username,
            "role": current_user.role,
            "hospital": current_user.hospital,
            "status": "Active",
        },
    }


@app.get("/roles")
def roles():
    return {
        "roles": get_permission_matrix()
    }


@app.get("/security/status")
def security_status(current_user: User = Depends(get_current_user)):
    return get_security_status(current_user.public_profile())


@app.get("/audit-logs")
def audit_logs(limit: int = 20, current_user: User = Depends(require_permission("admin"))):
    return {
        "logs": get_audit_logs(limit)
    }


@app.get("/research-report")
def research_report(current_user: User = Depends(require_permission("analytics"))):
    return generate_research_report()


@app.get("/publication-pack")
def publication_pack(current_user: User = Depends(require_permission("analytics"))):
    return generate_publication_pack()


@app.post("/clinical-trials/match")
def clinical_trials_match(
    data: ClinicalTrialMatchRequest,
    current_user: User = Depends(require_permission("trial_match")),
):
    trial_matches = match_trials(data.entities, data.age)
    pathway = generate_pathway(
        data.risk_level,
        entities=data.entities,
        trial_matches=trial_matches,
    )
    context = {
        "patient_age": int(data.age),
        "matched_trials": len(trial_matches),
        "available_trials": len(load_trials()),
        "diseases_considered": data.entities.get("diseases", []),
    }

    try:
        log_audit(
            username=current_user.username,
            action="Matched clinical trials",
            role=current_user.role,
            hospital=current_user.hospital,
            status="success",
            details=f"Matched {len(trial_matches)} trial(s)",
        )
    except Exception:
        pass

    return {
        "clinical_trials": trial_matches,
        "treatment_pathway": pathway,
        "trial_context": context,
    }
