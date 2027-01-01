import os
import json
import html
import re
import sys
from typing import Any, Dict

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# Ensure every plotly_chart has a unique key to avoid StreamlitDuplicateElementId
_st_plotly_chart_original = st.plotly_chart
def _st_plotly_chart_with_unique_key(*args, **kwargs):
    if "key" not in kwargs:
        try:
            import uuid

            kwargs["key"] = f"plotly_{uuid.uuid4().hex}"
        except Exception:
            # fallback to id based on object id
            kwargs.setdefault("key", f"plotly_{id(args[0])}")
    return _st_plotly_chart_original(*args, **kwargs)

st.plotly_chart = _st_plotly_chart_with_unique_key

from backend.graph_visualizer import build_graph, save_graph_html
from backend.report_generator import generate_pdf_report
from backend.simulator import simulate_patient


def _extract_number(value: Any, default: float, as_float: bool = False) -> float | int:
    if value in (None, ""):
        return default

    if isinstance(value, (int, float)):
        return float(value) if as_float else int(float(value))

    match = re.search(r"-?\d+(?:\.\d+)?", str(value))
    if not match:
        return default

    try:
        number = float(match.group(0))
        return number if as_float else int(number)
    except Exception:
        return default


def _entity_number(entities: Dict[str, Any], default: float, *keys: str, as_float: bool = False) -> float | int:
    for key in keys:
        if key in entities:
            return _extract_number(entities.get(key), default, as_float=as_float)
    return default


def _choice_index(options: list[int], value: Any, default_index: int = 0) -> int:
    try:
        candidate = int(float(value))
        if candidate in options:
            return options.index(candidate)
    except Exception:
        pass
    return default_index


def _api_headers() -> Dict[str, str]:
    token = str(st.session_state.get("access_token", "") or "").strip()
    if not token:
        return {}
    return {"Authorization": f"Bearer {token}"}


def _response_error_message(response: requests.Response, fallback: str) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            detail = payload.get("detail")
            if detail:
                return str(detail)
    except Exception:
        pass
    return str(response.text or fallback)


def _login_via_backend(username: str, password: str) -> tuple[Dict[str, Any] | None, str]:
    try:
        response = requests.post(
            "http://127.0.0.1:8000/login",
            json={"username": username, "password": password},
            timeout=60,
        )
    except requests.RequestException as exc:
        return None, f"Could not reach the login service: {exc}"

    if not response.ok:
        return None, _response_error_message(response, "Invalid username or password.")

    try:
        payload = response.json()
    except Exception as exc:
        return None, f"Invalid login response: {exc}"

    access_token = str(payload.get("access_token", "") or "").strip()
    if not access_token:
        return None, "Login succeeded but no access token was returned."

    st.session_state.access_token = access_token
    st.session_state.current_user = payload.get("user", {}) or {}
    st.session_state.user_session = payload.get("session", {}) or {}
    st.session_state.logged_in = True
    return payload, ""


def _mark(value: Any) -> str:
    return "Yes" if bool(value) else "No"


def _format_ratio(value: Any, digits: int = 1) -> str:
    try:
        if value in (None, ""):
            return "N/A"
        return f"{float(value) * 100:.{digits}f}%"
    except Exception:
        return "N/A"


def _format_metric_value(metric_name: Any, value: Any, digits: int = 4) -> str:
    if value in (None, ""):
        return "N/A"

    metric_key = str(metric_name or "").strip().lower()
    percent_metrics = {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "f1 score",
        "balanced accuracy",
        "balanced_accuracy",
        "specificity",
        "roc-auc",
        "roc_auc",
    }

    try:
        numeric = float(value)
    except Exception:
        return str(value)

    if metric_key in percent_metrics:
        return f"{numeric * 100:.1f}%"

    return f"{numeric:.{digits}f}"


def _html_text(value: Any, default: str = "") -> str:
    text = str(value or default)
    return html.escape(text)


def _inject_ui_theme():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Fraunces:wght@600;700&display=swap');

        :root {
            --mi-bg: #f3f7fc;
            --mi-surface: rgba(255, 255, 255, 0.86);
            --mi-surface-strong: rgba(255, 255, 255, 0.96);
            --mi-border: rgba(148, 163, 184, 0.22);
            --mi-text: #0f172a;
            --mi-muted: #475569;
            --mi-primary: #1d4ed8;
            --mi-primary-strong: #0f172a;
            --mi-accent: #06b6d4;
            --mi-doctor: #2563eb;
            --mi-nurse: #0f766e;
            --mi-patient: #d97706;
            --mi-research: #7c3aed;
            --mi-shadow: 0 24px 80px rgba(15, 23, 42, 0.12);
        }

        html, body, [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(circle at top left, rgba(37, 99, 235, 0.14), transparent 28%),
                radial-gradient(circle at top right, rgba(6, 182, 212, 0.12), transparent 24%),
                linear-gradient(180deg, #f8fbff 0%, #eff5fb 100%);
            color: var(--mi-text);
            font-family: "Manrope", "Trebuchet MS", sans-serif;
        }

        [data-testid="stAppViewContainer"] > .main {
            background:
                radial-gradient(circle at 12% 0%, rgba(124, 58, 237, 0.08), transparent 18%),
                radial-gradient(circle at 88% 12%, rgba(34, 197, 94, 0.08), transparent 20%),
                transparent;
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        #MainMenu, footer {
            visibility: hidden;
        }

        h1, h2, h3, h4, h5, h6 {
            font-family: "Fraunces", "Georgia", serif;
            letter-spacing: -0.02em;
            color: var(--mi-text);
        }

        p, li, span, label, div, input, textarea, button {
            font-family: "Manrope", "Trebuchet MS", sans-serif;
        }

        section.main > div {
            padding-top: 1rem;
            padding-bottom: 2rem;
        }

        section[data-testid="stSidebar"] {
            background:
                linear-gradient(180deg, rgba(15, 23, 42, 0.98), rgba(30, 41, 59, 0.96));
            border-right: 1px solid rgba(148, 163, 184, 0.18);
        }

        section[data-testid="stSidebar"] * {
            color: #e2e8f0;
        }

        .mi-shell {
            max-width: 1600px;
        }

        .mi-hero {
            position: relative;
            overflow: hidden;
            padding: 1.75rem 1.9rem;
            border-radius: 28px;
            background:
                linear-gradient(135deg, rgba(255, 255, 255, 0.94), rgba(255, 255, 255, 0.76)),
                radial-gradient(circle at top right, rgba(59, 130, 246, 0.12), transparent 28%),
                radial-gradient(circle at bottom left, rgba(14, 165, 233, 0.10), transparent 24%);
            border: 1px solid rgba(148, 163, 184, 0.18);
            box-shadow: var(--mi-shadow);
            backdrop-filter: blur(18px);
        }

        .mi-hero::after {
            content: "";
            position: absolute;
            inset: auto -8% -35% auto;
            width: 260px;
            height: 260px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(37, 99, 235, 0.16), transparent 68%);
            pointer-events: none;
        }

        .mi-kicker {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.24em;
            text-transform: uppercase;
            color: var(--mi-primary);
            margin-bottom: 0.75rem;
        }

        .mi-kicker::before {
            content: "";
            width: 0.6rem;
            height: 0.6rem;
            border-radius: 999px;
            background: linear-gradient(135deg, var(--mi-primary), var(--mi-accent));
            box-shadow: 0 0 0 6px rgba(37, 99, 235, 0.08);
        }

        .mi-hero-title {
            margin: 0;
            font-size: clamp(2.2rem, 4vw, 4.4rem);
            line-height: 0.98;
            max-width: 13ch;
        }

        .mi-hero-copy {
            margin: 1rem 0 0;
            max-width: 68ch;
            font-size: 1.02rem;
            line-height: 1.7;
            color: var(--mi-muted);
        }

        .mi-chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.6rem;
            margin-top: 1rem;
        }

        .mi-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.42rem 0.82rem;
            border-radius: 999px;
            background: rgba(15, 23, 42, 0.06);
            color: #0f172a;
            font-size: 0.77rem;
            font-weight: 700;
            border: 1px solid rgba(148, 163, 184, 0.18);
            white-space: nowrap;
        }

        .mi-chip.doctor {
            background: rgba(37, 99, 235, 0.10);
            color: var(--mi-doctor);
            border-color: rgba(37, 99, 235, 0.18);
        }

        .mi-chip.nurse {
            background: rgba(13, 148, 136, 0.10);
            color: var(--mi-nurse);
            border-color: rgba(13, 148, 136, 0.18);
        }

        .mi-chip.patient {
            background: rgba(249, 115, 22, 0.12);
            color: var(--mi-patient);
            border-color: rgba(249, 115, 22, 0.18);
        }

        .mi-chip.research {
            background: rgba(124, 58, 237, 0.12);
            color: var(--mi-research);
            border-color: rgba(124, 58, 237, 0.18);
        }

        .mi-chip.muted {
            color: var(--mi-muted);
            background: rgba(255, 255, 255, 0.7);
        }

        .mi-hero-meta {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.8rem;
            margin-top: 1.15rem;
        }

        .mi-role-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            margin-top: 1rem;
        }

        .mi-role-card {
            position: relative;
            min-height: 200px;
            border-radius: 24px;
            padding: 1rem 1rem 1.05rem;
            background: var(--mi-surface);
            border: 1px solid var(--mi-border);
            box-shadow: 0 16px 45px rgba(15, 23, 42, 0.08);
            backdrop-filter: blur(14px);
            overflow: hidden;
        }

        .mi-role-card::before {
            content: "";
            position: absolute;
            inset: 0 auto 0 0;
            width: 5px;
            background: linear-gradient(180deg, rgba(37, 99, 235, 0.95), rgba(6, 182, 212, 0.65));
        }

        .mi-role-card.doctor::before {
            background: linear-gradient(180deg, #2563eb, #0ea5e9);
        }

        .mi-role-card.nurse::before {
            background: linear-gradient(180deg, #0f766e, #14b8a6);
        }

        .mi-role-card.patient::before {
            background: linear-gradient(180deg, #d97706, #f59e0b);
        }

        .mi-role-card h3 {
            margin: 0.55rem 0 0.4rem;
            font-size: 1.45rem;
        }

        .mi-role-card p {
            margin: 0 0 0.8rem;
            color: var(--mi-muted);
            line-height: 1.65;
        }

        .mi-role-bullets {
            margin: 0;
            padding-left: 1rem;
            color: #334155;
            line-height: 1.55;
        }

        .mi-section-label {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.4rem 0.78rem;
            border-radius: 999px;
            background: rgba(37, 99, 235, 0.08);
            color: var(--mi-primary);
            border: 1px solid rgba(37, 99, 235, 0.12);
            font-size: 0.76rem;
            font-weight: 800;
            letter-spacing: 0.14em;
            text-transform: uppercase;
        }

        .mi-section-label::before {
            content: "";
            width: 0.45rem;
            height: 0.45rem;
            border-radius: 999px;
            background: currentColor;
        }

        div[data-testid="stMetric"] {
            background: var(--mi-surface);
            border: 1px solid var(--mi-border);
            border-radius: 18px;
            padding: 0.9rem 1rem;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
            backdrop-filter: blur(10px);
        }

        div[data-testid="stMetric"] label {
            color: var(--mi-muted) !important;
        }

        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: var(--mi-text);
            font-weight: 800;
        }

        .stButton > button,
        button[kind="primary"],
        button[kind="secondary"] {
            border-radius: 999px !important;
            border: 1px solid rgba(37, 99, 235, 0.18) !important;
            background: linear-gradient(135deg, #1d4ed8, #0f172a) !important;
            color: #ffffff !important;
            font-weight: 800 !important;
            padding: 0.68rem 1.2rem !important;
            box-shadow: 0 14px 32px rgba(37, 99, 235, 0.20);
            transition: transform 180ms ease, box-shadow 180ms ease, opacity 180ms ease;
        }

        .stButton > button:hover,
        button[kind="primary"]:hover,
        button[kind="secondary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 18px 36px rgba(37, 99, 235, 0.24);
        }

        div[data-baseweb="tab-list"] {
            gap: 0.45rem;
            padding: 0.5rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.68);
            border: 1px solid rgba(148, 163, 184, 0.18);
            box-shadow: 0 16px 38px rgba(15, 23, 42, 0.06);
            backdrop-filter: blur(14px);
        }

        button[data-baseweb="tab"] {
            border-radius: 999px !important;
            padding: 0.7rem 1rem !important;
            font-weight: 800 !important;
            color: #475569 !important;
        }

        button[data-baseweb="tab"][aria-selected="true"] {
            background: linear-gradient(135deg, #1d4ed8, #0f172a) !important;
            color: #ffffff !important;
        }

        div[data-testid="stForm"] {
            background: var(--mi-surface-strong);
            border: 1px solid var(--mi-border);
            border-radius: 24px;
            padding: 1.2rem 1.25rem;
            box-shadow: var(--mi-shadow);
        }

        div[data-testid="stExpander"] {
            background: rgba(255, 255, 255, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 18px;
        }

        div[data-testid="stDataFrame"] {
            border-radius: 18px;
            overflow: hidden;
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.06);
        }

        .mi-sidebar-card {
            padding: 1rem;
            border-radius: 20px;
            background: linear-gradient(180deg, rgba(37, 99, 235, 0.16), rgba(15, 23, 42, 0.28));
            border: 1px solid rgba(148, 163, 184, 0.16);
            margin-bottom: 0.9rem;
        }

        .mi-sidebar-card h3 {
            margin: 0;
            font-size: 1.35rem;
            color: #ffffff;
        }

        .mi-sidebar-card p {
            margin: 0.5rem 0 0;
            color: rgba(226, 232, 240, 0.88);
            line-height: 1.55;
        }

        .mi-sidebar-status {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.8rem;
        }

        .mi-sidebar-pill {
            padding: 0.35rem 0.65rem;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 700;
            background: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(255, 255, 255, 0.12);
            color: #f8fafc;
        }

        @media (max-width: 1100px) {
            .mi-hero-meta,
            .mi-role-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        @media (max-width: 720px) {
            .mi-hero {
                padding: 1.2rem 1rem;
            }

            .mi-hero-meta,
            .mi-role-grid {
                grid-template-columns: 1fr;
            }

            .mi-hero-title {
                max-width: 100%;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_login_screen():
    st.markdown(
        """
        <div class="mi-shell">
            <div class="mi-hero">
                <div class="mi-kicker">MediIntel-AI Clinical Command Center</div>
                <h1 class="mi-hero-title">A beautiful AI workspace for doctors, nurses, and patients.</h1>
                <p class="mi-hero-copy">
                    Turn medical PDFs into explainable decisions, monitoring dashboards, trial matching,
                    and publication-ready evidence in one polished interface.
                </p>
                <div class="mi-chip-row">
                    <span class="mi-chip doctor">Doctor workflow</span>
                    <span class="mi-chip nurse">Nurse workflow</span>
                    <span class="mi-chip patient">Patient workflow</span>
                    <span class="mi-chip research">Research workflow</span>
                    <span class="mi-chip muted">Secure login</span>
                    <span class="mi-chip muted">Audit logs</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    hero_metrics = st.columns(4)
    with hero_metrics[0]:
        st.metric("Clinical Modes", "4")
    with hero_metrics[1]:
        st.metric("Core Strengths", "Explainability")
    with hero_metrics[2]:
        st.metric("Research Ready", "Yes")
    with hero_metrics[3]:
        st.metric("Security", "JWT + RBAC")

    st.write("")
    left_col, right_col = st.columns([1.2, 0.8], gap="large")
    with left_col:
        st.markdown('<div class="mi-section-label">Built for healthcare teams</div>', unsafe_allow_html=True)
        role_grid = """
        <div class="mi-role-grid">
            <div class="mi-role-card doctor">
                <span class="mi-chip doctor">Doctor</span>
                <h3>Clinical command</h3>
                <p>Review risk, explanations, and trial matching with a research-grade audit trail.</p>
                <ul class="mi-role-bullets">
                    <li>Fast report interpretation</li>
                    <li>Explainable AI insights</li>
                    <li>Clinical trial recommendations</li>
                </ul>
            </div>
            <div class="mi-role-card nurse">
                <span class="mi-chip nurse">Nurse</span>
                <h3>Workflow clarity</h3>
                <p>Focus on monitoring, warnings, patient follow-up, and safe coordination.</p>
                <ul class="mi-role-bullets">
                    <li>Longitudinal patient trends</li>
                    <li>Risk alerts and handoff notes</li>
                    <li>Care-path consistency</li>
                </ul>
            </div>
            <div class="mi-role-card patient">
                <span class="mi-chip patient">Patient</span>
                <h3>Simple guidance</h3>
                <p>See the explanation, understand the next step, and test what-if scenarios visually.</p>
                <ul class="mi-role-bullets">
                    <li>Plain-language summaries</li>
                    <li>What-if simulation</li>
                    <li>Follow-up pathways</li>
                </ul>
            </div>
        </div>
        """
        st.markdown(role_grid, unsafe_allow_html=True)

    with right_col:
        st.markdown(
            """
            <div class="mi-sidebar-card">
                <div class="mi-kicker" style="color: #e2e8f0; margin-bottom: 0.45rem;">Secure access</div>
                <h3>Enter the workspace</h3>
                <p>Use a demo account to explore the full UI without any setup overhead.</p>
                <div class="mi-sidebar-status">
                    <span class="mi-sidebar-pill">admin / admin123</span>
                    <span class="mi-sidebar-pill">doctor01 / doctor123</span>
                    <span class="mi-sidebar-pill">nurse01 / nurse123</span>
                    <span class="mi-sidebar-pill">researcher01 / research123</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.form("login_form"):
            st.text_input("Username", key="login_username")
            st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Login", use_container_width=True)

        if submitted:
            username = st.session_state.get("login_username", "")
            password = st.session_state.get("login_password", "")
            payload, error = _login_via_backend(username, password)
            if payload:
                st.rerun()
            else:
                st.error(error or "Invalid Credentials")


def _render_role_overview(current_user: Dict[str, Any]):
    report_data = st.session_state.get("report_data") or {}
    trial_matches = st.session_state.get("clinical_trials") or []
    publication_pack = st.session_state.get("publication_pack_payload") or {}
    patient_id = report_data.get("patient_id") or "No patient loaded"
    risk_level = report_data.get("risk_level") or "Waiting for upload"
    role = current_user.get("role") or "Unknown"
    username = current_user.get("username") or "Unknown"
    hospital = current_user.get("hospital") or "Unknown"
    publication_status = "Ready" if publication_pack else "Not loaded"

    st.markdown(
        f"""
        <div class="mi-shell">
            <div class="mi-hero">
                <div class="mi-kicker">Live clinical workspace</div>
                <h1 class="mi-hero-title">Welcome back, {_html_text(username)}.</h1>
                <p class="mi-hero-copy">
                    {_html_text(role)} view for {_html_text(hospital)} with a patient-first dashboard that moves
                    from upload, to explanation, to research, to security in one flow.
                </p>
                <div class="mi-chip-row">
                    <span class="mi-chip doctor">Doctor</span>
                    <span class="mi-chip nurse">Nurse</span>
                    <span class="mi-chip patient">Patient</span>
                    <span class="mi-chip research">Researcher</span>
                    <span class="mi-chip muted">Role-based access</span>
                    <span class="mi-chip muted">Audit logging</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    summary_cols = st.columns(4)
    with summary_cols[0]:
        st.metric("Signed In", username)
    with summary_cols[1]:
        st.metric("Active Patient", patient_id)
    with summary_cols[2]:
        st.metric("Risk Level", risk_level)
    with summary_cols[3]:
        st.metric("Publication Pack", publication_status)

    st.markdown('<div class="mi-section-label">Care roles</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="mi-role-grid">
            <div class="mi-role-card doctor">
                <span class="mi-chip doctor">Doctor</span>
                <h3>Decision support</h3>
                <p>Focus on explainability, clinical reasoning, and faster actioning of the latest report.</p>
                <ul class="mi-role-bullets">
                    <li>Risk scoring and SHAP</li>
                    <li>Trial matching and treatment pathways</li>
                    <li>Research export and publication pack</li>
                </ul>
            </div>
            <div class="mi-role-card nurse">
                <span class="mi-chip nurse">Nurse</span>
                <h3>Care continuity</h3>
                <p>Track monitoring, warnings, and safe handoff details without leaving the dashboard.</p>
                <ul class="mi-role-bullets">
                    <li>Longitudinal monitoring</li>
                    <li>Alerts and clinical notes</li>
                    <li>Session and audit visibility</li>
                </ul>
            </div>
            <div class="mi-role-card patient">
                <span class="mi-chip patient">Patient</span>
                <h3>Clear next steps</h3>
                <p>See what the model means, simulate healthier scenarios, and understand follow-up actions.</p>
                <ul class="mi-role-bullets">
                    <li>Plain-language summary</li>
                    <li>What-if digital twin</li>
                    <li>Follow-up and lifestyle guidance</li>
                </ul>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown('<div class="mi-section-label">Workspace modules</div>', unsafe_allow_html=True)
    st.caption("Use the tabs below to move through the clinical, research, and security workflow.")


def _get_simulator_defaults() -> Dict[str, Any]:
    report_data = st.session_state.get("report_data") or {}
    entities = st.session_state.get("entities", report_data.get("entities", {})) or {}

    age = _entity_number(entities, 45, "age")
    sex = _entity_number(entities, 1, "sex")
    cp = _entity_number(entities, 0, "cp", "chest_pain", "chest_pain_type")
    trestbps = _entity_number(entities, 120, "trestbps", "blood_pressure", "bp")
    chol = _entity_number(entities, 245, "chol", "cholesterol")
    glucose = _entity_number(entities, 135, "glucose", "blood_sugar")
    thalach = _entity_number(entities, 150, "thalach", "heart_rate", "max_heart_rate")
    fbs_default = 1 if int(glucose) >= 126 else 0
    fbs = _entity_number(entities, fbs_default, "fbs", "fasting_blood_sugar")
    restecg = _entity_number(entities, 0, "restecg")
    exang = _entity_number(entities, 0, "exang")
    oldpeak = _entity_number(entities, 1.0, "oldpeak", as_float=True)
    slope = _entity_number(entities, 1, "slope")
    ca = _entity_number(entities, 0, "ca")
    thal = _entity_number(entities, 1, "thal")

    return {
        "age": max(20, min(90, int(age))),
        "sex": int(sex),
        "cp": max(0, min(3, int(cp))),
        "trestbps": max(80, min(220, int(trestbps))),
        "chol": max(100, min(400, int(chol))),
        "glucose": max(60, min(300, int(glucose))),
        "thalach": max(50, min(250, int(thalach))),
        "fbs": int(fbs),
        "restecg": max(0, min(2, int(restecg))),
        "exang": max(0, min(1, int(exang))),
        "oldpeak": max(0.0, min(10.0, float(oldpeak))),
        "slope": max(0, min(2, int(slope))),
        "ca": max(0, min(4, int(ca))),
        "thal": max(0, min(3, int(thal))),
    }


def _render_simulation_results(result: Dict[str, Any]):
    current_label = result.get("current_prediction", "Unknown")
    simulated_label = result.get("prediction", "Unknown")
    current_score = result.get("current_risk_score", 0)
    simulated_score = result.get("simulated_risk_score", 0)
    improvement = result.get("risk_improvement_percent", 0.0)
    risk_delta = result.get("risk_score_delta", 0)
    change_label = result.get("risk_change_label", "Unchanged")
    removed_factors = result.get("removed_factors", []) or []
    new_factors = result.get("new_factors", []) or []
    suggestions = result.get("suggestions", []) or []
    current_patient = result.get("current_patient", {}) or {}
    simulated_patient = result.get("simulated_patient", {}) or {}

    metric_cols = st.columns(3)
    with metric_cols[0]:
        st.metric("Current Risk", current_label)
    with metric_cols[1]:
        st.metric("Simulated Risk", simulated_label)
    with metric_cols[2]:
        st.metric("Risk Improvement", f"{improvement:.1f}%")

    status_cols = st.columns(2)
    with status_cols[0]:
        st.metric("Current Risk Score", current_score)
    with status_cols[1]:
        st.metric(
            "Simulated Risk Score",
            simulated_score,
            delta=risk_delta,
            delta_color="inverse",
        )

    if change_label == "Improved":
        st.success("The what-if scenario lowered the estimated risk.")
    elif change_label == "Worsened":
        st.warning("The what-if scenario increased the estimated risk.")
    else:
        st.info("The what-if scenario did not change the estimated risk band.")

    fig = go.Figure()
    fig.add_bar(x=["Current"], y=[current_score], marker_color="#9CA3AF")
    fig.add_bar(x=["Simulated"], y=[simulated_score], marker_color="#10B981")
    fig.update_layout(
        title="Risk Change Visualization",
        yaxis_title="Risk Score",
        xaxis_title="Scenario",
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    comparison_rows = []
    for label, key in [
        ("Age", "age"),
        ("Cholesterol", "chol"),
        ("Blood Pressure", "trestbps"),
        ("Glucose", "glucose"),
        ("Maximum Heart Rate", "thalach"),
    ]:
        current_value = current_patient.get(key)
        simulated_value = simulated_patient.get(key)
        comparison_rows.append(
            {
                "Metric": label,
                "Current": current_value,
                "Simulated": simulated_value,
                "Delta": (
                    round(float(simulated_value) - float(current_value), 1)
                    if current_value is not None and simulated_value is not None
                    else None
                ),
            }
        )

    st.subheader("Scenario Comparison")
    st.dataframe(pd.DataFrame(comparison_rows), use_container_width=True)

    if removed_factors:
        st.success("Risk drivers removed by the scenario: " + ", ".join(removed_factors))
    if new_factors:
        st.warning("Risk drivers still active: " + ", ".join(new_factors))

    st.subheader("Suggested Actions")
    for suggestion in suggestions:
        st.info(suggestion)


def _render_clinical_simulator_tab():
    st.header("Clinical Digital Twin")
    st.caption(
        "Compare the current patient profile against a what-if scenario and see how the estimated risk changes."
    )

    defaults = _get_simulator_defaults()

    with st.form("clinical_simulator_form"):
        current_col, scenario_col = st.columns(2)

        with current_col:
            st.subheader("Current Patient")
            age = st.slider("Age", 20, 90, defaults["age"], key="sim_current_age")
            sex = st.selectbox(
                "Sex",
                [0, 1],
                index=_choice_index([0, 1], defaults["sex"]),
                key="sim_current_sex",
            )
            cp = st.selectbox(
                "Chest Pain Type",
                [0, 1, 2, 3],
                index=_choice_index([0, 1, 2, 3], defaults["cp"]),
                key="sim_current_cp",
            )
            trestbps = st.slider(
                "Blood Pressure",
                80,
                220,
                defaults["trestbps"],
                key="sim_current_trestbps",
            )
            chol = st.slider(
                "Cholesterol",
                100,
                400,
                defaults["chol"],
                key="sim_current_chol",
            )
            glucose = st.slider(
                "Glucose",
                60,
                300,
                defaults["glucose"],
                key="sim_current_glucose",
            )
            thalach = st.slider(
                "Max Heart Rate",
                50,
                250,
                defaults["thalach"],
                key="sim_current_thalach",
            )

            with st.expander("Advanced Inputs", expanded=False):
                fbs = st.selectbox(
                    "Fasting Blood Sugar",
                    [0, 1],
                    index=_choice_index([0, 1], defaults["fbs"]),
                    key="sim_current_fbs",
                )
                restecg = st.selectbox(
                    "Rest ECG",
                    [0, 1, 2],
                    index=_choice_index([0, 1, 2], defaults["restecg"]),
                    key="sim_current_restecg",
                )
                exang = st.selectbox(
                    "Exercise Angina",
                    [0, 1],
                    index=_choice_index([0, 1], defaults["exang"]),
                    key="sim_current_exang",
                )
                oldpeak = st.slider(
                    "Oldpeak",
                    0.0,
                    10.0,
                    float(defaults["oldpeak"]),
                    step=0.1,
                    key="sim_current_oldpeak",
                )
                slope = st.selectbox(
                    "Slope",
                    [0, 1, 2],
                    index=_choice_index([0, 1, 2], defaults["slope"]),
                    key="sim_current_slope",
                )
                ca = st.selectbox(
                    "CA",
                    [0, 1, 2, 3, 4],
                    index=_choice_index([0, 1, 2, 3, 4], defaults["ca"]),
                    key="sim_current_ca",
                )
                thal = st.selectbox(
                    "Thal",
                    [0, 1, 2, 3],
                    index=_choice_index([0, 1, 2, 3], defaults["thal"]),
                    key="sim_current_thal",
                )

        with scenario_col:
            st.subheader("What-If Scenario")
            st.caption("Lower the modifiable values to test treatment, diet, and lifestyle changes.")

            target_chol = st.slider(
                "Target Cholesterol",
                100,
                400,
                max(100, min(400, defaults["chol"] - 30)),
                key="sim_target_chol",
            )
            target_bp = st.slider(
                "Target Blood Pressure",
                80,
                220,
                max(80, min(220, defaults["trestbps"] - 20)),
                key="sim_target_bp",
            )
            target_glucose = st.slider(
                "Target Glucose",
                60,
                300,
                max(60, min(300, defaults["glucose"] - 25)),
                key="sim_target_glucose",
            )
            target_thalach = st.slider(
                "Target Max Heart Rate",
                50,
                250,
                defaults["thalach"],
                key="sim_target_thalach",
            )

            st.markdown(
                """
Current risk uses the baseline patient.

Simulated risk applies the improved values above.
"""
            )

        submitted = st.form_submit_button("Run Simulation")

    current_patient = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal,
        "glucose": glucose,
    }

    if submitted:
        simulated_patient = dict(current_patient)
        simulated_patient["chol"] = target_chol
        simulated_patient["trestbps"] = target_bp
        simulated_patient["glucose"] = target_glucose
        simulated_patient["thalach"] = target_thalach
        simulated_patient["fbs"] = 1 if target_glucose >= 126 else 0

        payload = {
            "current_patient": current_patient,
            "scenario_patient": simulated_patient,
        }

        result = None
        response_ok = False
        try:
            response = requests.post(
                "http://127.0.0.1:8000/simulate",
                json=payload,
                timeout=60,
            )
            response_ok = response.ok
            if response_ok:
                result = response.json()
            else:
                try:
                    st.error(response.json().get("detail", response.text))
                except Exception:
                    st.error(response.text or "Simulation failed.")
        except requests.RequestException:
            st.info("Using the local simulator fallback because the backend could not be reached.")

        if result is None:
            result = simulate_patient(payload)
            if response_ok:
                st.info("Using the local simulator fallback because the backend response was not usable.")

        if result is not None:
            st.session_state.clinical_simulation_result = result
            st.session_state.clinical_simulation_source = "backend" if response_ok else "local"

    result = st.session_state.get("clinical_simulation_result")
    if result:
        _render_simulation_results(result)
        source = st.session_state.get("clinical_simulation_source")
        if source:
            st.caption(f"Simulation source: {source}")
    else:
        st.info("Run a simulation to compare the current and improved risk profiles.")


def _fetch_patient_ids() -> list[str]:
    try:
        response = requests.get(
            "http://127.0.0.1:8000/patient-ids",
            timeout=60,
        )
    except requests.RequestException:
        return []

    if not response.ok:
        return []

    try:
        ids = response.json().get("patient_ids", [])
        return [str(item).strip() for item in ids if str(item).strip()]
    except Exception:
        return []


def _load_patient_history(patient_id: str):
    patient_key = str(patient_id or "").strip()
    if not patient_key:
        return None, "Please enter a patient ID."

    try:
        response = requests.get(
            "http://127.0.0.1:8000/patient-history",
            params={"patient_id": patient_key},
            timeout=60,
        )
    except requests.RequestException as exc:
        return None, f"Could not load patient history: {exc}"

    if not response.ok:
        try:
            return None, response.json().get("detail", response.text or "Could not load patient history.")
        except Exception:
            return None, response.text or "Could not load patient history."

    try:
        payload = response.json()
    except Exception as exc:
        return None, f"Invalid patient history response: {exc}"

    st.session_state.patient_history_payload = payload
    st.session_state.patient_history_patient_id = payload.get("patient_id", patient_key)
    return payload, ""


def _load_patient_forecast(patient_id: str):
    patient_key = str(patient_id or "").strip()
    if not patient_key:
        st.session_state.patient_forecast_payload = None
        st.session_state.patient_forecast_patient_id = ""
        return None, "Please enter a patient ID."

    try:
        response = requests.get(
            "http://127.0.0.1:8000/forecast",
            params={"patient_id": patient_key},
            timeout=60,
        )
    except requests.RequestException as exc:
        st.session_state.patient_forecast_payload = None
        st.session_state.patient_forecast_patient_id = ""
        return None, f"Could not load forecast: {exc}"

    if not response.ok:
        st.session_state.patient_forecast_payload = None
        st.session_state.patient_forecast_patient_id = ""
        try:
            return None, response.json().get("detail", response.text or "Could not load forecast.")
        except Exception:
            return None, response.text or "Could not load forecast."

    try:
        payload = response.json()
    except Exception as exc:
        st.session_state.patient_forecast_payload = None
        st.session_state.patient_forecast_patient_id = ""
        return None, f"Invalid forecast response: {exc}"

    st.session_state.patient_forecast_payload = payload
    st.session_state.patient_forecast_patient_id = payload.get("patient_id", patient_key)
    return payload, ""


def _render_patient_history_dashboard(payload: dict, forecast_payload: dict | None = None):
    patient_id = payload.get("patient_id", "Unknown")
    history = payload.get("history", []) or []
    analytics = payload.get("analytics", {}) or {}
    forecast_payload = forecast_payload or st.session_state.get("patient_forecast_payload") or {}

    st.caption(f"Patient ID: {patient_id}")

    if not history:
        st.info("No history found for this patient yet. Upload multiple reports to build a trend.")
        insights = analytics.get("insights", []) or []
        for insight in insights:
            st.info(insight)
        return

    df = pd.DataFrame(history)
    df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
    df = df.sort_values("report_date").reset_index(drop=True)
    df["report_date_label"] = df["report_date"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df["risk_score"] = pd.to_numeric(df["risk_score"], errors="coerce").fillna(0).astype(int)
    df["cholesterol"] = pd.to_numeric(df["cholesterol"], errors="coerce").fillna(0.0)
    df["glucose"] = pd.to_numeric(df["glucose"], errors="coerce").fillna(0.0)

    latest = df.iloc[-1]
    first = df.iloc[0]

    top_cols = st.columns(4)
    with top_cols[0]:
        st.metric("Reports Tracked", len(df))
    with top_cols[1]:
        st.metric("Latest Risk Level", str(latest.get("risk_level", "Unknown")))
    with top_cols[2]:
        st.metric("Forecast", analytics.get("forecast_direction", "Stable"))
    with top_cols[3]:
        st.metric("Projected Risk Level", analytics.get("projected_risk_level", "Unknown"))

    value_cols = st.columns(3)
    with value_cols[0]:
        st.metric(
            "Cholesterol",
            f"{float(latest['cholesterol']):.1f}",
            delta=f"{float(analytics.get('cholesterol_change', 0.0)):.1f}",
            delta_color="inverse",
        )
    with value_cols[1]:
        st.metric(
            "Glucose",
            f"{float(latest['glucose']):.1f}",
            delta=f"{float(analytics.get('glucose_change', 0.0)):.1f}",
            delta_color="inverse",
        )
    with value_cols[2]:
        st.metric(
            "Risk Score",
            int(latest["risk_score"]),
            delta=int(analytics.get("risk_score_change", 0)),
            delta_color="inverse",
        )

    st.caption(
        f"First report: {first['report_date_label']} | Latest report: {latest['report_date_label']}"
    )

    fig_chol = px.line(
        df,
        x="report_date",
        y="cholesterol",
        markers=True,
        title="Cholesterol Trend",
    )
    st.plotly_chart(fig_chol, use_container_width=True)

    fig_glucose = px.line(
        df,
        x="report_date",
        y="glucose",
        markers=True,
        title="Glucose Trend",
    )
    st.plotly_chart(fig_glucose, use_container_width=True)

    fig_risk = px.line(
        df,
        x="report_date",
        y="risk_score",
        markers=True,
        title="Risk Trend",
    )
    st.plotly_chart(fig_risk, use_container_width=True)

    if forecast_payload:
        forecast_status = forecast_payload.get("forecast", "Stable")
        projected_risk_score = forecast_payload.get(
            "projected_risk_score",
            analytics.get("projected_risk_score", latest["risk_score"]),
        )
        projected_risk_level = forecast_payload.get(
            "predicted_risk_message",
            analytics.get("projected_risk_level", "Unknown"),
        )

        if forecast_status != "Insufficient Data":
            projected_date = latest["report_date"] + pd.Timedelta(days=90)

            fig_forecast = go.Figure()
            fig_forecast.add_trace(
                go.Scatter(
                    x=df["report_date"],
                    y=df["risk_score"],
                    mode="lines+markers",
                    name="Historical Risk",
                    line=dict(color="#2563EB", width=3),
                )
            )
            fig_forecast.add_trace(
                go.Scatter(
                    x=[latest["report_date"], projected_date],
                    y=[latest["risk_score"], float(projected_risk_score)],
                    mode="lines+markers",
                    name="Projected Risk",
                    line=dict(color="#DC2626", width=3, dash="dash"),
                )
            )
            fig_forecast.update_layout(
                title="Risk Forecast",
                xaxis_title="Report Date",
                yaxis_title="Risk Score",
            )
            st.plotly_chart(fig_forecast, use_container_width=True)
        else:
            st.info("More history is needed before the forecast curve can be drawn.")

        st.subheader("Early Warning System")
        ews_cols = st.columns(3)
        with ews_cols[0]:
            st.metric("Forecast", forecast_status)
        with ews_cols[1]:
            st.metric("90-Day Projection", projected_risk_level)
        with ews_cols[2]:
            st.metric(
                "Projected Risk Score",
                projected_risk_score if forecast_status != "Insufficient Data" else "N/A",
            )

        st.caption(
            "Cholesterol forecast: "
            f"{forecast_payload.get('cholesterol_forecast', 'Insufficient Data')} | "
            "Glucose forecast: "
            f"{forecast_payload.get('glucose_forecast', 'Insufficient Data')}"
        )

        warnings = forecast_payload.get("warnings", []) or []
        if warnings:
            for warning in warnings:
                st.warning(warning)
        else:
            st.info("No early warning signals detected yet.")

        if forecast_payload.get("forecast") == "Risk Increasing":
            st.error("Increased monitoring is recommended.")
            st.markdown(
                """
- Repeat laboratory tests
- Lifestyle intervention
- Clinical follow-up
- Medication review
"""
            )
        elif forecast_payload.get("forecast") == "Risk Improving":
            st.success("The trend suggests the patient is moving toward lower risk.")

    forecast_cols = st.columns(2)
    with forecast_cols[0]:
        st.info(
            "Forecast: "
            f"{analytics.get('forecast_direction', 'Stable')} | "
            f"Projected risk score: {analytics.get('projected_risk_score', 0)}"
        )
    with forecast_cols[1]:
        st.info(
            "Projected metrics: "
            f"Cholesterol {analytics.get('projected_cholesterol', 0.0):.1f}, "
            f"Glucose {analytics.get('projected_glucose', 0.0):.1f}"
        )

    insights = analytics.get("insights", []) or []
    if insights:
        st.subheader("Clinical Insights")
        for insight in insights:
            lowered = str(insight).lower()
            if "improve" in lowered:
                st.success(insight)
            elif "worsen" in lowered or "increase" in lowered:
                st.warning(insight)
            else:
                st.info(insight)

    # -------------------------
    # Patient Timeline (Interactive)
    # -------------------------
    st.subheader("Patient Timeline")
    st.caption("Interactive longitudinal view across visits, reports, clinical notes, and recommendations.")

    # Prepare a timeline dataset from available history payload
    timeline_df = df.copy()
    if "report_date_label" not in timeline_df.columns:
        timeline_df["report_date_label"] = timeline_df["report_date"].astype(str)

    # Risk score normalization
    timeline_df["risk_score"] = pd.to_numeric(timeline_df.get("risk_score"), errors="coerce").fillna(0).astype(int)
    timeline_df["risk_level"] = timeline_df.get("risk_level", "Unknown")

    # Risk over time (interactive)
    fig_timeline = px.line(
        timeline_df,
        x="report_date",
        y="risk_score",
        markers=True,
        title="Risk Score Over Time",
    )
    fig_timeline.update_layout(
        xaxis_title="Report Date",
        yaxis_title="Risk Score",
    )
    st.plotly_chart(fig_timeline, use_container_width=True)

    # Select a specific timeline event
    timeline_event_options = list(timeline_df["report_date_label"].astype(str).values)
    selected_label = st.selectbox("Select a timeline event", timeline_event_options, index=len(timeline_event_options) - 1 if timeline_event_options else 0)

    selected_rows = timeline_df[timeline_df["report_date_label"].astype(str) == str(selected_label)]
    selected_event = (selected_rows.iloc[0].to_dict() if not selected_rows.empty else (timeline_df.iloc[-1].to_dict() if len(timeline_df) else {}))

    # Category cards
    tcols = st.columns(2)
    with tcols[0]:
        st.markdown("### Hospital Visits")
        st.write(selected_event.get("report_date_label", "Unknown date"))

    # Attempt to infer report modalities from filename / available fields
    filename = str(selected_event.get("filename", "") or "")  # from history payload if present
    lower_fn = filename.lower()

    visit_categories = [
        ("Blood Reports", ("blood" in lower_fn) or ("cbc" in lower_fn) or ("lab" in lower_fn)),
        ("ECG", ("ecg" in lower_fn) or ("ecg" in str(selected_event.get("report_type", "") or "").lower())),
        ("Medications", bool(st.session_state.get("recommendations"))),
        ("Doctor Notes", bool(st.session_state.get("clinical_consensus"))),
    ]

    with tcols[1]:
        st.markdown("### Blood / ECG / Medications / Notes")
        for label, present in visit_categories:
            status = "Detected" if present else "Not available in payload"
            st.write(f"- **{label}**: {status}")

    # Recommendations
    st.markdown("### Recommendations")
    recs = st.session_state.get("recommendations") or []
    if recs:
        for rec in recs[:8]:
            st.success(rec)
    else:
        st.info("No recommendations available for this selected event (load a report to populate).")

    # Doctor notes + clinical interpretation
    st.markdown("### Doctor Notes")
    notes = st.session_state.get("clinical_consensus") or ""
    if notes:
        st.text(notes[:20000])
    else:
        # fall back to clinical_explanation list if consensus notes are absent
        clinical_expl = st.session_state.get("clinical_explanation") or []
        if clinical_expl:
            for item in clinical_expl[:6]:
                st.warning(item)
        else:
            st.info("No doctor notes available in current session (upload a report to populate).")

    # Embed an event details table
    st.markdown("### Event Details")
    detail_cols = [c for c in ["report_date_label", "risk_level", "risk_score", "cholesterol", "glucose", "filename"] if c in selected_event]
    if detail_cols:
        st.dataframe(pd.DataFrame([selected_event])[detail_cols], use_container_width=True)
    else:
        st.dataframe(pd.DataFrame([selected_event]), use_container_width=True)

    with st.expander("Historical Records (Raw)", expanded=False):
        st.dataframe(
            df[[
                "report_date_label",
                "cholesterol",
                "glucose",
                "risk_score",
                "risk_level",
            ]],
            use_container_width=True,
        )


def _render_patient_monitoring_tab():
    st.header("Longitudinal Patient Monitoring")
    st.caption(
        "Track one patient over time and watch cholesterol, glucose, and risk trends evolve across reports."
    )

    patient_ids = _fetch_patient_ids()
    default_patient_id = (
        st.session_state.get("patient_history_patient_id")
        or st.session_state.get("last_patient_id")
        or ""
    )

    if patient_ids and default_patient_id in patient_ids:
        st.session_state["patient_monitoring_select"] = default_patient_id
    elif not patient_ids and default_patient_id:
        st.session_state["patient_monitoring_input"] = default_patient_id

    with st.form("patient_monitoring_form"):
        if patient_ids:
            try:
                default_index = patient_ids.index(default_patient_id)
            except ValueError:
                default_index = 0

            selected_patient_id = st.selectbox(
                "Patient ID",
                patient_ids,
                index=default_index,
                key="patient_monitoring_select",
            )
        else:
            selected_patient_id = st.text_input(
                "Patient ID",
                value=default_patient_id,
                placeholder="Enter a patient ID used across reports",
                key="patient_monitoring_input",
            )

        submitted = st.form_submit_button("Load History")

    if submitted:
        payload, error = _load_patient_history(selected_patient_id)
        if error:
            st.error(error)
        elif payload:
            st.session_state.patient_history_payload = payload

        forecast_payload, forecast_error = _load_patient_forecast(selected_patient_id)
        if forecast_error:
            st.warning(forecast_error)
        elif forecast_payload:
            st.session_state.patient_forecast_payload = forecast_payload

    payload = st.session_state.get("patient_history_payload")
    forecast_payload = st.session_state.get("patient_forecast_payload")
    payload_patient_id = (payload or {}).get("patient_id") if payload else None
    forecast_patient_id = (forecast_payload or {}).get("patient_id") if forecast_payload else None
    if (
        payload
        and str(payload_patient_id or "").strip() == str(selected_patient_id or "").strip()
    ):
        matching_forecast = (
            forecast_payload
            if forecast_payload
            and str(forecast_patient_id or "").strip() == str(selected_patient_id or "").strip()
            else None
        )
        _render_patient_history_dashboard(payload, matching_forecast)
    elif selected_patient_id and not submitted:
        st.info("Load a patient history to view longitudinal trends and forecasts.")
    else:
        st.info("Pick or enter a patient ID, then load history to see the trend dashboard.")


def _load_federated_status(hospital_count: int):
    try:
        response = requests.get(
            "http://127.0.0.1:8000/federated",
            params={"hospital_count": hospital_count},
            timeout=60,
        )
    except requests.RequestException as exc:
        return None, f"Could not load federated status: {exc}"

    if not response.ok:
        try:
            return None, response.json().get("detail", response.text or "Could not load federated status.")
        except Exception:
            return None, response.text or "Could not load federated status."

    try:
        payload = response.json()
    except Exception as exc:
        return None, f"Invalid federated status response: {exc}"

    st.session_state.federated_ai_payload = payload
    st.session_state.federated_hospital_count = hospital_count
    return payload, ""


def _run_federated_training(hospital_count: int, epochs: int, learning_rate: float):
    try:
        response = requests.post(
            "http://127.0.0.1:8000/federated/train",
            json={
                "hospital_count": hospital_count,
                "epochs": epochs,
                "learning_rate": learning_rate,
            },
            timeout=120,
        )
    except requests.RequestException as exc:
        return None, f"Federated training failed: {exc}"

    if not response.ok:
        try:
            return None, response.json().get("detail", response.text or "Federated training failed.")
        except Exception:
            return None, response.text or "Federated training failed."

    try:
        payload = response.json()
    except Exception as exc:
        return None, f"Invalid federated training response: {exc}"

    st.session_state.federated_ai_payload = payload
    st.session_state.federated_hospital_count = hospital_count
    st.session_state.federated_epochs = epochs
    st.session_state.federated_learning_rate = learning_rate
    return payload, ""


def _render_federated_ai_tab():
    st.header("Federated AI")
    st.caption(
        "Train a global healthcare model across hospitals without moving raw patient data off-site."
    )

    control_cols = st.columns(3)
    with control_cols[0]:
        hospital_count = st.number_input(
            "Participating Hospitals",
            min_value=2,
            max_value=10,
            value=int(st.session_state.get("federated_hospital_count", 2)),
            step=1,
        )
    with control_cols[1]:
        epochs = st.slider(
            "Local Training Epochs",
            min_value=50,
            max_value=500,
            value=int(st.session_state.get("federated_epochs", 200)),
            step=10,
        )
    with control_cols[2]:
        learning_rate = st.slider(
            "Learning Rate",
            min_value=0.01,
            max_value=1.0,
            value=float(st.session_state.get("federated_learning_rate", 0.5)),
            step=0.01,
        )

    action_cols = st.columns(2)
    with action_cols[0]:
        if st.button("Run Federated Round"):
            payload, error = _run_federated_training(
                int(hospital_count),
                int(epochs),
                float(learning_rate),
            )
            if error:
                st.error(error)
            elif payload:
                st.success("Federated round completed.")

    with action_cols[1]:
        if st.button("Refresh Federated Status"):
            payload, error = _load_federated_status(int(hospital_count))
            if error:
                st.warning(error)
            elif payload:
                st.info("Federated status refreshed.")

    payload = st.session_state.get("federated_ai_payload")
    if not payload or int(payload.get("requested_hospitals", hospital_count)) != int(hospital_count):
        fetched, error = _load_federated_status(int(hospital_count))
        if fetched:
            payload = fetched
        elif error:
            st.info(error)

    if not payload:
        st.info("Run a federated round to see global metrics and hospital updates.")
        return

    metrics = st.columns(6)
    with metrics[0]:
        st.metric("Participating Hospitals", payload.get("participating_hospitals", 0))
    with metrics[1]:
        st.metric("Model Version", payload.get("model_version", 0))
    with metrics[2]:
        st.metric("Rounds Completed", payload.get("rounds_completed", 0))
    with metrics[3]:
        st.metric("Global Accuracy", f"{float(payload.get('global_accuracy', 0.0)):.1f}%")
    with metrics[4]:
        st.metric("Privacy Level", payload.get("privacy_level", "High"))
    with metrics[5]:
        st.metric("Communication Cost", f"{float(payload.get('communication_cost_kb', 0.0)):.1f} KB")

    summary_cols = st.columns(2)
    with summary_cols[0]:
        st.info(payload.get("privacy_summary", "Raw patient data stays local."))
    with summary_cols[1]:
        st.info(
            "Evaluation samples: "
            f"{payload.get('total_evaluation_samples', 0)} | "
            f"Training samples: {payload.get('total_training_samples', 0)}"
        )

    st.subheader("Federated Architecture")
    architecture = payload.get("architecture", []) or []
    if architecture:
        st.code("\n".join(architecture))
    else:
        st.code(
            "Hospital A -> Local Training -> Weight Updates -> Aggregation Server\n"
            "Hospital B -> Local Training -> Weight Updates -> Aggregation Server\n"
            "Aggregation Server -> Global Model -> Federated Dashboard"
        )

    st.subheader("Research Metrics")
    round_history = payload.get("round_history", []) or []
    if round_history:
        history_df = pd.DataFrame(round_history)
        display_columns = [
            column
            for column in [
                "round",
                "model_version",
                "participating_hospitals",
                "global_accuracy",
                "communication_cost_kb",
                "training_samples",
                "evaluation_samples",
                "timestamp",
            ]
            if column in history_df.columns
        ]

        if "global_accuracy" in history_df.columns:
            fig = px.line(
                history_df,
                x="round",
                y="global_accuracy",
                markers=True,
                title="Global Accuracy Across Rounds",
            )
            st.plotly_chart(fig, use_container_width=True)

        if display_columns:
            st.dataframe(history_df[display_columns], use_container_width=True)
    else:
        st.info("No training rounds have been recorded yet.")

    st.subheader("Hospital Updates")
    hospital_updates = payload.get("hospital_updates", []) or []
    if hospital_updates:
        update_df = pd.DataFrame(hospital_updates)
        if not update_df.empty:
            if "label_mix" in update_df.columns:
                update_df["label_mix"] = update_df["label_mix"].apply(lambda value: str(value))

            display_columns = [
                column
                for column in [
                    "hospital_id",
                    "sample_count",
                    "validation_count",
                    "train_accuracy",
                    "validation_accuracy",
                    "train_loss",
                    "label_mix",
                ]
                if column in update_df.columns
            ]
            if display_columns:
                st.dataframe(update_df[display_columns], use_container_width=True)
            else:
                st.dataframe(update_df, use_container_width=True)
    else:
        st.info("No hospital updates are available yet.")

    insights = payload.get("insights", []) or []
    if insights:
        st.subheader("Federated Insights")
        for insight in insights:
            st.info(insight)


def _render_knowledge_graph(entities: dict):
    diseases = entities.get("diseases", []) or []
    symptoms = entities.get("symptoms", []) or []
    medications = entities.get("medications", []) or []

    if not (diseases or symptoms or medications):
        st.info("Knowledge graph available once diseases, symptoms, or medications are extracted.")
        return

    graph = build_graph(
        {
            "diseases": diseases,
            "symptoms": symptoms,
            "medications": medications,
        }
    )

    graph_file = save_graph_html(graph)

    with open(graph_file, "r", encoding="utf-8") as file:
        st.components.v1.html(
            file.read(),
            height=650,
            scrolling=True,
        )

    st.subheader("Graph Statistics")
    st.info(
        f"""
Nodes:
{graph.number_of_nodes()}

Edges:
{graph.number_of_edges()}
"""
    )


def _get_chat_context():
    report_data = st.session_state.get("report_data") or {}

    entities = st.session_state.get(
        "entities",
        report_data.get("entities", {}),
    ) or {}

    risk_level = st.session_state.get(
        "risk_level",
        report_data.get("risk_level", "Unknown"),
    ) or "Unknown"

    recommendations = st.session_state.get(
        "recommendations",
        report_data.get("recommendations", []),
    ) or []

    medical_nlp = st.session_state.get(
        "medical_nlp",
        report_data.get("medical_nlp", []),
    ) or []

    medical_nlp_stats = st.session_state.get(
        "medical_nlp_stats",
        report_data.get("medical_nlp_stats", {}),
    ) or {}

    graph_rag = st.session_state.get(
        "graph_rag",
        report_data.get("graph_rag", []),
    ) or []

    clinical_summary = st.session_state.get(
        "groq_clinical_summary",
        report_data.get("groq_clinical_summary", ""),
    ) or ""

    clinical_consensus = st.session_state.get(
        "clinical_consensus",
        report_data.get("clinical_consensus", ""),
    ) or ""

    alerts = st.session_state.get(
        "alerts",
        report_data.get("alerts", []),
    ) or []

    clinical_warnings = st.session_state.get(
        "clinical_warnings",
        report_data.get("clinical_warnings", []),
    ) or []

    return {
        "entities": entities,
        "risk_level": risk_level,
        "recommendations": recommendations,
        "medical_nlp": medical_nlp,
        "medical_nlp_stats": medical_nlp_stats,
        "graph_rag": graph_rag,
        "clinical_summary": clinical_summary,
        "clinical_consensus": clinical_consensus,
        "alerts": alerts,
        "clinical_warnings": clinical_warnings,
    }


def _init_session_state():
    defaults = {
        "logged_in": False,
        "access_token": "",
        "current_user": {},
        "user_session": {},
        "report_data": None,
        "entities": {},
        "risk_level": "Unknown",
        "recommendations": [],
        "medical_nlp": [],
        "medical_nlp_stats": {},
        "medical_evidence": {},
        "graph_rag": [],
        "clinical_consensus": "",
        "clinical_agent_outputs": {},
        "groq_clinical_summary": "",
        "alerts": [],
        "clinical_warnings": [],
        "clinical_explanation": [],
        "patient_history_payload": None,
        "patient_history_patient_id": "",
        "patient_forecast_payload": None,
        "patient_forecast_patient_id": "",
        "last_patient_id": "",
        "federated_ai_payload": None,
        "federated_hospital_count": 2,
        "federated_epochs": 200,
        "federated_learning_rate": 0.5,
        "clinical_simulation_result": None,
        "clinical_simulation_source": "",
        "last_patient_age": 45,
        "gemini_clinical_summary": "",
        "clinical_trial_match_payload": None,
        "research_report_payload": None,
        "publication_pack_payload": None,
        "security_status_payload": None,
        "audit_logs_payload": None,
        "clinical_trials": [],
        "treatment_pathway": [],
        "trial_context": {},
        "performance_metrics": {},
        "chat_messages": [
            {
                "role": "assistant",
                "content": (
                    "I can explain your report, answer general medical questions, and "
                    "use uploaded report context when available."
                ),
            }
        ],
        "last_uploaded_key": None,
        "uploaded_filename": "",
        "latest_report_pdf": None,
        "login_username": "",
        "login_password": "",
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_chat_for_new_report():
    st.session_state.chat_messages = [
        {
            "role": "assistant",
            "content": (
                "Report loaded. Ask me why the risk level changed, what the values mean, "
                "or what steps to follow next."
            ),
        }
    ]


def _render_patient_context(context: dict):
    entities = context.get("entities", {}) or {}
    risk_level = context.get("risk_level", "Unknown")
    recommendations = context.get("recommendations", []) or []
    alerts = context.get("alerts", []) or []
    clinical_warnings = context.get("clinical_warnings", []) or []
    medical_nlp = context.get("medical_nlp", []) or []
    graph_rag = context.get("graph_rag", []) or []

    if not entities and risk_level == "Unknown":
        st.info("Upload a report to unlock patient-specific answers. General medical questions still work.")
        return

    metrics = [
        ("Risk Level", risk_level),
        ("Recommendations", len(recommendations)),
        ("Alerts", len(alerts)),
    ]
    if clinical_warnings:
        metrics.append(("Safety Flags", len(clinical_warnings)))
    if medical_nlp:
        metrics.append(("Medical NLP Entities", len(medical_nlp)))
    if graph_rag:
        metrics.append(("Graph-RAG Items", len(graph_rag)))

    cols = st.columns(len(metrics))
    for index, (label, value) in enumerate(metrics):
        with cols[index]:
            st.metric(label, value)


def _render_chat_tab():
    st.subheader("AI Clinical Assistant")
    st.caption(
        "Ask about your report, medical terms, risk level, recommendations, or general clinical questions."
    )

    context = _get_chat_context()
    _render_patient_context(context)

    st.markdown("### Try Asking")
    st.markdown(
        "\n".join(
            [
                "- Why is my risk moderate?",
                "- What does Metformin do?",
                "- Why is cholesterol dangerous?",
                "- What recommendations should I follow?",
                "- Explain my report in simple language.",
            ]
        )
    )

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a medical question")
    if question:
        st.session_state.chat_messages.append(
            {
                "role": "user",
                "content": question,
            }
        )

        payload = {
            "question": question,
            "entities": context["entities"],
            "risk_level": context["risk_level"],
            "recommendations": context["recommendations"],
            "medical_nlp": context["medical_nlp"],
            "graph_rag": context["graph_rag"],
            "clinical_summary": context["clinical_summary"],
            "clinical_consensus": context["clinical_consensus"],
            "alerts": context["alerts"],
            "conversation_history": st.session_state.chat_messages[-10:],
        }

        answer = "AI assistant unavailable."
        try:
            response = requests.post(
                "http://127.0.0.1:8000/chat",
                json=payload,
                timeout=60,
            )

            if response.ok:
                answer = response.json().get("answer", answer)
            else:
                try:
                    answer = response.json().get("detail", response.text or answer)
                except Exception:
                    answer = response.text or answer
        except requests.RequestException as exc:
            answer = f"Could not reach the backend: {exc}"

        st.session_state.chat_messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )
        st.rerun()


def _render_report_results(data: dict, filename: str):
    risk_score = data.get("risk_score", 0)
    risk_level = data.get("risk_level", "Unknown")
    patient_id = data.get("patient_id", "")
    report_date = data.get("report_date", "")
    recommendations = data.get("recommendations", []) or []
    entities = data.get("entities", {}) or {}
    medical_nlp = data.get("medical_nlp", []) or []
    medical_nlp_stats = data.get("medical_nlp_stats", {}) or {}
    medical_evidence = data.get("medical_evidence", {}) or {}
    graph_status = data.get("graph_status", {}) or {}
    graph_rag = data.get("graph_rag", []) or []
    alerts = data.get("alerts", []) or []
    clinical_explanation = data.get("clinical_explanation", []) or []
    clinical_consensus = data.get("clinical_consensus", "")
    clinical_agent_outputs = data.get("clinical_agent_outputs", {}) or {}
    groq_clinical_summary = data.get("groq_clinical_summary", "")
    clinical_summary = data.get("clinical_summary") or data.get("gemini_clinical_summary") or groq_clinical_summary
    explanation = data.get("explanation", {}) or {}
    fhir_bundle = data.get("fhir_bundle")
    clinical_trials = data.get("clinical_trials", []) or []
    treatment_pathway = data.get("treatment_pathway", []) or []
    trial_context = data.get("trial_context", {}) or {}
    performance_metrics = data.get("performance_metrics", {}) or {}


    st.success("Report analyzed successfully.")
    if patient_id or report_date:
        st.caption(
            f"Patient ID: {patient_id or 'Unknown'}"
            + (f" | Reported at: {report_date}" if report_date else "")
        )

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Risk Score", risk_score)
    with col2:
        st.metric("Risk Level", risk_level)

    # Premium risk horizon + confidence (derived; backend stays compatible)
    risk_band = str(risk_level or "").strip()
    horizon_5yr = "N/A"
    horizon_10yr = "N/A"
    horizon_life = "N/A"
    if risk_band == "High":
        horizon_life = "High band"
        horizon_10yr = "Moderate band"
        horizon_5yr = "Low band"
    elif risk_band == "Moderate":
        horizon_10yr = "Moderate band"
        horizon_5yr = "Low band"
        horizon_life = "Elevated (from moderate band)"
    else:
        horizon_5yr = "Low band"
        horizon_10yr = "Moderate band (possible)"
        horizon_life = "Elevated (low band baseline)"

    # Confidence Score: map score (0-2) -> (0-1) for UI display
    try:
        confidence_score = max(0.0, min(1.0, float(risk_score) / 2.0))
    except Exception:
        confidence_score = 0.0

    st.subheader("Risk Dashboard")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_score,
            title={"text": "Clinical Risk Score"},
            gauge={"axis": {"range": [0, 2]}},
        )
    )
    st.plotly_chart(fig, use_container_width=True)

    risk_cols = st.columns(4)
    with risk_cols[0]:
        st.metric("5 Year Risk", horizon_5yr)
    with risk_cols[1]:
        st.metric("10 Year Risk", horizon_10yr)
    with risk_cols[2]:
        st.metric("Lifetime Cardiovascular Risk", horizon_life)
    with risk_cols[3]:
        st.metric("Confidence Score", f"{confidence_score*100:.1f}%")

    if risk_band == "High":
        st.error(f"Risk Level: {risk_band}")
    elif risk_band == "Moderate":
        st.warning(f"Risk Level: {risk_band}")
    else:
        st.success(f"Risk Level: {risk_band}")

    # Prediction History (if patient history loaded)
    patient_history_payload = st.session_state.get("patient_history_payload")
    if patient_history_payload and isinstance(patient_history_payload, dict):
        history = patient_history_payload.get("history", []) or []
        if history:
            st.subheader("Prediction History")
            history_df = pd.DataFrame(history)
            if not history_df.empty and "report_date" in history_df.columns:
                history_df["report_date"] = pd.to_datetime(history_df["report_date"], errors="coerce")
                history_df = history_df.sort_values("report_date", ascending=True)
            show_cols = [c for c in ["report_date", "risk_level", "risk_score", "cholesterol", "glucose", "filename"] if c in history_df.columns]
            st.dataframe(history_df[show_cols] if show_cols else history_df, use_container_width=True)
        else:
            st.info("Prediction History: no prior predictions found.")
    else:
        st.info("Prediction History: load patient history to see longitudinal predictions.")

    st.subheader("Clinical Alerts")
    if alerts:
        for alert in alerts:
            severity = str(alert.get("severity", "INFO")).upper()
            message = alert.get("message", "")

            if severity == "CRITICAL":
                st.error(message)
            elif severity == "HIGH":
                st.warning(message)
            else:
                st.info(message)
    else:
        st.info("No clinical alerts were generated for this report.")

    st.subheader("Clinical Decision Summary")
    summary = f"""
Patient Risk Level: {risk_level}

Alerts Generated: {len(alerts)}

Recommendations: {len(recommendations)}
"""
    st.info(summary)

    st.subheader("Rule-Based Extraction")
    st.json(entities)

    st.subheader("FHIR Bundle")
    if fhir_bundle:
        st.json(fhir_bundle)
    else:
        st.info("FHIR Bundle not available for this report.")


    st.subheader("Medical NLP Output")
    if medical_nlp:
        nlp_df = pd.DataFrame(medical_nlp)
        display_columns = [
            column
            for column in [
                "text",
                "canonical_name",
                "type",
                "label",
                "umls_id",
                "confidence",
                "value",
                "source",
            ]
            if column in nlp_df.columns
        ]

        counts_by_type = medical_nlp_stats.get("counts_by_type", {}) if isinstance(medical_nlp_stats, dict) else {}
        total_entities = medical_nlp_stats.get("total", len(medical_nlp)) if isinstance(medical_nlp_stats, dict) else len(medical_nlp)
        linked_entities = medical_nlp_stats.get("linked_entities", 0) if isinstance(medical_nlp_stats, dict) else 0

        metric_cols = st.columns(5)
        with metric_cols[0]:
            st.metric("Medical Entities", total_entities)
        with metric_cols[1]:
            st.metric("Diseases", counts_by_type.get("Disease", 0))
        with metric_cols[2]:
            st.metric("Symptoms", counts_by_type.get("Symptom", 0))
        with metric_cols[3]:
            st.metric("Medications", counts_by_type.get("Medication", 0))
        with metric_cols[4]:
            st.metric("Linked Concepts", linked_entities)

        if display_columns:
            st.dataframe(nlp_df[display_columns], use_container_width=True)

        with st.expander("Raw Medical NLP JSON"):
            st.json(medical_nlp)
    else:
        st.info("No rich medical entities were detected for this report.")

    st.subheader("Medical Evidence Search")
    if medical_evidence:
        for disease, evidence_items in medical_evidence.items():
            with st.expander(disease, expanded=False):
                if evidence_items:
                    for item in evidence_items:
                        st.write(f"- {item}")
                else:
                    st.info("No evidence snippets found for this condition.")
    else:
        st.info("No disease-specific evidence was generated for this report.")

    st.subheader("Graph-RAG Evidence")
    if graph_rag:
        for item in graph_rag:
            disease = str(item.get("disease", "Unknown")).strip()
            medications = [str(med).strip() for med in item.get("medications", []) or [] if str(med).strip()]
            symptoms = [str(symptom).strip() for symptom in item.get("symptoms", []) or [] if str(symptom).strip()]

            details = []
            if medications:
                details.append("Medications: " + ", ".join(medications))
            if symptoms:
                details.append("Symptoms: " + ", ".join(symptoms))

            st.info(
                f"{disease} -> " + ("; ".join(details) if details else "No graph links found.")
            )

        if graph_status:
            st.caption(
                f"Graph storage: {graph_status.get('storage', 'unknown')} | "
                f"Diseases saved: {graph_status.get('diseases', 0)} | "
                f"Medications saved: {graph_status.get('medications', 0)} | "
                f"Symptoms saved: {graph_status.get('symptoms', 0)}"
            )
    else:
        st.info("No graph-rag evidence is available yet.")

    st.subheader("Knowledge Graph")
    _render_knowledge_graph(entities)

    st.subheader("Recommendations")
    if recommendations:
        for rec in recommendations:
            st.success(rec)
    else:
        st.info("No recommendations available.")

    st.subheader("Clinical Interpretation")
    if clinical_explanation:
        for item in clinical_explanation:
            st.warning(item)
    else:
        st.info("No clinical interpretation was returned. Interpretability elements below (SHAP + recommendations) may still be available.")

    st.subheader("AI Clinical Board")
    if clinical_agent_outputs:
        top_cols = st.columns(2)
        with top_cols[0]:
            st.markdown("**Doctor Agent**")
            st.info(
                clinical_agent_outputs.get(
                    "doctor",
                    clinical_agent_outputs.get(
                        "diagnostician",
                        "No doctor output available.",
                    ),
                )
            )
        with top_cols[1]:
            st.markdown("**Pharmacist Agent**")
            st.info(
                clinical_agent_outputs.get(
                    "pharmacist",
                    "No medication review available.",
                )
            )

        mid_cols = st.columns(2)
        with mid_cols[0]:
            st.markdown("**Risk Analyst Agent**")
            st.info(
                clinical_agent_outputs.get(
                    "risk",
                    clinical_agent_outputs.get(
                        "risk_analyst",
                        "No risk analysis available.",
                    ),
                )
            )
        with mid_cols[1]:
            st.markdown("**Evidence Agent**")
            st.info(
                clinical_agent_outputs.get(
                    "evidence",
                    "No evidence review available.",
                )
            )

        st.markdown("**Auditor Agent**")
        st.info(
            clinical_agent_outputs.get(
                "auditor",
                "No audit output available.",
            )
        )

        final_consensus = clinical_agent_outputs.get("final_consensus", "")
        if final_consensus:
            st.success(f"Consensus: {final_consensus}")

        if clinical_consensus:
            with st.expander("Full Consensus Transcript", expanded=False):
                st.text(clinical_consensus)
    elif clinical_consensus:
        st.info(clinical_consensus)

    st.subheader("Doctor Notes")
    st.text_area("Add Clinical Notes")

    st.subheader("AI Clinical Summary")
    summary_fallback = (
        f"Patient risk level: {risk_level}. "
        f"Cholesterol: {entities.get('cholesterol') or 'Unknown'}. "
        f"Glucose: {entities.get('glucose') or 'Unknown'}. "
        "Recommendations: " + (", ".join(recommendations) if recommendations else "None")
    )
    st.info(clinical_summary or summary_fallback)

    cholesterol = float(entities.get("cholesterol") or 0)
    glucose = float(entities.get("glucose") or 0)

    dashboard = pd.DataFrame(
        {
            "Metric": ["Cholesterol", "Glucose"],
            "Value": [cholesterol, glucose],
        }
    )

    fig2 = go.Figure()
    fig2.add_bar(x=dashboard["Metric"], y=dashboard["Value"])
    fig2.update_layout(title="Clinical Metrics")
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("AI Feature Importance")
    if isinstance(explanation, dict):
        shap_items = [(k, v) for k, v in explanation.items() if k != "error"]
    else:
        shap_items = []

    if shap_items:
        shap_df = pd.DataFrame(
            {
                "Feature": [k for k, _ in shap_items],
                "Impact": [float(v) for _, v in shap_items],
            }
        )
        shap_df["AbsImpact"] = shap_df["Impact"].abs()
        shap_df = shap_df.sort_values(by="AbsImpact", ascending=False)

        fig_shap = px.bar(
            shap_df.head(12),
            x="Feature",
            y="Impact",
            title="AI Feature Importance (SHAP Impact)",
            color="Impact",
            color_continuous_scale="RdBu",
        )
        st.plotly_chart(fig_shap, use_container_width=True)

        # -------------------------
        # Premium SHAP Visual Suite
        # -------------------------
        st.subheader("SHAP Explainability Suite")

        # Natural language explanation + top protective/pro-risk features
        top_n = 8
        top_features = shap_df.head(top_n).copy()

        positive = top_features[top_features["Impact"] > 0]
        negative = top_features[top_features["Impact"] < 0]

        top_risk = positive.sort_values("Impact", ascending=False)
        top_protective = negative.sort_values("Impact", ascending=True)

        def _nl_join(df: pd.DataFrame, limit: int = 3) -> str:
            if df.empty:
                return "None detected"
            rows = df.head(limit)
            return ", ".join([f"{str(r['Feature'])} ({float(r['Impact']):+.3f})" for _, r in rows.iterrows()])

        st.markdown(
            f"""
**Natural Language Explanation**
- **Top Risk Features**: {_nl_join(top_risk, 3)}
- **Top Protective Features**: {_nl_join(top_protective, 3)}
"""
        )

        # Summary plot (Impact vs Feature, bubble size = AbsImpact)
        st.markdown("**Summary Plot (Top Features)**")
        fig_summary = px.scatter(
            top_features,
            x="Impact",
            y="Feature",
            size="AbsImpact",
            color="Impact",
            color_continuous_scale="RdBu",
            title="SHAP Summary Plot (Interactive)",
        )
        fig_summary.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_summary, use_container_width=True)

        # Top risk/protective tables
        st.subheader("Top Risk Features")
        st.table(top_risk.head(5)[["Feature", "Impact"]].copy() if not top_risk.empty else pd.DataFrame(columns=["Feature", "Impact"]))

        st.subheader("Top Protective Features")
        st.table(
            top_protective.head(5)[["Feature", "Impact"]].copy()
            if not top_protective.empty
            else pd.DataFrame(columns=["Feature", "Impact"])
        )

        # Waterfall plot (approx using ordered impacts)
        st.markdown("**Waterfall Plot (Contribution Chain)**")
        wf = shap_df.head(10).copy()
        wf = wf.sort_values("AbsImpact", ascending=False)
        # compute cumulative contributions
        cumulative = wf["Impact"].cumsum()
        base = float(risk_score)  # use risk_score as a proxy base to keep UI consistent
        starts = [base] + [base + float(cumulative.iloc[i - 1]) for i in range(1, len(cumulative))]
        ends = [base + float(cumulative.iloc[i]) for i in range(0, len(cumulative))]
        waterfall_fig = go.Figure()
        for i in range(len(wf)):
            start = starts[i]
            end = ends[i]
            color = "#DC2626" if wf.iloc[i]["Impact"] > 0 else "#2563EB"
            waterfall_fig.add_trace(
                go.Bar(
                    x=[str(wf.iloc[i]["Feature"])],
                    y=[end - start],
                    base=start,
                    marker_color=color,
                    hovertemplate="Feature=%{x}<br>Contribution=%{y}<extra></extra>",
                )
            )
        waterfall_fig.update_layout(barmode="stack", title="SHAP Waterfall (Approx.)", showlegend=False)
        st.plotly_chart(waterfall_fig, use_container_width=True)

        # Force plot (diverging horizontal bars)
        st.markdown("**Force Plot (Positive vs Negative Contributions)**")
        df_force = shap_df.head(12).copy().sort_values("Impact")
        df_force["SignedImpact"] = df_force["Impact"]
        force_fig = go.Figure()
        force_fig.add_trace(
            go.Bar(
                x=df_force["SignedImpact"],
                y=df_force["Feature"],
                orientation="h",
                marker_color=df_force["SignedImpact"].apply(lambda v: "#10B981" if v > 0 else "#3B82F6"),
                hovertemplate="Feature=%{y}<br>Impact=%{x}<extra></extra>",
            )
        )
        force_fig.update_layout(
            title="SHAP Force Plot (Interactive Diverging Bars)",
            yaxis={"categoryorder": "total ascending"},
            xaxis_title="SHAP impact",
        )
        st.plotly_chart(force_fig, use_container_width=True)

        # Dependence plot (no raw feature value; use proxy index for interaction)
        st.markdown("**Dependence Plot (Impact vs Feature Proxy)**")
        dep_df = top_features.copy()
        dep_df["ProxyValue"] = range(1, len(dep_df) + 1)
        dep_fig = px.scatter(
            dep_df,
            x="ProxyValue",
            y="Impact",
            color="Impact",
            color_continuous_scale="RdBu",
            size="AbsImpact",
            title="SHAP Dependence Plot (Proxy)",
        )
        dep_fig.update_layout(xaxis_title="Feature proxy (ordered by importance)")
        st.plotly_chart(dep_fig, use_container_width=True)

        # Interactive charts selector
        st.subheader("Interactive Charts")
        shap_chart_choice = st.selectbox(
            "Choose a SHAP visualization",
            ["Summary Plot", "Waterfall Plot", "Force Plot", "Dependence Plot"],
            index=0,
        )
        if shap_chart_choice == "Summary Plot":
            st.plotly_chart(fig_summary, use_container_width=True)
        elif shap_chart_choice == "Waterfall Plot":
            st.plotly_chart(waterfall_fig, use_container_width=True)
        elif shap_chart_choice == "Force Plot":
            st.plotly_chart(force_fig, use_container_width=True)
        else:
            st.plotly_chart(dep_fig, use_container_width=True)

        # Keep original Top Risk Drivers section for compatibility
        st.subheader("Top Risk Drivers")
        st.table(shap_df.head(3)[["Feature", "Impact"]])

        col1, col2 = st.columns(2)
        with col1:
            st.success(f"Risk Increasing Factors: {len(positive)}")
        with col2:
            st.info(f"Risk Reducing Factors: {len(negative)}")

        # Keep the original single “primary contributor” highlight
        if not shap_df.empty:
            highest = shap_df.iloc[0]
            st.warning(
                f"""
Primary contributor:
{highest['Feature']}

Impact:
{highest['Impact']}
"""
            )
    else:
        if isinstance(explanation, dict) and explanation.get("error"):
            st.warning(f"SHAP explanation unavailable: {explanation['error']}")
        else:
            st.info("No SHAP explanation available for this report.")

    st.subheader("System Performance")
    if performance_metrics:
        perf_cols = st.columns(5)
        with perf_cols[0]:
            st.metric("PDF Processing", f"{float(performance_metrics.get('pdf_processing_seconds', 0.0)):.2f}s")
        with perf_cols[1]:
            st.metric("NLP", f"{float(performance_metrics.get('medical_nlp_seconds', 0.0)):.2f}s")
        with perf_cols[2]:
            st.metric("RAG Retrieval", f"{float(performance_metrics.get('rag_retrieval_seconds', 0.0)):.2f}s")
        with perf_cols[3]:
            st.metric("LLM Response", f"{float(performance_metrics.get('llm_response_seconds', 0.0)):.2f}s")
        with perf_cols[4]:
            st.metric("Total Pipeline", f"{float(performance_metrics.get('total_pipeline_seconds', 0.0)):.2f}s")

        st.dataframe(
            pd.DataFrame(
                [
                    {"Metric": "PDF Processing", "Seconds": performance_metrics.get("pdf_processing_seconds", 0.0)},
                    {"Metric": "Prediction", "Seconds": performance_metrics.get("prediction_seconds", 0.0)},
                    {"Metric": "RAG Retrieval", "Seconds": performance_metrics.get("rag_retrieval_seconds", 0.0)},
                    {"Metric": "LLM Response", "Seconds": performance_metrics.get("llm_response_seconds", 0.0)},
                    {"Metric": "Total Pipeline", "Seconds": performance_metrics.get("total_pipeline_seconds", 0.0)},
                ]
            ),
            use_container_width=True,
        )
    else:
        st.info("Performance metrics are not available for this report.")

    st.subheader("Clinical Trial Matches")
    if trial_context:
        context_cols = st.columns(4)
        with context_cols[0]:
            st.metric("Matched Trials", trial_context.get("matched_trials", len(clinical_trials)))
        with context_cols[1]:
            st.metric("Age Used", trial_context.get("patient_age", "Unknown"))
        with context_cols[2]:
            st.metric("Age Source", trial_context.get("age_source", "Unknown"))
        with context_cols[3]:
            st.metric("Available Trials", trial_context.get("available_trials", len(clinical_trials)))

    if clinical_trials:
        trial_df = pd.DataFrame(clinical_trials)
        display_columns = [
            column
            for column in [
                "trial_id",
                "title",
                "disease",
                "status",
                "phase",
                "treatment",
                "min_age",
                "max_age",
                "match_reason",
            ]
            if column in trial_df.columns
        ]
        if display_columns:
            st.dataframe(trial_df[display_columns], use_container_width=True)
        else:
            st.dataframe(trial_df, use_container_width=True)
    else:
        st.info("No clinical trial matches were found in this report.")

    st.subheader("Personalized Treatment Pathway")
    if treatment_pathway:
        for step in treatment_pathway:
            st.success(step)
    else:
        st.info("No treatment pathway was generated for this report.")

    st.subheader("Download Clinical Report")
    pdf_bytes = st.session_state.get("latest_report_pdf")
    if pdf_bytes:
        st.download_button(
            label="Download Clinical Report",
            data=pdf_bytes,
            file_name="clinical_report.pdf",
            mime="application/pdf",
        )

    if filename:
        st.caption(f"Source file: {filename}")


def _handle_report_upload(uploaded_file, patient_id: str = "", patient_age: int | None = None):
    upload_key = f"{uploaded_file.name}:{getattr(uploaded_file, 'size', 0)}"
    if st.session_state.get("last_uploaded_key") == upload_key and st.session_state.get("report_data"):
        return

    normalized_patient_id = str(patient_id or "").strip() or os.path.splitext(uploaded_file.name)[0]
    normalized_patient_age = int(patient_age or 45)

    files = {
        "file": (
            uploaded_file.name,
            uploaded_file,
            "application/pdf",
        )
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/upload-report",
            data={
                "patient_id": normalized_patient_id,
                "patient_age": normalized_patient_age,
            },
            files=files,
            headers=_api_headers(),
            timeout=120,
        )
    except requests.RequestException as exc:
        st.error(f"Upload failed: {exc}")
        return

    if response.status_code != 200:
        st.error(f"Backend API Error: {response.status_code}")
        try:
            st.text(response.text)
        except Exception:
            pass
        return

    data = response.json()
    st.session_state.report_data = data
    st.session_state.entities = data.get("entities", {}) or {}
    st.session_state.medical_nlp = data.get("medical_nlp", []) or []
    st.session_state.medical_nlp_stats = data.get("medical_nlp_stats", {}) or {}
    st.session_state.medical_evidence = data.get("medical_evidence", {}) or {}
    st.session_state.graph_rag = data.get("graph_rag", []) or []
    st.session_state.risk_level = data.get("risk_level", "Unknown")
    st.session_state.recommendations = data.get("recommendations", []) or []
    st.session_state.clinical_consensus = data.get("clinical_consensus", "") or ""
    st.session_state.clinical_agent_outputs = data.get("clinical_agent_outputs", {}) or {}
    st.session_state.groq_clinical_summary = data.get("groq_clinical_summary", "") or ""
    st.session_state.gemini_clinical_summary = data.get("gemini_clinical_summary", "") or data.get("clinical_summary", "") or ""
    st.session_state.performance_metrics = data.get("performance_metrics", {}) or {}
    st.session_state.clinical_trials = data.get("clinical_trials", []) or []
    st.session_state.treatment_pathway = data.get("treatment_pathway", []) or []
    st.session_state.trial_context = data.get("trial_context", {}) or {}
    st.session_state.alerts = data.get("alerts", []) or []
    st.session_state.clinical_explanation = data.get("clinical_explanation", []) or []
    st.session_state.last_patient_id = data.get("patient_id", normalized_patient_id) or normalized_patient_id
    st.session_state.last_patient_age = normalized_patient_age
    st.session_state.clinical_simulation_result = None
    st.session_state.clinical_simulation_source = ""
    st.session_state.uploaded_filename = uploaded_file.name
    st.session_state.last_uploaded_key = upload_key
    st.session_state.patient_history_patient_id = st.session_state.last_patient_id
    # Build a hospital-grade professional PDF including available evidence/SHAP/timeline context.
    # Keep backward compatibility: new optional params are keyword-only in backend/report_generator.py.
    history_payload, _ = _load_patient_history(st.session_state.last_patient_id) if st.session_state.get("last_patient_id") else (None, "")
    timeline = []
    if history_payload and isinstance(history_payload, dict):
        timeline = history_payload.get("history", []) or []

    # SHAP top-feature payload is available as `explanation` in the report result; keep best-effort.
    explanation = data.get("explanation") or {}
    shap_top_features = []
    if isinstance(explanation, dict):
        shap_top_features = explanation.get("top_features") or explanation.get("shap_top_features") or []
        # Some pipelines may directly store a list under 'shap' or similar.
        if not shap_top_features:
            shap_top_features = explanation.get("shap") or []

    st.session_state.latest_report_pdf = generate_pdf_report(
        uploaded_file.name,
        data.get("risk_score", 0),
        data.get("risk_level", "Unknown"),
        st.session_state.recommendations,
        clinical_warnings=st.session_state.get("clinical_warnings") or data.get("clinical_warnings") or st.session_state.get("clinical_explanation") or [],
        hospital_name="MediIntel-AI Hospital",
        patient_info={
            "patient_id": st.session_state.get("last_patient_id"),
            "age": st.session_state.get("last_patient_age", 45),
            "sex": (st.session_state.get("entities") or {}).get("sex"),
        },
        diagnosis=data.get("diagnosis") or data.get("risk_diagnosis") or "Cardiovascular Risk Assessment",
        confidence_score=data.get("confidence_score"),
        shap_top_features=shap_top_features,
        charts={
            "Cholesterol": (st.session_state.get("entities") or {}).get("cholesterol") or (st.session_state.get("entities") or {}).get("chol"),
            "Glucose": (st.session_state.get("entities") or {}).get("glucose"),
        },
        timeline=timeline,
        evidence={
            "evidence_items": data.get("medical_evidence") or data.get("medical_evidence", {}),
            "graph_rag": data.get("graph_rag") or [],
        },
        clinical_consensus=data.get("clinical_consensus") or st.session_state.get("clinical_consensus"),
        doctor_notes=st.session_state.get("clinical_agent_outputs") or data.get("clinical_agent_outputs") or {},
        clinical_explanation=data.get("clinical_explanation") or st.session_state.get("clinical_explanation") or [],
    )

    # Preserve existing history loading behavior for the rest of the session.
    history_payload, _ = _load_patient_history(st.session_state.last_patient_id)
    if history_payload:
        st.session_state.patient_history_payload = history_payload
        forecast_payload, _ = _load_patient_forecast(st.session_state.last_patient_id)
        if forecast_payload:
            st.session_state.patient_forecast_payload = forecast_payload
    _reset_chat_for_new_report()


def _render_upload_tab():
    st.subheader("Upload Medical Report")
    st.caption("Use the same patient ID across uploads to build a longitudinal trend.")
    default_patient_id = st.session_state.get("last_patient_id", "")
    default_patient_age = int(st.session_state.get("last_patient_age", 45) or 45)
    patient_id = st.text_input(
        "Patient ID",
        value=default_patient_id,
        placeholder="e.g. patient-001",
        key="upload_patient_id",
    )
    patient_age = st.number_input(
        "Patient Age",
        min_value=0,
        max_value=120,
        value=default_patient_age,
        key="upload_patient_age",
    )
    st.caption("Trial matching uses this age when it is not extracted from the report.")
    uploaded_file = st.file_uploader(
        "Upload Medical Report",
        type=["pdf"],
        key="medical_report_uploader",
    )

    if uploaded_file:
        _handle_report_upload(uploaded_file, patient_id, int(patient_age))

    report_data = st.session_state.get("report_data")
    if report_data:
        _render_report_results(
            report_data,
            st.session_state.get("uploaded_filename") or report_data.get("filename", ""),
        )
    else:
        st.info("Upload a PDF report to view risk scoring, graphs, and recommendations.")

    st.subheader("Patient Report History")
    try:
        history = requests.get(
            "http://127.0.0.1:8000/history",
            timeout=60,
        )
        if history.status_code == 200:
            reports = history.json().get("reports", [])
            if reports:
                history_df = pd.DataFrame(reports)
                st.dataframe(history_df, use_container_width=True)
            else:
                st.info("No reports found in history.")
        else:
            st.error(f"Could not load history: {history.status_code}")
    except requests.RequestException as exc:
        st.error(f"Could not load history: {exc}")


def _render_heart_disease_tab():
    st.header("Heart Disease Assessment")

    age = st.number_input("Age", 18, 100, 45)
    sex = st.selectbox("Sex", [0, 1])
    cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
    trestbps = st.number_input("Resting Blood Pressure", 80, 250, 120)
    chol = st.number_input("Cholesterol", 100, 600, 200)
    fbs = st.selectbox("Fasting Blood Sugar", [0, 1])
    restecg = st.selectbox("Rest ECG", [0, 1, 2])
    thalach = st.number_input("Maximum Heart Rate", 50, 250, 150)
    exang = st.selectbox("Exercise Angina", [0, 1])
    oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0)
    slope = st.selectbox("Slope", [0, 1, 2])
    ca = st.selectbox("CA", [0, 1, 2, 3, 4])
    thal = st.selectbox("Thal", [0, 1, 2, 3])

    if st.button("Predict Heart Disease"):
        payload = {
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal,
        }

        try:
            response = requests.post(
                "http://127.0.0.1:8000/predict",
                json=payload,
                timeout=60,
            )
        except requests.RequestException as exc:
            st.error(f"Prediction Error: {exc}")
            return

        if response.status_code == 200:
            result = response.json()

            col1, col2 = st.columns(2)
            with col1:
                st.metric(
                    "Prediction",
                    "Heart Disease" if result["prediction"] == 1 else "No Heart Disease",
                )
            with col2:
                st.metric("Risk Level", result["risk"])

            # Premium risk horizon mapping (keep backend model compatible)
            risk_band = str(result.get("risk", "Unknown") or "Unknown").strip()
            horizon_label = "Lifetime Cardiovascular Risk" if risk_band == "High" else (
                "10 Year Risk" if risk_band == "Moderate" else "5 Year Risk"
            )

            if result["prediction"] == 1:
                st.warning(f"{horizon_label}: {risk_band}")
            else:
                st.success(f"{horizon_label}: {risk_band}")
        else:
            st.error(f"Prediction Error: {response.status_code}")

    st.header("Clinical Intelligence Dashboard")

    try:
        analytics = requests.get(
            "http://127.0.0.1:8000/analytics",
            timeout=60,
        )
    except requests.RequestException as exc:
        st.error(f"Could not load analytics: {exc}")
        return

    if analytics.status_code == 200:
        stats = analytics.json()

        risk_rows = stats.get("risk_distribution", []) or []
        disease_rows = stats.get("top_diseases", []) or []

        risk_df = pd.DataFrame(risk_rows, columns=["Risk Level", "Count"])
        disease_df = pd.DataFrame(disease_rows, columns=["Disease", "Count"])

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Total Patients", stats.get("patients", 0))
        with c2:
            st.metric("Total Reports", stats.get("total_patient_reports", 0))
        with c3:
            st.metric("Avg Cholesterol", stats.get("average_cholesterol", 0))
        with c4:
            st.metric("Avg Glucose", stats.get("average_glucose", 0))

        c5, c6, c7 = st.columns(3)
        # Population-level horizon mapping (keep existing analytics-compatible fields)
        with c5:
            st.metric("Lifetime Cardiovascular Risk", stats.get("high_risk", 0))
        with c6:
            st.metric("10 Year Risk", stats.get("moderate_risk", 0))
        with c7:
            st.metric("5 Year Risk", stats.get("low_risk", 0))

        st.subheader("Risk Distribution")
        if not risk_df.empty:
            fig = px.pie(
                risk_df,
                names="Risk Level",
                values="Count",
                title="Population Risk Distribution",
            )
            st.plotly_chart(fig, use_container_width=True)

            fig2 = px.bar(
                risk_df,
                x="Risk Level",
                y="Count",
                title="Risk Category Counts",
            )
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No risk distribution data is available yet.")

        st.subheader("Top Diseases")
        if not disease_df.empty:
            fig3 = px.bar(
                disease_df,
                x="Disease",
                y="Count",
                title="Most Common Diseases",
            )
            st.plotly_chart(fig3, use_container_width=True)
            st.dataframe(disease_df, use_container_width=True)
        else:
            st.info(
                "No disease analytics are available yet. "
                "Upload more reports to build the dataset."
            )

        st.subheader("Population Forecast")
        population_forecast = stats.get("population_forecast", {}) or {}
        monthly_series = population_forecast.get("monthly_series", []) or []
        if monthly_series:
            pop_df = pd.DataFrame(monthly_series)
            if not pop_df.empty:
                pop_df["month"] = pop_df["month"].astype(str)
                fig_pop = px.line(
                    pop_df,
                    x="month",
                    y="high_risk",
                    markers=True,
                    title="High-Risk Population Trend",
                )
                st.plotly_chart(fig_pop, use_container_width=True)

                pop_cols = st.columns(4)
                with pop_cols[0]:
                    st.metric("Current Period", population_forecast.get("current_period", "Unknown"))
                with pop_cols[1]:
                    st.metric(
                        "High-Risk Cases",
                        population_forecast.get("current_high_risk", 0),
                    )
                with pop_cols[2]:
                    growth_percent = population_forecast.get("high_risk_growth_percent")
                    growth_label = f"{growth_percent:.1f}%" if growth_percent is not None else "N/A"
                    growth_cases = population_forecast.get("high_risk_growth")
                    st.metric(
                        "Growth",
                        growth_label,
                        delta=(
                            f"{growth_cases} cases"
                            if growth_cases is not None
                            else None
                        ),
                        delta_color="inverse",
                    )
                with pop_cols[3]:
                    st.metric(
                        "Projected Next",
                        population_forecast.get("projected_high_risk", 0),
                    )

                forecast_label = population_forecast.get("population_forecast", "Stable")
                st.caption(f"Population forecast: {forecast_label}")
                warnings = population_forecast.get("warnings", []) or []
                for warning in warnings:
                    if forecast_label == "High-Risk Population Growing":
                        st.error(warning)
                    elif forecast_label == "High-Risk Population Improving":
                        st.success(warning)
                    else:
                        st.info(warning)
            else:
                st.info("No population forecast data is available yet.")
        else:
            st.info("No population forecast data is available yet.")

        st.subheader("Clinical Insights")
        insights = stats.get("insights", []) or []
        if insights:
            for insight in insights:
                st.info(insight)
        else:
            st.info("No population insights are available yet.")

        st.subheader("Recent Agent Logs")
        try:
            agent_logs = requests.get(
                "http://127.0.0.1:8000/agent-logs",
                timeout=60,
            )
        except requests.RequestException as exc:
            st.error(f"Could not load agent logs: {exc}")
        else:
            if agent_logs.status_code == 200:
                logs = agent_logs.json().get("logs", [])
                if logs:
                    logs_df = pd.DataFrame(logs)
                    display_columns = [
                        column
                        for column in [
                            "created_at",
                            "patient_id",
                            "filename",
                            "doctor_output",
                            "pharmacist_output",
                            "risk_output",
                            "evidence_output",
                            "auditor_output",
                            "consensus",
                            "risk_level",
                        ]
                        if column in logs_df.columns
                    ]
                    if display_columns:
                        st.dataframe(logs_df[display_columns], use_container_width=True)
                    else:
                        st.dataframe(logs_df, use_container_width=True)
                else:
                    st.info("No agent logs found yet.")
            else:
                st.error(f"Could not load agent logs: {agent_logs.status_code}")
    else:
        st.error(f"Could not load analytics: {analytics.status_code}")


def _load_research_report():
    try:
        response = requests.get(
            "http://127.0.0.1:8000/research-report",
            headers=_api_headers(),
            timeout=60,
        )
    except requests.RequestException as exc:
        return None, f"Could not load research report: {exc}"

    if not response.ok:
        return None, _response_error_message(response, "Could not load research report.")

    try:
        payload = response.json()
    except Exception as exc:
        return None, f"Invalid research report response: {exc}"

    st.session_state.research_report_payload = payload
    return payload, ""


def _render_research_evaluation_tab():
    st.header("Experimental Evaluation")
    st.caption(
        "Benchmark the deployed model, compare baselines, and prepare paper-ready results."
    )

    action_cols = st.columns(2)
    with action_cols[0]:
        if st.button("Load Research Report"):
            payload, error = _load_research_report()
            if error:
                st.error(error)
            elif payload:
                st.session_state.research_report_payload = payload
                st.success("Research report loaded.")
    with action_cols[1]:
        if st.button("Refresh Research Report"):
            payload, error = _load_research_report()
            if error:
                st.warning(error)
            elif payload:
                st.session_state.research_report_payload = payload

    payload = st.session_state.get("research_report_payload")
    if not payload:
        payload, error = _load_research_report()
        if error:
            st.info(error)

    if not payload:
        st.info("Load the research report to see model metrics and benchmark comparisons.")
        return

    st.info(payload.get("summary", "Research summary unavailable."))

    dataset = payload.get("dataset", {}) or {}
    dataset_cols = st.columns(4)
    with dataset_cols[0]:
        st.metric("Dataset", dataset.get("name", "Heart Disease"))
    with dataset_cols[1]:
        st.metric("Samples", dataset.get("samples", 0))
    with dataset_cols[2]:
        st.metric("Train Samples", dataset.get("train_samples", 0))
    with dataset_cols[3]:
        st.metric("Test Samples", dataset.get("test_samples", 0))

    model_metrics = payload.get("model_metrics", {}) or {}
    metric_cols = st.columns(6)
    with metric_cols[0]:
        st.metric("Accuracy", f"{float(model_metrics.get('accuracy', 0.0)) * 100:.1f}%")
    with metric_cols[1]:
        st.metric("Precision", f"{float(model_metrics.get('precision', 0.0)) * 100:.1f}%")
    with metric_cols[2]:
        st.metric("Recall", f"{float(model_metrics.get('recall', 0.0)) * 100:.1f}%")
    with metric_cols[3]:
        st.metric("F1 Score", f"{float(model_metrics.get('f1', 0.0)) * 100:.1f}%")
    with metric_cols[4]:
        st.metric(
            "Balanced Acc.",
            f"{float(model_metrics.get('balanced_accuracy', 0.0)) * 100:.1f}%",
        )
    with metric_cols[5]:
        roc_auc = model_metrics.get("roc_auc")
        st.metric("ROC-AUC", f"{float(roc_auc) * 100:.1f}%" if roc_auc is not None else "N/A")

    st.subheader("Results Table")
    results_table = payload.get("results_table", []) or []
    if results_table:
        results_df = pd.DataFrame(results_table)
        if not results_df.empty:
            if "Value" in results_df.columns:
                results_df["Value"] = results_df.apply(
                    lambda row: _format_metric_value(row.get("Metric"), row.get("Value")),
                    axis=1,
                )
            st.dataframe(results_df, use_container_width=True)
    else:
        st.info("No metric table is available yet.")

    st.subheader("Model Comparison Dashboard")
    benchmark_results = payload.get("benchmark_results", []) or []
    if benchmark_results:
        benchmark_df = pd.DataFrame(benchmark_results)
        if not benchmark_df.empty and "accuracy" in benchmark_df.columns:
            fig = px.bar(
                benchmark_df,
                x="model",
                y="accuracy",
                color="model",
                title="Model Accuracy Comparison",
            )
            st.plotly_chart(fig, use_container_width=True)

            display_columns = [
                column
                for column in [
                    "model",
                    "implementation",
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "roc_auc",
                    "samples",
                ]
                if column in benchmark_df.columns
            ]
            if display_columns:
                display_df = benchmark_df[display_columns].copy()
                for column in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
                    if column in display_df.columns:
                        display_df[column] = display_df[column].apply(
                            lambda value: f"{float(value) * 100:.1f}%" if value is not None else "N/A"
                        )
                st.dataframe(display_df, use_container_width=True)
    else:
        st.info("No baseline benchmark results are available yet.")

    best_baseline = payload.get("best_baseline_model", {}) or {}
    if best_baseline:
        best_cols = st.columns(3)
        with best_cols[0]:
            st.metric("Best Baseline", best_baseline.get("model", "Unknown"))
        with best_cols[1]:
            st.metric("Accuracy", f"{float(best_baseline.get('accuracy', 0.0)) * 100:.1f}%")
        with best_cols[2]:
            roc_auc = best_baseline.get("roc_auc")
            st.metric("ROC-AUC", f"{float(roc_auc) * 100:.1f}%" if roc_auc is not None else "N/A")

    st.subheader("Benchmark Comparison")
    existing_systems = payload.get("existing_systems", []) or []
    if existing_systems:
        existing_df = pd.DataFrame(existing_systems)
        for column in ["PDF", "NLP", "Explainable AI", "Graph-RAG", "Multi-Agent"]:
            if column in existing_df.columns:
                existing_df[column] = existing_df[column].apply(_mark)
        st.dataframe(existing_df, use_container_width=True)
    else:
        st.info("No existing-system benchmark table is available yet.")

    st.subheader("Ablation Study")
    ablation_study = payload.get("ablation_study", []) or []
    if ablation_study:
        ablation_df = pd.DataFrame(ablation_study)
        if not ablation_df.empty:
            st.dataframe(ablation_df, use_container_width=True)
            if "Recommendation Quality" in ablation_df.columns:
                fig_ablation = px.bar(
                    ablation_df,
                    x="Configuration",
                    y="Recommendation Quality",
                    title="Ablation Study Results",
                )
                st.plotly_chart(fig_ablation, use_container_width=True)
    else:
        st.info("No ablation study is available yet.")

    st.subheader("Paper Structure")
    paper_structure = payload.get("paper_structure", []) or []
    if paper_structure:
        st.code(
            "\n".join(
                f"{index + 1}. {section}"
                for index, section in enumerate(paper_structure)
            )
        )
    else:
        st.info("No paper structure has been defined yet.")

    st.subheader("Final Figures")
    figure_checklist = payload.get("figure_checklist", []) or []
    if figure_checklist:
        st.table(
            pd.DataFrame(
                {
                    "Figure": figure_checklist,
                }
            )
        )
    else:
        st.info("No figure checklist is available yet.")

    performance_metrics = st.session_state.get("performance_metrics", {}) or {}
    if performance_metrics:
        st.subheader("Latest Pipeline Performance")
        perf_cols = st.columns(5)
        with perf_cols[0]:
            st.metric("PDF", f"{float(performance_metrics.get('pdf_processing_seconds', 0.0)):.2f}s")
        with perf_cols[1]:
            st.metric("Prediction", f"{float(performance_metrics.get('prediction_seconds', 0.0)):.2f}s")
        with perf_cols[2]:
            st.metric("RAG", f"{float(performance_metrics.get('rag_retrieval_seconds', 0.0)):.2f}s")
        with perf_cols[3]:
            st.metric("LLM", f"{float(performance_metrics.get('llm_response_seconds', 0.0)):.2f}s")
        with perf_cols[4]:
            st.metric("Total", f"{float(performance_metrics.get('total_pipeline_seconds', 0.0)):.2f}s")


def _load_publication_pack():
    try:
        response = requests.get(
            "http://127.0.0.1:8000/publication-pack",
            headers=_api_headers(),
            timeout=60,
        )
    except requests.RequestException as exc:
        return None, f"Could not load publication pack: {exc}"

    if not response.ok:
        return None, _response_error_message(response, "Could not load publication pack.")

    try:
        payload = response.json()
    except Exception as exc:
        return None, f"Invalid publication pack response: {exc}"

    st.session_state.publication_pack_payload = payload
    return payload, ""


def _render_publication_pack_tab():
    st.header("Publication Pack")
    st.caption(
        "Day 57 adds reproducibility, calibration, subgroup analysis, and exportable paper artifacts."
    )

    action_cols = st.columns(3)
    with action_cols[0]:
        if st.button("Load Publication Pack"):
            payload, error = _load_publication_pack()
            if error:
                st.error(error)
            elif payload:
                st.session_state.publication_pack_payload = payload
                st.success("Publication pack loaded.")
    with action_cols[1]:
        if st.button("Refresh Publication Pack"):
            payload, error = _load_publication_pack()
            if error:
                st.warning(error)
            elif payload:
                st.session_state.publication_pack_payload = payload
    with action_cols[2]:
        if st.button("Use Research Cache"):
            if st.session_state.get("research_report_payload"):
                st.info("Research report cache is ready.")
            else:
                st.warning("Load the research tab first to populate the cache.")

    payload = st.session_state.get("publication_pack_payload")
    if not payload:
        payload, error = _load_publication_pack()
        if error:
            st.info(error)

    if not payload:
        st.info("Load the publication pack to see reproducibility, calibration, and export artifacts.")
        return

    summary = payload.get("summary", "Publication pack unavailable.")
    st.info(summary)

    research_report = payload.get("research_report", {}) or {}
    model_metrics = research_report.get("model_metrics", {}) or {}
    calibration = payload.get("calibration", {}) or {}

    metric_cols = st.columns(6)
    with metric_cols[0]:
        st.metric("Accuracy", _format_ratio(model_metrics.get("accuracy")))
    with metric_cols[1]:
        st.metric("Precision", _format_ratio(model_metrics.get("precision")))
    with metric_cols[2]:
        st.metric("Recall", _format_ratio(model_metrics.get("recall")))
    with metric_cols[3]:
        st.metric("F1", _format_ratio(model_metrics.get("f1")))
    with metric_cols[4]:
        st.metric("Balanced Acc.", _format_ratio(model_metrics.get("balanced_accuracy")))
    with metric_cols[5]:
        roc_auc = model_metrics.get("roc_auc")
        st.metric("ROC-AUC", _format_ratio(roc_auc) if roc_auc is not None else "N/A")

    extra_cols = st.columns(4)
    with extra_cols[0]:
        st.metric("Brier Score", f"{float(calibration.get('brier_score', 0.0)):.4f}" if calibration.get("brier_score") is not None else "N/A")
    with extra_cols[1]:
        st.metric("MCC", f"{float(model_metrics.get('mcc', 0.0)):.4f}" if model_metrics.get("mcc") is not None else "N/A")
    with extra_cols[2]:
        ci_count = len(payload.get("confidence_intervals", []) or [])
        st.metric("CI Metrics", ci_count)
    with extra_cols[3]:
        st.metric("Generated", str(payload.get("generated_at", "Unknown"))[:19].replace("T", " "))

    st.subheader("Confidence Intervals")
    confidence_intervals = payload.get("confidence_intervals", []) or []
    if confidence_intervals:
        ci_df = pd.DataFrame(confidence_intervals)
        display_df = ci_df.copy()
        for column in ["estimate", "ci_low", "ci_high", "std"]:
            if column in display_df.columns:
                display_df[column] = display_df.apply(
                    lambda row, col=column: _format_metric_value(row.get("metric"), row.get(col)),
                    axis=1,
                )
        st.dataframe(display_df, use_container_width=True)
    else:
        st.info("No confidence interval data is available yet.")

    st.subheader("Calibration")
    if calibration.get("bins"):
        cal_df = pd.DataFrame(calibration.get("bins", []))
        display_cal = cal_df.copy()
        for column in ["mean_predicted", "fraction_positive", "calibration_gap"]:
            if column in display_cal.columns:
                display_cal[column] = display_cal[column].apply(lambda value: _format_ratio(value) if value is not None else "N/A")
        st.dataframe(display_cal, use_container_width=True)

        fig_calibration = go.Figure()
        fig_calibration.add_trace(
            go.Bar(
                x=[str(row.get("bin")) for row in calibration.get("bins", [])],
                y=[float(row.get("fraction_positive", 0.0)) for row in calibration.get("bins", [])],
                name="Observed",
                marker_color="#0EA5E9",
            )
        )
        fig_calibration.add_trace(
            go.Scatter(
                x=[str(row.get("bin")) for row in calibration.get("bins", [])],
                y=[float(row.get("mean_predicted", 0.0)) for row in calibration.get("bins", [])],
                mode="lines+markers",
                name="Predicted",
                line=dict(color="#F97316", width=3),
            )
        )
        fig_calibration.update_layout(
            title="Calibration Curve",
            yaxis_title="Probability",
            xaxis_title="Bin",
        )
        st.plotly_chart(fig_calibration, use_container_width=True)
    else:
        st.info(calibration.get("note", "Calibration data is not available yet."))

    st.subheader("Subgroup Analysis")
    subgroup_analysis = payload.get("subgroup_analysis", {}) or {}
    subgroup_tabs = st.tabs(["Sex", "Age Band"])
    for tab, subgroup_name in zip(subgroup_tabs, ["sex", "age_band"]):
        with tab:
            rows = subgroup_analysis.get(subgroup_name, []) or []
            if rows:
                subgroup_df = pd.DataFrame(rows)
                display_df = subgroup_df.copy()
                for column in ["accuracy", "precision", "recall", "f1", "roc_auc", "balanced_accuracy", "specificity", "mcc"]:
                    if column in display_df.columns:
                        display_df[column] = display_df.apply(
                            lambda row, col=column: _format_metric_value(col, row.get(col)),
                            axis=1,
                        )
                st.dataframe(display_df, use_container_width=True)

                if "accuracy" in subgroup_df.columns:
                    fig_subgroup = px.bar(
                        subgroup_df,
                        x="label",
                        y="accuracy",
                        color="label",
                        title=f"{subgroup_name.replace('_', ' ').title()} Accuracy",
                    )
                    st.plotly_chart(fig_subgroup, use_container_width=True)
            else:
                st.info("No subgroup results are available yet.")

    st.subheader("Model Card")
    model_card = payload.get("model_card", {}) or {}
    if model_card:
        model_cols = st.columns(3)
        with model_cols[0]:
            st.metric("Model", model_card.get("model_name", "Unknown"))
        with model_cols[1]:
            st.metric("Version", model_card.get("version", "Unknown"))
        with model_cols[2]:
            st.metric("Inputs", len(model_card.get("inputs", []) or []))

        with st.expander("Intended Use", expanded=False):
            for item in model_card.get("intended_use", []) or []:
                st.info(item)
        with st.expander("Limitations", expanded=False):
            for item in model_card.get("limitations", []) or []:
                st.warning(item)
        with st.expander("Ethical Considerations", expanded=False):
            for item in model_card.get("ethical_considerations", []) or []:
                st.info(item)
    else:
        st.info("No model card data is available yet.")

    st.subheader("Dataset Card")
    dataset_card = payload.get("dataset_card", {}) or {}
    if dataset_card:
        dataset_cols = st.columns(4)
        with dataset_cols[0]:
            st.metric("Dataset", dataset_card.get("name", "Unknown"))
        with dataset_cols[1]:
            st.metric("Samples", dataset_card.get("samples", 0))
        with dataset_cols[2]:
            st.metric("Train", dataset_card.get("train_samples", 0))
        with dataset_cols[3]:
            st.metric("Test", dataset_card.get("test_samples", 0))
        st.caption(f"Checksum: {dataset_card.get('data_checksum', 'Unknown')}")

        with st.expander("Dataset Notes", expanded=False):
            for item in dataset_card.get("notes", []) or []:
                st.info(item)
            st.json(dataset_card.get("target_distribution", {}))
    else:
        st.info("No dataset card data is available yet.")

    st.subheader("Reproducibility Manifest")
    reproducibility = payload.get("reproducibility", {}) or {}
    if reproducibility:
        repro_cols = st.columns(4)
        with repro_cols[0]:
            st.metric("Python", reproducibility.get("python_version", "Unknown"))
        with repro_cols[1]:
            st.metric("Manifest", "Loaded")
        with repro_cols[2]:
            st.metric("Model Hash", str(reproducibility.get("model_checksum", "Unknown"))[:10])
        with repro_cols[3]:
            st.metric("Data Hash", str(reproducibility.get("data_checksum", "Unknown"))[:10])

        st.caption(f"Platform: {reproducibility.get('platform', 'Unknown')}")

        package_versions = reproducibility.get("package_versions", {}) or {}
        versions_df = pd.DataFrame(
            [
                {"Package": name, "Version": version or "Not installed"}
                for name, version in package_versions.items()
            ]
        )
        if not versions_df.empty:
            st.dataframe(versions_df, use_container_width=True)

        with st.expander("Manifest JSON", expanded=False):
            st.json(reproducibility)
    else:
        st.info("No reproducibility manifest is available yet.")

    st.subheader("Export Pack")
    markdown_report = str(payload.get("markdown", "") or "")
    if markdown_report:
        download_cols = st.columns(2)
        with download_cols[0]:
            st.download_button(
                label="Download Markdown",
                data=markdown_report,
                file_name=str(payload.get("export_filename", "mediintel_publication_pack.md")),
                mime="text/markdown",
            )
        with download_cols[1]:
            json_payload = json.dumps(payload, indent=2, default=str)
            st.download_button(
                label="Download JSON",
                data=json_payload,
                file_name=str(payload.get("json_export_filename", "mediintel_publication_pack.json")),
                mime="application/json",
            )

        with st.expander("Markdown Preview", expanded=False):
            st.code(markdown_report[:8000], language="markdown")
    else:
        st.info("No markdown export is available yet.")


def _run_clinical_trial_match(entities: Dict[str, Any], age: int, risk_level: str):
    try:
        response = requests.post(
            "http://127.0.0.1:8000/clinical-trials/match",
            json={
                "entities": entities,
                "age": age,
                "risk_level": risk_level,
            },
            headers=_api_headers(),
            timeout=60,
        )
    except requests.RequestException as exc:
        return None, f"Could not load clinical trial matches: {exc}"

    if not response.ok:
        return None, _response_error_message(response, "Could not load clinical trial matches.")

    try:
        payload = response.json()
    except Exception as exc:
        return None, f"Invalid clinical trial response: {exc}"

    st.session_state.clinical_trial_match_payload = payload
    st.session_state.clinical_trials = payload.get("clinical_trials", []) or []
    st.session_state.treatment_pathway = payload.get("treatment_pathway", []) or []
    st.session_state.trial_context = payload.get("trial_context", {}) or {}
    return payload, ""


def _render_clinical_trials_tab():
    st.header("Clinical Trial Matching")
    st.caption(
        "Prototype matching against a curated trial dataset. The logic is intentionally transparent for research demos."
    )

    report_data = st.session_state.get("report_data") or {}
    entities = st.session_state.get("entities", report_data.get("entities", {})) or {}
    trial_context = st.session_state.get("trial_context", report_data.get("trial_context", {})) or {}
    default_age = int(trial_context.get("patient_age") or st.session_state.get("last_patient_age", 45) or 45)
    default_risk = st.session_state.get("risk_level", report_data.get("risk_level", "Moderate")) or "Moderate"
    extracted_diseases = [str(item).strip() for item in entities.get("diseases", []) or [] if str(item).strip()]
    common_diseases = [
        "diabetes",
        "hypertension",
        "heart disease",
        "hyperlipidemia",
        "coronary artery disease",
    ]
    disease_options = list(dict.fromkeys(extracted_diseases + common_diseases))

    with st.form("clinical_trial_match_form"):
        age = st.number_input(
            "Patient Age",
            min_value=0,
            max_value=120,
            value=default_age,
            key="trial_match_age",
        )
        risk_level = st.selectbox(
            "Risk Level",
            ["Low", "Moderate", "High"],
            index=["Low", "Moderate", "High"].index(default_risk if default_risk in ["Low", "Moderate", "High"] else "Moderate"),
            key="trial_match_risk",
        )
        selected_diseases = st.multiselect(
            "Diseases",
            options=disease_options,
            default=extracted_diseases if extracted_diseases else disease_options[:1],
            key="trial_match_diseases",
        )
        submitted = st.form_submit_button("Find Trials")

    if submitted:
        payload, error = _run_clinical_trial_match(
            {
                "diseases": selected_diseases,
            },
            int(age),
            risk_level,
        )
        if error:
            st.error(error)
        elif payload:
            st.success("Clinical trial matching completed.")

    payload = st.session_state.get("clinical_trial_match_payload") or {
        "clinical_trials": st.session_state.get("clinical_trials", []) or [],
        "treatment_pathway": st.session_state.get("treatment_pathway", []) or [],
        "trial_context": st.session_state.get("trial_context", {}) or {},
    }

    trial_matches = payload.get("clinical_trials", []) or []
    treatment_pathway = payload.get("treatment_pathway", []) or []
    trial_context = payload.get("trial_context", {}) or {}

    context_cols = st.columns(4)
    with context_cols[0]:
        st.metric("Matched Trials", trial_context.get("matched_trials", len(trial_matches)))
    with context_cols[1]:
        st.metric("Age Used", trial_context.get("patient_age", default_age))
    with context_cols[2]:
        st.metric("Age Source", trial_context.get("age_source", "manual"))
    with context_cols[3]:
        st.metric("Available Trials", trial_context.get("available_trials", len(trial_matches)))

    if trial_matches:
        trial_df = pd.DataFrame(trial_matches)
        display_columns = [
            column
            for column in [
                "trial_id",
                "title",
                "disease",
                "status",
                "phase",
                "treatment",
                "min_age",
                "max_age",
                "match_reason",
            ]
            if column in trial_df.columns
        ]
        if display_columns:
            st.dataframe(trial_df[display_columns], use_container_width=True)
        else:
            st.dataframe(trial_df, use_container_width=True)
    else:
        st.info("No clinical trial matches are available for the current selection.")

    st.subheader("Personalized Treatment Pathway")
    if treatment_pathway:
        for step in treatment_pathway:
            st.success(step)
    else:
        st.info("No treatment pathway is available yet.")


def _load_security_context():
    try:
        response = requests.get(
            "http://127.0.0.1:8000/session",
            headers=_api_headers(),
            timeout=60,
        )
    except requests.RequestException as exc:
        return None, f"Could not load session details: {exc}"

    if not response.ok:
        return None, _response_error_message(response, "Could not load session details.")

    try:
        payload = response.json()
    except Exception as exc:
        return None, f"Invalid session response: {exc}"

    st.session_state.user_session = payload.get("session", {}) or {}
    st.session_state.current_user = payload.get("user", {}) or st.session_state.current_user
    return payload, ""


def _load_security_status():
    try:
        response = requests.get(
            "http://127.0.0.1:8000/security/status",
            headers=_api_headers(),
            timeout=60,
        )
    except requests.RequestException as exc:
        return None, f"Could not load security status: {exc}"

    if not response.ok:
        return None, _response_error_message(response, "Could not load security status.")

    try:
        payload = response.json()
    except Exception as exc:
        return None, f"Invalid security status response: {exc}"

    st.session_state.security_status_payload = payload
    return payload, ""


def _load_audit_logs(limit: int = 20):
    try:
        response = requests.get(
            "http://127.0.0.1:8000/audit-logs",
            params={"limit": limit},
            headers=_api_headers(),
            timeout=60,
        )
    except requests.RequestException as exc:
        return None, f"Could not load audit logs: {exc}"

    if not response.ok:
        return None, _response_error_message(response, "Could not load audit logs.")

    try:
        payload = response.json()
    except Exception as exc:
        return None, f"Invalid audit log response: {exc}"

    st.session_state.audit_logs_payload = payload
    return payload, ""


def _render_compare_reports_tab():
    st.header("Compare Reports")
    st.caption("Upload a new report and compare it against an older one from patient history. Then generate an AI summary.")

    # History loader
    def _load_history_for_patient(patient_id: str) -> list[dict]:
        try:
            resp = requests.get(
                "http://127.0.0.1:8000/history",
                timeout=60,
            )
        except requests.RequestException:
            return []

        if not resp.ok:
            return []

        try:
            reports = resp.json().get("reports", []) or []
        except Exception:
            return []

        if not patient_id:
            return reports
        pid = str(patient_id).strip()
        filtered = [r for r in reports if str(r.get("patient_id", "")).strip() == pid]
        return filtered if filtered else reports

    patient_id = st.text_input(
        "Patient ID (optional)",
        value=str(st.session_state.get("last_patient_id") or ""),
        placeholder="e.g. patient-001",
    )

    history_reports = _load_history_for_patient(patient_id.strip())

    old_report_options = []
    for r in history_reports:
        rid = r.get("report_id") or r.get("id") or ""
        label = r.get("filename") or r.get("report_name") or rid or "Report"
        dt = r.get("report_date") or r.get("date") or ""
        if dt:
            old_report_options.append((label, r))
        else:
            old_report_options.append((label, r))

    old_labels = [opt[0] for opt in old_report_options]
    old_payload = None
    if old_labels:
        selected_old_label = st.selectbox("Old Report", old_labels, index=max(0, len(old_labels) - 1))
        for lbl, payload in old_report_options:
            if lbl == selected_old_label:
                old_payload = payload
                break
    else:
        st.info("No history reports found. Upload a report first.")

    st.divider()

    uploaded_new_file = st.file_uploader(
        "Upload New Report (PDF)",
        type=["pdf"],
        key="compare_new_upload",
    )

    patient_age = st.number_input(
        "Patient Age (used if not extracted)",
        min_value=0,
        max_value=120,
        value=int(st.session_state.get("last_patient_age", 45) or 45),
    )

    new_report_data = None
    if uploaded_new_file and st.button("Upload & Analyze New Report", type="primary"):
        try:
            files = {"file": (uploaded_new_file.name, uploaded_new_file, "application/pdf")}
            normalized_patient_id = (patient_id.strip() or os.path.splitext(uploaded_new_file.name)[0]).strip()

            resp = requests.post(
                "http://127.0.0.1:8000/upload-report",
                data={"patient_id": normalized_patient_id, "patient_age": int(patient_age)},
                files=files,
                headers=_api_headers(),
                timeout=120,
            )
        except requests.RequestException as exc:
            st.error(f"Upload failed: {exc}")
            resp = None

        if resp is not None and resp.ok:
            try:
                new_report_data = resp.json()
                st.success("New report analyzed successfully.")
            except Exception:
                st.error("New report uploaded but response could not be parsed.")
        elif resp is not None:
            st.error(f"Backend API Error: {resp.status_code}")
            try:
                st.text(resp.text)
            except Exception:
                pass

    st.subheader("Comparison")
    cols = st.columns(2)
    with cols[0]:
        st.markdown("### Old Report")
        if old_payload:
            st.json({
                "risk_level": old_payload.get("risk_level", "Unknown"),
                "risk_score": old_payload.get("risk_score", "N/A"),
                "cholesterol": old_payload.get("cholesterol", "N/A"),
                "glucose": old_payload.get("glucose", "N/A"),
                "bp": old_payload.get("bp", old_payload.get("blood_pressure", "N/A")),
                "medications": old_payload.get("medications", old_payload.get("medication", "N/A")),
            })
        else:
            st.info("Old report not selected.")

    with cols[1]:
        st.markdown("### New Report")
        if new_report_data:
            st.json({
                "risk_level": new_report_data.get("risk_level", "Unknown"),
                "risk_score": new_report_data.get("risk_score", "N/A"),
                "cholesterol": (new_report_data.get("entities", {}) or {}).get("cholesterol", "N/A"),
                "glucose": (new_report_data.get("entities", {}) or {}).get("glucose", "N/A"),
                "bp": (new_report_data.get("entities", {}) or {}).get("bp", (new_report_data.get("entities", {}) or {}).get("blood_pressure", "N/A")),
                "medications": (new_report_data.get("entities", {}) or {}).get("medications", "N/A"),
            })
        else:
            st.info("Upload a new report to compare.")

    # Risk change view (best-effort)
    if old_payload and new_report_data:
        try:
            old_score = float(old_payload.get("risk_score", 0) or 0)
        except Exception:
            old_score = 0
        try:
            new_score = float(new_report_data.get("risk_score", 0) or 0)
        except Exception:
            new_score = 0

        st.subheader("Risk Change")
        st.metric("Old Risk Score", old_score)
        st.metric("New Risk Score", new_score)
        delta = new_score - old_score
        st.info(f"Delta (New - Old): {delta:+.3f}")

    st.subheader("Generate AI Summary")
    if st.button("Generate AI Summary"):
        # Build prompt-like context with whatever we have
        old_context = old_payload or {}
        new_context = new_report_data or {}

        def _safe_get(d: dict, path: list[str], default="N/A"):
            cur = d
            for k in path:
                if not isinstance(cur, dict):
                    return default
                cur = cur.get(k, default)
            return cur

        comparison_text = (
            "OLD REPORT:\n"
            f"- Risk Level: {_safe_get(old_context, ['risk_level'], 'Unknown')}\n"
            f"- Risk Score: {_safe_get(old_context, ['risk_score'], 'N/A')}\n"
            f"- Cholesterol: {_safe_get(old_context, ['cholesterol'], 'N/A')}\n"
            f"- Glucose: {_safe_get(old_context, ['glucose'], 'N/A')}\n"
            f"- BP: {_safe_get(old_context, ['bp'], _safe_get(old_context, ['blood_pressure'], 'N/A'))}\n"
            f"- Medications: {_safe_get(old_context, ['medications'], _safe_get(old_context, ['medication'], 'N/A'))}\n\n"
            "NEW REPORT:\n"
            f"- Risk Level: {_safe_get(new_context, ['risk_level'], 'Unknown')}\n"
            f"- Risk Score: {_safe_get(new_context, ['risk_score'], 'N/A')}\n"
            f"- Cholesterol: {_safe_get(new_context, ['entities', 'cholesterol'], 'N/A')}\n"
            f"- Glucose: {_safe_get(new_context, ['entities', 'glucose'], 'N/A')}\n"
            f"- BP: {_safe_get(new_context, ['entities', 'bp'], _safe_get(new_context, ['entities', 'blood_pressure'], 'N/A'))}\n"
            f"- Medications: {_safe_get(new_context, ['entities', 'medications'], 'N/A')}\n"
        )

        # Use backend /chat when possible; otherwise fallback
        payload = {
            "question": "Compare the old and new report and provide a concise clinical summary focusing on risk change, cholesterol, glucose, BP, and medications.",
            "entities": (new_context.get("entities") or {}) if isinstance(new_context, dict) else {},
            "risk_level": new_context.get("risk_level", "Unknown") if isinstance(new_context, dict) else "Unknown",
            "recommendations": new_context.get("recommendations", []) if isinstance(new_context, dict) else [],
            "medical_nlp": (new_context.get("medical_nlp") or []) if isinstance(new_context, dict) else [],
            "graph_rag": (new_context.get("graph_rag") or []) if isinstance(new_context, dict) else [],
            "clinical_summary": new_context.get("clinical_summary", "") if isinstance(new_context, dict) else "",
            "clinical_consensus": new_context.get("clinical_consensus", "") if isinstance(new_context, dict) else "",
            "alerts": new_context.get("alerts", []) if isinstance(new_context, dict) else [],
            "conversation_history": st.session_state.chat_messages[-10:],
        }

        ai_summary = None
        try:
            resp = requests.post(
                "http://127.0.0.1:8000/chat",
                json={**payload, "comparison_text": comparison_text},
                timeout=60,
            )
            if resp.ok:
                ai_summary = resp.json().get("answer")
        except Exception:
            ai_summary = None

        if ai_summary:
            st.success("AI Summary generated.")
            st.write(ai_summary)
        else:
            st.warning("AI summary unavailable from backend; showing a best-effort summary.")
            st.write(
                comparison_text
                + "\nBest-effort clinical summary: Review risk changes, assess trends in cholesterol/glucose/BP, and verify medication adherence. If risk increased, consider targeted lifestyle and medication optimization per clinician judgment."
            )

    return


def _render_drug_interaction_checker_tab():
    st.header("Drug Interaction Checker")
    st.caption("Select supported medications to generate interaction risk, severity, evidence, and recommendations (best-effort, rule-based).")

    supported_drugs = [
        "Aspirin",
        "Warfarin",
        "Clopidogrel",
        "Metformin",
        "Statins",
        "ACE Inhibitors",
        "Beta Blockers",
    ]

    selected = st.multiselect(
        "Support",
        options=supported_drugs,
        default=st.session_state.get("drug_interaction_selected", []) or [],
    )
    st.session_state.drug_interaction_selected = selected

    st.subheader("Interaction Results")

    # Rule-based interaction matrix for requested drugs
    # Note: Evidence text is intentionally generic to avoid overclaiming; backend integration can replace later.
    interaction_rules = [
        {
            "pair": {"Warfarin", "Aspirin"},
            "interaction": "Increased bleeding risk (antiplatelet + anticoagulant)",
            "severity": "High",
            "evidence": "Warfarin increases anticoagulation; aspirin impairs platelet aggregation → additive bleeding risk.",
            "recommendation": "Monitor INR closely, assess bleeding history, consider gastroprotection, and reassess need for dual therapy.",
        },
        {
            "pair": {"Warfarin", "Clopidogrel"},
            "interaction": "Marked bleeding risk (anticoagulant + P2Y12 inhibitor)",
            "severity": "High",
            "evidence": "Combination therapy increases platelet inhibition and anticoagulation effects.",
            "recommendation": "Use only with clear indication; monitor closely for GI bleeding and bruising; consider safer alternatives where appropriate.",
        },
        {
            "pair": {"Warfarin", "Statins"},
            "interaction": "Possible INR elevation (variable risk by statin)",
            "severity": "Moderate",
            "evidence": "Some statins can increase warfarin exposure and INR in susceptible patients.",
            "recommendation": "Recheck INR after starting/changing statin dose and adjust warfarin per anticoagulation plan.",
        },
        {
            "pair": {"Aspirin", "Clopidogrel"},
            "interaction": "Increased bleeding risk (dual antiplatelet therapy)",
            "severity": "Moderate",
            "evidence": "Dual antiplatelet therapy increases mucocutaneous and GI bleeding risk compared with monotherapy.",
            "recommendation": "Use shortest effective duration when dual therapy is indicated; monitor for bleeding symptoms; consider PPI if GI risk.",
        },
        {
            "pair": {"Metformin", "ACE Inhibitors"},
            "interaction": "Potential hypoglycemia risk (indirect; usually minimal)",
            "severity": "Low",
            "evidence": "ACE inhibitors may improve insulin sensitivity in some patients, rarely contributing to lower glucose.",
            "recommendation": "Monitor glucose, especially in patients with renal impairment or on other glucose-lowering agents.",
        },
        {
            "pair": {"Metformin", "Beta Blockers"},
            "interaction": "Masked hypoglycemia symptoms",
            "severity": "Moderate",
            "evidence": "Beta blockers can blunt adrenergic warning signs of hypoglycemia.",
            "recommendation": "Ensure patient education on hypoglycemia symptoms; consider glucose monitoring plan during dose changes.",
        },
    ]

    results = []
    # If <2 selected, show info
    if len(selected) < 2:
        st.info("Select at least two medications to check potential interactions.")
        return

    selected_set = set(selected)
    for rule in interaction_rules:
        if rule["pair"].issubset(selected_set):
            results.append(
                {
                    "Interaction": rule["interaction"],
                    "Severity": rule["severity"],
                    "Evidence": rule["evidence"],
                    "Recommendations": rule["recommendation"],
                }
            )

    if results:
        out_df = pd.DataFrame(results)
        st.dataframe(out_df, use_container_width=True)
    else:
        st.success("No supported interactions detected for the selected medication set.")

    with st.expander("Supported Interaction Coverage", expanded=False):
        st.write("This checker currently covers only the drug pairs required in your specification.")
        st.write("Backend integration can replace these rules with authoritative knowledge sources later.")
    
def _render_ecg_analysis_tab():
    st.header("ECG Analysis")
    st.caption("Upload an ECG export (CSV waveform samples) or a PDF containing numeric waveform samples. Then classify rhythm and show confidence.")

    uploaded_file = st.file_uploader(
        "Upload ECG (CSV or PDF)",
        type=["csv", "pdf"],
        key="ecg_uploader",
    )

    samples: list[float] = []
    parse_result: dict[str, Any] = {}
    derived_features: dict[str, Any] = {}

    headers = _api_headers()

    if uploaded_file:
        try:
            files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type or "application/octet-stream")}
            parse_response = requests.post(
                "http://127.0.0.1:8000/ecg/parse",
                files=files,
                headers=headers,
                timeout=120,
            )

            if not parse_response.ok:
                st.error(f"ECG parse failed: {parse_response.status_code}")
                try:
                    st.text(parse_response.text)
                except Exception:
                    pass
                return

            parse_result = parse_response.json() or {}
            samples = parse_result.get("samples", []) or []
            derived_features = parse_result.get("derived_features", {}) or {}

            st.success(f"ECG parsed: {len(samples)} sample(s) extracted.")

        except requests.RequestException as exc:
            st.error(f"Could not reach ECG parsing service: {exc}")
            return
        except Exception as exc:
            st.error(f"ECG parsing error: {exc}")
            return

    if samples:
        with st.expander("Waveform Visualization", expanded=True):
            x_vals = list(range(len(samples)))
            df_wave = pd.DataFrame({"t": x_vals, "signal": samples})
            fig_wave = px.line(
                df_wave,
                x="t",
                y="signal",
                title="ECG Waveform (Extracted Samples)",
            )
            st.plotly_chart(fig_wave, use_container_width=True)

        if derived_features:
            with st.expander("Derived Signal Features", expanded=False):
                st.json(derived_features)

        st.subheader("Rhythm Prediction")
        if st.button("Classify ECG", key="ecg_classify_btn", type="primary"):
            try:
                payload: dict[str, Any] = {"samples": samples}
                if parse_result.get("sampling_rate_hz") is not None:
                    payload["sampling_rate_hz"] = parse_result.get("sampling_rate_hz")

                pred_response = requests.post(
                    "http://127.0.0.1:8000/ecg/predict",
                    json=payload,
                    headers=headers,
                    timeout=120,
                )

                if not pred_response.ok:
                    st.error(f"ECG prediction failed: {pred_response.status_code}")
                    try:
                        st.text(pred_response.text)
                    except Exception:
                        pass
                    return

                pred = pred_response.json() or {}
                classification = pred.get("classification", "Unknown")
                confidence = pred.get("confidence")

                confidences = pred.get("confidences", {}) or {}
                derived_pred_features = pred.get("derived_features", {}) or {}

                left, right = st.columns(2)
                with left:
                    st.metric("Predicted Rhythm", classification)
                with right:
                    if confidence is not None:
                        st.metric("Confidence", f"{float(confidence):.3f}")
                    else:
                        st.metric("Confidence", "N/A")

                st.subheader("Confidence Distribution")
                if confidences:
                    conf_df = pd.DataFrame(
                        {
                            "Rhythm": list(confidences.keys()),
                            "Confidence": [float(v) for v in list(confidences.values())],
                        }
                    ).sort_values("Confidence", ascending=False)

                    fig_conf = px.bar(
                        conf_df,
                        x="Rhythm",
                        y="Confidence",
                        title="ECG Class Confidences",
                        color="Confidence",
                        color_continuous_scale="Blues",
                    )
                    st.plotly_chart(fig_conf, use_container_width=True)
                    st.dataframe(conf_df, use_container_width=True)
                else:
                    st.info("No confidence distribution returned.")

                if derived_pred_features:
                    with st.expander("Heuristic Derived Features (Explainability)", expanded=False):
                        st.json(derived_pred_features)

            except requests.RequestException as exc:
                st.error(f"Could not reach ECG prediction service: {exc}")
            except Exception as exc:
                st.error(f"ECG prediction error: {exc}")
    else:
        st.info("Upload an ECG CSV or PDF to visualize, classify, and view confidence.")

        # End ECG analysis tab
def _render_security_tab():
    st.header("Security Dashboard")
    st.caption("JWT authentication, role-based access control, audit logging, and system health.")

    action_cols = st.columns(3)
    with action_cols[0]:
        if st.button("Refresh Session"):
            session_payload, error = _load_security_context()
            if error:
                st.warning(error)
            elif session_payload:
                st.success("Session refreshed.")
    with action_cols[1]:
        if st.button("Refresh Security Status"):
            status_payload, error = _load_security_status()
            if error:
                st.warning(error)
            elif status_payload:
                st.success("Security status refreshed.")
    with action_cols[2]:
        if st.button("Refresh Audit Logs"):
            logs_payload, error = _load_audit_logs()
            if error:
                st.warning(error)
            elif logs_payload:
                st.success("Audit logs refreshed.")

    session_payload = st.session_state.get("user_session", {}) or {}
    if not session_payload:
        loaded_session, error = _load_security_context()
        if loaded_session:
            session_payload = loaded_session.get("session", {}) or {}
        elif error:
            st.info(error)

    status_payload = st.session_state.get("security_status_payload") or {}
    if not status_payload:
        loaded_status, error = _load_security_status()
        if loaded_status:
            status_payload = loaded_status
        elif error:
            st.info(error)

    current_user = session_payload or st.session_state.get("current_user", {}) or {}
    if current_user:
        st.subheader("Session Management")
        user_cols = st.columns(4)
        with user_cols[0]:
            st.metric("Username", current_user.get("username", "Unknown"))
        with user_cols[1]:
            st.metric("Role", current_user.get("role", "Unknown"))
        with user_cols[2]:
            st.metric("Hospital", current_user.get("hospital", "Unknown"))
        with user_cols[3]:
            st.metric("Session", session_payload.get("status", "Active"))
        st.json(current_user)

    # -------------------------
    # Admin Clinical Insights
    # (Best-effort from existing analytics/history endpoints)
    # -------------------------
    st.subheader("Admin Dashboard (Clinical Operations)")

    analytics_payload = None
    try:
        resp = requests.get("http://127.0.0.1:8000/analytics", timeout=60)
        if resp.ok:
            analytics_payload = resp.json()
    except Exception:
        analytics_payload = None

    # History reports for admin metrics (high-risk, disease distribution, readmission-rate best-effort)
    history_payload = None
    try:
        resp = requests.get("http://127.0.0.1:8000/history", timeout=60)
        if resp.ok:
            history_payload = resp.json()
    except Exception:
        history_payload = None

    reports = (history_payload or {}).get("reports", []) or []
    reports_df = pd.DataFrame(reports) if reports else pd.DataFrame()

    # Safe extraction helpers
    def _avg(df: pd.DataFrame, col: str) -> float | None:
        if df is None or df.empty or col not in df.columns:
            return None
        try:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            if vals.empty:
                return None
            return float(vals.mean())
        except Exception:
            return None

    def _safe_count(df: pd.DataFrame, cond) -> int:
        if df is None or df.empty:
            return 0
        try:
            return int(df[cond].shape[0])
        except Exception:
            return 0

    # Metrics: High Risk Patients
    high_risk_patients = 0
    disease_distribution = []
    monthly_reports = []
    readmission_rate = None

    if not reports_df.empty:
        # High risk approximation: use risk_level field in report rows.
        if "risk_level" in reports_df.columns:
            risk_series = reports_df["risk_level"].astype(str).str.lower()
            high_risk_rows = reports_df[risk_series.eq("high")]
            high_risk_patients = int(len(high_risk_rows))

        # Disease distribution approximation
        if "disease" in reports_df.columns:
            disease_col = reports_df["disease"].astype(str).str.strip()
            vc = disease_col.value_counts().head(8)
            disease_distribution = [{"Disease": str(k), "Count": int(v)} for k, v in vc.items()]

        # Monthly reports approximation
        if "report_date" in reports_df.columns:
            d = pd.to_datetime(reports_df["report_date"], errors="coerce")
            tmp = reports_df.copy()
            tmp["month"] = d.dt.strftime("%Y-%m")
            tmp = tmp[tmp["month"].notna()]
            vc = tmp["month"].value_counts().sort_index().tail(12)
            monthly_reports = [{"Month": str(k), "Count": int(v)} for k, v in vc.items()]

        # Readmission rate approximation (best-effort): same patient_id appearing multiple times
        if "patient_id" in reports_df.columns and "report_date" in reports_df.columns:
            tmp = reports_df.copy()
            tmp["report_date"] = pd.to_datetime(tmp["report_date"], errors="coerce")
            tmp = tmp[tmp["report_date"].notna()]
            if not tmp.empty:
                counts_by_patient = tmp.groupby("patient_id").size()
                # "Readmission" ≈ patient with 2+ reports
                readmitted = int((counts_by_patient >= 2).sum())
                total_patients = int(counts_by_patient.shape[0])
                readmission_rate = (readmitted / total_patients) if total_patients else None

    avg_chol = _avg(reports_df, "cholesterol") if not reports_df.empty else None
    avg_bp = _avg(reports_df, "bp") if ("bp" in reports_df.columns) else _avg(reports_df, "blood_pressure") if not reports_df.empty and ("blood_pressure" in reports_df.columns) else None

    # Doctor performance (best-effort): available in logs if present
    doctor_performance = []
    try:
        loaded_logs, _ = _load_audit_logs(limit=200)
        logs = (loaded_logs or {}).get("logs", []) or []
        logs_df = pd.DataFrame(logs) if logs else pd.DataFrame()
        if not logs_df.empty and "doctor_output" in logs_df.columns and "username" in logs_df.columns:
            # count actions per doctor user with non-empty output
            tmp = logs_df.copy()
            tmp["doctor_output_present"] = tmp["doctor_output"].astype(str).fillna("").str.strip().ne("")
            doc_counts = tmp.groupby("username")["doctor_output_present"].sum().sort_values(ascending=False).head(6)
            doctor_performance = [{"Doctor": str(k), "Actions": int(v)} for k, v in doc_counts.items()]
    except Exception:
        doctor_performance = []

    admin_kpi_cols = st.columns(6)
    with admin_kpi_cols[0]:
        st.metric("High Risk Patients", high_risk_patients)
    with admin_kpi_cols[1]:
        st.metric("Average Cholesterol", f"{avg_chol:.1f}" if avg_chol is not None else "N/A")
    with admin_kpi_cols[2]:
        st.metric("Average BP", f"{avg_bp:.1f}" if avg_bp is not None else "N/A")
    with admin_kpi_cols[3]:
        st.metric(
            "Readmission Rate",
            f"{(readmission_rate * 100):.1f}%" if readmission_rate is not None else "N/A",
        )
    with admin_kpi_cols[4]:
        st.metric("Disease Distribution", len(disease_distribution) if disease_distribution else 0)
    with admin_kpi_cols[5]:
        st.metric("Monthly Reports", len(monthly_reports) if monthly_reports else 0)

    # Charts section (Admin)
    st.subheader("Operational Charts")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Disease Distribution (Top)")
        if disease_distribution:
            ddf = pd.DataFrame(disease_distribution)
            fig = px.bar(ddf, x="Disease", y="Count", title="Disease Distribution")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(ddf, use_container_width=True)
        else:
            st.info("No disease distribution found in history payload.")

    with c2:
        st.markdown("### Monthly Reports (Last 12)")
        if monthly_reports:
            mdf = pd.DataFrame(monthly_reports)
            fig = px.line(mdf, x="Month", y="Count", markers=True, title="Monthly Reports")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(mdf, use_container_width=True)
        else:
            st.info("No monthly report series found. Upload more reports with report_date populated.")

    # Doctor performance table
    st.markdown("### Doctor Performance (Best-effort)")
    if doctor_performance:
        pdf = pd.DataFrame(doctor_performance)
        st.dataframe(pdf, use_container_width=True)
    else:
        st.info("Doctor performance is not available from audit logs in this environment.")

    # -------------------------
    # Existing Security Dashboard (kept intact)
    # -------------------------
    st.subheader("System Health")
    health_cols = st.columns(6)
    with health_cols[0]:
        st.metric("Users Online", status_payload.get("users_online", 0))
    with health_cols[1]:
        st.metric("Reports Today", status_payload.get("reports_today", 0))
    with health_cols[2]:
        st.metric("Failed Logins", status_payload.get("failed_logins", 0))
    with health_cols[3]:
        st.metric("JWT Status", status_payload.get("jwt_status", "Unknown"))
    with health_cols[4]:
        st.metric("API Status", status_payload.get("api_status", "Unknown"))
    with health_cols[5]:
        st.metric("Database", status_payload.get("database_status", "Unknown"))

    permissions = status_payload.get("permissions", []) or []
    if permissions:
        st.subheader("Role-Based Access Control")
        permissions_df = pd.DataFrame(permissions)
        for column in ["upload", "analytics", "admin", "audit", "trial_match"]:
            if column in permissions_df.columns:
                permissions_df[column] = permissions_df[column].apply(_mark)
        st.dataframe(permissions_df, use_container_width=True)

    role_distribution = status_payload.get("role_distribution", []) or []
    if role_distribution:
        st.subheader("Login Activity by Role")
        role_df = pd.DataFrame(role_distribution)
        if not role_df.empty and "count" in role_df.columns:
            fig = px.bar(
                role_df,
                x="role",
                y="count",
                color="role",
                title="Successful Logins by Role",
            )
            st.plotly_chart(fig, use_container_width=True)

    audit_payload = st.session_state.get("audit_logs_payload") or {}
    if not audit_payload:
        loaded_logs, error = _load_audit_logs()
        if loaded_logs:
            audit_payload = loaded_logs
        elif error:
            st.info(error)

    recent_logs = audit_payload.get("logs", []) or []
    if recent_logs:
        st.subheader("Audit History")
        audit_df = pd.DataFrame(recent_logs)
        display_columns = [
            column
            for column in [
                "created_at",
                "username",
                "action",
                "patient_id",
                "file_name",
                "role",
                "hospital",
                "status",
                "ip_address",
                "details",
            ]
            if column in audit_df.columns
        ]
        if display_columns:
            st.dataframe(audit_df[display_columns], use_container_width=True)
        else:
            st.dataframe(audit_df, use_container_width=True)
    else:
        st.info("No audit events are available yet.")

    st.subheader("Compliance Checklist")
    for item in [
        "HIPAA Ready",
        "FHIR Compatible",
        "Audit Logs",
        "Role-Based Access",
        "Secure Authentication",
        "Encrypted Storage",
        "HTTPS Deployment",
    ]:
        st.info(item)


def main():
    st.set_page_config(
        page_title="MediIntel-AI Clinical Command Center",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Theme init (default: auto -> dark on most apps; allow explicit toggle via session state)
    _init_session_state()
    if "ui_theme" not in st.session_state:
        st.session_state.ui_theme = "dark"  # default enterprise-like mode

    _inject_ui_theme()

    # Apply dark/light switch via root class to keep CSS scalable
    st.markdown(
        f"""
        <script>
        // Streamlit rerun-safe: inject class immediately; CSS uses .mi-theme-dark overrides.
        const existing = document.documentElement.classList.contains('mi-theme-dark');
        const wantDark = {str(st.session_state.ui_theme == 'dark').lower()};
        if (wantDark && !existing) document.documentElement.classList.add('mi-theme-dark');
        if (!wantDark && existing) document.documentElement.classList.remove('mi-theme-dark');
        </script>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.logged_in:
        _render_login_screen()
        st.stop()

    current_user = st.session_state.get("current_user", {}) or {}
    report_data = st.session_state.get("report_data") or {}
    trial_matches = st.session_state.get("clinical_trials") or []

    with st.sidebar:
        st.markdown(
            f"""
            <div class="mi-sidebar-card">
                <div class="mi-kicker" style="color: #cbd5e1; margin-bottom: 0.35rem;">MediIntel-AI</div>
                <h3>{_html_text(current_user.get("username", "Unknown"))}</h3>
                <p>{_html_text(current_user.get("role", "Clinical user"))} at {_html_text(current_user.get("hospital", "Unknown"))}</p>
                <div class="mi-sidebar-status">
                    <span class="mi-sidebar-pill">Doctor</span>
                    <span class="mi-sidebar-pill">Nurse</span>
                    <span class="mi-sidebar-pill">Patient</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.metric("Risk Level", report_data.get("risk_level") or "Waiting")
        st.metric("Patient ID", report_data.get("patient_id") or "No report loaded")
        st.metric("Trial Matches", len(trial_matches))
        st.metric(
            "Publication Pack",
            "Ready" if st.session_state.get("publication_pack_payload") else "Idle",
        )
        st.caption("Role-based access, audit logging, and secure clinical workflows.")

    _render_role_overview(current_user)

    if st.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.access_token = ""
        st.session_state.current_user = {}
        st.session_state.user_session = {}
        st.session_state.report_data = None
        st.session_state.entities = {}
        st.session_state.medical_nlp = []
        st.session_state.graph_rag = []
        st.session_state.clinical_trials = []
        st.session_state.treatment_pathway = []
        st.session_state.trial_context = {}
        st.session_state.performance_metrics = {}
        st.session_state.last_patient_age = 45
        st.session_state.gemini_clinical_summary = ""
        st.session_state.clinical_simulation_result = None
        st.session_state.clinical_simulation_source = ""
        st.session_state.research_report_payload = None
        st.session_state.clinical_trial_match_payload = None
        st.session_state.publication_pack_payload = None
        st.session_state.security_status_payload = None
        st.session_state.audit_logs_payload = None
        st.session_state.login_username = ""
        st.session_state.login_password = ""
        st.session_state.chat_messages = [
            {
                "role": "assistant",
                "content": (
                    "I can explain your report, answer general medical questions, and "
                    "use uploaded report context when available."
                ),
            }
        ]
        st.rerun()

    st.write("")
    st.divider()

    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9, tab10, tab11, tab12, tab13 = st.tabs(
        [
            "Chat",
            "Upload Report",
            "Heart Disease Assessment",
            "Clinical Simulator",
            "Patient Monitoring",
            "Federated AI",
            "Experimental Evaluation",
            "Publication Pack",
            "Clinical Trials",
            "Security",
            "ECG Analysis",
            "Compare Reports",
            "Drug Interaction Checker",
        ]
    )

    with tab1:
        _render_chat_tab()

    with tab2:
        _render_upload_tab()

    with tab3:
        _render_heart_disease_tab()

    with tab4:
        _render_clinical_simulator_tab()

    with tab5:
        _render_patient_monitoring_tab()

    with tab6:
        _render_federated_ai_tab()

    with tab7:
        _render_research_evaluation_tab()

    with tab8:
        _render_publication_pack_tab()

    with tab9:
        _render_clinical_trials_tab()

    with tab10:
        _render_security_tab()

    with tab11:
        _render_ecg_analysis_tab()

    with tab12:
        _render_compare_reports_tab()

    with tab13:
        _render_drug_interaction_checker_tab()

if __name__ == "__main__":
    main()
