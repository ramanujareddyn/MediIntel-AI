import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from backend.report_generator import generate_pdf_report

st.set_page_config(
    page_title="MediIntel-AI",
    layout="wide"
)

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.title("🔐 MediIntel-AI Login")

    username = st.text_input("Username")

    password = st.text_input(
        "Password",
        type="password"
    )

    if st.button("Login"):
        if (
            username == "admin"
            and password == "admin123"
        ):
            st.session_state.logged_in = True
            st.rerun()
        else:
            st.error(
                "Invalid Credentials"
            )

    st.stop()

st.title("🏥 MediIntel-AI")
st.subheader(
    "AI-Powered Clinical Decision Support System"
)

if st.button("Logout"):
    st.session_state.logged_in = False
    st.rerun()

if "report_data" not in st.session_state:
    st.session_state.report_data = None

tab1, tab2, tab3 = st.tabs(["Chat", "Upload Report", "Heart Disease Assessment"])

with tab1:
    question = st.text_input(
        "Ask about your report"
    )
    if question:
        if st.session_state.report_data is None:
            st.warning(
                "Upload a medical report first before asking about it."
            )
        else:
            chat_response = requests.post(
                "http://127.0.0.1:8000/chat",
                json={
                    "question": question,
                    "entities": st.session_state.report_data["entities"]
                }
            )

            if chat_response.status_code == 200:
                answer = chat_response.json()
                st.info(
                    answer["answer"]
                )

with tab2:
    uploaded_file = st.file_uploader(
        "Upload Medical Report",
        type=["pdf"]
    )

    if uploaded_file:
        files = {
            "file": (
                uploaded_file.name,
                uploaded_file,
                "application/pdf"
            )
        }

        response = requests.post(
            "http://127.0.0.1:8000/upload-report",
            files=files
        )

        if response.status_code == 200:
            data = response.json()
            st.session_state.report_data = data

            risk_score = data["risk_score"]
            risk_level = data["risk_level"]
            recommendations = data["recommendations"]

            generate_pdf_report(
                uploaded_file.name,
                risk_score,
                risk_level,
                recommendations
            )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Risk Score",
                    risk_score
                )

            with col2:
                st.metric(
                    "Risk Level",
                    risk_level
                )

            st.subheader("Risk Dashboard")

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_score,
                title={
                    "text": "Heart Disease Risk Score"
                },
                gauge={
                    "axis": {
                        "range": [0, 2]
                    }
                }
            ))

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            if risk_level == "High":
                st.error(
                    f"Risk Level: {risk_level}"
                )
            elif risk_level == "Moderate":
                st.warning(
                    f"Risk Level: {risk_level}"
                )
            else:
                st.success(
                    f"Risk Level: {risk_level}"
                )

            st.subheader(
                "Clinical Alerts"
            )

            if "alerts" in data:
                for alert in data["alerts"]:
                    severity = alert["severity"]
                    message = alert["message"]

                    if severity == "CRITICAL":
                        st.error("🚨 " + message)
                    elif severity == "HIGH":
                        st.warning("⚠ " + message)
                    else:
                        st.info("ℹ " + message)

            st.subheader(
                "Clinical Decision Summary"
            )

            summary = f"""
Patient Risk Level: {risk_level}

Alerts Generated: {len(data.get('alerts', []))}

Recommendations: {len(recommendations)}
"""

            st.info(summary)

            st.subheader(
                "Extracted Entities"
            )

            st.json(
                data["entities"]
            )

            st.subheader(
                "Medical NLP Output"
            )

            nlp_entities = {
                "diseases": data["entities"].get("diseases", []),
                "symptoms": data["entities"].get("symptoms", []),
                "medications": data["entities"].get("medications", [])
            }

            st.json(nlp_entities)

            st.subheader(
                "Recommendations"
            )

            for rec in recommendations:
                st.success(rec)

            st.subheader(
                "Clinical Interpretation"
            )

            if "clinical_explanation" in data:
                for item in data["clinical_explanation"]:
                    st.warning(item)

            st.subheader(
                "Doctor Notes"
            )

            doctor_notes = st.text_area(
                "Add Clinical Notes"
            )

            cholesterol = float(
                data["entities"].get(
                    "cholesterol",
                    0
                )
            )

            glucose = float(
                data["entities"].get(
                    "glucose",
                    0
                )
            )

            dashboard = pd.DataFrame({
                "Metric": [
                    "Cholesterol",
                    "Glucose"
                ],
                "Value": [
                    cholesterol,
                    glucose
                ]
            })

            fig2 = go.Figure()

            fig2.add_bar(
                x=dashboard["Metric"],
                y=dashboard["Value"]
            )

            fig2.update_layout(
                title="Clinical Metrics"
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

            st.subheader(
                "AI Feature Importance"
            )

            st.json(
                data["explanation"]
            )

            if os.path.exists(
                    "clinical_report.pdf"
                ):
                with open(
                    "clinical_report.pdf",
                    "rb"
                ) as file:
                    st.download_button(
                        label="📄 Download Clinical Report",
                        data=file,
                        file_name="clinical_report.pdf",
                        mime="application/pdf"
                    )

        else:
            st.error(
                f"Backend API Error: {response.status_code}"
            )
            try:
                st.text(response.text)
            except Exception:
                pass

    st.subheader("Patient Report History")
    history = requests.get(
        "http://127.0.0.1:8000/history"
    )
    if history.status_code == 200:
        reports = history.json()["reports"]
        history_df = pd.DataFrame(reports)
        st.dataframe(
            history_df,
            use_container_width=True
        )

with tab3:
    st.header("Heart Disease Assessment")

    age = st.number_input(
        "Age",
        18,
        100,
        45
    )

    sex = st.selectbox(
        "Sex",
        [0, 1]
    )

    cp = st.selectbox(
        "Chest Pain Type",
        [0, 1, 2, 3]
    )

    trestbps = st.number_input(
        "Resting Blood Pressure",
        80,
        250,
        120
    )

    chol = st.number_input(
        "Cholesterol",
        100,
        600,
        200
    )

    fbs = st.selectbox(
        "Fasting Blood Sugar",
        [0, 1]
    )

    restecg = st.selectbox(
        "Rest ECG",
        [0, 1, 2]
    )

    thalach = st.number_input(
        "Maximum Heart Rate",
        50,
        250,
        150
    )

    exang = st.selectbox(
        "Exercise Angina",
        [0, 1]
    )

    oldpeak = st.number_input(
        "Oldpeak",
        0.0,
        10.0,
        1.0
    )

    slope = st.selectbox(
        "Slope",
        [0, 1, 2]
    )

    ca = st.selectbox(
        "CA",
        [0, 1, 2, 3, 4]
    )

    thal = st.selectbox(
        "Thal",
        [0, 1, 2, 3]
    )

    if st.button(
        "Predict Heart Disease"
    ):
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
            "thal": thal
        }

        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=payload
        )

        if response.status_code == 200:
            result = response.json()

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Prediction",
                    "Heart Disease" if result["prediction"] == 1 else "No Heart Disease"
                )

            with col2:
                st.metric(
                    "Risk Level",
                    result["risk"]
                )

            if result["prediction"] == 1:
                st.warning(f"⚠️ High Risk: {result['risk']}")
            else:
                st.success(f"✅ Low Risk: {result['risk']}")

        else:
            st.error(
                f"Prediction Error: {response.status_code}"
            )


    # Admin Analytics Dashboard
    st.header(
        "📊 Admin Analytics Dashboard"
    )

    dashboard = requests.get(
        "http://127.0.0.1:8000/dashboard"
    )

    if dashboard.status_code == 200:

        stats = dashboard.json()

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric(
                "Total Reports",
                stats["total_reports"]
            )

        with c2:
            st.metric(
                "High Risk",
                stats["high_risk"]
            )

        with c3:
            st.metric(
                "Moderate Risk",
                stats["moderate_risk"]
            )

        with c4:
            st.metric(
                "Low Risk",
                stats["low_risk"]
            )

        chart_data = {
            "Risk Level": [
                "High",
                "Moderate",
                "Low"
            ],
            "Count": [
                stats["high_risk"],
                stats["moderate_risk"],
                stats["low_risk"]
            ]
        }

        df = pd.DataFrame(
            chart_data
        )

        fig = px.pie(
            df,
            names="Risk Level",
            values="Count",
            title="Patient Risk Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        fig2 = px.bar(
            df,
            x="Risk Level",
            y="Count",
            title="Risk Category Counts"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )
    else:
        st.error(f"Could not load dashboard: {dashboard.status_code}")