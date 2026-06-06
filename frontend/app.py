import streamlit as st
import requests

st.set_page_config(
    page_title="MediIntel-AI",
    layout="wide"
)

st.title("🏥 MediIntel-AI")
st.subheader(
    "AI-Powered Clinical Decision Support System"
)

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

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Risk Score",
                data["risk_score"]
            )

        with col2:
            st.metric(
                "Risk Level",
                data["risk_level"]
            )

        st.subheader("Extracted Entities")

        st.json(
            data["entities"]
        )

        st.subheader(
            "Recommendations"
        )

        for rec in data["recommendations"]:
            st.success(rec)

    else:
        st.error(
            "Backend API Error"
        )