from io import BytesIO

from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def generate_pdf_report(
        filename,
        risk_score,
        risk_level,
        recommendations):

    pdf_buffer = BytesIO()
    doc = SimpleDocTemplate(pdf_buffer)
    styles = getSampleStyleSheet()
    content = []

    content.append(
        Paragraph(
            "MediIntel-AI Clinical Report",
            styles["Title"]
        )
    )

    content.append(Spacer(1, 12))

    content.append(
        Paragraph(
            f"Source File: {filename}",
            styles["BodyText"]
        )
    )

    content.append(
        Paragraph(
            f"Risk Score: {risk_score}",
            styles["BodyText"]
        )
    )

    content.append(
        Paragraph(
            f"Risk Level: {risk_level}",
            styles["BodyText"]
        )
    )

    content.append(Spacer(1, 12))

    content.append(
        Paragraph(
            "Recommendations",
            styles["Heading2"]
        )
    )

    if recommendations:
        for rec in recommendations:
            content.append(
                Paragraph(
                    f"- {rec}",
                    styles["BodyText"]
                )
            )
    else:
        content.append(
            Paragraph(
                "No recommendations available.",
                styles["BodyText"]
            )
        )

    doc.build(content)
    pdf_buffer.seek(0)

    return pdf_buffer.getvalue()
