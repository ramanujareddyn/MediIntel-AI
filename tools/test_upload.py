from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
import requests
import io

summary = """Patient risk level: Moderate. Cholesterol: 245. Glucose: 135. Recommendations: Metformin improves insulin sensitivity and glucose control., High cholesterol increases the risk of cardiovascular disease., Cholesterol levels should be monitored regularly., Glucose control is critical for diabetic patients. (Gemini model unavailable — fallback summary.)"""

# create PDF in memory
buffer = io.BytesIO()
c = canvas.Canvas(buffer, pagesize=letter)
textobject = c.beginText(40, 700)
for line in summary.split('. '):
    textobject.textLine(line.strip())
c.drawText(textobject)
c.showPage()
c.save()
buffer.seek(0)

files = {'file': ('test_summary.pdf', buffer, 'application/pdf')}
try:
    resp = requests.post('http://127.0.0.1:8000/upload-report', files=files, timeout=60)
    print('status', resp.status_code)
    try:
        print(resp.json())
    except Exception as e:
        print('resp_text', resp.text)
except Exception as e:
    print('error', e)
