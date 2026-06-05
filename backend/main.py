from fastapi import FastAPI, UploadFile, File
import fitz

app = FastAPI()

@app.post("/upload-report")
async def upload_report(file: UploadFile = File(...)):

    contents = await file.read()

    pdf = fitz.open(stream=contents, filetype="pdf")

    extracted_text = ""

    for page in pdf:
        extracted_text += page.get_text()

    return {
        "filename": file.filename,
        "text": extracted_text[:1000]
    }