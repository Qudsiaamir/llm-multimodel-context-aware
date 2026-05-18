import logging
import os
import tempfile

import fitz
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile
from summarizer import Summarizer

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(levelname)s - %(message)s",
)

app = FastAPI(title="PDF Text Extraction Service")
logger = logging.getLogger("fastapi")


def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF file."""
    doc = fitz.open(pdf_path)
    try:
        text = ""
        for page in doc:
            text += page.get_text("text") + "\n"
        return text.strip()
    finally:
        doc.close()


def summarize_text(text):
    """Summarize text using BERT Extractive Summarizer."""
    model = Summarizer()
    return model(text)


@app.post("/process-pdf/")
async def process_pdf(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename or "")[1] or ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(file.file.read())
        file_location = temp_file.name

    try:
        text = extract_text_from_pdf(file_location)
        word_count = len(text.split())
    finally:
        os.remove(file_location)

    if word_count <= 1000:
        logger.info("Extracted PDF text with %s words", word_count)
        return {"message": "Text extracted", "word_count": word_count, "content": text}

    logger.info("Word count is %s, summarizing", word_count)
    summary = summarize_text(text)
    word_count_summary = len(summary.split())
    return {"message": "Text summarized", "word_count": word_count_summary, "summary": summary}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("PDF_SERVICE_HOST", "0.0.0.0"),
        port=int(os.getenv("PDF_SERVICE_PORT", "8800")),
    )
