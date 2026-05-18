import logging
import os
import tempfile

from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(levelname)s - %(message)s",
)

app = FastAPI(title="PDF Text Extraction Service")
logger = logging.getLogger("fastapi")


def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF file."""
    import fitz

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
    from summarizer import Summarizer

    model = Summarizer()
    return model(text)


def build_pdf_response(text, summarizer=summarize_text, summary_threshold=1000):
    word_count = len(text.split())

    if word_count <= summary_threshold:
        logger.info("Extracted PDF text with %s words", word_count)
        return {"message": "Text extracted", "word_count": word_count, "content": text}

    logger.info("Word count is %s, summarizing", word_count)
    summary = summarizer(text)
    return {
        "message": "Text summarized",
        "word_count": len(summary.split()),
        "summary": summary,
    }


@app.post("/process-pdf/")
async def process_pdf(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename or "")[1] or ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(file.file.read())
        file_location = temp_file.name

    try:
        text = extract_text_from_pdf(file_location)
    finally:
        os.remove(file_location)

    return build_pdf_response(text)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("PDF_SERVICE_HOST", "0.0.0.0"),
        port=int(os.getenv("PDF_SERVICE_PORT", "8800")),
    )
