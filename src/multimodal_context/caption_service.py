import io
import logging
import os
from pathlib import Path

import torch
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile
from PIL import Image
from transformers import AutoProcessor, BlipForConditionalGeneration

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("fastapi")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_MODEL_DIR = PROJECT_ROOT / "caption_model"
DEFAULT_MODEL = (
    str(LOCAL_MODEL_DIR)
    if LOCAL_MODEL_DIR.exists()
    else "Salesforce/blip-image-captioning-base"
)
MODEL_NAME_OR_PATH = os.getenv("CAPTION_MODEL_DIR", DEFAULT_MODEL)

app = FastAPI(title="Image Caption Service")
_caption_model = None


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_caption_model():
    global _caption_model

    if _caption_model is None:
        device = get_device()
        logger.info("Loading caption model from %s on %s", MODEL_NAME_OR_PATH, device)
        processor = AutoProcessor.from_pretrained(MODEL_NAME_OR_PATH)
        model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME_OR_PATH).to(device)
        _caption_model = processor, model, device

    return _caption_model


@app.post("/generate-caption/")
async def generate_caption(file: UploadFile = File(...)):
    try:
        processor, model, device = load_caption_model()
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)
        generated_ids = model.generate(pixel_values=inputs.pixel_values, max_length=50)
        caption = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        logger.info("Generated image caption: %s", caption)
        return {"caption": caption}

    except Exception as e:
        logger.exception("Caption generation failed")
        return {"error": str(e)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("CAPTION_SERVICE_HOST", "0.0.0.0"),
        port=int(os.getenv("CAPTION_SERVICE_PORT", "8801")),
    )
