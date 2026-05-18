import csv
import logging
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(levelname)s - %(message)s",
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
captions_file_value = os.getenv("CAPTIONS_FILE", "data/captions.txt")
CAPTIONS_FILE = Path(captions_file_value)
if not CAPTIONS_FILE.is_absolute():
    CAPTIONS_FILE = PROJECT_ROOT / CAPTIONS_FILE
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

app = FastAPI(title="FAISS Caption Similarity API")
logger = logging.getLogger("fastapi")
_search_state = None


def load_captions(captions_file):
    captions = []
    with Path(captions_file).open("r", encoding="utf-8") as file:
        reader = csv.reader(file)
        next(reader, None)

        for row in reader:
            if len(row) >= 2:
                captions.append(row[1])

    return list(dict.fromkeys(captions))


def build_faiss_index(caption_embeddings):
    import faiss

    index = faiss.IndexFlatIP(caption_embeddings.shape[1])
    index.add(caption_embeddings)
    return index


def get_search_state():
    global _search_state

    if _search_state is None:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model %s", EMBEDDING_MODEL)
        model = SentenceTransformer(EMBEDDING_MODEL)

        logger.info("Loading captions from %s", CAPTIONS_FILE)
        captions = load_captions(CAPTIONS_FILE)

        caption_embeddings = model.encode(captions, normalize_embeddings=True)
        caption_embeddings = np.array(caption_embeddings).astype("float32")
        index = build_faiss_index(caption_embeddings)
        _search_state = model, captions, index

    return _search_state


def format_search_results(captions, scores, indices):
    return [
        {"caption": captions[idx], "score": float(scores[0][i])}
        for i, idx in enumerate(indices[0])
    ]


class QueryRequest(BaseModel):
    query: str
    top_k: int = 3


@app.post("/search")
def search_similar_captions(request: QueryRequest):
    model, captions, index = get_search_state()
    query_embedding = model.encode([request.query], normalize_embeddings=True).astype("float32")
    scores, indices = index.search(query_embedding, request.top_k)

    results = format_search_results(captions, scores, indices)
    logger.info("Similar captions for context: %s", results)
    return {"query": request.query, "results": results}


@app.get("/")
def home():
    return {"message": "Welcome to the FAISS Caption Similarity API"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("SIMILARITY_SERVICE_HOST", "0.0.0.0"),
        port=int(os.getenv("SIMILARITY_SERVICE_PORT", "8802")),
    )
