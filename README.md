# LLM Multi-Modal Context-Aware Assistant

A Python multi-modal AI assistant that combines image captioning, PDF text extraction, caption similarity search, and a Mistral LLM to answer questions with richer context.

## What It Does

The app lets a user upload images and PDFs, ask a question, and receive a response that uses all available context. It runs as a Gradio web UI backed by small FastAPI services for image captioning, PDF extraction, and FAISS-powered caption similarity search.

## Features

- Upload images and generate captions with a BLIP image captioning model.
- Upload PDFs and extract or summarize their text.
- Search similar image captions using SentenceTransformers and FAISS.
- Combine image, document, and user text context in a Mistral-powered chat response.
- Save uploaded files and conversation logs locally for inspection.
- Keep services separate so each model component can be run and debugged independently.

## Tech Stack

- Python
- Gradio
- FastAPI and Uvicorn
- Mistral AI
- LangChain Mistral integration
- Hugging Face Transformers
- PyTorch
- SentenceTransformers
- FAISS
- PyMuPDF
- BERT Extractive Summarizer

## Folder Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── .env.example
├── src/
│   └── multimodal_context/
│       ├── ui.py
│       ├── caption_service.py
│       ├── pdf_service.py
│       └── similarity_service.py
├── data/
│   ├── captions.txt
│   └── training_images/
├── examples/
│   ├── sample-image.jpg
│   └── sample-receipt.pdf
├── notebooks/
│   └── image_training.ipynb
├── docs/
│   ├── architecture.md
│   └── reports/
├── scripts/
│   └── run_services.sh
├── logs/
├── uploads/
└── caption_model/
```

`logs/`, `uploads/`, and `caption_model/` are runtime folders and are ignored by Git.

## Installation

Python 3.10 or 3.11 is recommended. Some ML dependencies may be slower or harder to install on newer Python versions.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Create your local environment file:

```bash
cp .env.example .env
```

Then edit `.env` and set:

```bash
MISTRAL_API_KEY=your-mistral-api-key
```

## Run Locally

Start all services with one command:

```bash
./scripts/run_services.sh
```

Open the Gradio UI at:

```text
http://127.0.0.1:7860
```

You can also run services one at a time:

```bash
PYTHONPATH=src python -m multimodal_context.pdf_service
PYTHONPATH=src python -m multimodal_context.caption_service
PYTHONPATH=src python -m multimodal_context.similarity_service
PYTHONPATH=src python -m multimodal_context.ui
```

## Environment Variables

The defaults are listed in `.env.example`.

| Variable | Purpose |
| --- | --- |
| `MISTRAL_API_KEY` | Required API key for Mistral responses |
| `MISTRAL_MODEL` | Chat model, defaults to `mistral-large-latest` |
| `CAPTION_MODEL_DIR` | Local model directory or Hugging Face model id |
| `CAPTIONS_FILE` | Caption CSV used by the similarity service |
| `EMBEDDING_MODEL` | SentenceTransformer model for similarity search |
| `LOG_DIR` | Conversation log output folder |
| `UPLOAD_DIR` | Uploaded file output folder |

If `./caption_model/` exists, the caption service uses it by default. Otherwise it falls back to `Salesforce/blip-image-captioning-base`. You can override this with `CAPTION_MODEL_DIR`.

## Example Usage

1. Start the services.
2. Open the UI.
3. Upload `examples/sample-image.jpg` or `examples/sample-receipt.pdf`.
4. Ask a question such as:

```text
What is shown in the uploaded file?
```

The UI will call the relevant service, build context, and return an LLM-generated answer.

## Training Notebook

The notebook in `notebooks/image_training.ipynb` contains the original image-captioning training workflow. It can save a fine-tuned model into `caption_model/`, which is intentionally ignored by Git.

## Testing and Code Quality

Run the unit tests:

```bash
python -m pytest
```

Run lightweight syntax and repository checks:

```bash
python -m compileall src
bash -n scripts/run_services.sh
git diff --check
```

For a runtime smoke test, install dependencies, set `MISTRAL_API_KEY`, start the services, and upload one example file through the UI.

## Troubleshooting

- **Missing Mistral key:** copy `.env.example` to `.env` and set `MISTRAL_API_KEY`.
- **Port already in use:** change the relevant port in `.env`.
- **Caption model downloads slowly:** set `CAPTION_MODEL_DIR=caption_model` after generating a local model with the notebook.
- **FAISS install issues:** make sure you are using a compatible Python version and install `faiss-cpu`.
- **Large model memory usage:** start services one at a time to identify which model is using the most memory.

## Roadmap

- Add a small automated test suite.
- Add Docker support for repeatable local startup.
- Cache FAISS embeddings instead of rebuilding them at service startup.
- Add richer file type support such as TXT and DOCX.
- Improve error handling in the UI for unavailable services.

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
