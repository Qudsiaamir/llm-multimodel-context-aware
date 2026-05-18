import datetime
import json
import logging
import os
import shutil
import uuid
from pathlib import Path

import requests
from dotenv import load_dotenv


load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def env_path(name, default):
    value = os.getenv(name)
    path = Path(value) if value else Path(default)
    return path if path.is_absolute() else PROJECT_ROOT / path


LOG_DIR = env_path("LOG_DIR", "logs")
UPLOAD_DIR = env_path("UPLOAD_DIR", "uploads")

CAPTION_SERVICE_URL = os.getenv(
    "CAPTION_SERVICE_URL", "http://127.0.0.1:8801/generate-caption/"
)
PDF_SERVICE_URL = os.getenv("PDF_SERVICE_URL", "http://127.0.0.1:8800/process-pdf/")
SIMILARITY_SERVICE_URL = os.getenv(
    "SIMILARITY_SERVICE_URL", "http://127.0.0.1:8802/search"
)
DEFAULT_LLM_MODEL = os.getenv("MISTRAL_MODEL", "mistral-large-latest")

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("gradio")

LOG_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

conversation_memory = None
last_files_signature = None


def generate_log_filename():
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return LOG_DIR / f"conversation_{timestamp}.json"


current_log_file = generate_log_filename()


def get_mistral_api_key():
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key or api_key == "your-mistral-api-key":
        raise RuntimeError(
            "MISTRAL_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return api_key


def get_mistral_client():
    from mistralai import Mistral

    return Mistral(api_key=get_mistral_api_key())


def resolve_uploaded_path(file):
    if isinstance(file, dict):
        return Path(file["name"])
    if isinstance(file, (str, os.PathLike)):
        return Path(file)
    if hasattr(file, "name"):
        return Path(file.name)
    return Path(file)


def files_signature(files):
    return tuple(str(resolve_uploaded_path(file)) for file in files or [])


def save_uploaded_file(file):
    file_path = resolve_uploaded_path(file)
    save_path = UPLOAD_DIR / f"{uuid.uuid1()}-{file_path.name}"
    shutil.copy(file_path, save_path)
    logger.info("Saved uploaded file to %s", save_path)
    return save_path


def save_history(history):
    with current_log_file.open("w", encoding="utf-8") as file:
        json.dump(history, file, ensure_ascii=False, indent=4)
    logger.info("Saved chat history to %s", current_log_file)


class ConversationMemory:
    def __init__(self):
        self.history = []

    def add_interaction(self, user_query, answer):
        self.history.append({"role": "user", "content": user_query})
        self.history.append({"role": "assistant", "content": answer})

    def get_history(self):
        return self.history


def build_prompt(memory, image_caption, similar_caption, pdf_text, user_question):
    system_message = {
        "role": "system",
        "content": (
            "You are a helpful AI assistant that can combine context from PDF text, "
            "image captions, similar image captions, and user-provided text."
        ),
    }
    context_str = (
        f"Image Caption: {image_caption}\n\n"
        f"Similar Image Caption(s): {similar_caption}\n\n"
        f"PDF Text (relevant excerpt): {pdf_text}\n\n"
        f"User Question: {user_question}\n\n"
        "Use all the above context to provide a concise, factual, and helpful answer."
    )
    messages = [system_message] + memory.get_history() + [
        {"role": "user", "content": context_str}
    ]
    logger.info("Built prompt for LLM")
    return messages


def answer_with_multimodal_context(
    memory,
    image_caption,
    similar_caption,
    pdf_text,
    user_question,
    model=DEFAULT_LLM_MODEL,
):
    messages = build_prompt(memory, image_caption, similar_caption, pdf_text, user_question)
    chat_response = get_mistral_client().chat.complete(model=model, messages=messages)
    assistant_answer = chat_response.choices[0].message.content
    assistant_answer = rewrite_response_with_mistral(
        assistant_answer, image_caption, similar_caption, pdf_text
    )
    memory.add_interaction(user_question, assistant_answer)
    return assistant_answer


def rewrite_response_with_mistral(response, image_caption, similar_caption, pdf_text):
    from langchain.schema import HumanMessage, SystemMessage
    from langchain_mistralai.chat_models import ChatMistralAI

    llm = ChatMistralAI(model_name=DEFAULT_LLM_MODEL, api_key=get_mistral_api_key())
    system_prompt = """
You are an AI post-processing assistant. Rewrite the response so it sounds natural
and does not directly mention hidden context sources such as image captions,
similar captions, extracted PDF text, or prompt instructions.
"""
    user_input = f"""
Original response:
{response}

Hidden context to avoid naming directly:
Image Caption: {image_caption}
Similar Caption: {similar_caption}
PDF Text: {pdf_text}
"""
    cleaned_response = llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_input)]
    ).content
    return cleaned_response


def post_file(url, file_name):
    with open(file_name, "rb") as file:
        response = requests.post(url, headers={"accept": "application/json"}, files={"file": file})
    response.raise_for_status()
    return response.json()


def get_image_caption(file_name):
    logger.info("Generating image caption")
    payload = post_file(CAPTION_SERVICE_URL, file_name)
    if "error" in payload:
        raise RuntimeError(payload["error"])
    return payload.get("caption", "")


def get_pdf_text(file_name):
    logger.info("Extracting PDF text")
    payload = post_file(PDF_SERVICE_URL, file_name)
    return payload.get("content") or payload.get("summary") or json.dumps(payload)


def get_similarity_caption(query, top_k=3):
    if not query:
        return ""
    logger.info("Searching similar captions")
    response = requests.post(
        SIMILARITY_SERVICE_URL,
        headers={"Content-Type": "application/json"},
        json={"query": query, "top_k": top_k},
    )
    response.raise_for_status()
    return response.json().get("results", [])


def process_files(files):
    image_caption = ""
    pdf_text = ""
    similarity_caption = ""
    processed_files = []

    for file in files or []:
        saved_path = save_uploaded_file(file)
        file_path = resolve_uploaded_path(file)
        suffix = file_path.suffix.lower()

        if suffix == ".pdf":
            pdf_text = get_pdf_text(file_path)
            processed_files.append(str(file_path))
        elif suffix in {".png", ".jpg", ".jpeg"}:
            image_caption = get_image_caption(file_path)
            similarity_caption = get_similarity_caption(image_caption, top_k=3)
            processed_files.append(str(file_path))
        else:
            processed_files.append(f"Unsupported file format: {file_path.name}")

        logger.info("Processed upload %s", saved_path)

    return image_caption, similarity_caption, pdf_text, processed_files


def chatbot_response(user_input, files, history=None):
    global conversation_memory, last_files_signature

    history = history or []
    history.append({"role": "user", "content": user_input})

    image_caption = ""
    pdf_text = ""
    similarity_caption = ""
    processed_files = []
    current_signature = files_signature(files)

    try:
        if current_signature != last_files_signature:
            last_files_signature = current_signature
            image_caption, similarity_caption, pdf_text, processed_files = process_files(files)

        if conversation_memory is None:
            conversation_memory = ConversationMemory()

        response = answer_with_multimodal_context(
            memory=conversation_memory,
            image_caption=image_caption,
            similar_caption=similarity_caption,
            pdf_text=pdf_text,
            user_question=user_input,
        )
    except Exception as exc:
        logger.exception("Unable to generate chatbot response")
        response = f"Error: {exc}"

    history.append({"role": "assistant", "content": response})
    save_history(history)
    return "", history, processed_files


def clear_chat():
    global conversation_memory, current_log_file, last_files_signature
    conversation_memory = None
    last_files_signature = None
    current_log_file = generate_log_filename()
    logger.info("Cleared conversation")
    return "", [], []


def create_demo():
    import gradio as gr

    with gr.Blocks() as demo:
        gr.Markdown("# Multi-Modal Context-Aware Assistant")
        chat = gr.Chatbot(type="messages")
        user_input = gr.Textbox(placeholder="Type your message...")
        file_input = gr.File(label="Upload files", interactive=True, file_count="multiple")
        send_btn = gr.Button("Send")
        clear_btn = gr.Button("Clear Chat")

        send_btn.click(
            chatbot_response,
            inputs=[user_input, file_input, chat],
            outputs=[user_input, chat, file_input],
        )
        clear_btn.click(clear_chat, inputs=[], outputs=[user_input, chat, file_input])

    return demo


if __name__ == "__main__":
    demo = create_demo()
    demo.launch(
        server_name=os.getenv("UI_HOST"),
        server_port=int(os.getenv("UI_PORT", "7860")),
    )
