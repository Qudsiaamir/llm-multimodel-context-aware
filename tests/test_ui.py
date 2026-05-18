from pathlib import Path
from types import SimpleNamespace

import pytest

from multimodal_context import ui


def test_get_mistral_api_key_requires_real_value(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
        ui.get_mistral_api_key()

    monkeypatch.setenv("MISTRAL_API_KEY", "your-mistral-api-key")

    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
        ui.get_mistral_api_key()


def test_get_mistral_api_key_returns_configured_value(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")

    assert ui.get_mistral_api_key() == "test-key"


def test_files_signature_handles_gradio_file_shapes():
    file_dict = {"name": "/tmp/example.pdf"}
    file_object = SimpleNamespace(name="/tmp/example.jpg")

    assert ui.files_signature([file_dict, file_object]) == (
        "/tmp/example.pdf",
        "/tmp/example.jpg",
    )


def test_build_prompt_combines_memory_and_context():
    memory = ui.ConversationMemory()
    memory.add_interaction("previous question", "previous answer")

    messages = ui.build_prompt(
        memory=memory,
        image_caption="a sample image",
        similar_caption=[{"caption": "related caption"}],
        pdf_text="sample pdf text",
        user_question="current question",
    )

    assert messages[0]["role"] == "system"
    assert messages[1]["content"] == "previous question"
    assert messages[-1]["role"] == "user"
    assert "a sample image" in messages[-1]["content"]
    assert "current question" in messages[-1]["content"]


def test_get_similarity_caption_skips_empty_query():
    assert ui.get_similarity_caption("") == ""


def test_process_files_reports_unsupported_file(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    unsupported_file = tmp_path / "notes.txt"
    unsupported_file.write_text("hello", encoding="utf-8")

    monkeypatch.setattr(ui, "UPLOAD_DIR", upload_dir)

    image_caption, similarity_caption, pdf_text, processed_files = ui.process_files(
        [Path(unsupported_file)]
    )

    assert image_caption == ""
    assert similarity_caption == ""
    assert pdf_text == ""
    assert processed_files == ["Unsupported file format: notes.txt"]

