from multimodal_context import pdf_service


def test_build_pdf_response_returns_extracted_text_for_short_input():
    response = pdf_service.build_pdf_response(
        "short pdf text",
        summarizer=lambda text: "should not be used",
        summary_threshold=1000,
    )

    assert response == {
        "message": "Text extracted",
        "word_count": 3,
        "content": "short pdf text",
    }


def test_build_pdf_response_summarizes_long_input():
    text = " ".join(["word"] * 5)

    response = pdf_service.build_pdf_response(
        text,
        summarizer=lambda value: "short summary",
        summary_threshold=3,
    )

    assert response == {
        "message": "Text summarized",
        "word_count": 2,
        "summary": "short summary",
    }

