import numpy as np

from multimodal_context import similarity_service


def test_load_captions_deduplicates_and_skips_malformed_rows(tmp_path):
    captions_file = tmp_path / "captions.csv"
    captions_file.write_text(
        "\n".join(
            [
                "image,caption",
                "image-1.jpg,A first caption",
                "malformed-row",
                "image-2.jpg,A second caption",
                "image-3.jpg,A first caption",
            ]
        ),
        encoding="utf-8",
    )

    assert similarity_service.load_captions(captions_file) == [
        "A first caption",
        "A second caption",
    ]


def test_format_search_results_pairs_captions_and_scores():
    scores = np.array([[0.95, 0.75]], dtype="float32")
    indices = np.array([[1, 0]])

    results = similarity_service.format_search_results(
        ["first caption", "second caption"],
        scores,
        indices,
    )

    assert results == [
        {"caption": "second caption", "score": float(scores[0][0])},
        {"caption": "first caption", "score": float(scores[0][1])},
    ]

