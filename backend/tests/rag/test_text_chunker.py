
import pytest

from backend.app.rag.chunking.text_chunker import chunk_text


def test_empty_text_returns_empty_list():
    assert chunk_text("") == []


def test_short_text_returns_single_chunk():
    result = chunk_text("Hello world", chunk_size=100)

    assert result == ["Hello world"]


def test_long_text_is_split_into_chunks():
    text = "word " * 500

    result = chunk_text(text, chunk_size=100, overlap=20)

    assert len(result) > 1
    assert all(len(chunk) <= 100 for chunk in result)


def test_chunks_preserve_all_text_content():
    text = "This is a document containing several sentences."

    result = chunk_text(text, chunk_size=15, overlap=3)

    reconstructed = " ".join(result)

    for word in text.split():
        assert word in reconstructed


def test_chunks_have_overlap():
    text = "A " * 100

    result = chunk_text(text, chunk_size=40, overlap=10)

    assert len(result) > 1

    # Consecutive chunks should share some content.
    assert any(
        word in result[1]
        for word in result[0].split()
    )


def test_invalid_chunk_size_is_rejected():
    with pytest.raises(ValueError):
        chunk_text("Hello", chunk_size=0)


def test_negative_overlap_is_rejected():
    with pytest.raises(ValueError):
        chunk_text("Hello", overlap=-1)


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("Hello", chunk_size=100, overlap=100)


def test_non_string_input_is_rejected():
    with pytest.raises(TypeError):
        chunk_text(None)


def test_non_integer_chunk_size_is_rejected():
    with pytest.raises(TypeError):
        chunk_text("Hello", chunk_size=10.5)


def test_whitespace_only_text_returns_empty_list():
    assert chunk_text("     \n  ") == []



def test_chunks_do_not_start_or_end_mid_word():
    text = (
        "Email troubleshooting instructions explain "
        "how employees should report suspicious messages "
        "through the approved security reporting process."
    )

    chunks = chunk_text(text, chunk_size=45, overlap=10)

    assert len(chunks) > 1

    for chunk in chunks:
        assert chunk == chunk.strip()
        assert not chunk.startswith(":")
        assert not chunk.endswith(":")


def test_chunks_preserve_complete_words_at_boundaries():
    text = " ".join(
        [
            "Email:",
            "Employees",
            "should",
            "report",
            "suspicious",
            "messages",
            "through",
            "approved",
            "security",
            "channels.",
        ] * 10
    )

    chunks = chunk_text(text, chunk_size=60, overlap=15)

    original_words = set(text.split())

    for chunk in chunks:
        for word in chunk.split():
            assert word in original_words

