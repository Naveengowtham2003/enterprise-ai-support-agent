
import pytest

from backend.app.rag.ingestion.text_cleaner import clean_text


def test_removes_leading_and_trailing_whitespace():
    assert clean_text("   Hello World   ") == "Hello World"


def test_normalizes_line_endings():
    result = clean_text("First line\r\nSecond line\rThird line")

    assert result == "First line\nSecond line\nThird line"


def test_collapses_excessive_blank_lines():
    result = clean_text("First paragraph\n\n\n\nSecond paragraph")

    assert result == "First paragraph\n\nSecond paragraph"


def test_removes_null_characters():
    assert clean_text("Hello\x00 World") == "Hello World"


def test_collapses_repeated_spaces():
    assert clean_text("Hello     World") == "Hello World"


def test_preserves_paragraph_boundaries():
    result = clean_text("Paragraph one.\n\nParagraph two.")

    assert result == "Paragraph one.\n\nParagraph two."


def test_normalizes_unicode():
    result = clean_text("ＡＢＣ")

    assert result == "ABC"


def test_empty_string():
    assert clean_text("") == ""


def test_rejects_non_string_input():
    with pytest.raises(TypeError):
        clean_text(None)


def test_rejects_numeric_input():
    with pytest.raises(TypeError):
        clean_text(123)
