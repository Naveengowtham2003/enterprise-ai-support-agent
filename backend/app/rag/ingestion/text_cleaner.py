
import re
import unicodedata


def clean_text(text: str) -> str:
    """
    Normalize extracted document text before chunking.

    - Normalize Unicode characters.
    - Remove null characters.
    - Normalize line endings.
    - Remove unnecessary whitespace.
    - Preserve paragraph boundaries.
    """

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    # Normalize Unicode representation.
    text = unicodedata.normalize("NFKC", text)

    # Remove null characters.
    text = text.replace("\x00", "")

    # Normalize Windows and old Mac line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove trailing spaces from individual lines.
    lines = [line.strip() for line in text.split("\n")]

    text = "\n".join(lines)

    # Collapse three or more consecutive newlines into two.
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Collapse repeated horizontal whitespace.
    text = re.sub(r"[ \t]{2,}", " ", text)

    return text.strip()
