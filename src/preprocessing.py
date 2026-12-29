"""Text cleaning shared by the training and prediction pipelines."""

import re


def clean_text(text: object) -> str:
    """Match the original notebook's English text normalization exactly."""
    text = str(text).lower()
    text = text.replace("_", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
