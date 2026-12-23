"""Text normalization (E0). Report NORMALIZE_VERSION with every WER value.

v0.1: Unicode NFC, lowercasing, punctuation removal and whitespace collapse.
Numbers, units and medical abbreviations are not normalized in this version.
"""
import re
import unicodedata

NORMALIZE_VERSION = "v0.1"

_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACES = re.compile(r"\s+")

def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    text = _PUNCT.sub(" ", text)
    text = text.replace("_", " ")
    text = _SPACES.sub(" ", text).strip()
    return text
