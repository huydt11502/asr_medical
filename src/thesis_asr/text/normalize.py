"""Quy tắc chuẩn hóa chữ (E0). MỖI CON SỐ WER PHẢI GHI NORMALIZE_VERSION.

v0.1: Unicode NFC, chữ thường, bỏ dấu câu, gộp khoảng trắng.
TODO (tuần 4): chuẩn hóa số, đơn vị, viết tắt y khoa (cần Thầy chốt quy ước).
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
