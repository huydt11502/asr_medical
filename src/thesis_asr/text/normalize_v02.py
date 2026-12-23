"""Normalization v0.2, defined from G2 and VietMed train/dev only."""
import re
import unicodedata

from thesis_asr.text.normalize import normalize as normalize_v01

NORMALIZE_VERSION = "v0.2"
_DIGITS = ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín")
_NUMBER = re.compile(r"(?<!\w)[0-9]+(?:[,.][0-9]+)*(?!\w)")
_TONE_OA = {"à": "ò", "á": "ó", "ả": "ỏ", "ã": "õ", "ạ": "ọ"}
_TONE_UY = {"ỳ": "ù", "ý": "ú", "ỷ": "ủ", "ỹ": "ũ", "ỵ": "ụ"}
_WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)


def _read_under_thousand(n: int, force_hundreds: bool = False) -> str:
    hundreds, rem = divmod(n, 100)
    tens, ones = divmod(rem, 10)
    parts = []
    if hundreds or force_hundreds:
        parts.extend((_DIGITS[hundreds], "trăm"))
    if tens > 1:
        parts.extend((_DIGITS[tens], "mươi"))
    elif tens == 1:
        parts.append("mười")
    elif ones and (hundreds or force_hundreds):
        parts.append("lẻ")
    if ones:
        if ones == 1 and tens > 1:
            parts.append("mốt")
        elif ones == 5 and tens:
            parts.append("lăm")
        else:
            parts.append(_DIGITS[ones])
    return " ".join(parts) or _DIGITS[0]


def _read_integer(value: str) -> str:
    if len(value) > 1 and value.startswith("0"):
        return " ".join(_DIGITS[int(char)] for char in value)
    number = int(value)
    if number >= 1_000_000:
        return value  # Avoid guessing a reading for large or identifier-like numbers.
    thousands, remainder = divmod(number, 1000)
    if not thousands:
        return _read_under_thousand(remainder)
    words = _read_under_thousand(thousands) + " nghìn"
    return words if not remainder else words + " " + _read_under_thousand(remainder, remainder < 100)


def _read_number(match: re.Match) -> str:
    value = match.group()
    parts = re.split(r"[,.]", value)
    # Multiple separators can be dates or grouped numbers: retain digit groups.
    if len(parts) > 2:
        return " ".join(_read_integer(part) for part in parts)
    result = _read_integer(parts[0])
    if len(parts) == 2:
        result += " phẩy " + " ".join(_DIGITS[int(char)] for char in parts[1])
    return result


def _tone(word: re.Match) -> str:
    value = word.group()
    if len(value) >= 2 and value[-2] == "o" and value[-1] in _TONE_OA:
        return value[:-2] + _TONE_OA[value[-1]] + "a"
    if len(value) >= 2 and value[-2] == "u" and value[-1] in _TONE_UY:
        return value[:-2] + _TONE_UY[value[-1]] + "y"
    return value


def normalize_v02(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = _NUMBER.sub(_read_number, text)
    text = _WORDS.sub(_tone, text)
    # G2 supplies this spelling pair; canonical "oxy" is present in train/dev.
    text = re.sub(r"(?<!\w)ô\s+xy(?!\w)", "oxy", text)
    return normalize_v01(text)
