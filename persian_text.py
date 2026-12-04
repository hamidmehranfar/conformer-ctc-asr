from __future__ import annotations

import re
import unicodedata

# Normalization policy version is saved with each prepared experiment.
NORMALIZATION_VERSION = "fa-asr-v1"

_PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
_DIGIT_MAP = {str(i): _PERSIAN_DIGITS[i] for i in range(10)}
_DIGIT_MAP.update({chr(0x0660 + i): _PERSIAN_DIGITS[i] for i in range(10)})

_FA_TRANSLATION = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "ۀ": "هٔ",
        "ة": "ه",
        "أ": "ا",
        "إ": "ا",
        "ٱ": "ا",
        **_DIGIT_MAP,
    }
)

# Punctuation is mapped to whitespace (not deleted) to avoid joining words.
_SPACE_RE = re.compile(r"\s+")


class UnsupportedTranscriptError(ValueError):
    """Raised when a transcript contains content outside the selected CTC policy."""


def _base_normalize(text: str, preserve_zwj: bool = False) -> str:
    text = unicodedata.normalize("NFKC", str(text)).translate(_FA_TRANSLATION)
    text = text.replace("ـ", "")  # Arabic tatweel

    # Preserve ZWNJ in training: it is a meaningful Persian orthographic boundary
    # and SentencePiece can learn it. For metrics it is normalized to whitespace.
    if not preserve_zwj:
        text = text.replace("\u200c", " ")
    # ZWJ and directional formatting marks are not spoken content.
    for ch in ("\u200d", "\u200e", "\u200f", "\ufeff", "\u200b"):
        text = text.replace(ch, "")

    # Remove Arabic diacritics/combining marks, including the combining hamza in هٔ.
    text = "".join(ch for ch in text if not unicodedata.category(ch).startswith("M"))

    # Independent hamza is not retained in the selected Persian ASR policy.
    text = text.replace("ء", "")
    return text


def normalize_persian_for_training(text: str, reject_latin: bool = True) -> str:
    """Normalize a Common Voice Persian transcript for SentencePiece/CTC.

    Policy:
      * Arabic/Persian character variants and three digit systems are unified.
      * ZWNJ is preserved as a trainable character.
      * diacritics, tatweel, and non-spoken formatting controls are removed.
      * punctuation becomes a word boundary.
      * Latin letters and unsupported symbols reject the *whole* transcript;
        meaningful content is never silently deleted.

    Returns an empty string for an empty transcript. The preparation script
    records and excludes empty/unsupported examples in a rejection report.
    """
    text = _base_normalize(text, preserve_zwj=True)
    out: list[str] = []

    for ch in text:
        if ch.isspace() or ch == "\u200c":
            out.append(ch)
            continue

        category = unicodedata.category(ch)
        name = unicodedata.name(ch, "")

        if ch in {"%", "٪", "‰", "٫", "٬", "$", "€", "+", "="}:
            raise UnsupportedTranscriptError(f"Unsupported numeric/symbol expression: {ch!r}")

        if category.startswith("P"):
            out.append(" ")
            continue

        if category.startswith("L"):
            if reject_latin and "LATIN" in name:
                raise UnsupportedTranscriptError(f"Latin character: {ch!r}")
            if "ARABIC" in name:
                out.append(ch)
                continue
            # Allow Persian letters that Unicode may name outside Arabic block only
            # if their normalized code point is in the explicit Persian alphabet.
            if ch in "پچژگکی":
                out.append(ch)
                continue
            raise UnsupportedTranscriptError(f"Unsupported letter: {ch!r} ({name})")

        if category.startswith("N"):
            # _FA_TRANSLATION maps ASCII and Arabic-Indic digits to Persian digits.
            if ch in _PERSIAN_DIGITS:
                out.append(ch)
                continue
            raise UnsupportedTranscriptError(f"Unsupported numeric character: {ch!r}")

        if category == "Cf":
            # Other formatting controls are not part of the transcript.
            continue

        if ch in _PERSIAN_DIGITS:
            out.append(ch)
            continue

        raise UnsupportedTranscriptError(f"Unsupported character: {ch!r} ({name})")

    normalized = _SPACE_RE.sub(" ", "".join(out)).strip()
    return normalized


def normalize_persian_for_metric(text: str) -> str:
    """A permissive, deterministic text normalizer for WER/CER only.

    Unlike the training normalizer, it does not reject Latin characters because
    both references and hypotheses must be scored under the same rule.
    """
    text = _base_normalize(text, preserve_zwj=False)
    out: list[str] = []
    for ch in text:
        if ch.isspace():
            out.append(" ")
        elif unicodedata.category(ch).startswith("P"):
            out.append(" ")
        else:
            out.append(ch)
    return _SPACE_RE.sub(" ", "".join(out)).strip()
