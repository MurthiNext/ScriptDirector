from __future__ import annotations

import unicodedata
from dataclasses import dataclass

_KANA_MAP: dict[int, str] = {
    0x30A1 + i: chr(0x3041 + i) for i in range(0x30F6 - 0x30A1 + 1)
}
_KANA_MAP.update(
    {
        0x30F7: "ゔ",
        0x30F8: "ゔ",
        0x30F9: "ゔ",
        0x30FA: "ゔ",
        0x30FD: "ゝ",
        0x30FE: "ゞ",
    }
)


@dataclass(frozen=True)
class Normalized:
    original: str
    text: str
    origin_indices: list[int]


def _is_match_char(ch: str) -> bool:
    category = unicodedata.category(ch)
    return category[0] in ("L", "M", "N")


def _fold_char(ch: str) -> str:
    normalized = unicodedata.normalize("NFKC", ch)
    normalized = normalized.translate(_KANA_MAP)
    return normalized.casefold()


def _append_folded(
    chars: list[str], indices: list[int], folded: str, index: int
) -> None:
    if chars and unicodedata.category(folded)[0] == "M":
        combined = unicodedata.normalize("NFC", chars[-1] + folded)
        if len(combined) == 1:
            chars[-1] = combined
            return
    chars.append(folded)
    indices.append(index)


def fold_text(original: str) -> Normalized:
    chars: list[str] = []
    indices: list[int] = []
    for index, ch in enumerate(original):
        for folded in _fold_char(ch):
            if _is_match_char(folded):
                _append_folded(chars, indices, folded, index)
    return Normalized(original=original, text="".join(chars), origin_indices=indices)


def fold_display(display: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    indices: list[int] = []
    for index, ch in enumerate(display):
        for folded in _fold_char(ch):
            if _is_match_char(folded):
                _append_folded(chars, indices, folded, index)
    return "".join(chars), indices


def is_meaningful_text(text: str) -> bool:
    return bool(fold_text(text).text)
