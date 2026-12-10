from __future__ import annotations

import re
from typing import Iterable

from .normalize import fold_display, is_meaningful_text
from .types import LineKind, ScriptLine

_BRACKET_PATTERN = (
    r"\[[^\]]*\]" r"|【[^】]*】" r"|（[^）]*）" r"|\([^)]*\)" r"|<[^>]*>" r"|\{[^}]*\}"
)
_BRACKET_RE = re.compile(_BRACKET_PATTERN)
_LEADING_BULLET_RE = re.compile(r"^[\s◆◇■□●○★☆※#＞>・\-]+")
_SE_RE = re.compile(r"^\s*SE\s*[：:]", re.IGNORECASE)
_META_PREFIXES = ("※", "#", "//", "＞＞", ">>")
_TERMINAL_RUN_RE = re.compile(r"[。！？!?…]+")
_CLAUSE_BREAK_RE = re.compile(r"(?<=、)")


def remove_annotations(text: str) -> str:
    return _BRACKET_RE.sub("", text)


def clean_display(text: str) -> str:
    text = remove_annotations(text)
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = _LEADING_BULLET_RE.sub("", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def _is_heading(
    raw: str, line_index: int, first_nonempty: int, lines: list[str]
) -> bool:
    if line_index != first_nonempty:
        return False
    stripped = raw.strip()
    if not (stripped.startswith(("「", "『")) and stripped.endswith(("」", "』"))):
        return False
    has_keyword = any(
        keyword in stripped
        for keyword in ("タイトル", "ボイス", "作品", "台本", "字幕", "本編")
    )
    if len(stripped) < 12 and not has_keyword:
        return False
    next_index = line_index + 1
    next_is_blank = next_index >= len(lines) or not lines[next_index].strip()
    return next_is_blank or has_keyword


def _classify(raw: str, cleaned: str) -> LineKind:
    stripped = raw.strip()
    if _SE_RE.match(stripped):
        return LineKind.DIRECTION
    if stripped.startswith(_META_PREFIXES):
        return LineKind.META
    if not is_meaningful_text(cleaned):
        return LineKind.DIRECTION
    return LineKind.DIALOGUE


def split_clauses(text: str) -> list[str]:
    parts: list[str] = []
    start = 0
    for match in _TERMINAL_RUN_RE.finditer(text):
        end = match.end()
        parts.append(text[start:end].strip())
        start = end
    if start < len(text):
        parts.append(text[start:].strip())

    result: list[str] = []
    for part in parts:
        if not part:
            continue
        if len(part) > 40:
            result.extend(
                piece.strip() for piece in _CLAUSE_BREAK_RE.split(part) if piece.strip()
            )
        else:
            result.append(part)
    return result


def _make_line(
    index: int, source_line: int, raw: str, display: str, kind: LineKind
) -> ScriptLine:
    spoken, spoken_to_display = fold_display(display)
    return ScriptLine(
        index=index,
        source_line=source_line,
        raw=raw,
        display=display,
        spoken=spoken,
        kind=kind,
        spoken_to_display=spoken_to_display,
    )


def parse_script(text: str, short_sentences: bool = False) -> list[ScriptLine]:
    raw_lines = text.splitlines()
    first_nonempty = next(
        (index for index, line in enumerate(raw_lines) if line.strip()), -1
    )
    result: list[ScriptLine] = []
    index = 0

    for source_line, raw in enumerate(raw_lines):
        if not raw.strip():
            continue
        cleaned = clean_display(raw)
        if _is_heading(raw, source_line, first_nonempty, raw_lines):
            result.append(
                _make_line(index, source_line, raw, cleaned, LineKind.HEADING)
            )
            index += 1
            continue

        kind = _classify(raw, cleaned)
        if kind != LineKind.DIALOGUE:
            result.append(_make_line(index, source_line, raw, cleaned, kind))
            index += 1
            continue

        pieces = split_clauses(cleaned) if short_sentences else [cleaned]
        for piece in pieces:
            if not piece or not is_meaningful_text(piece):
                continue
            result.append(_make_line(index, source_line, raw, piece, LineKind.DIALOGUE))
            index += 1

    return result


def dialogue_lines(lines: Iterable[ScriptLine]) -> list[ScriptLine]:
    return [line for line in lines if line.kind == LineKind.DIALOGUE and line.spoken]
