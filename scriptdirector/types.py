from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class LineKind(str, Enum):
    DIALOGUE = "dialogue"
    HEADING = "heading"
    DIRECTION = "direction"
    META = "meta"


@dataclass
class ScriptLine:
    index: int
    source_line: int
    raw: str
    display: str
    spoken: str
    kind: LineKind
    spoken_to_display: list[int] = field(default_factory=list)


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class AsrSegment:
    index: int
    text: str
    start: float
    end: float
    words: list[Word] = field(default_factory=list)


@dataclass
class Subtitle:
    text: str
    start: float
    end: float


@dataclass
class SegmentResult:
    index: int
    start: float
    end: float
    original: str
    corrected: str
    status: str
    coverage: float
    similarity: float = 0.0


@dataclass
class CorrectionStats:
    segments: int = 0
    matched: int = 0
    partial: int = 0
    unmatched: int = 0
    empty: int = 0
    missing_lines: int = 0
    script_lines: int = 0


@dataclass
class CorrectionResult:
    subtitles: list[Subtitle]
    segments: list[SegmentResult]
    missing_lines: list[dict]
    stats: CorrectionStats
