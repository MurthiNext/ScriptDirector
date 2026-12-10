from __future__ import annotations

import bisect
import math
import re
from dataclasses import dataclass
from typing import Optional

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from .config import Settings
from .logging_setup import logger
from .normalize import fold_text
from .refine import build_local_asr, correct_component
from .script import dialogue_lines
from .timeline import interpolate_times, normalize_timeline
from .types import (
    AsrSegment,
    CorrectionResult,
    CorrectionStats,
    LineKind,
    ScriptLine,
    SegmentResult,
    Subtitle,
)

_OPENING_MARKS = set("「『（【〈《“‘\"'")


@dataclass
class _ScriptIndex:
    lines: list[ScriptLine]
    chars: list[str]
    line_of_char: list[int]
    line_offsets: dict[int, tuple[int, int]]
    boundaries: list[int]
    text: str


@dataclass
class _AsrIndex:
    segments: list[AsrSegment]
    chars: list[str]
    segment_of_char: list[int]
    original_of_char: list[int]
    char_start: list[float]
    char_end: list[float]
    segment_offsets: list[tuple[int, int]]
    text: str


def _char_times(segment: AsrSegment, normalized: str) -> list[tuple[float, float]]:
    length = len(normalized)
    if length == 0:
        return []

    if segment.words:
        word_chars: list[str] = []
        word_spans: list[tuple[float, float]] = []
        for word in segment.words:
            folded = fold_text(word.text).text
            for ch in folded:
                word_chars.append(ch)
                word_spans.append((word.start, word.end))
        if "".join(word_chars) == normalized:
            return word_spans

    start = segment.start
    end = max(segment.end, start + 0.001)
    step = (end - start) / length
    return [
        (start + index * step, start + (index + 1) * step) for index in range(length)
    ]


def _build_script_index(lines: list[ScriptLine]) -> _ScriptIndex:
    dialogue = dialogue_lines(lines)
    chars: list[str] = []
    line_of_char: list[int] = []
    offsets: dict[int, tuple[int, int]] = {}
    boundaries: set[int] = {0}

    for line in dialogue:
        start = len(chars)
        offsets[line.index] = (start, start + len(line.spoken))
        boundaries.add(start)
        boundaries.add(start + len(line.spoken))
        for position, ch in enumerate(line.spoken):
            chars.append(ch)
            line_of_char.append(line.index)
            if position > 0:
                previous_display = line.spoken_to_display[position - 1]
                current_display = line.spoken_to_display[position]
                between = line.display[previous_display + 1 : current_display]
                if any(mark in "、。！？!?…" for mark in between):
                    boundaries.add(start + position)

    return _ScriptIndex(
        lines=dialogue,
        chars=chars,
        line_of_char=line_of_char,
        line_offsets=offsets,
        boundaries=sorted(boundaries),
        text="".join(chars),
    )


def _build_asr_index(segments: list[AsrSegment]) -> _AsrIndex:
    chars: list[str] = []
    segment_of_char: list[int] = []
    original_of_char: list[int] = []
    char_start: list[float] = []
    char_end: list[float] = []
    offsets: list[tuple[int, int]] = []

    for segment_position, segment in enumerate(segments):
        normalized = fold_text(segment.text)
        start = len(chars)
        offsets.append((start, start + len(normalized.text)))
        times = _char_times(segment, normalized.text)
        for index, ch in enumerate(normalized.text):
            chars.append(ch)
            segment_of_char.append(segment_position)
            original_of_char.append(normalized.origin_indices[index])
            char_start.append(times[index][0])
            char_end.append(times[index][1])

    return _AsrIndex(
        segments=segments,
        chars=chars,
        segment_of_char=segment_of_char,
        original_of_char=original_of_char,
        char_start=char_start,
        char_end=char_end,
        segment_offsets=offsets,
        text="".join(chars),
    )


def _display_span(line: ScriptLine, start: int, end: int) -> str:
    if end <= start or not line.display:
        return ""
    display_start = line.spoken_to_display[start]
    display_end = line.spoken_to_display[end - 1] + 1
    text = line.display

    if start == 0:
        while display_start > 0 and not text[display_start - 1].isalnum():
            display_start -= 1
    elif display_start > 0 and text[display_start - 1] in _OPENING_MARKS:
        display_start -= 1
    if end < len(line.spoken):
        limit = line.spoken_to_display[end]
        while display_end < limit and text[display_end] not in _OPENING_MARKS:
            display_end += 1
    else:
        while display_end < len(text) and not text[display_end].isalnum():
            display_end += 1

    return text[display_start:display_end]


def _needs_space(previous: str, upcoming: str) -> bool:
    return (
        previous.isascii()
        and upcoming.isascii()
        and previous.isalnum()
        and upcoming.isalnum()
    )


def _join_text_parts(parts: list[str]) -> str:
    result = ""
    for part in parts:
        if not part:
            continue
        if not result:
            result = part.lstrip()
            continue
        stripped = part.lstrip()
        if result.endswith((" ", "\t")) or part.startswith((" ", "\t")):
            result += part
        elif stripped and _needs_space(result[-1], stripped[0]):
            result += " " + stripped
        else:
            result += part
    return result.rstrip()


def _clean_output(text: str) -> str:
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = re.sub(r"[ \t]+", " ", text).strip()
    text = re.sub(r"\s+([、。！？!?，．：；])", r"\1", text)
    text = re.sub(r"([「『（])\s+", r"\1", text)
    text = re.sub(r"\s+([」』）])", r"\1", text)
    text = re.sub(r"\s+([「『（【〈《“‘])", r"\1", text)
    text = re.sub(r"([、。，．])\1+", r"\1", text)
    return text.strip()


def _display_for_range(
    script: _ScriptIndex,
    line_by_index: dict[int, ScriptLine],
    start: int,
    end: int,
) -> str:
    if end <= start:
        return ""
    parts: list[str] = []
    position = start
    while position < end:
        line_index = script.line_of_char[position]
        next_position = position
        while next_position < end and script.line_of_char[next_position] == line_index:
            next_position += 1
        line = line_by_index[line_index]
        line_start, _ = script.line_offsets[line_index]
        parts.append(
            _display_span(
                line,
                position - line_start,
                next_position - line_start,
            )
        )
        position = next_position
    return _join_text_parts(parts)


def _snap_source_position(
    position: int, low: int, high: int, boundaries: list[int], max_distance: int
) -> int:
    if max_distance <= 0:
        return position
    index = bisect.bisect_left(boundaries, position)
    if index >= len(boundaries):
        return position
    closest = boundaries[index]
    if low <= closest <= high and closest - position <= max_distance:
        return closest
    return position


def _split_long_subtitle(
    text: str, start: float, end: float, max_duration: float
) -> list[Subtitle]:
    duration = end - start
    if duration <= max_duration or len(text) <= 1:
        return [Subtitle(text=text, start=start, end=end)]

    pieces = [piece for piece in re.split(r"(?<=[。！？!?…、])", text) if piece.strip()]
    if len(pieces) <= 1:
        count = math.ceil(duration / max_duration)
        count = min(count, len(text))
        chunk = math.ceil(len(text) / count)
        pieces = [text[index : index + chunk] for index in range(0, len(text), chunk)]

    total_length = sum(len(piece) for piece in pieces)
    if total_length == 0:
        return [Subtitle(text=text, start=start, end=end)]

    result: list[Subtitle] = []
    cursor = start
    for piece in pieces:
        piece_duration = duration * len(piece) / total_length
        result.append(
            Subtitle(text=piece.strip(), start=cursor, end=cursor + piece_duration)
        )
        cursor += piece_duration
    return [item for item in result if item.text]


def _component_corrected_texts(
    script: _ScriptIndex,
    asr: _AsrIndex,
    segments: list[AsrSegment],
    settings: Settings,
    line_by_index: dict[int, ScriptLine],
    source_to_dest: list[Optional[int]],
) -> dict[int, str]:
    line_data: dict[int, tuple[set[int], dict[int, int], int]] = {}
    segment_source_counts = [0] * len(segments)
    for source_position, dest_position in enumerate(source_to_dest):
        if dest_position is not None:
            segment_source_counts[asr.segment_of_char[dest_position]] += 1
    for line in script.lines:
        start, end = script.line_offsets[line.index]
        counts: dict[int, int] = {}
        for source_position in range(start, end):
            dest_position = source_to_dest[source_position]
            if dest_position is not None:
                segment_position = asr.segment_of_char[dest_position]
                counts[segment_position] = counts.get(segment_position, 0) + 1
        if not counts:
            continue
        length = max(1, end - start)
        positions = {
            segment_position
            for segment_position, count in counts.items()
            if count >= 2
            or length <= 3
            or count / length >= 0.25
            or asr.segment_offsets[segment_position][1]
            - asr.segment_offsets[segment_position][0]
            <= 3
        }
        line_data[line.index] = (positions or set(counts), counts, length)

    components: list[tuple[list[int], list[int]]] = []
    current_lines: list[int] = []
    current_segments: set[int] = set()
    max_segment = -1

    for line in script.lines:
        data = line_data.get(line.index)
        if data is None:
            continue
        positions, counts, length = data

        overlap = positions & current_segments
        if current_lines and overlap:
            overlap_count = sum(counts[segment] for segment in overlap)
            if length > 3 and overlap_count < max(2, length * 0.2):
                positions = positions - overlap
                if not positions:
                    positions = set(counts)

        low, high = min(positions), max(positions)
        if current_lines and low > max_segment:
            components.append((current_lines, sorted(current_segments)))
            current_lines = []
            current_segments = set()
            max_segment = -1
        current_lines.append(line.index)
        current_segments.update(range(low, high + 1))
        max_segment = max(max_segment, high)

    if current_lines:
        components.append((current_lines, sorted(current_segments)))

    corrected: dict[int, str] = {}
    for line_indices, segment_positions in components:
        first_segment = segment_positions[0]
        last_segment = segment_positions[-1]
        kept_segments = []
        for position in segment_positions:
            if position in (first_segment, last_segment):
                kept_segments.append(position)
                continue
            start, end = asr.segment_offsets[position]
            if segment_source_counts[position] >= 2 or end - start <= 3:
                kept_segments.append(position)
        local_script = _build_script_index(
            [line_by_index[index] for index in line_indices]
        )
        local_asr = build_local_asr(asr, kept_segments)
        corrected.update(
            correct_component(
                local_script,
                local_asr,
                segments,
                settings,
                _snap_source_position,
                _display_for_range,
                _join_text_parts,
                _clean_output,
                line_by_index,
            )
        )

    logger.info(f"局部对齐完成：{len(components)} 个组件。")
    return corrected


def align_and_correct(
    lines: list[ScriptLine],
    segments: list[AsrSegment],
    settings: Settings,
    mode: str = "asr",
    total_duration: Optional[float] = None,
) -> CorrectionResult:
    script = _build_script_index(lines)
    asr = _build_asr_index(segments)
    line_by_index = {line.index: line for line in script.lines}

    if total_duration is None and segments:
        total_duration = max(segment.end for segment in segments)

    if not script.text or not asr.text:
        subtitles = [
            Subtitle(text=segment.text, start=segment.start, end=segment.end)
            for segment in segments
            if segment.text.strip()
        ]
        subtitles = normalize_timeline(subtitles, total_duration, settings.min_duration)
        results = [
            SegmentResult(
                index=position,
                start=segment.start,
                end=segment.end,
                original=segment.text,
                corrected=segment.text,
                status="empty" if not fold_text(segment.text).text else "unmatched",
                coverage=0.0,
                similarity=0.0,
            )
            for position, segment in enumerate(segments)
        ]
        missing = [
            {
                "index": line.index,
                "line": line.source_line,
                "text": line.display,
                "coverage": 0.0,
                "similarity": 0.0,
            }
            for line in script.lines
        ]
        stats = CorrectionStats(
            segments=len(segments),
            unmatched=len(segments),
            missing_lines=len(missing),
            script_lines=len(script.lines),
        )
        logger.warning(
            f"对齐输入为空：台本字符 {len(script.text)}，ASR 字符 {len(asr.text)}。"
        )
        return CorrectionResult(subtitles, results, missing, stats)

    logger.info(
        f"开始字符级对齐：台本 {len(script.lines)} 句 / {len(script.text)} 字，"
        f"ASR {len(segments)} 段 / {len(asr.text)} 字。"
    )
    raw_opcodes = list(Levenshtein.opcodes(script.text, asr.text))
    opcodes = [
        {
            "tag": opcode.tag,
            "src_start": opcode.src_start,
            "src_end": opcode.src_end,
            "dest_start": opcode.dest_start,
            "dest_end": opcode.dest_end,
        }
        for opcode in raw_opcodes
    ]

    source_to_dest: list[Optional[int]] = [None] * len(script.text)
    dest_to_source: list[Optional[int]] = [None] * len(asr.text)
    mapped_dest = [False] * len(asr.text)

    for opcode in opcodes:
        if opcode["tag"] in ("equal", "replace"):
            source_length = opcode["src_end"] - opcode["src_start"]
            dest_length = opcode["dest_end"] - opcode["dest_start"]
            for source_position in range(opcode["src_start"], opcode["src_end"]):
                if source_length > 0:
                    relative = source_position - opcode["src_start"]
                    dest_position = opcode["dest_start"] + min(
                        dest_length - 1,
                        relative * dest_length // source_length,
                    )
                    source_to_dest[source_position] = dest_position
            for dest_position in range(opcode["dest_start"], opcode["dest_end"]):
                mapped_dest[dest_position] = True
                if dest_length > 0:
                    relative = dest_position - opcode["dest_start"]
                    source_position = opcode["src_start"] + min(
                        source_length - 1,
                        relative * source_length // dest_length,
                    )
                    dest_to_source[dest_position] = source_position

    segment_mapped = [0] * len(segments)
    for dest_position, is_mapped in enumerate(mapped_dest):
        if is_mapped:
            segment_mapped[asr.segment_of_char[dest_position]] += 1

    segment_similarity: list[float] = [0.0] * len(segments)
    segment_coverage: list[float] = [0.0] * len(segments)
    for position, segment in enumerate(segments):
        start, end = asr.segment_offsets[position]
        length = end - start
        if length <= 0:
            continue
        script_chars: list[str] = []
        for dest_position in range(start, end):
            source_position = dest_to_source[dest_position]
            if source_position is not None:
                script_chars.append(script.chars[source_position])
        segment_coverage[position] = segment_mapped[position] / length
        if script_chars:
            segment_similarity[position] = (
                fuzz.ratio("".join(script_chars), asr.text[start:end]) / 100.0
            )

    line_similarity: dict[int, float] = {}
    line_coverage: dict[int, float] = {}
    for line_index, (start, end) in script.line_offsets.items():
        length = end - start
        asr_chars: list[str] = []
        mapped_count = 0
        for source_position in range(start, end):
            dest_position = source_to_dest[source_position]
            if dest_position is not None:
                asr_chars.append(asr.chars[dest_position])
                mapped_count += 1
        line_coverage[line_index] = mapped_count / length if length else 0.0
        if asr_chars:
            line_similarity[line_index] = (
                fuzz.ratio(script.text[start:end], "".join(asr_chars)) / 100.0
            )
        else:
            line_similarity[line_index] = 0.0

    corrected_components = _component_corrected_texts(
        script,
        asr,
        segments,
        settings,
        line_by_index,
        source_to_dest,
    )

    results: list[SegmentResult] = []
    for position, segment in enumerate(segments):
        start, end = asr.segment_offsets[position]
        coverage = segment_coverage[position]
        similarity = segment_similarity[position]
        if end <= start:
            status = "empty"
            corrected = segment.text
        elif (
            coverage < settings.min_segment_coverage
            or similarity < settings.min_segment_similarity
        ):
            status = "unmatched"
            corrected = segment.text
        else:
            corrected = corrected_components.get(position, "")
            if not corrected:
                corrected = segment.text
                status = "unmatched"
            elif coverage < 0.75 or similarity < 0.75:
                status = "partial"
            else:
                status = "matched"

        results.append(
            SegmentResult(
                index=position,
                start=segment.start,
                end=segment.end,
                original=segment.text,
                corrected=corrected,
                status=status,
                coverage=coverage,
                similarity=similarity,
            )
        )

    for position, result in enumerate(results):
        if result.status != "unmatched":
            continue
        start, end = asr.segment_offsets[position]
        length = end - start
        if length == 0 or length > 30:
            continue
        short_rescue = length <= 3 and result.coverage >= 0.9
        if not short_rescue and (result.coverage < 0.7 or result.similarity < 0.25):
            continue
        previous_ok = position > 0 and results[position - 1].status in (
            "matched",
            "partial",
        )
        next_ok = position + 1 < len(results) and results[position + 1].status in (
            "matched",
            "partial",
        )
        if not previous_ok and not next_ok:
            continue
        corrected = corrected_components.get(position, "")
        if corrected:
            result.corrected = corrected
            result.status = "partial"

    missing_lines: list[dict] = []
    for line in script.lines:
        coverage = line_coverage.get(line.index, 0.0)
        similarity = line_similarity.get(line.index, 0.0)
        if (
            coverage < settings.min_line_coverage
            or similarity < settings.min_line_similarity
        ):
            missing_lines.append(
                {
                    "index": line.index,
                    "line": line.source_line,
                    "text": line.display,
                    "coverage": round(coverage, 4),
                    "similarity": round(similarity, 4),
                }
            )

    if mode == "script":
        subtitles = _render_script_subtitles(
            script,
            source_to_dest,
            asr,
            settings,
            total_duration,
        )
    else:
        subtitles = [
            Subtitle(text=result.corrected, start=result.start, end=result.end)
            for result in results
            if result.corrected.strip()
        ]
        subtitles = normalize_timeline(subtitles, total_duration, settings.min_duration)

    stats = CorrectionStats(
        segments=len(results),
        matched=sum(result.status == "matched" for result in results),
        partial=sum(result.status == "partial" for result in results),
        unmatched=sum(result.status == "unmatched" for result in results),
        empty=sum(result.status == "empty" for result in results),
        missing_lines=len(missing_lines),
        script_lines=len(script.lines),
    )
    logger.info(
        f"校正完成：{stats.matched} 段匹配 / {stats.partial} 段部分匹配 / "
        f"{stats.unmatched} 段保留原 ASR / {stats.missing_lines} 句台本未对上。"
    )
    unmatched_logged = 0
    for result in results:
        if result.status == "unmatched":
            if unmatched_logged < 20:
                logger.warning(
                    f"ASR 段 #{result.index} 未匹配，保留原文："
                    f"[{result.start:.2f}-{result.end:.2f}] {result.original}"
                )
            unmatched_logged += 1
    if unmatched_logged > 20:
        logger.warning(f"另有 {unmatched_logged - 20} 段未匹配 ASR 未逐条列出。")
    for item in missing_lines[:20]:
        logger.warning(f"台本第 {item['line'] + 1} 行未对齐：{item['text']}")

    return CorrectionResult(subtitles, results, missing_lines, stats)


def _render_script_subtitles(
    script: _ScriptIndex,
    source_to_dest: list[Optional[int]],
    asr: _AsrIndex,
    settings: Settings,
    total_duration: Optional[float],
) -> list[Subtitle]:
    matched_times: dict[int, tuple[float, float]] = {}
    for position, line in enumerate(script.lines):
        start, end = script.line_offsets[line.index]
        dest_positions: list[int] = []
        for source_position in range(start, end):
            dest_position = source_to_dest[source_position]
            if dest_position is not None:
                dest_positions.append(dest_position)
        if not dest_positions:
            continue
        coverage = len(dest_positions) / max(1, end - start)
        if coverage < settings.min_line_coverage:
            continue
        starts = [asr.char_start[dest] for dest in dest_positions]
        ends = [asr.char_end[dest] for dest in dest_positions]
        matched_times[position] = (min(starts), max(ends))

    interpolated = interpolate_times(
        matched_times,
        len(script.lines),
        total_duration=total_duration,
        default_duration=settings.default_duration,
        min_duration=settings.min_duration,
    )

    subtitles: list[Subtitle] = []
    for position, start, end in interpolated:
        line = script.lines[position]
        if not line.display.strip():
            continue
        subtitles.extend(
            _split_long_subtitle(
                line.display.strip(), start, end, settings.max_duration
            )
        )
    return normalize_timeline(subtitles, total_duration, settings.min_duration)
