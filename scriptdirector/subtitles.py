from __future__ import annotations

import json
import os
import re
from typing import Any

from .logging_setup import logger
from .types import AsrSegment, Subtitle, Word

_SRT_TIME_RE = re.compile(
    r"(\d{1,3}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*"
    r"(\d{1,3}):(\d{2}):(\d{2})[,.](\d{1,3})"
)
_LRC_TIME_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
_LRC_OFFSET_RE = re.compile(r"\[offset\s*:\s*([+-]?\d+)\]", re.IGNORECASE)


def read_text(path: str) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp932"):
        try:
            with open(path, "r", encoding=encoding) as file:
                return file.read()
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("utf-8", b"", 0, 1, f"无法解码文件: {path}")


def _to_seconds(hours: int, minutes: int, seconds: int, fraction: str) -> float:
    milliseconds = int(fraction.ljust(3, "0")[:3])
    return hours * 3600 + minutes * 60 + seconds + milliseconds / 1000


def parse_srt(path: str) -> list[AsrSegment]:
    content = read_text(path).strip()
    if not content:
        raise ValueError(f"SRT 文件为空: {path}")

    blocks = re.split(r"\r?\n\s*\r?\n", content)
    segments: list[AsrSegment] = []
    for block in blocks:
        lines = block.splitlines()
        timestamp_index = next(
            (index for index, line in enumerate(lines) if "-->" in line), None
        )
        if timestamp_index is None:
            continue
        match = _SRT_TIME_RE.search(lines[timestamp_index])
        if not match:
            continue
        start = _to_seconds(
            int(match.group(1)),
            int(match.group(2)),
            int(match.group(3)),
            match.group(4),
        )
        end = _to_seconds(
            int(match.group(5)),
            int(match.group(6)),
            int(match.group(7)),
            match.group(8),
        )
        text = " ".join(
            line.strip() for line in lines[timestamp_index + 1 :] if line.strip()
        )
        segments.append(
            AsrSegment(index=len(segments), text=text, start=start, end=end, words=[])
        )

    if not segments:
        raise ValueError(f"未能从 SRT 文件解析出字幕: {path}")
    logger.info(f"SRT 解析完成，共 {len(segments)} 条: {path}")
    return segments


def parse_lrc(path: str, default_duration: float = 5.0) -> list[AsrSegment]:
    content = read_text(path)
    offset_match = _LRC_OFFSET_RE.search(content)
    offset = int(offset_match.group(1)) / 1000 if offset_match else 0.0

    entries: list[tuple[float, str]] = []
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        times = list(_LRC_TIME_RE.finditer(line))
        if not times:
            continue
        text = line[times[-1].end() :].strip()
        if not text:
            continue
        for match in times:
            minutes, seconds, fraction = match.groups()
            fraction = fraction or "0"
            start = (
                int(minutes) * 60 + int(seconds) + int(fraction.ljust(2, "0")[:2]) / 100
            )
            entries.append((max(0.0, start + offset), text))

    entries.sort(key=lambda item: item[0])
    segments: list[AsrSegment] = []
    for index, (start, text) in enumerate(entries):
        if index + 1 < len(entries):
            end = entries[index + 1][0]
        else:
            end = start + default_duration
        segments.append(
            AsrSegment(index=index, text=text, start=start, end=end, words=[])
        )

    if not segments:
        raise ValueError(f"未能从 LRC 文件解析出字幕: {path}")
    logger.info(f"LRC 解析完成，共 {len(segments)} 条: {path}")
    return segments


def _word_from_json(data: dict, index: int) -> Word:
    text = str(data.get("word") or data.get("text") or "").strip()
    return Word(
        text=text,
        start=float(data.get("start", 0.0)),
        end=float(data.get("end", 0.0)),
    )


def parse_json(path: str) -> list[AsrSegment]:
    with open(path, "r", encoding="utf-8-sig") as file:
        data = json.load(file)

    if isinstance(data, dict):
        raw_segments = data.get("segments")
        if raw_segments is None and isinstance(data.get("result"), dict):
            raw_segments = data["result"].get("segments")
    elif isinstance(data, list):
        raw_segments = data
    else:
        raw_segments = None

    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError(f"JSON 中没有找到 segments: {path}")

    segments: list[AsrSegment] = []
    for raw_segment in raw_segments:
        if not isinstance(raw_segment, dict):
            continue
        words = [
            _word_from_json(word, index)
            for index, word in enumerate(raw_segment.get("words") or [])
            if isinstance(word, dict)
        ]
        text = str(raw_segment.get("text") or "").strip()
        if not text and words:
            text = "".join(word.text for word in words).strip()
        start = float(raw_segment.get("start", 0.0))
        end = float(raw_segment.get("end", 0.0))
        if end <= start and words:
            end = words[-1].end
        segments.append(
            AsrSegment(
                index=len(segments), text=text, start=start, end=end, words=words
            )
        )

    if not segments:
        raise ValueError(f"JSON 中没有有效的字幕段: {path}")
    logger.info(f"JSON 解析完成，共 {len(segments)} 条: {path}")
    return segments


def parse_subtitle(path: str, default_duration: float = 5.0) -> list[AsrSegment]:
    extension = os.path.splitext(path)[1].lower()
    if extension == ".srt":
        return parse_srt(path)
    if extension == ".lrc":
        return parse_lrc(path, default_duration)
    if extension == ".json":
        return parse_json(path)
    raise ValueError(f"不支持的字幕格式: {extension}")


def format_srt_time(seconds: float) -> str:
    total_milliseconds = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, milliseconds = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def format_lrc_time(seconds: float) -> str:
    total_centiseconds = max(0, int(round(seconds * 100)))
    minutes, remainder = divmod(total_centiseconds, 6_000)
    secs, centiseconds = divmod(remainder, 100)
    return f"[{minutes:02d}:{secs:02d}.{centiseconds:02d}]"


def _write_text_atomic(path: str, content: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as file:
        file.write(content)
    os.replace(temporary, path)


def save_srt(subtitles: list[Subtitle], output_path: str) -> None:
    chunks: list[str] = []
    for index, subtitle in enumerate(subtitles, 1):
        text = subtitle.text.strip()
        if not text:
            continue
        chunks.append(
            f"{index}\n"
            f"{format_srt_time(subtitle.start)} --> {format_srt_time(subtitle.end)}\n"
            f"{text}\n"
        )
    _write_text_atomic(output_path, "\n".join(chunks))
    logger.info(f"已保存 SRT 字幕到 {output_path}")


def save_lrc(subtitles: list[Subtitle], output_path: str) -> None:
    lines = [
        f"{format_lrc_time(subtitle.start)} {subtitle.text.strip()}"
        for subtitle in subtitles
        if subtitle.text.strip()
    ]
    _write_text_atomic(output_path, "\n".join(lines) + "\n")
    logger.info(f"已保存 LRC 歌词到 {output_path}")


def save_subtitles(
    subtitles: list[Subtitle], output_path: str, output_format: str
) -> None:
    if output_format.lower() == "lrc":
        save_lrc(subtitles, output_path)
    else:
        save_srt(subtitles, output_path)


def save_report(report: dict[str, Any], output_path: str) -> None:
    _write_text_atomic(output_path, json.dumps(report, ensure_ascii=False, indent=2))
    logger.info(f"已保存对齐报告到 {output_path}")
