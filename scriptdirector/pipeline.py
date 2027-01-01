from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Optional

from .align import align_and_correct
from .asr import transcribe_audio, transcription_supported
from .config import Settings
from .logging_setup import logger
from .media import extract_audio_from_video, is_video_file
from .script import parse_script
from .subtitles import parse_subtitle, read_text, save_report, save_subtitles
from .types import CorrectionResult, LineKind

PROGRESS_ALIGN_START = 80
PROGRESS_ALIGN_END = 95
PROGRESS_DONE = 100


@dataclass
class PipelineRequest:
    script_path: str
    output_path: str
    audio_path: str = ""
    asr_path: str = ""
    output_format: str = "srt"
    mode: str = "asr"
    short_sentences: bool = False
    report_path: str = ""
    settings: Settings = field(default_factory=Settings)
    verbose: Optional[bool] = True
    log_queue: Optional[Any] = None
    progress_queue: Optional[Any] = None


def _progress(request: PipelineRequest, value: int) -> None:
    if request.progress_queue is not None:
        request.progress_queue.put(value)


def _build_report(request: PipelineRequest, result: CorrectionResult) -> dict:
    stats = result.stats
    return {
        "mode": request.mode,
        "script_path": os.path.abspath(request.script_path),
        "asr_path": os.path.abspath(request.asr_path) if request.asr_path else "",
        "audio_path": os.path.abspath(request.audio_path) if request.audio_path else "",
        "stats": {
            "segments": stats.segments,
            "matched": stats.matched,
            "partial": stats.partial,
            "unmatched": stats.unmatched,
            "empty": stats.empty,
            "missing_lines": stats.missing_lines,
            "script_lines": stats.script_lines,
        },
        "segments": [
            {
                "index": segment.index,
                "start": round(segment.start, 3),
                "end": round(segment.end, 3),
                "status": segment.status,
                "coverage": round(segment.coverage, 4),
                "similarity": round(segment.similarity, 4),
                "original": segment.original,
                "corrected": segment.corrected,
            }
            for segment in result.segments
        ],
        "missing_lines": result.missing_lines,
    }


def run_pipeline(request: PipelineRequest) -> CorrectionResult:
    script_text = read_text(request.script_path)
    short_sentences = request.short_sentences and request.mode == "script"
    lines = parse_script(script_text, short_sentences=short_sentences)
    dialogue_count = sum(line.kind == LineKind.DIALOGUE for line in lines)
    logger.info(
        f"台本解析完成：{len(lines)} 行，其中台词 {dialogue_count} 行，"
        f"短句模式 {'开启' if short_sentences else '关闭'}。"
    )

    temporary_audio = None
    total_duration: Optional[float] = None

    if request.asr_path:
        logger.info(f"使用已有 ASR 结果：{request.asr_path}")
        segments = parse_subtitle(request.asr_path, request.settings.default_duration)
        if segments:
            total_duration = max(segment.end for segment in segments)
        _progress(request, PROGRESS_ALIGN_START)
    elif request.audio_path:
        if not transcription_supported():
            raise RuntimeError(
                "当前构建未包含 Whisper 转录模块（lite 版）："
                "请提供 ASR 文件，或到 GitHub Releases 下载 full 版。"
            )
        audio_path = os.path.abspath(request.audio_path)
        if is_video_file(audio_path):
            logger.info(f"检测到视频文件，准备提取音频：{audio_path}")
            temp_dir = os.path.join(tempfile.gettempdir(), "opencode")
            os.makedirs(temp_dir, exist_ok=True)
            file_descriptor, temporary_audio = tempfile.mkstemp(
                suffix=".wav", dir=temp_dir
            )
            os.close(file_descriptor)
            try:
                extract_audio_from_video(audio_path, temporary_audio)
            except Exception as error:
                if os.path.exists(temporary_audio):
                    os.remove(temporary_audio)
                raise RuntimeError(f"视频音频提取失败: {error}") from error
            audio_path = temporary_audio

        try:
            segments, total_duration = transcribe_audio(
                audio_path,
                request.settings,
                progress_queue=request.progress_queue,
                log_queue=request.log_queue,
                verbose=request.verbose,
            )
        except Exception:
            if temporary_audio and os.path.exists(temporary_audio):
                try:
                    os.remove(temporary_audio)
                except OSError:
                    pass
            raise
    else:
        raise ValueError("必须提供音频/视频文件或已有 ASR 字幕文件。")

    _progress(request, PROGRESS_ALIGN_START)
    result = align_and_correct(
        lines,
        segments,
        request.settings,
        mode=request.mode,
        total_duration=total_duration,
    )
    _progress(request, PROGRESS_ALIGN_END)

    save_subtitles(result.subtitles, request.output_path, request.output_format)
    if request.report_path:
        save_report(_build_report(request, result), request.report_path)

    _progress(request, PROGRESS_DONE)
    logger.info(
        f"处理完成：{len(result.subtitles)} 条字幕，"
        f"{result.stats.matched} 段完全匹配，"
        f"{result.stats.partial} 段部分匹配，"
        f"{result.stats.unmatched} 段保留原 ASR。"
    )

    if temporary_audio and os.path.exists(temporary_audio):
        try:
            os.remove(temporary_audio)
        except OSError as error:
            logger.warning(f"临时音频清理失败：{error}")

    return result
