from __future__ import annotations

import importlib.util
import multiprocessing
import os
import queue
import sys
import traceback
from typing import Optional

from .config import Settings
from .logging_setup import logger, setup_logging, setup_subprocess_logging
from .media import ensure_ffmpeg_in_path
from .paths import resolve_app_path
from .process import kill_process_tree
from .types import AsrSegment, Word

PROGRESS_TRANSCRIBE_MAX = 80
PROCESS_EXIT_TIMEOUT = 10

ASR_MODULES = ("stable_whisper", "faster_whisper")


def transcription_supported() -> bool:
    """检测当前环境是否包含 Whisper 转录模块（lite 构建不含）。"""
    for module in ASR_MODULES:
        try:
            if importlib.util.find_spec(module) is None:
                return False
        except (ImportError, ValueError):
            return False
    return True


def _transcribe_worker(
    audio_path: str,
    model_path: str,
    language: str,
    device: str,
    compute_type: str,
    beam_size: int,
    vad_filter: bool,
    vad_parameters: dict,
    verbose: Optional[bool],
    progress_queue: Optional[multiprocessing.Queue],
    log_queue: Optional[multiprocessing.Queue],
    result_queue: multiprocessing.Queue,
) -> None:
    try:
        # 窗口化打包的子进程没有控制台，stdout/stderr 为 None，
        # 会导致 tqdm 等库写入失败
        if sys.stdout is None:
            sys.stdout = open(os.devnull, "w", encoding="utf-8")
        if sys.stderr is None:
            sys.stderr = open(os.devnull, "w", encoding="utf-8")

        if log_queue is not None:
            setup_subprocess_logging(log_queue)
        else:
            setup_logging(console=True, file=False, clear_existing=True)
        ensure_ffmpeg_in_path()

        import stable_whisper
        from faster_whisper import decode_audio

        def progress_callback(processed: float, total: float) -> None:
            if progress_queue is not None and total > 0:
                progress_queue.put(
                    int(min(processed / total, 1.0) * PROGRESS_TRANSCRIBE_MAX)
                )

        logger.info("正在加载模型...")
        model = stable_whisper.load_faster_whisper(
            model_path, device=device, compute_type=compute_type
        )
        logger.info(f"模型加载完成：{model_path}")

        # 提前用 PyAV 解码，避免 stable-ts 在静音对齐阶段调用外部 ffmpeg
        audio = decode_audio(audio_path, sampling_rate=16000)

        result = model.transcribe(
            audio,
            language=language,
            word_timestamps=True,
            beam_size=beam_size,
            vad_filter=vad_filter,
            vad_parameters=vad_parameters if vad_filter else None,
            progress_callback=progress_callback,  # type: ignore[call-arg]
            verbose=verbose,  # type: ignore[call-arg]
        )

        segments: list[dict] = []
        for segment in result.segments:
            words: list[dict] = []
            for word in segment.words or []:
                text = (word.word or "").strip()
                if not text:
                    continue
                words.append(
                    {
                        "text": text,
                        "start": float(word.start or 0.0),
                        "end": float(word.end or 0.0),
                    }
                )
            text = (segment.text or "").strip()
            if not text and words:
                text = "".join(word["text"] for word in words).strip()
            start = float(segment.start or 0.0)
            end = float(segment.end or 0.0)
            if end <= start and words:
                end = words[-1]["end"]
            if not text:
                continue
            segments.append({"text": text, "start": start, "end": end, "words": words})

        duration = (
            result.ori_dict.get("duration", 0.0) if hasattr(result, "ori_dict") else 0.0
        )
        try:
            duration = float(duration)
        except (TypeError, ValueError):
            duration = 0.0
        if duration <= 0 and segments:
            duration = segments[-1]["end"]

        if progress_queue is not None:
            progress_queue.put(PROGRESS_TRANSCRIBE_MAX)
        logger.info(f"转录完成：{len(segments)} 段，总时长 {duration:.2f} 秒。")
        result_queue.put(("ok", segments, duration))
    except Exception as error:
        message = f"转录子进程发生错误：{error}\n{traceback.format_exc()}"
        logger.error(message)
        result_queue.put(("error", message))


def transcribe_audio(
    audio_path: str,
    settings: Settings,
    model_path: Optional[str] = None,
    progress_queue: Optional[multiprocessing.Queue] = None,
    log_queue: Optional[multiprocessing.Queue] = None,
    verbose: Optional[bool] = False,
) -> tuple[list[AsrSegment], float]:
    model_path = model_path or settings.model
    if not model_path:
        raise ValueError("未配置 Whisper 模型路径。")
    model_path = resolve_app_path(model_path)

    result_queue: multiprocessing.Queue = multiprocessing.Queue()
    process = multiprocessing.Process(
        target=_transcribe_worker,
        args=(
            audio_path,
            model_path,
            settings.lang,
            settings.device,
            settings.compute,
            settings.beam_size,
            settings.vad_filter,
            settings.vad_parameters,
            verbose,
            progress_queue,
            log_queue,
            result_queue,
        ),
    )
    process.start()
    logger.info("已启动转录子进程。")

    try:
        while True:
            try:
                result = result_queue.get(timeout=1.0)
                break
            except queue.Empty:
                if not process.is_alive():
                    raise RuntimeError("转录子进程已退出，但没有返回结果。")
    except Exception as error:
        if process.is_alive():
            logger.error("转录子进程未返回结果，正在终止。")
            kill_process_tree(process.pid)
            process.join()
        raise RuntimeError(f"获取转录结果失败: {error}") from error

    process.join(timeout=PROCESS_EXIT_TIMEOUT)
    if process.is_alive():
        logger.warning("转录子进程未及时退出，强制终止。")
        kill_process_tree(process.pid)
        process.join()

    if not isinstance(result, tuple) or len(result) < 2:
        raise RuntimeError(f"无法识别的转录结果: {type(result)}")
    if result[0] == "error":
        message = str(result[1])
        if "cublas" in message.lower() or "cuda" in message.lower():
            message += (
                "\n提示：CUDA 运行库缺失或版本不匹配。"
                "请安装对应 CUDA/cuBLAS，或将 config.ini 中的 device 改为 cpu。"
            )
        raise RuntimeError(f"语音识别失败: {message}")

    raw_segments, duration = result[1], result[2]
    segments: list[AsrSegment] = []
    for index, raw in enumerate(raw_segments):
        segments.append(
            AsrSegment(
                index=index,
                text=raw["text"],
                start=raw["start"],
                end=raw["end"],
                words=[Word(**word) for word in raw["words"]],
            )
        )
    return segments, float(duration)
