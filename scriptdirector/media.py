from __future__ import annotations

import os
import shutil
import subprocess

from .logging_setup import logger
from .paths import app_dir

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".webm",
    ".ts",
    ".mts",
    ".m2ts",
    ".flv",
    ".wmv",
    ".3gp",
    ".mpeg",
}

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"}


def is_video_file(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in VIDEO_EXTENSIONS


def is_audio_file(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in AUDIO_EXTENSIONS


def find_ffmpeg() -> str | None:
    local_exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    candidates = [os.path.join(app_dir(), "ffmpeg", local_exe)]
    # 打包后 __file__ 位于 _internal 下，保留该查找位置以兼容旧包结构
    legacy_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    legacy_path = os.path.join(legacy_dir, "ffmpeg", local_exe)
    if os.path.normcase(os.path.normpath(legacy_path)) != os.path.normcase(
        os.path.normpath(candidates[0])
    ):
        candidates.append(legacy_path)
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return shutil.which("ffmpeg")


def ensure_ffmpeg_in_path() -> str | None:
    ffmpeg_path = find_ffmpeg()
    if ffmpeg_path is None:
        return None

    ffmpeg_dir = os.path.dirname(ffmpeg_path)
    normalized_dir = os.path.normcase(os.path.normpath(ffmpeg_dir))
    path_dirs = os.environ.get("PATH", "").split(os.pathsep)
    if not any(
        os.path.normcase(os.path.normpath(directory)) == normalized_dir
        for directory in path_dirs
        if directory
    ):
        os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")

    return ffmpeg_path


def extract_audio_from_video(
    video_path: str, output_path: str, sample_rate: int = 16000
) -> str:
    ffmpeg_path = find_ffmpeg()
    if ffmpeg_path is None:
        raise RuntimeError(
            "未找到 ffmpeg。请将 ffmpeg 放入项目根目录的 ffmpeg/ 文件夹，"
            "或将其添加到系统 PATH 环境变量中。"
        )
    command = [
        ffmpeg_path,
        "-y",
        "-i",
        video_path,
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        output_path,
    ]
    logger.info(f"正在从视频提取音频: {os.path.basename(video_path)}")
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg 音频提取失败: {result.stderr.strip()}")
    if not os.path.exists(output_path):
        raise RuntimeError(f"ffmpeg 未生成输出文件: {output_path}")
    logger.info(f"音频提取完成: {output_path}")
    return output_path
