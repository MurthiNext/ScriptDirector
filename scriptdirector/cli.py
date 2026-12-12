from __future__ import annotations

import multiprocessing
import os
import queue
import threading
from typing import Optional

import click
from tqdm import tqdm

from .asr import transcription_supported
from .config import Settings, load_config, save_config
from .logging_setup import logger, setup_logging
from .media import is_audio_file, is_video_file
from .paths import app_path
from .pipeline import PipelineRequest, run_pipeline

_COMMON_KEYS = {"model", "lang", "device", "compute"}
_ADVANCED_KEYS = {
    "beam_size",
    "vad_filter",
    "vad_parameters",
    "default_duration",
    "min_segment_coverage",
    "min_segment_similarity",
    "min_line_coverage",
    "min_line_similarity",
    "max_insert_chars",
    "min_duration",
    "max_duration",
    "boundary_snap_chars",
}


@click.group(invoke_without_command=True)
@click.pass_context
def cli(context: click.Context) -> None:
    """Script Director：用台本校正 ASR 结果。"""
    if context.invoked_subcommand is None:
        click.echo(context.get_help())


@cli.command(name="help", short_help="显示命令帮助。")
@click.argument("command_name", required=False, type=str)
def help_command(command_name: Optional[str] = None) -> None:
    if command_name:
        command = cli.commands.get(command_name)
        if command is None:
            click.echo(f"错误：未知命令 '{command_name}'")
            return
        with click.Context(command) as context:
            click.echo(command.get_help(context))
    else:
        click.echo(cli.get_help(click.Context(cli)))


@cli.command(name="init", short_help="初始化配置文件。")
def init_config() -> None:
    config_path = app_path("config.ini")
    if os.path.exists(config_path):
        overwrite = input("配置文件已存在，是否覆盖？(y/n): ").strip().lower()
        if overwrite != "y":
            click.echo("已取消初始化。")
            return

    settings = Settings()
    click.echo("基础配置：")
    settings.model = input("Faster Whisper 模型路径: ").strip()
    settings.lang = input("语言代码（ja/zh/en 等）: ").strip() or "ja"
    settings.device = input("设备（cuda/cpu）: ").strip() or "cuda"
    settings.compute = input("计算类型（float16/int8 等）: ").strip() or "float16"

    click.echo("高级配置（直接回车使用默认值）：")
    advanced_fields = [
        "beam_size",
        "vad_filter",
        "vad_parameters",
        "default_duration",
        "min_segment_coverage",
        "min_segment_similarity",
        "min_line_coverage",
        "min_line_similarity",
        "max_insert_chars",
        "min_duration",
        "max_duration",
        "boundary_snap_chars",
    ]
    for name in advanced_fields:
        default = getattr(settings, name)
        value = input(f"{name}（默认 {default!r}）: ").strip()
        if not value:
            continue
        setattr(settings, name, _convert_value(name, value, default))

    save_config(settings, config_path)
    click.echo(f"配置文件已保存：{config_path}")


def _convert_value(name: str, value: str, default):
    from .config import parse_advanced_value

    return parse_advanced_value(name, value, default)


@cli.command(name="config", short_help="修改配置项，格式：key=value")
@click.argument("key_value", type=str)
def modify_config(key_value: str) -> None:
    config_path = app_path("config.ini")
    if not os.path.exists(config_path):
        raise click.ClickException("配置文件不存在，请先运行 init 命令。")
    if "=" not in key_value:
        raise click.ClickException("参数格式应为 key=value")
    key, value = (part.strip() for part in key_value.split("=", 1))
    if not key or not value:
        raise click.ClickException("键和值不能为空")

    settings = load_config(config_path)
    if key not in _COMMON_KEYS and key not in _ADVANCED_KEYS:
        raise click.ClickException(f"未知配置项：{key}")
    default = getattr(settings, key)
    setattr(settings, key, _convert_value(key, value, default))
    save_config(settings, config_path)
    click.echo(f"已更新配置项 {key} = {value}")


@cli.command(name="process", short_help="用台本校正 ASR 结果或生成字幕。")
@click.argument("input_str", type=str)
@click.option(
    "-t",
    "--type",
    "output_format",
    type=click.Choice(["srt", "lrc"], case_sensitive=False),
    default="srt",
    help="输出格式，默认 srt。",
)
@click.option("-n", "--name", type=str, default=None, help="输出文件名（不含扩展名）。")
@click.option(
    "-p",
    "--preprocess",
    is_flag=True,
    default=False,
    help="兼容旧参数；新版本始终清洗台本。",
)
@click.option(
    "-s",
    "--shorter",
    is_flag=True,
    default=False,
    help="仅台本字幕模式有效：按标点切分长句。",
)
@click.option(
    "--mode",
    type=click.Choice(["asr", "script"], case_sensitive=False),
    default="asr",
    help="asr=保留 ASR 分段并校正文本（默认）；script=一句台本一条字幕。",
)
@click.option(
    "--report",
    is_flag=True,
    default=False,
    help="在输出字幕旁生成 .report.json 对齐报告。",
)
def process_command(
    input_str: str,
    output_format: str,
    name: Optional[str],
    preprocess: bool,
    shorter: bool,
    mode: str,
    report: bool,
) -> None:
    """输入台本和 ASR 结果（或音频），生成校正后的字幕。

    \b
    示例：
        python cli.py process "audio.wav,script.txt"
        python cli.py process "script.txt,audio.srt" --report
        python cli.py process "script.txt,asr.json" --mode script -s
    """
    setup_logging(console=True, file=True)

    files = [
        os.path.abspath(part.strip()) for part in input_str.split(",") if part.strip()
    ]
    if len(files) != 2:
        raise click.UsageError("输入参数必须是两个文件路径，用英文逗号分隔。")

    script_path: Optional[str] = None
    media_path: Optional[str] = None
    asr_path: Optional[str] = None
    for path in files:
        if not os.path.isfile(path):
            raise click.FileError(path, f"文件不存在：{path}")
        extension = os.path.splitext(path)[1].lower()
        if extension == ".txt":
            script_path = path
        elif extension in (".srt", ".lrc", ".json"):
            asr_path = path
        elif is_audio_file(path) or is_video_file(path):
            media_path = path
        else:
            raise click.UsageError(f"无法识别文件类型：{path}")

    if not script_path:
        raise click.UsageError("未找到台本文件（.txt）。")
    if not media_path and not asr_path:
        raise click.UsageError("未找到音频/视频文件或 ASR 字幕文件。")
    if asr_path and media_path:
        click.echo("同时提供了 ASR 文件和音频，将优先使用 ASR 文件。")

    config_path = app_path("config.ini")
    settings = load_config(config_path)
    if media_path and not asr_path:
        if not transcription_supported():
            raise click.ClickException(
                "当前构建未包含 Whisper 转录模块（lite 版）："
                "请提供 ASR 文件，或到 GitHub Releases 下载 full 版。"
            )
        if not settings.model:
            raise click.ClickException("配置文件缺少模型路径，请先运行 init 命令。")

    mode = mode.lower()
    if mode == "asr" and shorter:
        click.echo("警告：asr 模式下短句参数无效，已忽略。")
        shorter = False
    if preprocess:
        click.echo("提示：新版本始终清洗标题、场外提示和行内注音，-p 已无额外作用。")

    source_path = asr_path or media_path
    assert source_path is not None
    output_dir = os.path.dirname(source_path)
    base_name = name or os.path.splitext(os.path.basename(source_path))[0]
    output_path = os.path.join(output_dir, f"{base_name}.{output_format.lower()}")
    report_path = f"{os.path.splitext(output_path)[0]}.report.json" if report else ""

    request = PipelineRequest(
        script_path=script_path,
        output_path=output_path,
        audio_path=media_path or "",
        asr_path=asr_path or "",
        output_format=output_format.lower(),
        mode=mode,
        short_sentences=shorter,
        report_path=report_path,
        settings=settings,
        verbose=False,
    )

    progress_queue = multiprocessing.Queue()
    request.progress_queue = progress_queue
    stop_event = threading.Event()
    progress_bar = tqdm(
        total=100, desc="Processing", unit="%", bar_format="{l_bar}{bar}| {n:.0f}/100"
    )

    def update_progress() -> None:
        while not stop_event.is_set():
            try:
                value = progress_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if value is None:
                break
            value = max(0, min(100, int(value)))
            if value > progress_bar.n:
                progress_bar.n = value
                progress_bar.refresh()

    progress_thread = threading.Thread(target=update_progress, daemon=True)
    progress_thread.start()

    try:
        result = run_pipeline(request)
    except Exception as error:
        logger.exception("处理失败")
        raise click.ClickException(str(error)) from error
    finally:
        stop_event.set()
        progress_queue.put(None)
        progress_thread.join(timeout=2)
        if progress_bar.n < 100:
            progress_bar.n = 100
            progress_bar.refresh()
        progress_bar.close()

    click.echo(f"字幕已生成：{output_path}")
    if report_path:
        click.echo(f"对齐报告：{report_path}")
    click.echo(
        f"匹配 {result.stats.matched} 段，部分匹配 {result.stats.partial} 段，"
        f"保留原 ASR {result.stats.unmatched} 段，未对齐台本 {result.stats.missing_lines} 行。"
    )


def main() -> None:
    cli()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
