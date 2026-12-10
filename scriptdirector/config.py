from __future__ import annotations

import configparser
import json
import os
from dataclasses import dataclass, field
from typing import Any

from .logging_setup import logger


@dataclass
class Settings:
    model: str = ""
    lang: str = "ja"
    device: str = "cuda"
    compute: str = "float16"
    beam_size: int = 5
    vad_filter: bool = False
    vad_parameters: dict = field(default_factory=dict)
    default_duration: float = 5.0
    min_segment_coverage: float = 0.35
    min_segment_similarity: float = 0.3
    min_line_coverage: float = 0.35
    min_line_similarity: float = 0.3
    max_insert_chars: int = 12
    min_duration: float = 0.2
    max_duration: float = 12.0
    boundary_snap_chars: int = 2


_COMMON_DEFAULTS = {
    "model": "",
    "lang": "ja",
    "device": "cuda",
    "compute": "float16",
}

_ADVANCED_DEFAULTS: dict[str, Any] = {
    "beam_size": 5,
    "vad_filter": False,
    "vad_parameters": {},
    "default_duration": 5.0,
    "min_segment_coverage": 0.35,
    "min_segment_similarity": 0.3,
    "min_line_coverage": 0.35,
    "min_line_similarity": 0.3,
    "max_insert_chars": 12,
    "min_duration": 0.2,
    "max_duration": 12.0,
    "boundary_snap_chars": 2,
}


def parse_advanced_value(key: str, content: str, default: Any) -> Any:
    try:
        if isinstance(default, bool):
            return content.strip().lower() in ("true", "1", "yes", "on")
        if isinstance(default, int):
            return int(content)
        if isinstance(default, float):
            return float(content)
        if isinstance(default, dict):
            return json.loads(content)
    except (ValueError, json.JSONDecodeError) as error:
        logger.warning(
            f"配置项 [advanced] {key} 的值 '{content}' 无效，使用默认值 {default!r}：{error}"
        )
        return default
    return content


def load_config(config_path: str = "config.ini") -> Settings:
    settings = Settings()
    if not os.path.exists(config_path):
        logger.warning(f"配置文件 {config_path} 不存在，使用默认配置。")
        return settings

    config = configparser.ConfigParser(interpolation=None)
    try:
        config.read(config_path, encoding="utf-8")
    except configparser.Error as error:
        logger.warning(f"配置文件读取失败，使用默认配置：{error}")
        return settings

    if config.has_section("common"):
        for key, default in _COMMON_DEFAULTS.items():
            if config.has_option("common", key):
                setattr(settings, key, config.get("common", key).strip())
            else:
                logger.warning(f"配置缺少 [common] {key}，使用默认值 {default!r}。")
    else:
        logger.warning("配置缺少 [common] 节，使用默认值。")

    if config.has_section("advanced"):
        for key, default in _ADVANCED_DEFAULTS.items():
            if config.has_option("advanced", key):
                value = parse_advanced_value(key, config.get("advanced", key), default)
                setattr(settings, key, value)
            else:
                logger.info(f"配置缺少 [advanced] {key}，使用默认值 {default!r}。")
    else:
        logger.info("配置缺少 [advanced] 节，使用默认值。")

    return settings


def save_config(settings: Settings, config_path: str) -> None:
    config = configparser.ConfigParser(interpolation=None)
    config["common"] = {
        "model": settings.model,
        "lang": settings.lang,
        "device": settings.device,
        "compute": settings.compute,
    }
    config["advanced"] = {
        "beam_size": str(settings.beam_size),
        "vad_filter": str(settings.vad_filter),
        "vad_parameters": json.dumps(settings.vad_parameters, ensure_ascii=False),
        "default_duration": str(settings.default_duration),
        "min_segment_coverage": str(settings.min_segment_coverage),
        "min_segment_similarity": str(settings.min_segment_similarity),
        "min_line_coverage": str(settings.min_line_coverage),
        "min_line_similarity": str(settings.min_line_similarity),
        "max_insert_chars": str(settings.max_insert_chars),
        "min_duration": str(settings.min_duration),
        "max_duration": str(settings.max_duration),
        "boundary_snap_chars": str(settings.boundary_snap_chars),
    }
    with open(config_path, "w", encoding="utf-8") as file:
        config.write(file)
