from __future__ import annotations

import os
import sys

__all__ = ["app_dir", "app_path", "resolve_app_path"]


def app_dir() -> str:
    """程序所在目录：打包后为 exe 所在目录，源码运行为项目根目录。"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def app_path(*parts: str) -> str:
    return os.path.join(app_dir(), *parts)


def resolve_app_path(path: str) -> str:
    """相对路径按程序目录解析，绝对路径与 ~ 前缀原样展开。"""
    if not path:
        return path
    expanded = os.path.expanduser(path)
    if os.path.isabs(expanded):
        return os.path.normpath(expanded)
    return os.path.normpath(app_path(expanded))
