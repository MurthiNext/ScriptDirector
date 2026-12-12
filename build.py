"""构建 ScriptDirector 发布包。

用法：
    python build.py lite            # 无 Whisper 的轻量包
    python build.py full            # 含 CPU/GPU 转录的完整包，7z 分卷
    python build.py lite --no-archive

产物输出到 dist/：
    ScriptDirector-<版本>-win64-lite.7z
    ScriptDirector-<版本>-win64-full-<torch 标签>.7z.001/.002/...
    SHA256SUMS-<variant>.txt

full 包含 CUDA 运行库，体积超过 GitHub Release 单文件 2GiB 上限，
因此按 1.9GiB 自动分卷；打包前请先安装 requirements-full.txt。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys

from scriptdirector import __version__

VARIANTS = ("lite", "full")
VOLUME_SIZE = "1900m"

# full 构建需要显式声明的 ASR 依赖（与旧版 cli.spec / gui.spec 保持一致）
ASR_HIDDEN_IMPORTS = [
    "stable_whisper",
    "faster_whisper",
    "ctranslate2",
    "av",
    "onnxruntime",
    "tokenizers",
    "huggingface_hub",
]

# lite 构建排除整个 ASR 栈；asr.py 在函数体内延迟 import，
# PyInstaller 静态分析仍会跟踪到这些模块，必须用 excludes 剪掉
ASR_EXCLUDES = [
    "stable_whisper",
    "faster_whisper",
    "ctranslate2",
    "av",
    "onnxruntime",
    "tokenizers",
    "tiktoken",
    "huggingface_hub",
    "hf_xet",
    "openai_whisper",
    "whisper",
    "numba",
    "llvmlite",
    "torch",
    "torchaudio",
]

# rapidfuzz / tqdm 等包的可选集成会被静态分析顺带打进来，
# 本程序的代码路径运行时不会触达，lite 一并排除
OPTIONAL_EXCLUDES = [
    "numpy",
    "pandas",
    "scipy",
    "dateutil",
    "tzdata",
    "yaml",
    "Cython",
    "requests",
    "urllib3",
    "certifi",
    "charset_normalizer",
    "idna",
    "setuptools",
    "pkg_resources",
    "markupsafe",
]

SPEC_TEMPLATE = """\
# 由 build.py 生成，请勿手动编辑
# -*- mode: python ; coding: utf-8 -*-

a_cli = Analysis(
    ['__ENTRY_CLI__'],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=__HIDDEN__,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=__EXCLUDES__,
    noarchive=False,
    optimize=0,
)

a_gui = Analysis(
    ['__ENTRY_GUI__'],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=__HIDDEN__,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=__EXCLUDES__,
    noarchive=False,
    optimize=0,
)

pyz_cli = PYZ(a_cli.pure)
pyz_gui = PYZ(a_gui.pure)

exe_cli = EXE(
    pyz_cli,
    a_cli.scripts,
    [],
    exclude_binaries=True,
    name='cli',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

exe_gui = EXE(
    pyz_gui,
    a_gui.scripts,
    [],
    exclude_binaries=True,
    name='gui',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe_cli,
    exe_gui,
    a_cli.binaries,
    a_cli.datas,
    a_gui.binaries,
    a_gui.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='__PACKAGE__',
)
"""


def run_command(command: list[str], cwd: str | None = None) -> None:
    print("> " + " ".join(command))
    subprocess.run(command, cwd=cwd, check=True)


def torch_tag() -> str:
    """读取当前环境 torch 的本地带 CUDA 标签（如 cu129），无则为 cpu。"""
    try:
        import torch
    except ImportError as error:
        raise SystemExit(
            "full build requires torch: pip install -r requirements-full.txt"
        ) from error
    version = torch.__version__
    return version.split("+", 1)[1] if "+" in version else "cpu"


def find_7z() -> str:
    for name in ("7z", "7z.exe"):
        exe = shutil.which(name)
        if exe:
            return exe
    for path in (
        r"C:\Program Files\7-Zip\7z.exe",
        r"C:\Program Files (x86)\7-Zip\7z.exe",
    ):
        if os.path.isfile(path):
            return path
    raise SystemExit("7z not found; install 7-Zip first (e.g. scoop install 7zip)")


def render_spec(
    root: str, package_name: str, hidden: list[str], excludes: list[str]
) -> str:
    entry_cli = os.path.join(root, "cli.py").replace("\\", "/")
    entry_gui = os.path.join(root, "gui.py").replace("\\", "/")
    return (
        SPEC_TEMPLATE.replace("__ENTRY_CLI__", entry_cli)
        .replace("__ENTRY_GUI__", entry_gui)
        .replace("__PACKAGE__", package_name)
        .replace("__HIDDEN__", repr(hidden))
        .replace("__EXCLUDES__", repr(excludes))
    )


def build(variant: str, archive: bool) -> None:
    root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(root)

    package_name = f"ScriptDirector-{__version__}-win64-{variant}"
    if variant == "full":
        package_name += f"-{torch_tag()}"

    spec_dir = os.path.join("build", "specs")
    os.makedirs(spec_dir, exist_ok=True)
    spec_path = os.path.join(spec_dir, f"{variant}.spec")
    hidden = ASR_HIDDEN_IMPORTS if variant == "full" else []
    if variant == "lite":
        excludes = ASR_EXCLUDES + OPTIONAL_EXCLUDES
    else:
        excludes = []
    with open(spec_path, "w", encoding="utf-8") as file:
        file.write(render_spec(root, package_name, hidden, excludes))
    print(f"Wrote spec: {spec_path}")

    work_path = os.path.join("build", f"pyi-{variant}")
    run_command(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--distpath=dist",
            f"--workpath={work_path}",
            spec_path,
        ]
    )
    shutil.rmtree(work_path, ignore_errors=True)

    package_dir = os.path.join("dist", package_name)
    for name in ("config.ini", "LICENSE"):
        shutil.copy2(name, os.path.join(package_dir, name))
    print(f"Package ready: {package_dir}")

    if not archive:
        return

    archive_name = package_name + ".7z"
    for name in os.listdir("dist"):
        if name.startswith(archive_name):
            os.remove(os.path.join("dist", name))
    command = [find_7z(), "a", "-t7z"]
    if variant == "full":
        command.append(f"-v{VOLUME_SIZE}")
    command += [archive_name, package_name]
    run_command(command, cwd="dist")

    archives = [
        os.path.join("dist", name)
        for name in sorted(os.listdir("dist"))
        if name.startswith(archive_name)
    ]
    write_checksums(archives, variant)


def write_checksums(archives: list[str], variant: str) -> None:
    lines = []
    for path in archives:
        digest = hashlib.sha256()
        with open(path, "rb") as file:
            while chunk := file.read(1024 * 1024):
                digest.update(chunk)
        lines.append(f"{digest.hexdigest()}  {os.path.basename(path)}")
    checksum_path = os.path.join("dist", f"SHA256SUMS-{variant}.txt")
    with open(checksum_path, "w", encoding="utf-8", newline="\n") as file:
        file.write("\n".join(lines) + "\n")
    print("SHA256:")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build ScriptDirector release packages."
    )
    parser.add_argument("variant", choices=VARIANTS, help="package variant")
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="produce the package directory only, without 7z archives",
    )
    args = parser.parse_args()
    build(args.variant, archive=not args.no_archive)


if __name__ == "__main__":
    main()
