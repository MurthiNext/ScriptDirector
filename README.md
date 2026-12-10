# Script Director 台本校正 ASR

<div align=left>
   <img src="https://img.shields.io/github/v/release/MurthiNext/ScriptDirector">
   <img src="https://img.shields.io/badge/python-3.11%2B-blue">
   <img src="https://img.shields.io/github/license/MurthiNext/ScriptDirector">
   <img src="https://img.shields.io/github/downloads/MurthiNext/ScriptDirector/total">
   <img src="https://img.shields.io/github/stars/MurthiNext/ScriptDirector">
</div>

Script Director 用一份参考台本校正 ASR 结果：台本负责给出正确文案，ASR 负责给出分段与时间轴。程序会先清洗台本中的标题、场外提示、括号注音等非朗读内容，再把台本与 ASR 文本做字符级对齐，最后按 ASR 分段输出校正后的字幕。

## 下载与安装

从 [Releases](https://github.com/MurthiNext/ScriptDirector/releases/latest) 获取发布包，按需选择版本：

| 版本 | 适合 | 体积 |
| --- | --- | --- |
| `lite` | 已有 ASR 文件（SRT / LRC / 词级 JSON），只做台本校正 | 约 100 MB |
| `full-cuXXX` | 需要内置 Whisper 转录音频/视频（CPU 或 NVIDIA GPU） | 约 2 GB，7z 分卷 |

- full 是 7z 分卷（`.001` / `.002` / …），下载全部卷后用 7-Zip 解压 `.001`。
- lite 不含 Whisper：界面会禁用模型相关选项，音频/视频输入必须搭配 ASR 文件。
- 配置文件 `config.ini` 与日志 `log.log` 固定生成在程序目录（exe 同级），不受启动时工作目录影响。
- 下载后可用 Release 附带的 `SHA256SUMS.txt` 校验完整性。

### ffmpeg (full)

处理视频输入时需要 ffmpeg，程序按以下优先级查找：程序目录 `ffmpeg/` → 打包内部目录 → 系统 PATH。把 `ffmpeg.exe` 放进程序同级 `ffmpeg/` 文件夹即可；lite 只处理已有 ASR 文件，无需 ffmpeg。

### 模型 (full)

模型不随包分发，自行下载并解压：

- 速度优先：[faster-whisper-large-v3-turbo](https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2)
- 精度优先：[faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3)
- 其他尺寸：[Systran/faster-whisper-*](https://huggingface.co/Systran)

中国大陆可尝试 [HF-Mirror](https://hf-mirror.com/)。

把模型文件夹放到程序同级目录后，在 `config.ini` 中写相对路径即可（相对路径始终按程序目录解析）；也可以在 GUI 中用“浏览”直接选择模型文件夹：

```ini
[common]
model = ./faster-whisper-large-v3-turbo
```

CUDA 运行库已随 full 包附带；如遇 CUDA 相关报错，可将 `device` 改为 `cpu`。

## 从源码运行与构建

- Python 3.11+（当前开发环境为 3.12）
- 开发环境依赖见 `requirements.txt`；构建发布包用下述分文件：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

构建发布包（产物输出到 `dist/`，full 自动按 1.9 GiB 分卷并生成校验和）：

```bash
python build.py lite
python build.py full
```

- lite 建议在只装了 `requirements-lite.txt` 的干净环境中构建，`build.py` 会用 excludes 排除整个 ASR 栈。
- 推送 `v*` 标签会触发 GitHub Actions 自动构建两个变体并发布 Release。

## 对齐与校正流程

```text
台本 ──清洗──> 台词行（display / spoken）
ASR  ──归一化──> 字符序列 + 分段边界
                  │
                  ├─ 全局字符级对齐（定位大致对应关系）
                  ├─ 按台本行 / ASR 段分组（避免跨句漂移）
                  ├─ 组内局部对齐 + 边界修正
                  ├─ 按 ASR 分段重组文本
                  └─ 时间轴约束 + 输出 SRT/LRC + 报告
```

关键点：

- 匹配使用 `spoken`（去掉标点、符号、注音、场外提示后的可朗读文本），输出使用 `display`（清洗后的台本台词）。
- 字符级对齐基于 `rapidfuzz.distance.Levenshtein.opcodes`，对日语汉字/假名混写、ASR 同音错误有较好容忍度。
- 台本行与 ASR 段先建立分组，再在组内对齐，避免一句台本跨到很远的 ASR 段落。
- ASR 中多出来的句子会作为 `insert` 保留；台本中缺失的短句会按配置插入到相邻 ASR 段。
- 无法匹配的 ASR 段保留原文，状态记为 `unmatched`，不会强行替换成无关台本。

## 配置说明

```ini
[common]
model = ./faster-whisper-large-v3-turbo # Faster Whisper 模型文件夹，相对路径按程序目录解析
lang = ja # 语言代码，如 `ja`、`zh`、`en`
device = cuda # `cuda` 或 `cpu`
compute = float16 # `float16`、`int8` 等

[advanced]
beam_size = 5 # 束搜索宽度
vad_filter = False # Whisper VAD 设置
vad_parameters = {} # Whisper VAD 设置
default_duration = 5.0 # 插值或 LRC 末尾字幕的默认时长
min_segment_coverage = 0.35 # ASR 段被台本覆盖的最低比例，低于该值保留原 ASR
min_segment_similarity = 0.3 # ASR 段与台本片段的相似度门槛
min_line_coverage = 0.35 # 台本行被视为“未对齐”的门槛
min_line_similarity = 0.3 # # 台本行被视为“未对齐”的门槛
max_insert_chars = 12 # 允许补入 ASR 段的台本缺失字符数上限
min_duration = 0.2 # 字幕最小时长（秒）
max_duration = 12.0 # 字幕最大时长（秒）
boundary_snap_chars = 2 # 组内切分时向标点/行边界吸附的最大字符距离
```

## 已知限制

- 字符级对齐不是强制对齐；时间轴仍来自 ASR 分段，不会重新做声学对齐。
- 对完全无关的台本/ASR，程序会保留大量原 ASR 段并在报告中标记，而不是产生错误替换。
- 台本需要 UTF-8 编码；带 BOM 或 cp932 的常见字幕会尝试自动解码。
- LRC 只保存开始时间，结束时间由相邻条目推断。
- 输出模式为 `asr` 时，字幕条数由 ASR 分段决定；如果原 ASR 断句很差，可改用 `--mode script` 或先修正 ASR 分段。

## 许可证

[MIT License](LICENSE)

---

**Happy Subtitling!** 🎬
