from __future__ import annotations

import logging
import multiprocessing
import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Optional

import customtkinter as ctk

from scriptdirector.asr import transcription_supported
from scriptdirector.config import load_config
from scriptdirector.logging_setup import logger, setup_logging
from scriptdirector.paths import app_path
from scriptdirector.pipeline import PipelineRequest, run_pipeline
from scriptdirector.process import kill_process_tree

log_queue = multiprocessing.Queue()
progress_queue = multiprocessing.Queue()
command_queue: queue.Queue = queue.Queue()
result_queue: queue.Queue = queue.Queue()


def format_log_record(record: logging.LogRecord) -> str:
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s")
    return formatter.format(record)


def open_file_dialog(file_type: str, initial_dir: str = "") -> str:
    root = tk.Tk()
    root.withdraw()
    if file_type == "audio":
        path = filedialog.askopenfilename(
            title="选择音频或视频文件",
            initialdir=initial_dir,
            filetypes=[
                (
                    "媒体文件",
                    "*.wav *.mp3 *.flac *.m4a *.ogg *.aac *.mp4 *.mkv *.avi *.mov *.webm",
                ),
                ("音频文件", "*.wav *.mp3 *.flac *.m4a *.ogg *.aac"),
                ("视频文件", "*.mp4 *.mkv *.avi *.mov *.webm *.ts *.flv"),
            ],
        )
    elif file_type == "script":
        path = filedialog.askopenfilename(
            title="选择台本文件",
            initialdir=initial_dir,
            filetypes=[("文本文件", "*.txt")],
        )
    elif file_type == "subtitle":
        path = filedialog.askopenfilename(
            title="选择 ASR 字幕或 JSON",
            initialdir=initial_dir,
            filetypes=[
                ("ASR 文件", "*.srt *.lrc *.json"),
                ("字幕文件", "*.srt *.lrc"),
                ("JSON 文件", "*.json"),
            ],
        )
    elif file_type == "model":
        path = filedialog.askdirectory(title="选择模型文件夹", initialdir=initial_dir)
    else:
        path = ""
    root.destroy()
    return path


def processing_thread(app: "App") -> None:
    while not app.stop_event.is_set():
        try:
            request = command_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        if request is None:
            break
        try:
            result = run_pipeline(request)
            result_queue.put(("success", request.output_path, result.stats))
        except Exception as error:
            logger.exception("处理失败")
            result_queue.put(("error", str(error)))


class App(ctk.CTk):
    model_entry: ctk.CTkEntry
    model_button: ctk.CTkButton
    audio_entry: ctk.CTkEntry
    script_entry: ctk.CTkEntry
    name_entry: ctk.CTkEntry
    device_menu: ctk.CTkOptionMenu
    compute_menu: ctk.CTkOptionMenu

    def __init__(self) -> None:
        super().__init__()
        self.title("Script Director GUI")
        self.geometry("1400x760")
        self.resizable(False, False)

        self.config_path = app_path("config.ini")
        self.log_path = app_path("log.log")
        self.settings = load_config(self.config_path)
        self.asr_available = transcription_supported()

        setup_logging(
            console=False,
            file=False,
            log_queue=log_queue,
            log_file=self.log_path,
            clear_existing=True,
        )
        with open(self.log_path, "w", encoding="utf-8"):
            pass

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.default_font = ctk.CTkFont(family="Microsoft YaHei", size=13)
        self.button_font = ctk.CTkFont(family="Microsoft YaHei", size=14, weight="bold")
        self.log_font = ctk.CTkFont(family="Microsoft YaHei", size=12)

        self.is_processing = False
        self.stop_event = threading.Event()

        self.grid_columnconfigure(0, weight=0, minsize=520)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.left_frame = ctk.CTkFrame(self)
        self.left_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        self.left_frame.grid_propagate(False)
        self.left_frame.configure(width=520)
        self.left_frame.grid_columnconfigure(0, weight=0)
        self.left_frame.grid_columnconfigure(1, weight=1)
        self.left_frame.grid_columnconfigure(2, weight=0)

        self.right_frame = ctk.CTkFrame(self)
        self.right_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)

        row = 0
        row = self._add_entry_row(
            row, "模型路径：", "model", self.browse_model, is_dir=True
        )
        row = self._add_language_row(row)
        row = self._add_option_row(row, "设备类型：", "device", ["cuda", "cpu"])
        row = self._add_option_row(
            row,
            "计算类型：",
            "compute",
            ["float16", "int8_float16", "int8", "float32"],
        )

        separator = ctk.CTkFrame(self.left_frame, height=2, fg_color="gray")
        separator.grid(row=row, column=0, columnspan=3, padx=5, pady=10, sticky="ew")
        row += 1

        row = self._add_entry_row(row, "音频/视频：", "audio", self.browse_audio)
        row = self._add_entry_row(row, "台本文件：", "script", self.browse_script)

        subtitle_label = ctk.CTkLabel(
            self.left_frame,
            text="ASR 文件：",
            anchor="e",
            width=100,
            font=self.default_font,
        )
        subtitle_label.grid(row=row, column=0, padx=5, pady=5, sticky="e")
        self.subtitle_entry = ctk.CTkEntry(
            self.left_frame,
            font=self.default_font,
            placeholder_text="可选：SRT / LRC / 词级 JSON",
        )
        self.subtitle_entry.grid(row=row, column=1, padx=5, pady=5, sticky="ew")
        subtitle_button = ctk.CTkButton(
            self.left_frame,
            text="浏览",
            width=80,
            font=self.button_font,
            command=self.browse_subtitle,
        )
        subtitle_button.grid(row=row, column=2, padx=5, pady=5)
        row += 1

        self.mode_label = ctk.CTkLabel(
            self.left_frame,
            text="输出模式：",
            anchor="e",
            width=100,
            font=self.default_font,
        )
        self.mode_label.grid(row=row, column=0, padx=5, pady=5, sticky="e")
        self.mode_menu = ctk.CTkOptionMenu(
            self.left_frame,
            values=["校正 ASR", "台本字幕"],
            font=self.default_font,
            command=self.on_mode_change,
        )
        self.mode_menu.grid(row=row, column=1, padx=5, pady=5, sticky="w")
        self.mode_menu.set("校正 ASR")
        row += 1

        row = self._add_entry_row(row, "输出名称：", "name", None)

        self.type_label = ctk.CTkLabel(
            self.left_frame,
            text="输出格式：",
            anchor="e",
            width=100,
            font=self.default_font,
        )
        self.type_label.grid(row=row, column=0, padx=5, pady=5, sticky="e")
        self.type_menu = ctk.CTkOptionMenu(
            self.left_frame, values=["srt", "lrc"], width=120, font=self.default_font
        )
        self.type_menu.grid(row=row, column=1, padx=5, pady=5, sticky="w")
        self.type_menu.set("srt")
        row += 1

        self.short_sentences_var = tk.BooleanVar()
        self.short_sentences_check = ctk.CTkCheckBox(
            self.left_frame,
            text="短句模式（仅台本字幕模式有效）",
            variable=self.short_sentences_var,
            font=self.default_font,
        )
        self.short_sentences_check.grid(
            row=row, column=0, columnspan=3, padx=5, pady=8, sticky="w"
        )
        row += 1

        self.report_var = tk.BooleanVar(value=True)
        self.report_check = ctk.CTkCheckBox(
            self.left_frame,
            text="生成对齐报告（.report.json）",
            variable=self.report_var,
            font=self.default_font,
        )
        self.report_check.grid(
            row=row, column=0, columnspan=3, padx=5, pady=8, sticky="w"
        )
        row += 1

        self.start_button = ctk.CTkButton(
            self.left_frame,
            text="开始处理",
            width=150,
            height=35,
            font=self.button_font,
            command=self.start_processing,
        )
        self.start_button.grid(row=row, column=0, columnspan=3, padx=5, pady=10)

        self.progress_label = ctk.CTkLabel(
            self.right_frame, text="处理进度：", anchor="w", font=self.default_font
        )
        self.progress_label.pack(pady=(5, 0), padx=10, anchor="w")
        self.progress_bar = ctk.CTkProgressBar(self.right_frame)
        self.progress_bar.pack(pady=5, padx=10, fill="x")
        self.progress_bar.set(0)
        self.progress_text = ctk.CTkLabel(
            self.right_frame, text="0%", anchor="w", font=self.default_font
        )
        self.progress_text.pack(pady=(0, 10), padx=10, anchor="w")

        self.log_label = ctk.CTkLabel(
            self.right_frame, text="运行日志：", anchor="w", font=self.default_font
        )
        self.log_label.pack(pady=(10, 0), padx=10, anchor="w")
        self.log_text = ctk.CTkTextbox(
            self.right_frame, wrap="word", font=self.log_font
        )
        self.log_text.pack(pady=5, padx=10, fill="both", expand=True)

        self.thread = threading.Thread(
            target=processing_thread, args=(self,), daemon=True
        )
        self.thread.start()
        self.after(100, self.check_queues)
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.on_mode_change()
        self._load_settings()

        if not self.asr_available:
            self._set_transcription_state("disabled")
            self.model_entry.configure(placeholder_text="lite 版不含转录，无需模型")
            self.append_log(
                "提示：当前 lite 构建未包含 Whisper 转录，"
                "音频/视频输入需提供 ASR 文件。"
            )

    def _set_transcription_state(self, state: str) -> None:
        self.model_entry.configure(state=state)
        self.model_button.configure(state=state)
        self.device_menu.configure(state=state)
        self.compute_menu.configure(state=state)

    def _add_entry_row(self, row, label_text, attribute, command, is_dir=False):
        label = ctk.CTkLabel(
            self.left_frame,
            text=label_text,
            anchor="e",
            width=100,
            font=self.default_font,
        )
        label.grid(row=row, column=0, padx=5, pady=5, sticky="e")
        entry = ctk.CTkEntry(self.left_frame, font=self.default_font)
        entry.grid(row=row, column=1, padx=5, pady=5, sticky="ew")
        if command is not None:
            button = ctk.CTkButton(
                self.left_frame,
                text="浏览",
                width=80,
                font=self.button_font,
                command=command,
            )
            button.grid(row=row, column=2, padx=5, pady=5)
            setattr(self, f"{attribute}_button", button)
        setattr(self, f"{attribute}_entry", entry)
        return row + 1

    def _add_language_row(self, row):
        label = ctk.CTkLabel(
            self.left_frame,
            text="语言代码：",
            anchor="e",
            width=100,
            font=self.default_font,
        )
        label.grid(row=row, column=0, padx=5, pady=5, sticky="e")
        self.language_menu = ctk.CTkOptionMenu(
            self.left_frame,
            values=["ja", "zh", "en", "ko", "fr", "de", "ru", "es"],
            font=self.default_font,
        )
        self.language_menu.grid(row=row, column=1, padx=5, pady=5, sticky="w")
        self.language_menu.set("ja")
        return row + 1

    def _add_option_row(self, row, label_text, attribute, values):
        label = ctk.CTkLabel(
            self.left_frame,
            text=label_text,
            anchor="e",
            width=100,
            font=self.default_font,
        )
        label.grid(row=row, column=0, padx=5, pady=5, sticky="e")
        menu = ctk.CTkOptionMenu(self.left_frame, values=values, font=self.default_font)
        menu.grid(row=row, column=1, padx=5, pady=5, sticky="w")
        menu.set(values[0])
        setattr(self, f"{attribute}_menu", menu)
        return row + 1

    def _load_settings(self) -> None:
        if self.settings.model:
            self.model_entry.insert(0, self.settings.model)
        if self.settings.lang:
            self.language_menu.set(self.settings.lang)
        if self.settings.device:
            self.device_menu.set(self.settings.device)
        if self.settings.compute:
            self.compute_menu.set(self.settings.compute)

    def on_mode_change(self, value: Optional[str] = None) -> None:
        mode = self.mode_menu.get()
        if mode == "台本字幕":
            self.short_sentences_check.configure(state="normal")
        else:
            self.short_sentences_check.configure(state="disabled")
            self.short_sentences_var.set(False)

    def browse_audio(self) -> None:
        initial_dir = (
            os.path.dirname(self.audio_entry.get()) if self.audio_entry.get() else ""
        )
        path = open_file_dialog("audio", initial_dir)
        if path:
            self.audio_entry.delete(0, "end")
            self.audio_entry.insert(0, os.path.abspath(path))

    def browse_script(self) -> None:
        initial_dir = (
            os.path.dirname(self.script_entry.get()) if self.script_entry.get() else ""
        )
        path = open_file_dialog("script", initial_dir)
        if path:
            self.script_entry.delete(0, "end")
            self.script_entry.insert(0, os.path.abspath(path))

    def browse_subtitle(self) -> None:
        initial_dir = (
            os.path.dirname(self.subtitle_entry.get())
            if self.subtitle_entry.get()
            else ""
        )
        path = open_file_dialog("subtitle", initial_dir)
        if path:
            self.subtitle_entry.delete(0, "end")
            self.subtitle_entry.insert(0, os.path.abspath(path))

    def browse_model(self) -> None:
        initial_dir = self.model_entry.get() if self.model_entry.get() else ""
        path = open_file_dialog("model", initial_dir)
        if path:
            if not os.path.exists(os.path.join(path, "model.bin")):
                messagebox.showerror(
                    "错误", "模型路径无效，该路径下未找到 model.bin 文件。"
                )
                return
            self.model_entry.delete(0, "end")
            self.model_entry.insert(0, os.path.abspath(path))

    def _value(self, entry) -> str:
        text = entry.get().strip()
        return os.path.abspath(text) if text else ""

    def start_processing(self) -> None:
        if self.is_processing:
            self.append_log("错误：已有任务正在处理，请等待完成。")
            return
        with open(self.log_path, "w", encoding="utf-8"):
            pass
        self.log_text.delete("1.0", "end")

        script = self._value(self.script_entry)
        audio = self._value(self.audio_entry)
        subtitle = self._value(self.subtitle_entry)
        model_path = self._value(self.model_entry)
        output_format = self.type_menu.get().lower()
        output_name = self.name_entry.get().strip()
        mode = "script" if self.mode_menu.get() == "台本字幕" else "asr"
        short_sentences = self.short_sentences_var.get() and mode == "script"
        report = self.report_var.get()

        if not script:
            self.append_log("错误：请填写台本文件路径")
            return
        if not subtitle and not audio:
            self.append_log("错误：请填写音频/视频文件或 ASR 文件")
            return
        if not subtitle:
            if not self.asr_available:
                message = (
                    "当前 lite 构建未包含 Whisper 转录模块。\n"
                    "请提供 ASR 文件（SRT / LRC / JSON），或到 GitHub Releases 下载 full 版。"
                )
                self.append_log(
                    "错误：lite 构建不支持内置转录，请提供 ASR 文件或改用 full 版。"
                )
                messagebox.showwarning("lite 版本", message)
                return
            if not model_path:
                self.append_log("错误：听写模式需要模型路径")
                return
            if not os.path.exists(os.path.join(model_path, "model.bin")):
                self.append_log("错误：模型路径无效，该路径下未找到 model.bin 文件。")
                return

        source = subtitle or audio
        output_dir = os.path.dirname(source)
        base_name = output_name or os.path.splitext(os.path.basename(source))[0]
        output_path = os.path.join(output_dir, f"{base_name}.{output_format}")
        report_path = (
            f"{os.path.splitext(output_path)[0]}.report.json" if report else ""
        )

        settings = load_config(self.config_path)
        settings.model = model_path or settings.model
        settings.lang = self.language_menu.get()
        settings.device = self.device_menu.get()
        settings.compute = self.compute_menu.get()

        request = PipelineRequest(
            script_path=script,
            output_path=output_path,
            audio_path=audio,
            asr_path=subtitle,
            output_format=output_format,
            mode=mode,
            short_sentences=short_sentences,
            report_path=report_path,
            settings=settings,
            verbose=False,
            log_queue=log_queue,
            progress_queue=progress_queue,
        )

        logger.info(f"""
========== 当前配置 ==========
模型： {model_path or '(使用 ASR 文件，无需模型)'}
语言： {settings.lang}
设备： {settings.device}
计算类型： {settings.compute}
输出模式： {'校正 ASR' if mode == 'asr' else '台本字幕'}
台本文件： {script}
ASR 文件： {subtitle or '(使用音频转录)'}
音频文件： {audio or '(无)'}
输出名称： {output_name or '(自动生成)'}
输出格式： {output_format}
短句模式： {short_sentences}
对齐报告： {bool(report_path)}
==============================""")

        self.is_processing = True
        self.progress_bar.set(0)
        self.progress_text.configure(text="0%")
        command_queue.put(request)

    def append_log(self, message: str) -> None:
        self.log_text.insert("end", message + "\n")
        self.log_text.see("end")

    def check_queues(self) -> None:
        try:
            while True:
                item = log_queue.get_nowait()
                if isinstance(item, logging.LogRecord):
                    message = format_log_record(item)
                    self.append_log(message)
                    try:
                        with open(self.log_path, "a", encoding="utf-8") as file:
                            file.write(message + "\n")
                    except OSError:
                        pass
                else:
                    self.append_log(str(item))
        except queue.Empty:
            pass

        try:
            while True:
                progress = progress_queue.get_nowait()
                self.progress_bar.set(progress / 100.0)
                self.progress_text.configure(text=f"{progress}%")
                if progress == 100:
                    self.is_processing = False
        except queue.Empty:
            pass

        try:
            message = result_queue.get_nowait()
            if message[0] == "success":
                self.is_processing = False
                self.progress_bar.set(1.0)
                self.progress_text.configure(text="100%")
                stats = message[2]
                summary = (
                    f"匹配 {stats.matched} 段，部分匹配 {stats.partial} 段，"
                    f"保留原 ASR {stats.unmatched} 段，未对齐台本 {stats.missing_lines} 行。"
                )
                self.append_log(f"成功生成字幕：{message[1]}")
                self.append_log(summary)
                messagebox.showinfo("完成", f"字幕已生成：{message[1]}\n{summary}")
            elif message[0] == "error":
                self.is_processing = False
                self.append_log(f"错误：{message[1]}")
                messagebox.showerror("错误", f"处理失败：{message[1]}")
        except queue.Empty:
            pass

        self.after(100, self.check_queues)

    def on_closing(self) -> None:
        self.stop_event.set()
        if self.is_processing:
            if not messagebox.askyesno(
                "确认退出", "正在处理中，强制退出可能导致字幕不完整。\n确定要退出吗？"
            ):
                return
            for child in multiprocessing.active_children():
                child.terminate()
            for child in multiprocessing.active_children():
                child.join(timeout=1)
            try:
                kill_process_tree(os.getpid())
            except Exception:
                pass
        os._exit(0)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    app = App()
    app.mainloop()
