from __future__ import annotations

import json
import os
import tempfile
import unittest

from scriptdirector.align import align_and_correct
from scriptdirector.config import Settings, load_config, save_config
from scriptdirector.logging_setup import setup_logging
from scriptdirector.normalize import fold_text
from scriptdirector.script import LineKind, parse_script
from scriptdirector.subtitles import (
    parse_json,
    parse_lrc,
    parse_srt,
    save_lrc,
    save_srt,
)
from scriptdirector.timeline import normalize_timeline
from scriptdirector.types import AsrSegment, Subtitle


class ScriptParserTest(unittest.TestCase):
    def test_drops_title_and_stage_directions(self):
        text = """「テスト用のタイトルボイス」

（SE：歩く音）
おい、そこのお前だよ
お前の母ちゃん（いんキャ）……でべそ～！
（落ち着いて）つまりまあ、そういうことだ。
"""
        lines = parse_script(text)
        dialogue = [line.display for line in lines if line.kind == LineKind.DIALOGUE]
        self.assertEqual(
            dialogue,
            [
                "おい、そこのお前だよ",
                "お前の母ちゃん……でべそ～！",
                "つまりまあ、そういうことだ。",
            ],
        )
        self.assertFalse(any("SE" in line.display for line in lines))

    def test_short_sentences_keep_terminal_marks_together(self):
        lines = parse_script("えっ！？そうなのか？", short_sentences=True)
        dialogue = [line.display for line in lines if line.kind == LineKind.DIALOGUE]
        self.assertEqual(dialogue, ["えっ！？", "そうなのか？"])


class NormalizeTest(unittest.TestCase):
    def test_full_width_and_kana(self):
        self.assertEqual(fold_text("テスト！ＡＢＣ、１２３").text, "てすとabc123")
        self.assertEqual(fold_text("ヴァイオリン").text, "ゔぁいおりん")
        self.assertEqual(fold_text("ｶﾞｯﾂﾎﾟｰｽﾞ").text, "がっつぽーず")


class AlignmentTest(unittest.TestCase):
    def setUp(self):
        setup_logging(console=False, file=False, clear_existing=True)
        self.settings = Settings()

    def _align(self, script_text, segments, mode="asr"):
        lines = parse_script(script_text)
        return align_and_correct(
            lines, segments, self.settings, mode=mode, total_duration=10.0
        )

    def test_corrects_dictation_errors(self):
        script = """「テスト用のタイトルボイス」
そこの陰キャ（いんキャ）。
なにせ俺は機嫌が悪いんだ。
"""
        segments = [
            AsrSegment(0, "そこの陰気や", 0.0, 1.0),
            AsrSegment(1, "何して俺は機嫌が悪いんだ", 1.0, 2.0),
        ]
        result = self._align(script, segments)
        self.assertEqual(
            [subtitle.text for subtitle in result.subtitles],
            ["そこの陰キャ。", "なにせ俺は機嫌が悪いんだ。"],
        )
        self.assertEqual(result.stats.unmatched, 0)

    def test_keeps_unmatched_asr(self):
        script = "「テスト用のタイトルボイス」\nこんにちは。\n"
        segments = [
            AsrSegment(0, "こんにちは", 0.0, 1.0),
            AsrSegment(1, "ご視聴ありがとうございました", 1.0, 2.0),
        ]
        result = self._align(script, segments)
        self.assertEqual(result.segments[1].status, "unmatched")
        self.assertEqual(result.segments[1].corrected, "ご視聴ありがとうございました")

    def test_line_split_across_segments(self):
        script = "お前の母ちゃん……でべそ～！\n"
        segments = [
            AsrSegment(0, "お前の母ちゃん", 0.0, 1.0),
            AsrSegment(1, "でべそ～", 1.0, 2.0),
        ]
        result = self._align(script, segments)
        joined = "".join(subtitle.text for subtitle in result.subtitles)
        self.assertEqual(joined, "お前の母ちゃん……でべそ～！")

    def test_script_mode_has_no_negative_times(self):
        script = "「テスト用のタイトルボイス」\nこんにちは。\nさようなら。\n"
        segments = [AsrSegment(0, "こんにちは", 2.0, 3.0)]
        result = self._align(script, segments, mode="script")
        self.assertTrue(result.subtitles)
        for subtitle in result.subtitles:
            self.assertGreaterEqual(subtitle.start, 0)
            self.assertGreater(subtitle.end, subtitle.start)


class TimelineTest(unittest.TestCase):
    def test_clamps_and_removes_overlap(self):
        subtitles = [
            Subtitle("a", -1.0, 1.0),
            Subtitle("b", 0.5, 0.5),
            Subtitle("c", 1.0, 0.1),
        ]
        result = normalize_timeline(subtitles, total_duration=5.0, min_duration=0.2)
        self.assertEqual(len(result), 3)
        for subtitle in result:
            self.assertGreaterEqual(subtitle.start, 0)
            self.assertGreater(subtitle.end, subtitle.start)
        for previous, current in zip(result, result[1:]):
            self.assertLessEqual(previous.end, current.start + 1e-6)


class ConfigTest(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "config.ini")
            settings = Settings(
                model="model",
                lang="zh",
                device="cpu",
                compute="int8",
                min_segment_similarity=0.4,
            )
            save_config(settings, path)
            loaded = load_config(path)
            self.assertEqual(loaded.model, "model")
            self.assertEqual(loaded.lang, "zh")
            self.assertEqual(loaded.device, "cpu")
            self.assertEqual(loaded.compute, "int8")
            self.assertAlmostEqual(loaded.min_segment_similarity, 0.4)


class SubtitleIoTest(unittest.TestCase):
    def test_srt_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "test.srt")
            save_srt(
                [Subtitle("こんにちは", 0.0, 1.5), Subtitle("さようなら", 2.0, 3.25)],
                path,
            )
            segments = parse_srt(path)
            self.assertEqual(len(segments), 2)
            self.assertEqual(segments[0].text, "こんにちは")
            self.assertAlmostEqual(segments[0].start, 0.0)
            self.assertAlmostEqual(segments[1].end, 3.25)

    def test_lrc_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "test.lrc")
            save_lrc(
                [Subtitle("こんにちは", 0.0, 1.5), Subtitle("さようなら", 2.0, 3.25)],
                path,
            )
            segments = parse_lrc(path)
            self.assertEqual(len(segments), 2)
            self.assertEqual(segments[0].text, "こんにちは")
            self.assertAlmostEqual(segments[0].start, 0.0)
            self.assertAlmostEqual(segments[1].start, 2.0)

    def test_json_with_words(self):
        data = {
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "text": "こんにちは",
                    "words": [
                        {"word": "こん", "start": 0.0, "end": 0.4},
                        {"word": "にちは", "start": 0.4, "end": 1.0},
                    ],
                }
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "test.json")
            with open(path, "w", encoding="utf-8") as file:
                json.dump(data, file, ensure_ascii=False)
            segments = parse_json(path)
            self.assertEqual(len(segments), 1)
            self.assertEqual(segments[0].words[1].text, "にちは")


if __name__ == "__main__":
    unittest.main()
