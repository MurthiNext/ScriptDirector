from __future__ import annotations

import os
import unittest

from scriptdirector.paths import app_dir, app_path, resolve_app_path


class PathsTest(unittest.TestCase):
    def test_app_dir_is_project_root_in_source(self):
        self.assertTrue(os.path.isfile(app_path("cli.py")))
        self.assertTrue(os.path.isfile(app_path("gui.py")))
        self.assertEqual(app_dir(), os.path.dirname(app_path("cli.py")))

    def test_app_path_joins_parts(self):
        joined = app_path("ffmpeg", "ffmpeg.exe")
        self.assertEqual(joined, os.path.join(app_dir(), "ffmpeg", "ffmpeg.exe"))

    def test_resolve_app_path_keeps_absolute(self):
        absolute = os.path.abspath(os.path.join("somewhere", "model"))
        self.assertEqual(resolve_app_path(absolute), os.path.normpath(absolute))

    def test_resolve_app_path_maps_relative_to_app_dir(self):
        self.assertEqual(
            resolve_app_path("./faster-whisper-large-v3-turbo"),
            app_path("faster-whisper-large-v3-turbo"),
        )

    def test_resolve_app_path_empty(self):
        self.assertEqual(resolve_app_path(""), "")


if __name__ == "__main__":
    unittest.main()
