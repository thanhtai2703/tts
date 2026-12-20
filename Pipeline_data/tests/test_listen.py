"""Offline review page data and local WAV safety."""

import json
import re
import tempfile
import unittest
from pathlib import Path

from listen import write_review


class TestListen(unittest.TestCase):
    def test_page_and_empty_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            row = dict(id="42", speaker_id=7, text="Câu hỏi </script><b>Việt</b>",
                       wav_path="wavs/7/42.wav", raw_path="/private/path", similarity=0.521)
            path = write_review(Path(d), [row], [dict(speaker_id=7, speaker="Mẫu")])
            page = path.read_text(encoding="utf8")
            self.assertNotIn("/private/path", page)
            self.assertNotIn("</script><b>", page)
            payload = re.search(r'<script id="data" type="application/json">(.*?)</script>', page)
            self.assertEqual(json.loads(payload[1])["items"][0]["text"], row["text"])
            self.assertIn('"items":[]', write_review(d, [], []).read_text(encoding="utf8"))

    def test_unsafe_paths_and_duplicate_id(self):
        with tempfile.TemporaryDirectory() as d:
            for f in ("wavs/7/../../secret.wav", "https://example.org/a.wav", "/a.wav"):
                with self.assertRaises(ValueError):
                    write_review(d, [dict(id="1", wav_path=f)], [])
            with self.assertRaises(ValueError):
                write_review(d, [dict(id="1", wav_path="wavs/7/test.wav")] * 2, [])
