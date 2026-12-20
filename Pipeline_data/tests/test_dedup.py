"""Kiểm thử lọc trùng không tải model hoặc audio ngoài."""

import unicodedata
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from dedup import deduplicate


class DedupTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.rng = np.random.default_rng(1324)
        self.tone = self.rng.normal(0, 0.06, 44100)
        self.text = "Những ngày đầu đông ở thành phố, trời rất lạnh."

    def row(self, uid, x=None, **kw):
        f = self.tmp / (uid + ".wav")
        x = self.tone if x is None else x
        sf.write(f, x, 22050)
        r = dict(
            id=uid,
            wav=str(f),
            speaker_id=7,
            source_sha=uid,
            audio_sha=uid,
            split="train",
            cer=0.02,
            similarity=0.7,
            text=self.text,
            duration=2.0,
        )
        r.update(kw)
        return r

    def test_wave_and_hash_priority(self):
        # Lệch 140 mẫu, khác biên độ và thêm nhiễu.
        z = np.roll(self.tone, 140) * 0.47 + self.rng.normal(0, 0.001, 44100)
        a = self.row("a", z)
        b = self.row("b", cer=0.01)
        c = self.row("c", text="Câu hoàn toàn khác.", audio_sha="b")
        d = self.row("d", self.rng.normal(0, 0.06, 44100))
        expect = {"a": "duplicate_wave", "c": "duplicate_hash"}
        self.assertEqual(deduplicate([a, b, c, d]), expect)
        self.assertEqual(deduplicate([d, c, a, b]), expect)

    def test_near_text_conflicts_across_speakers(self):
        a = self.row("a", text=self.text.replace("ngày", "ngời"), speaker_id=8)
        b = self.row("b", -self.tone)
        self.assertEqual(deduplicate([a, b]), {"a": "speaker_conflict", "b": "speaker_conflict"})

    def test_val_leak_prevention(self):
        a = self.row("a")
        b = self.row("b", split="val", source_sha="a", text="Một dòng khác.")
        c = self.row(
            "c",
            self.rng.normal(0, 0.06, 44100),
            split="val",
            speaker_id=8,
            text=unicodedata.normalize("NFD", self.text.upper().replace(",", "")),
        )
        d = self.row("d", split="val", similarity=0.99, cer=0.0, audio_sha="a")
        self.assertEqual(
            deduplicate([d, c, b, a]),
            {"b": "val_source_overlap", "c": "val_text_overlap", "d": "duplicate_hash"},
        )

    def test_distinct_readings_and_schema(self):
        a = self.row("a")
        b = self.row("b", self.rng.normal(0, 0.06, 44100), speaker_id=8)
        self.assertEqual(deduplicate([a, b]), {})
        self.assertEqual(deduplicate([]), {})
        with self.assertRaises(ValueError):
            deduplicate([a, a])
        with self.assertRaises(ValueError):
            deduplicate([dict(b, source_sha="")])


if __name__ == "__main__":
    unittest.main()
