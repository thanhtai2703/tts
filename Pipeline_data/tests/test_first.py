import unittest, tempfile, contextlib
from pathlib import Path
from unittest.mock import patch, Mock
import numpy as np
import soundfile as sf
import first, extra
from main import parse
from quality import process


class First(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_default(self):
        self.assertEqual(parse(["run"]).demucs, "always")
        self.assertNotEqual(parse(["run"]).name, "v1")

    def test_long(self):
        mix = self.root / "mix.wav"
        out = self.root / "out.wav"
        data = np.random.default_rng(0).normal(0, 0.03, (44100 * 15 + 1, 2)).astype("f")
        sf.write(mix, data, 44100, subtype="FLOAT")
        c = Mock()
        c._separate.side_effect = lambda a: a[::2, 0] * 0.5
        first.vocals(c, mix, out)
        self.assertEqual(c._separate.call_count, 3)
        np.testing.assert_allclose(sf.read(out)[0], data[::2, 0] * 0.5, atol=1e-7)

    def test_fail_closed(self):
        mix = self.root / "mix.wav"
        sf.write(mix, np.ones(44100) * 0.1, 22050)
        with (
            contextlib.chdir(self.root),
            patch("first.separate_file", side_effect=RuntimeError("test")),
            patch("legacy.p2_segment.segment") as vad,
        ):
            with self.assertRaises(RuntimeError):
                extra._worker(str(mix), 7, "podcast", extra.sha(mix), "", 2, "cpu", 0)
            vad.assert_not_called()

    def test_no_raw_filter(self):
        with self.assertRaisesRegex(ValueError, "Thiếu bước tách"):
            process([{}], 8, "podcast", self.root, None, [], "dominant")

    def test_archive_retranscribed(self):
        mix = self.root / "mix.wav"
        sf.write(mix, np.ones(66150) * 0.2, 22050)
        rows = [
            dict(id="old", text="bad", cer=1.0, ser=1.0, duration=3.0, wav=str(mix))
        ]
        text = "hôm nay chúng ta học về mạng máy tính"

        def infer(rows, model, batch):
            self.assertTrue(rows[0]["vocals_first"])
            self.assertAlmostEqual(sf.read(rows[0]["wav"])[0][0], 0.1, places=4)
            return {"old": text}

        with (
            patch("acoustic.Cleaner._separate", side_effect=lambda x: x / 2),
            patch("legacy.p3_transcribe.infer", side_effect=infer) as recog,
        ):
            first.redo_original(rows, 7, "podcast", self.root, "cpu", 1)
            self.assertEqual(recog.call_count, 2)
            self.assertEqual(rows[0]["cer"], 0)
            self.assertEqual(rows[0]["text"], text + ".")
