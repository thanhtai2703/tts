"""Offline tests for ingestion of additional recordings."""

import contextlib
import subprocess
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import extra
import numpy as np
import soundfile as sf

TEXT = "Hôm nay chúng ta đọc đoạn này trong bài học."
HEADER = "start_s\tend_s\tspeaker_id\ttext\n"


class ExtraTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # Simulate only the separator and child process. Real FFmpeg decodes the source.
        run = subprocess.run

        def invoke(cmd, **kwargs):
            if "--worker" not in cmd:
                return run(cmd, **kwargs)
            with contextlib.chdir(kwargs["cwd"]):
                extra._worker(**json.loads(kwargs["input"]))
            return subprocess.CompletedProcess(cmd, 0)

        def vocal(src, dest, device):
            data, sr = sf.read(src)
            self.assertEqual(sr, 44100)
            sf.write(dest, data[::2, 0], 22050)

        self.enterContext(patch("first.separate_file", side_effect=vocal))
        self.enterContext(patch("extra.subprocess.run", side_effect=invoke))
        self.root = Path(tmp.name)
        self.media = self.root / "source with spaces.wav"
        self.tsv = Path(str(self.media) + ".tsv")
        t = np.arange(22050 * 3) / 22050
        self.audio = 0.35 * np.sin(2 * np.pi * 200 * t) * ((t % 0.6) > 0.13)
        sf.write(self.media, self.audio, 22050)

    def prepare(self, minutes=0):
        return extra.prepare_media(
            self.media, 31, "education", self.root / "cache", 4, "cpu", minutes
        )

    def test_label_cache_and_resume(self):
        before = Path.cwd()
        self.tsv.write_text(HEADER + f"0\t3\t31\t{TEXT}\n", encoding="utf8")
        with patch.dict(os.environ, HF_TOKEN="hf_thisIsAFakeToken"):
            (row,) = self.prepare()
        self.assertEqual(before, Path.cwd())
        self.assertEqual(row["speaker_id"], 31)
        self.assertEqual(row["asr_model"], "manual")
        self.assertFalse(row["cer_measured"])
        self.assertEqual(row["source_sha"], extra.sha(self.media))
        self.assertRegex(row["audio_sha"], "^[a-f0-9]{64}$")
        self.assertRegex(row["wav_path"], r"^wavs/31/[a-f0-9]{24}\.wav$")
        self.assertEqual(sf.info(row["wav"]).frames, 66150)
        (cached,) = self.root.glob("cache/*/accepted.jsonl")
        data = cached.read_text(encoding="utf8")
        self.assertNotIn("hf_thisIsAFakeToken", data)
        self.assertNotIn(str(self.root), data)
        with patch("extra.subprocess.run", side_effect=AssertionError):
            self.assertEqual(self.prepare(), [row])
        sf.write(row["wav"], np.zeros(66150), 22050)
        self.assertEqual(self.prepare(), [row])
        self.assertGreater(np.max(sf.read(row["wav"])[0]), 0.1)
        Path(row["wav"]).unlink()
        self.assertEqual(self.prepare(), [row])
        self.tsv.write_text(
            HEADER + f"0\t3\t31\t{TEXT.replace('nay', 'qua')}\n", encoding="utf8"
        )
        (other,) = self.prepare()
        self.assertNotEqual(other["text"], row["text"])
        self.assertNotEqual(other["wav"], row["wav"])

    def test_limit_and_bad_speaker(self):
        sf.write(self.media, np.tile(self.audio, 21), 22050)
        self.tsv.write_text(
            HEADER + f"0\t3\t31\t{TEXT}\n60\t63\t31\t{TEXT}\n", encoding="utf8"
        )
        (row,) = self.prepare(1)
        self.assertEqual(row["end_s"], 3.0)
        self.tsv.write_text(HEADER + f"0\t3\t32\t{TEXT}\n", encoding="utf8")
        with self.assertRaises(ValueError):
            self.prepare()

    def test_unlabelled_asr(self):
        with (
            contextlib.chdir(self.root),
            patch("legacy.p2_segment.spans", return_value=[(0, 66150, None)]),
            patch("legacy.p3_transcribe.infer") as infer,
        ):
            infer.side_effect = lambda rows, model, batch: {r["id"]: TEXT for r in rows}
            extra._worker(
                str(self.media), 31, "education", extra.sha(self.media), "", 4, "cpu", 0
            )
            row = json.loads(Path("accepted.jsonl").read_text(encoding="utf8"))
            self.assertEqual(infer.call_count, 2)
            self.assertTrue(row["cer_measured"])
            self.assertIn("PhoWhisper-large", row["asr_model"])
            self.assertIn("wav2vec2", row["check_model"])
            self.assertEqual(row["cer"], 0.0)
            self.assertEqual(row["ser"], 0.0)

    def test_redact(self):
        with patch.dict(os.environ, HF_TOKEN="abcdef"):
            msg = extra._clean_error(
                "abcdef hf_fakehuggingface https://example.com/?token=secret"
            )
        self.assertNotIn("abcdef", msg)
        self.assertNotIn("secret", msg)
        self.assertNotIn("hf_", msg)


if __name__ == "__main__":
    unittest.main()
