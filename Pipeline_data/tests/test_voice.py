"""Offline tests for dominant-voice checks, explicit examples and split halves."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from voice import Voice, _compare

A, B = [1.0, 0.0], [0.0, 1.0]


class TestVoice(unittest.TestCase):
    def test_dominant_and_halves(self):
        rows, stats = _compare([A, A, B, A, A], {0: (A, B), 1: (A, A)}, [])
        self.assertEqual(
            [x["reason"] for x in rows], ["voice_change", "", "voice_mismatch", "", ""]
        )
        self.assertAlmostEqual(stats["support"], 0.8)
        self.assertEqual(stats["accepted"], 3)
        json.dumps([rows, stats], allow_nan=False)

    def test_tie_insufficient_and_references(self):
        rows, stats = _compare([A, B] * 4, {}, [])
        self.assertTrue(stats["ambiguous"])
        self.assertTrue(all(x["reason"] == "ambiguous_voice" for x in rows))
        rows, stats = _compare([A], {}, [])
        self.assertEqual(stats["warning"], "few_voice_samples")
        rows, stats = _compare([A], {}, [A, B])
        self.assertEqual(rows[0]["reason"], "conflicting_refs")
        rows, stats = _compare([B, B, B, A], {}, [A])
        self.assertEqual(rows[-1]["mode"], "reference")
        self.assertEqual(rows[-1]["reason"], "")
        self.assertEqual(stats["accepted"], 1)

    def test_fit_only_train(self):
        v = Voice()
        with patch.object(
            v, "_embed", side_effect=[([A] * 4, {}), ([B] * 8 + [A], {8: (A, B)})]
        ) as fn:
            rows, stats = v.score(range(13), fit_count=4)
            self.assertEqual(fn.call_count, 2)
            self.assertEqual(stats["support"], 1.0)
            self.assertEqual(stats["accepted"], 4)
            self.assertEqual(stats["fit_count"], 4)
            self.assertEqual(rows[4]["reason"], "voice_mismatch")
            self.assertEqual(rows[-1]["reason"], "voice_change")
            self.assertEqual([x["reason"] for x in rows[:4]], [""] * 4)
        rows, stats = _compare([A] * 5, {}, [], 0)
        self.assertTrue(stats["ambiguous"])

    def test_lazy_and_empty(self):
        v = Voice()
        self.assertEqual(v.score([], [])[0], [])
        self.assertIsNone(v.net)
        with self.assertRaises(ValueError):
            _compare([[0, 0]], {}, [A])

    def test_batch_order_and_resample(self):
        v = Voice(batch=2)

        def fake(xs):
            self.assertLessEqual(len(xs), 2)
            self.assertLessEqual(max(map(len, xs)), min(map(len, xs)) * 1.13)
            return [A if np.mean(x) > 0 else B for x in xs]

        with tempfile.TemporaryDirectory() as d, patch.object(v, "_encode", side_effect=fake):
            names = []
            for i, (seconds, sign) in enumerate([(7, 1), (2, -1), (5, 1), (3, 1), (2, 0)]):
                f = Path(d) / f"{i}.wav"
                sf.write(f, np.full(22050 * seconds, 0.3 * sign), 22050)
                names.append(f)
            rows, _ = v.score(names[:-1], [names[0]])
            self.assertEqual([x["reason"] for x in rows], ["", "voice_mismatch", "", ""])
            self.assertIn("half_pair", rows[0])
            self.assertNotIn("half_pair", rows[1])
            with self.assertRaises(ValueError):
                v.score(names[:-1], [names[-1]])


if __name__ == "__main__":
    unittest.main()
