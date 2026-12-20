"""Tests for edge and separation policies. No model downloads."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acoustic import SR, Cleaner


def clip(*intervals, n=5, noise=0.0):
    x = np.random.default_rng(29).normal(0, noise, n * SR)
    for a, b in intervals:
        t = np.arange(round(a * SR), round(b * SR))
        x[t] += 0.2 * np.sin(2 * np.pi * 300 * t / SR)
    return x.astype(np.float32)


def stamps(*intervals):
    return [(round(a * SR), round(b * SR)) for a, b in intervals]


class AcousticTests(unittest.TestCase):
    def test_invalid_and_short(self):
        c = Cleaner()
        for x, reason in [
            (np.empty(0), "duration"),
            (np.zeros(200), "duration"),
            (np.zeros(2 * SR), "low_energy"),
            (np.ones(2 * SR), "clipping"),
            (np.full(3 * SR, np.nan), "invalid_signal"),
            (np.zeros((2 * SR, 2)), "invalid_signal"),
            (np.zeros(12 * SR), "duration"),
        ]:
            y, m = c.process(x, "podcast")
            self.assertIsNone(y)
            self.assertEqual(m["reason"], reason)
            json.dumps(m, allow_nan=False)
        with self.assertRaises(ValueError):
            Cleaner(demucs="some_other_setting")

    def test_preserve_interior_and_pad(self):
        c = Cleaner()
        iv = ((0.5, 2.5), (2.85, 4.4))
        x = clip(*iv)
        with patch.object(c, "_vad", return_value=stamps(*iv)):
            y, m = c.process(x, "podcast")
        self.assertEqual(m["reason"], "")
        a, b = m["trim_left_samples"], m["trim_right_samples"]
        self.assertAlmostEqual(a / SR, 0.38, 4)
        self.assertAlmostEqual(b / SR, 0.45, 4)
        self.assertAlmostEqual(m["max_pause_s"], 0.35, 4)
        np.testing.assert_array_equal(y, x[a : len(x) - b])
        self.assertFalse(m["demucs_tested"])
        json.dumps(m, allow_nan=False)

    def test_style_policy(self):
        c = Cleaner()
        iv = ((0.4, 2.1), (3, 4.6))
        x = clip(*iv)
        with patch.object(c, "_vad", return_value=stamps(*iv)):
            self.assertEqual(c.process(x, "podcast")[1]["reason"], "long_pause")
            self.assertEqual(c.process(x, "meditation")[1]["reason"], "")

    def test_no_cut_if_speech_is_missed(self):
        c = Cleaner()
        x = clip((0, 0.25), (0.8, 4.1), (4.7, 5))
        with patch.object(c, "_vad", return_value=stamps((0.8, 4.1))):
            y, m = c.process(x, "xianxia")
        self.assertEqual(m["reason"], "")
        np.testing.assert_array_equal(x, y)
        with patch.object(c, "_vad", return_value=[]):
            self.assertEqual(c.process(x, "podcast")[1]["reason"], "no_speech")

    def test_demucs_conditions(self):
        c = Cleaner(demucs="auto")
        iv = ((0.3, 2.1), (2.54, 4.6))
        x = clip(*iv, noise=0.016)
        v = clip(*iv)
        original = stamps(*iv)
        with patch.object(c, "_vad", return_value=original), patch.object(c, "_separate") as sep:
            self.assertFalse(c.process(v, "podcast")[1]["demucs_tested"])
            sep.assert_not_called()
            sep.return_value = v
            _y, m = c.process(x, "podcast")
            self.assertTrue(m["demucs_used"])
            self.assertEqual(m["reason"], "")
            self.assertEqual(m["demucs_vad_recall"], 1)
            for bad in (x, -x, np.zeros_like(x), x[1:], x * np.nan):
                sep.return_value = bad
                z, metrics = c.process(x, "podcast")
                self.assertFalse(metrics["demucs_used"])
                np.testing.assert_array_equal(z, x)
        with (
            patch.object(c, "_vad", side_effect=[original, stamps((1.5, 4.6))]),
            patch.object(c, "_separate", return_value=v),
        ):
            z, m = c.process(x, "podcast")
            self.assertEqual(m["demucs_decision"], "speech_loss")
            np.testing.assert_array_equal(z, x)
