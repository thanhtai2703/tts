"""Offline checks for DNSMOS P.835. No network or GPU required."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from mos import WINDOW, Mos, _calibrate, _weights, _window
from scipy.signal import resample_poly


class TestMos(unittest.TestCase):
    def test_window(self):
        x = np.random.default_rng(7).normal(0, 0.1, 22050 * 10).astype(np.float32)
        short = _window(x[:22050])
        self.assertEqual(short.shape, (144160,))
        np.testing.assert_array_equal(short[:16000], short[16000:32000])
        start = (160000 - WINDOW) // 2
        np.testing.assert_array_equal(
            _window(x), resample_poly(x, 320, 441)[start : start + WINDOW]
        )
        for bad in ([], [[1]], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                _window(bad)

    def test_scoring(self):
        m = Mos("cuda")
        self.assertEqual(m.score([]), [])
        raw = np.array(
            [[4.0241437, 4.002727, 3.6507356]] * 4 + [[4.1896605, 3.8634737, 3.6829083]]
        )
        with patch.object(m, "_predict", side_effect=[raw[:4], raw[4:]]) as predict:
            rows = m.score([np.zeros(22050)] * 5)
            self.assertEqual(predict.call_count, 2)
        self.assertEqual(
            rows[:4], [{"mos_sig": 3.55824, "mos_bak": 3.93539, "mos_ovr": 3.21649}] * 4
        )
        self.assertEqual(
            rows[-1], {"mos_sig": 3.64615, "mos_bak": 3.85554, "mos_ovr": 3.23641}
        )
        with self.assertRaises(ValueError):
            _calibrate(np.array([[2.0, np.nan, 4.0]]))

    def test_reject_bad_weights(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, CLEAN12_MODELS=folder),
        ):
            (Path(folder) / "sig_bak_ovr.onnx").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                _weights()

    @unittest.skipUnless(
        (Path(os.getenv("CLEAN12_MODELS", "models")) / "sig_bak_ovr.onnx").is_file(),
        "No cached DNSMOS weights",
    )
    def test_onnx_reference(self):
        # Reference generated with ONNX Runtime CPU on the original pinned graph.
        x = np.random.default_rng(17).normal(0, 0.1, 22050 * 3).astype(np.float32)
        with patch("requests.get", side_effect=AssertionError("network forbidden")):
            scores = Mos().score([x])[0]
        np.testing.assert_allclose(
            [scores[k] for k in ("mos_sig", "mos_bak", "mos_ovr")],
            [1.18295, 1.09689, 1.11098],
            atol=1e-4,
        )


if __name__ == "__main__":
    unittest.main()
