"""Microsoft DNSMOS P.835 (non-personalized), using the original ONNX weights.

Source and polynomial calibration: Microsoft DNS-Challenge, DNSMOS/dnsmos_local.py
https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS
CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
This implementation evaluates one 9.01 s window per short clip in PyTorch.
These numbers estimate quality, not transcript accuracy or listener MOS.
"""

import hashlib
import os
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

SHA = "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd"
URL = "https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
WINDOW = 144160
COEFF = np.array(
    [
        [-0.08397278, 1.22083953, 0.00524390],
        [-0.13166888, 1.60915514, -0.39604546],
        [-0.06766283, 1.11546468, 0.04602535],
    ]
)
KEYS = ("mos_sig", "mos_bak", "mos_ovr")


def _weights():
    import requests

    p = Path(os.getenv("CLEAN12_MODELS", "models")) / "sig_bak_ovr.onnx"
    if p.is_file():
        data = p.read_bytes()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError(
                f"DNSMOS sai SHA-256. Kiểm tra hoặc đổi tên {p} để tải lại."
            )
        return data
    p.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(3):
        try:
            response = requests.get(URL, timeout=(10, 60))
            response.raise_for_status()
            data = response.content
            if hashlib.sha256(data).hexdigest() != SHA:
                raise ValueError("Trọng số DNSMOS tải về sai SHA-256.")
            tmp = p.with_suffix(f".{os.getpid()}.part")
            tmp.write_bytes(data)
            tmp.replace(p)
            return data
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def _window(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("DNSMOS cần clip mono không rỗng, giá trị hữu hạn.")
    y = resample_poly(x, 320, 441)
    if len(y) < WINDOW:
        return np.resize(y, WINDOW)
    start = (len(y) - WINDOW) // 2
    return y[start : start + WINDOW]


def _calibrate(raw):
    a, b, c = COEFF.T
    calibrated = (a * raw + b) * raw + c
    if not np.isfinite(calibrated).all():
        raise ValueError("DNSMOS trả về kết quả không hữu hạn.")
    return [
        dict(zip(KEYS, np.round(row, 5).tolist(), strict=True)) for row in calibrated
    ]


class Mos:
    def __init__(self, device="cpu"):
        self.device = device
        self.layers = None

    def _load(self):
        import onnx
        import torch

        model = onnx.load_model_from_string(_weights())
        weights = {
            v.name: torch.from_numpy(onnx.numpy_helper.to_array(v).copy()).to(
                self.device
            )
            for v in model.graph.initializer
        }
        self.stft = torch.cat(
            [
                weights[f"time2freq/stft-{k}/kernel:0"].squeeze(-1)
                for k in ("real", "imag")
            ]
        )
        self.dense = []
        for suffix in ("", "_1", "_3"):
            key = f"mos_estimator_logpow/dense{suffix}/"
            self.dense.append(
                tuple(
                    weights[key + k + "/ReadVariableOp/resource:0"]
                    for k in ("MatMul", "BiasAdd")
                )
            )
        self.layers = []
        for i in range(7):
            key = "conv2d" + (f"_{i}" if i else "")
            kernel = weights[key + "/kernel:0"].contiguous(
                memory_format=torch.channels_last
            )
            self.layers.append((kernel, weights[key + "/bias:0"]))

    def _predict(self, windows):
        import torch
        import torch.nn.functional as F

        if self.layers is None:
            self._load()
        with torch.inference_mode():
            x = torch.as_tensor(windows, dtype=torch.float32, device=self.device)
            # The pinned graph joins successive non-overlapping 160-sample frames.
            frames = x.unfold(1, 320, 160).contiguous()
            real, imag = F.linear(frames, self.stft).chunk(2, dim=-1)
            x = (real.square() + imag.square()).clamp_min_(1e-12).log10_().unsqueeze(1)
            x = x.contiguous(memory_format=torch.channels_last)
            for i, (kernel, bias) in enumerate(self.layers):
                x = F.conv2d(x, kernel, bias, padding=1).relu_()
                if i in (3, 4, 5):
                    x = F.max_pool2d(x, 2, 2)
            x = x.amax((2, 3))
            for i, (kernel, bias) in enumerate(self.dense):
                x = torch.addmm(bias, x, kernel)
                if i < 2:
                    x.relu_()
            return x.cpu().numpy()

    def score(self, xs):
        """Score mono float arrays at 22050 Hz. One result dictionary per input."""
        result = []
        xs = list(xs)
        size = 1 if str(self.device) == "cpu" else 4
        for start in range(0, len(xs), size):
            frames = np.stack([_window(x) for x in xs[start : start + size]])
            result.extend(_calibrate(self._predict(frames)))
        return result
