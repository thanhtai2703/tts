"""Conservative processing of mono 22.05 kHz clips already paired with text.

Only the two ends may be trimmed. No splicing or time compression. Durations,
coverage, pauses and frame contrast below are measurements on the returned
signal. acoustic_snr_db is a percentile contrast proxy, not a calibrated SNR.
A positive Demucs decision is a heuristic, not proof of the presence of music.
"""

import itertools
import math

import numpy as np
from scipy.signal import resample_poly

SR = 22050
HOP = 441  # 20 ms, integer in both 22.05 kHz and 44.1 kHz
# Minimum voiced fraction, maximum internal pause (s), left and right padding (s).
POLICY = {
    "podcast": (0.70, 0.70, 0.12, 0.15),
    "education": (0.70, 0.80, 0.12, 0.15),
    "xianxia": (0.65, 0.90, 0.14, 0.18),
    "social_fiction": (0.65, 0.90, 0.14, 0.18),
    "horror": (0.65, 1.00, 0.14, 0.18),
    "meditation": (0.55, 1.50, 0.18, 0.22),
}
DEFAULT = (0.70, 0.80, 0.12, 0.15)


def _levels(x):
    frames = x[: len(x) // HOP * HOP].reshape(-1, HOP)
    return 10 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)


def _contrast(x):
    p10, p90 = np.percentile(_levels(x), [10, 90])
    return float(p90 - p10)


def _db(x):
    return 20.0 * math.log10(max(float(x), 1e-6))


def _bounds(x, spans, left_pad, right_pad):
    """VAD targets bounded by quiet frames. Keep the full clip if in doubt."""
    levels = _levels(x)
    # Protect low-level consonants and breath around VAD transitions.
    active = np.flatnonzero(levels > min(-42.0, np.percentile(levels, 90) - 30))
    if not len(active):
        return 0, len(x)
    start = max(0, min(spans[0][0] - round(left_pad * SR), (int(active[0]) - 1) * HOP))
    end = min(
        len(x), max(spans[-1][1] + round(right_pad * SR), (int(active[-1]) + 2) * HOP)
    )
    # Never drop below 2 s by cutting a boundary.
    if end - start < 2 * SR:
        start = max(0, min(start, len(x) - 2 * SR, (start + end - 2 * SR) // 2))
        end = max(end, start + 2 * SR)
    return start, end


def _stats(x):
    return {
        "rms_dbfs": round(_db(np.sqrt(np.mean(x.astype(np.float64) ** 2))), 3),
        "peak_dbfs": round(_db(np.max(np.abs(x))), 3),
        "clip_fraction": round(float(np.mean(np.abs(x) >= 0.999)), 7),
        "acoustic_snr_db": round(_contrast(x), 3),
    }


class Cleaner:
    """Lazy Silero VAD on CPU and optional torchaudio Hybrid Demucs on device.

    Off preserves original samples except trims. Auto checks material with
    <24 dB p90/p10 contrast; it requires at least 2 dB improvement, >94%
    retained VAD coverage and high waveform agreement. Severe unresolved
    background (contrast below 14 dB) is rejected in either mode. Adjust only
    after listening to a sample of clips. Model load failures propagate.
    """

    def __init__(self, device="cpu", demucs="off"):
        if demucs not in {"off", "auto"}:
            raise ValueError("demucs must be off or auto")
        self.device = device
        self.demucs = demucs
        self._detector = None
        self._separator = None

    def _vad(self, x):
        import torch

        if self._detector is None:
            from silero_vad import get_speech_timestamps, load_silero_vad

            self._detector = load_silero_vad(), get_speech_timestamps
        model, timestamps = self._detector
        with torch.inference_mode():
            stamps = timestamps(
                torch.from_numpy(resample_poly(x, 320, 441)),
                model,
                sampling_rate=16000,
                threshold=0.45,
                min_speech_duration_ms=150,
                min_silence_duration_ms=180,
                speech_pad_ms=0,
            )
        spans = []
        for st in stamps:
            a = max(0, round(int(st["start"]) * SR / 16000))
            b = min(len(x), round(int(st["end"]) * SR / 16000))
            if b > a:
                spans.append((a, b))
        return spans

    def _separate(self, x):
        import torch

        if self._separator is None:
            from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB_PLUS as bundle
            from torchaudio.utils import download_asset

            download_asset(
                "models/hdemucs_high_trained.pt",
                hash="a004b2790d73ffeaa535db458a1a79b539dfdbafbccc31f275d07e632ebd7816",
            )
            if bundle.sample_rate != 2 * SR:
                raise RuntimeError("Unexpected Demucs rate")
            self._separator = bundle.get_model().eval().to(self.device)
        model = self._separator
        with torch.inference_mode():
            waveform = torch.from_numpy(
                resample_poly(x, 2, 1)[None, :]
                if x.ndim == 1
                else np.ascontiguousarray(x.T)
            ).to(self.device)
            # Match the model's mono reference normalization for both channels.
            center = waveform.mean()
            scale = waveform.std().clamp_min(1e-7)
            stereo = (
                ((waveform - center) / scale).unsqueeze(0).expand(1, 2, -1).contiguous()
            )
            stem = model(stereo)[0, model.sources.index("vocals")].mean(dim=0)
            y = (stem * scale + center).cpu().numpy()
        return np.asarray(resample_poly(y, 1, 2), dtype=np.float32)

    def _try_separation(self, x, spans, result):
        result["demucs_tested"] = True
        y = self._separate(x)
        if (
            y.shape != x.shape
            or not np.isfinite(y).all()
            or np.max(np.abs(y)) > 1.0
            or np.mean(np.abs(y) >= 0.999) > 0.001
        ):
            result["demucs_decision"] = "invalid_stem"
            return x, spans
        before = np.concatenate([x[a:b] for a, b in spans]).astype(np.float64)
        after = np.concatenate([y[a:b] for a, b in spans]).astype(np.float64)
        # Skip on negligible residual, substantial vocal damage or weak benefit.
        p = np.sum(before**2)
        q = np.sum(after**2)
        sim = float(np.sum(before * after) / max(math.sqrt(p * q), 1e-10))
        diff = _contrast(y) - float(result["acoustic_snr_db"])
        residual = 10 * math.log10(
            max(float(np.sum((before - after) ** 2)) / max(p, 1e-10), 1e-12)
        )
        result.update(
            demucs_similarity=round(sim, 5),
            demucs_improvement_db=round(diff, 3),
            demucs_residual_db=round(residual, 3),
        )
        if sim < 0.85 or diff < 2.0 or not -36 <= residual <= -2 or q < 0.45 * p:
            result["demucs_decision"] = "weak_benefit_or_distortion"
            return x, spans
        candidate = self._vad(y)
        coverage = [
            sum(max(0, min(b, d) - max(a, c)) for c, d in candidate) for a, b in spans
        ]
        recall = sum(coverage) / len(before)
        result["demucs_vad_recall"] = round(recall, 5)
        if recall < 0.94 or any(
            t < 0.8 * (b - a) for t, (a, b) in zip(coverage, spans)
        ):
            result["demucs_decision"] = "speech_loss"
            return x, spans
        result.update(demucs_used=True, demucs_decision="accepted")
        return y, candidate

    def process(self, x, style):
        result = {
            "reason": "",
            "demucs_used": False,
            "demucs_tested": False,
            "demucs_decision": "off" if self.demucs == "off" else "not_needed",
        }
        x = np.asarray(x, dtype=np.float32)

        def reject(reason):
            result["reason"] = reason
            return None, result

        if x.ndim != 1 or not np.isfinite(x).all():
            return reject("invalid_signal")
        if len(x) < 2 * SR or len(x) > 11 * SR:
            return reject("duration")
        result.update(_stats(x))
        if result["clip_fraction"] > 0.001 or np.max(np.abs(x)) > 1.0:
            return reject("clipping")
        if result["rms_dbfs"] < -50 or result["peak_dbfs"] < -40:
            return reject("low_energy")
        spans = self._vad(x)
        original_spans = spans
        if self.demucs == "auto" and result["acoustic_snr_db"] < 24 and spans:
            x, spans = self._try_separation(x, spans, result)
        if not spans:
            return reject("no_speech")
        ratio_min, pause_max, pad_l, pad_r = POLICY.get(style, DEFAULT)
        left, end = _bounds(x, spans, pad_l, pad_r)
        if result["demucs_used"]:
            # Guard against trimming consonants that the separated VAD misses.
            left = max(0, min(left, original_spans[0][0] - round(pad_l * SR)))
            end = min(len(x), max(end, original_spans[-1][1] + round(pad_r * SR)))
        n = end - left
        voice_ratio = sum(b - a for a, b in spans) / n
        pause = (
            max((k - j for (_, j), (k, _) in itertools.pairwise(spans)), default=0) / SR
        )
        result.update(
            trim_left_s=round(left / SR, 6),
            trim_right_s=round((len(x) - end) / SR, 6),
            trim_left_samples=int(left),
            trim_right_samples=int(len(x) - end),
            speech_ratio=round(voice_ratio, 5),
            max_pause_s=round(pause, 5),
        )
        y = x[left:end].copy()
        result.update(_stats(y))
        if result["clip_fraction"] > 0.001:
            return reject("clipping")
        if result["rms_dbfs"] < -50 or result["peak_dbfs"] < -40:
            return reject("low_energy")
        if voice_ratio < ratio_min:
            return reject("speech_ratio")
        if pause > pause_max:
            return reject("long_pause")
        if result["acoustic_snr_db"] < 14:
            return reject("low_contrast")
        return y, result
