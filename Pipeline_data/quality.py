"""Process one original speaker or one supplementary recording. No cross-source voice drift."""

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from core import SR, check, sha, validate

# Calibrated, non-personalized DNSMOS. These are conservative operating points, not guarantees.
THRESHOLDS = {"mos_sig": 3.20, "mos_bak": 3.20, "mos_ovr": 2.85}


def text_gate(r):
    if any(
        not isinstance(r.get(k), (int, float)) or not math.isfinite(r[k]) or r[k] < 0
        for k in ("cer", "ser")
    ):
        return "missing_asr_scores"
    if r["cer"] > 0.07 or r["ser"] > 0.19:
        return "asr_disagree"
    if re.search(
        r"[_\ufffd]|https?://|(?:đăng k[ýí]|subscribe) (?:kênh|cho)|nhấn (?:like|chuông)",
        r["text"].lower(),
    ):
        return "text_check"
    return ""


def score(r):
    return round(
        0.4 * r["mos_ovr"] / 5
        + 0.2 * r["mos_sig"] / 5
        + 0.1 * r["mos_bak"] / 5
        + 0.2 * max(0, r["similarity"])
        + 0.1 * (1 - min(1, r["cer"] / 0.1)),
        6,
    )


class Models:
    def __init__(self, device, batch, demucs):
        from acoustic import Cleaner
        from mos import Mos
        from voice import Voice

        self.device = device
        self.batch = batch
        self.v = Voice(device, batch)
        check(demucs == "always", "Demucs FIRST bắt buộc")
        self.a = Cleaner(device, "off")  # input is already vocals
        self.m = Mos(device)

        self.meter = pyln.Meter(SR)

    def acoustic(self, chunk, style):
        good = []
        bad = []
        for r in chunk:
            x, sr = sf.read(r["wav"], dtype="float32")
            check(
                sr == SR and x.ndim == 1 and abs(len(x) / sr - r["duration"]) < 0.001,
                "Sai thời lượng hoặc định dạng WAV",
            )
            y, m = self.a.process(x, style)
            if y is None:
                bad.append((r, m["reason"]))
                continue
            good.append([r, x, y, m])
        if not good:
            return [], bad
        after = self.m.score([z[2] for z in good])
        accepted = []
        for (r, x, y, m), a in zip(good, after, strict=True):
            m.update(
                demucs_used=True, demucs_tested=True, demucs_decision="always_first"
            )
            r.update(m)
            r.update(a)
            problem = next(
                (
                    k
                    for k, th in THRESHOLDS.items()
                    if not math.isfinite(a[k]) or a[k] < th
                ),
                "",
            )
            if problem:
                bad.append((r, problem))
                continue
            lu = float(self.meter.integrated_loudness(y))
            if not math.isfinite(lu) or lu < -48:
                bad.append((r, "lufs_low"))
                continue
            r.update(
                input_lufs=round(lu, 3), duration=round(len(y) / SR, 7), frames=len(y)
            )
            accepted.append((r, y))
        return accepted, bad


def process(rows, sid, style, work, models, refs, mode):
    wav = work / "wavs" / str(sid)
    wav.mkdir(parents=True, exist_ok=True)
    rejects = []
    selected = []
    valid = []

    def reject(r, code):
        rejects.append(
            dict(
                id=r["id"],
                reason=code,
                split=r["split"],
                source_sha=r["source_sha"],
                speaker_id=sid,
            )
        )

    for r in rows:
        check(
            r.get("vocals_first") is True,
            "Thiếu bước tách vocals, không dùng audio gốc",
        )
        if r.get("fresh_reject"):
            reject(r, r["fresh_reject"])
            continue
        validate(r, sid, style)
        reason = text_gate(r)
        if reason:
            reject(r, reason)
        else:
            valid.append(r)
    print(
        f"[{sid}] {len(rows)} đoạn → {len(valid)} qua kiểm tra lời. VAD và DNSMOS trên vocals…",
        flush=True,
    )
    for start in range(0, len(valid), models.batch):
        good, bad = models.acoustic(valid[start : start + models.batch], style)
        for r, why in bad:
            reject(r, why)
        for r, y in good:
            p = work / r["wav_path"]
            sf.write(p, y, SR, subtype="FLOAT")
            r["wav"] = str(p)
            selected.append(r)
        if (start // models.batch) % 10 == 0 or start + models.batch >= len(valid):
            print(
                f"[{sid}] Âm thanh {min(len(valid), start + models.batch)}/{len(valid)} · giữ tạm {len(selected)}",
                flush=True,
            )
    selected.sort(key=lambda r: (r["split"] != "train", r["id"]))
    print(
        f"[{sid}] ECAPA trên {len(selected)} đoạn, {len(refs)} mẫu đối chiếu",
        flush=True,
    )
    ntrain = sum(r["split"] == "train" for r in selected)
    if not refs and ntrain < 3:
        for r in selected:
            reject(r, "few_voice_samples")
            Path(r["wav"]).unlink()
        return (
            [],
            rejects,
            dict(mode="dominant", support=0, warning="few_voice_samples"),
        )
    checks, meta = models.v.score(
        [Path(r["wav"]) for r in selected], refs, fit_count=ntrain
    )
    sources = defaultdict(list)
    for r, decision in zip(selected, checks, strict=True):
        if decision["reason"]:
            reject(r, decision["reason"])
            Path(r["wav"]).unlink()
            continue
        r.update(decision)
        r["mode"] = mode
        sources[r["source_sha"]].append(r)
    final = []
    for src, group in sources.items():
        center = float(np.median([r["input_lufs"] for r in group]))
        for r in group:
            p = Path(r["wav"])
            x, _ = sf.read(p, dtype="float32")
            # center loudness per recording, then correct at most 4 dB per clip.
            gain = min(
                -20.0 - center + float(np.clip(center - r["input_lufs"], -4, 4)),
                22.0,
                -1.1 - r["peak_dbfs"],
            )
            y = x * 10 ** (gain / 20)
            lu = float(models.meter.integrated_loudness(y))
            if not math.isfinite(lu) or not -27 <= lu <= -15:
                reject(r, "level_outlier")
                p.unlink()
                continue
            sf.write(p, y, SR, subtype="PCM_16")
            r.update(
                gain_db=round(gain, 4),
                source_lufs=round(center, 3),
                output_lufs=round(lu, 3),
                output_sha=sha(p),
                output_peak_dbfs=round(20 * math.log10(float(abs(y).max())), 3),
                reviewed=False,
                score=score(r),
            )
            # Keep a fixed schema. No absolute file paths, credentials, URLs or directory names.
            fields = "id speaker_id style text split duration frames wav_path source_sha audio_sha start_s end_s snr_db cer ser cer_measured asr_model check_model similarity weak_half half_pair mode speech_ratio max_pause_s trim_left_s trim_right_s acoustic_snr_db clip_fraction demucs_used demucs_tested demucs_decision mos_sig mos_bak mos_ovr input_lufs source_lufs gain_db output_lufs output_peak_dbfs output_sha score reviewed"
            final.append({k: r[k] for k in fields.split() if k in r})
    print(
        f"[{sid}] Giữ {len(final)}/{len(rows)} · loại {dict(Counter(x['reason'] for x in rejects))}",
        flush=True,
    )
    return final, rejects, meta
