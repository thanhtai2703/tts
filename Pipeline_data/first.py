"""Mandatory vocal isolation. Neither the reference mix nor a fallback reaches ASR."""

import contextlib, hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
import yaml
from acoustic import Cleaner, SR
from core import check
from legacy.common import profile


def vocals(separator, source, dest):
    """Stream 8-second windows with a one-second overlap. Output mono 22050 Hz."""
    dest = Path(dest)
    temp = dest.with_suffix(".part.wav")
    with sf.SoundFile(source) as inp:
        rate = inp.samplerate
        check(
            (rate, inp.channels) in [(SR, 1), (2 * SR, 2)] and len(inp) > 0,
            "Sai định dạng đầu vào Demucs",
        )
        step = 7 * rate
        expected = (len(inp) * SR + rate - 1) // rate
        pending = None
        with sf.SoundFile(temp, "w", SR, 1, subtype="FLOAT", format="RF64") as out:
            for offset in range(0, len(inp), step):
                inp.seek(offset)
                data = inp.read(8 * rate, dtype="float32")
                n = (len(data) * SR + rate - 1) // rate
                last = offset + len(data) >= len(inp)
                if len(data) < 2 * rate:
                    data = np.pad(
                        data, [(0, 2 * rate - len(data))] + [(0, 0)] * (data.ndim - 1)
                    )
                y = separator._separate(data)[:n].copy()
                check(
                    y.shape == (n,) and np.isfinite(y).all(),
                    "Demucs trả về audio sai. Dừng, không dùng bản gốc.",
                )
                if pending is not None:
                    ramp = np.linspace(0, 1, SR, dtype=np.float32)
                    y[:SR] = pending * (1 - ramp) + y[:SR] * ramp
                if last:
                    out.write(y)
                    break
                out.write(y[:-SR])
                pending = y[-SR:].copy()
                if offset % (step * 10) == 0:
                    print(
                        f"[Demucs] {offset // rate + 7}/{len(inp) / rate:.1f} giây",
                        flush=True,
                    )
            check(out.tell() == expected, "Sai thời lượng sau Demucs")
    temp.replace(dest)


def separate_file(source, dest, device):
    import torch
    import gc

    print(
        "[Demucs FIRST] Tách vocals toàn bộ phần đã giải mã trước VAD/ASR", flush=True
    )
    vocals(Cleaner(device, "off"), source, dest)
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def redo_original(rows, sid, style, folder, device, batch):
    from legacy.p3_transcribe import infer
    from legacy.p4_filter import cer, ser, text_check, estimate_snr
    from legacy.text_vi import normalize_text
    from extra import CONFIG

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf8"))
    opt = profile(cfg, style)
    separator = Cleaner(device, "off")
    print(f"[{sid}] Demucs FIRST · {len(rows)} WAV trước ASR và mọi bộ lọc", flush=True)
    for i, r in enumerate(rows, 1):
        src = Path(r["wav"]).resolve()
        target = src.with_suffix(".vocals.wav")
        vocals(separator, src, target)
        pcm, sr = sf.read(target, dtype="float32")
        r.update(
            wav=str(target),
            audio_sha=hashlib.sha256(pcm.astype("<f4").tobytes()).hexdigest(),
            vocals_first=True,
        )
        if i % 25 == 0 or i == len(rows):
            print(f"[{sid}] Demucs {i}/{len(rows)}", flush=True)
    del separator
    import gc, torch

    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    folder.mkdir(parents=True, exist_ok=True)
    with contextlib.chdir(folder):
        hyps = infer(rows, cfg["asr_model"], batch)
        other = infer(rows, cfg["check_model"], batch)
    for r in rows:
        uid = r["id"]
        r.update(
            text_raw=hyps[uid],
            identity="source",
            snr_db=round(estimate_snr(r["wav"]), 2),
            asr_model=cfg["asr_model"],
            check_model=cfg["check_model"],
            cer_measured=True,
        )
        reason = text_check(r, opt)
        if reason:
            r["fresh_reject"] = reason
            continue
        second = normalize_text(other[uid])
        r.update(
            cer=round(cer(r["text"], second), 4), ser=round(ser(r["text"], second), 4)
        )
