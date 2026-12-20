"""Phân đoạn từng nguồn bổ sung bằng Silero VAD hoặc TSV."""

import csv
import hashlib
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

from ._asr import resample
from .common import dump, key, manifest, pool, profile, read, replace_stage, sha


@lru_cache(maxsize=1)
def vad():
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    torch.set_num_threads(1)
    return load_silero_vad(), get_speech_timestamps


def cut_long(x, sr, start, end, low, high):
    """Cắt lặp, không đệ quy. Ghi mức năng lượng ở cả hai mép trong."""
    pos = start
    last = None
    hop = sr // 100
    while end - pos > high:
        lim = min(pos + high, end - low)
        lo = pos + low
        view = x[pos:lim].astype("float64")
        sums = np.r_[0.0, np.cumsum(view * view)]
        centers = np.arange(lo - pos, len(view) - hop + 1, hop)
        if not len(centers):
            mid = lo
            db = 0.0
        else:
            power = (sums[centers + hop] - sums[centers - hop]) / (2 * hop)
            n = int(power.argmin())
            mid = pos + int(centers[n])
            db = round(10 * math.log10((max(0, power[n]) + 1e-12) / (np.median(power) + 1e-12)), 2)
        yield pos, mid, max(last, db) if last is not None else db
        pos, last = mid, db
    if end - pos >= low:
        yield pos, end, last


def spans(x, sr, x16, opt):
    import torch

    model, call = vad()
    stamps = call(
        torch.from_numpy(x16),
        model,
        sampling_rate=16000,
        threshold=opt["vad_threshold"],
        min_speech_duration_ms=350,
        min_silence_duration_ms=300,
        speech_pad_ms=opt["pad_ms"],
    )
    low, high = [round(sr * opt[k]) for k in ("min_duration", "max_duration")]
    buf = None
    for st in stamps:
        s, e = [min(len(x), round(st[k] * sr / 16000)) for k in ("start", "end")]
        if buf and e - buf[0] <= high and s - buf[1] < opt["join_s"] * sr:
            buf[1] = e
        else:
            if buf:
                yield from cut_long(x, sr, *buf, low, high)
            buf = [s, e]
    if buf:
        yield from cut_long(x, sr, *buf, low, high)


def labeled(tsv, ids, sr, length, opt, preview):
    previous = 0
    with tsv.open(encoding="utf-8-sig", newline="") as f:
        for line, r in enumerate(csv.DictReader(f, delimiter="\t"), 2):
            a, b = [round(float(r[k]) * sr) for k in ("start_s", "end_s")]
            sid = int(r["speaker_id"])
            if a < previous or b <= a or sid not in ids:
                raise ValueError(f"{tsv}:{line}: nhãn hoặc khoảng thời gian sai/chồng nhau")
            if b > length:
                if preview:
                    break
                raise ValueError(f"{tsv}:{line}: vượt cuối file")
            if not opt["min_duration"] <= (b - a) / sr <= opt["max_duration"]:
                raise ValueError(f"{tsv}:{line}: độ dài ngoài cấu hình")
            previous = b
            yield a, b, None, sid, (r.get("text") or "").strip()


def segment(g, cfg, args):
    result = []
    sr = cfg["sample_rate"]
    clips = pool(g) / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    for src in read(manifest(g, "p1_raw")):
        wav = Path(src["raw_wav"])
        opt = profile(cfg, src["style"])
        tsv = Path(src["source_file"] + ".tsv")
        tag = key(
            "segment-v3", src, opt, args.diarize, args.demucs, sha(tsv) if tsv.exists() else ""
        )
        cache = pool(g) / "cache" / (tag + ".jsonl")
        if cache.exists() and not args.refresh:
            done = read(cache)
            if all(Path(r["wav"]).is_file() for r in done):
                result.extend(done)
                continue
        rows = []
        with sf.SoundFile(wav) as audio:
            assert audio.samplerate == sr and audio.channels == 1

            def save(x, a, b, cut, sid, text, reject=""):
                pcm = np.rint(np.clip(x, -1, 32767 / 32768) * 32768).astype("<i2")
                digest = hashlib.sha256(pcm.tobytes()).hexdigest()
                uid = key(g, src["source_sha"], a, b, digest)
                file = clips / (uid + ".wav")
                tmp = file.with_suffix(".part.wav")
                sf.write(tmp, pcm, sr, subtype="PCM_16")
                tmp.replace(file)
                rows.append(
                    dict(
                        src,
                        id=uid,
                        wav=file.as_posix(),
                        audio_sha=digest,
                        start_s=round(a / sr, 5),
                        end_s=round(b / sr, 5),
                        duration=round((b - a) / sr, 5),
                        cat_cung_db=cut,
                        speaker_id=sid,
                        known_text=text,
                        reject_segment=reject,
                        demucs=args.demucs,
                        diarized=args.diarize,
                    )
                )

            if tsv.is_file():
                for a, b, cut, sid, text in labeled(
                    tsv, src["candidates"], sr, len(audio), opt, args.minutes
                ):
                    audio.seek(a)
                    save(audio.read(b - a, dtype="float32"), a, b, cut, sid, text)
            else:
                # Không nạp cả cuốn sách vào RAM. Bỏ đoạn chạm ranh giới khối.
                for i, x in enumerate(audio.blocks(blocksize=600 * sr, dtype="float32")):
                    if len(x) < sr * opt["min_duration"]:
                        continue
                    offset = i * 600 * sr
                    x16 = resample(x, sr)
                    for a, b, cut in spans(x, sr, x16, opt):
                        reason = ""
                        if (offset and a < 0.05 * sr) or (
                            offset + len(x) < len(audio) and b > len(x) - sr * 0.05
                        ):
                            reason = "bien_khoi"
                        save(x[a:b], a + offset, b + offset, cut, None, "", reason)
        dump(cache, rows)
        result.extend(rows)
        print(f"[{g}] {src['source_file']} → {len(rows)} đoạn", flush=True)
    replace_stage(g, "p2_segments", result)
    if not result:
        print(f"[{g}] Không có đoạn nào. Kiểm tra VAD và nguồn.")


def release():
    vad.cache_clear()
