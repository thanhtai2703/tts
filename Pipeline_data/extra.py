"""Bổ sung từng tệp gốc. Worker độc lập để giải phóng GPU giữa các nguồn.

Dùng foo.wav.tsv cùng foo.wav khi có nhãn tin cậy. Mỗi dòng TSV chứa
start_s, end_s, speaker_id, text. Nếu text trống sẽ dùng cả hai ASR.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import soundfile as sf
import yaml
from legacy.common import dump, key, manifest, profile, read, sha

HERE = Path(__file__).resolve()
CONFIG = HERE.parent / "legacy" / "config" / "settings.yaml"


class MediaError(ValueError):
    """Invalid media/annotations. All other worker failures must abort the pipeline."""


def _clean_error(message):
    token = os.environ.get("HF_TOKEN")
    if token:
        message = message.replace(token, "[ẩn]")
    message = re.sub(r"hf_[a-zA-Z0-9]{10,}", "[ẩn]", message)
    return re.sub(r"(https?://[^\s?]+)\?[^\s]*", r"\1", message)[:1200]


def _decode(media, limit):
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        media,
        "-vn",
        "-map",
        "0:a:0",
    ]
    if limit:
        command += ["-t", str(limit * 60)]
    command += [
        "-ac",
        "2",
        "-ar",
        "44100",
        "-c:a",
        "pcm_f32le",
        "-rf64",
        "auto",
        "mix.wav",
    ]
    # Không truyền token cho trình giải mã.
    result = subprocess.run(
        command,
        capture_output=True,
        env={k: v for k, v in os.environ.items() if k != "HF_TOKEN"},
    )
    if result.returncode:
        raise MediaError(
            "FFmpeg không đọc được audio của tệp này. Kiểm tra định dạng và ổ đĩa."
        )


def _worker(media, sid, style, source_sha, annotation_sha, batch, device, limit):
    from legacy.p2_segment import release, segment
    from legacy.p3_transcribe import infer
    from legacy.p4_filter import cer, quality, ser, text_check
    from legacy.text_vi import normalize_text

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf8"))
    cfg["styles"].setdefault(style, {})
    opt = profile(cfg, style)
    g = str(sid)
    args = SimpleNamespace(minutes=limit, refresh=True, demucs=True, diarize=False)
    # Chỉ thay đổi thư mục làm việc của tiến trình con.
    src = dict(
        source_file="media",
        raw_wav="raw.wav",
        source_sha=source_sha,
        style=style,
        candidates=[sid],
    )
    if annotation_sha:
        shutil.copyfile(media + ".tsv", "media.tsv")
        if sha("media.tsv") != annotation_sha:
            raise MediaError("Nhãn TSV đã thay đổi trong khi xử lý.")
    dump(manifest(g, "p1_raw"), [src])
    try:
        _decode(media, limit)
        from first import separate_file

        separate_file("mix.wav", "raw.wav", device)
        try:
            segment(g, cfg, args)
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            if annotation_sha:
                raise MediaError("Kiểm tra nhãn và các cột TSV.") from exc
            raise
    finally:
        release()
        Path("mix.wav").unlink(missing_ok=True)
        Path("raw.wav").unlink(missing_ok=True)
        Path("media.tsv").unlink(missing_ok=True)

    rejected = collections.Counter()
    rows = read(manifest(g, "p2_segments"))
    eligible = []
    for r in rows:
        reason = quality(r, opt)
        if reason:
            rejected[reason] += 1
            continue
        r.update(
            identity="tsv" if r["speaker_id"] is not None else "source", speaker_id=sid
        )
        eligible.append(r)

    todo = [r for r in eligible if not r["known_text"]]
    if todo and device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Không thấy GPU CUDA trong worker ASR.")
    hypotheses = infer(todo, cfg["asr_model"], batch) if todo else {}
    readable = []
    for r in eligible:
        r["text_raw"] = r["known_text"] or hypotheses[r["id"]]
        reason = text_check(r, opt)
        if reason:
            rejected[reason] += 1
            continue
        readable.append(r)

    check = [r for r in readable if not r["known_text"]]
    other = infer(check, cfg["check_model"], batch) if check else {}
    keep = []
    for r in readable:
        uid = r["id"]
        measured = not bool(r["known_text"])
        if measured:
            hyp = normalize_text(other[uid])
            c, s = round(cer(r["text"], hyp), 4), round(ser(r["text"], hyp), 4)
            if c > opt["max_cer"] or s > opt["max_ser"]:
                rejected["asr_disagreement"] += 1
                continue
        else:
            # Giá trị tương thích cột số. Cờ cer_measured đánh dấu chưa đối chiếu.
            c, s = 0.0, 0.0
        item = {
            k: r[k]
            for k in (
                "id",
                "wav",
                "text",
                "speaker_id",
                "style",
                "source_sha",
                "audio_sha",
                "start_s",
                "end_s",
                "duration",
                "snr_db",
                "identity",
            )
        }
        item.update(
            cer=c,
            ser=s,
            cer_measured=measured,
            vocals_first=True,
            split="train",
            wav_path=f"wavs/{sid}/{uid}.wav",
            asr_model=cfg["asr_model"] if measured else "manual",
            check_model=cfg["check_model"] if measured else "manual",
        )
        keep.append(item)

    print(
        f"[{sid}] Bổ sung {len(keep)}/{len(rows)} đoạn · loại {dict(rejected)}",
        flush=True,
    )
    keep_ids = {r["id"] for r in keep}
    for r in rows:
        if r["id"] not in keep_ids:
            Path(r["wav"]).unlink(missing_ok=True)
    dump(Path("accepted.jsonl"), keep)
    dump(Path("done.jsonl"), [dict(count=len(keep), sha=sha("accepted.jsonl"))])


def _cached(work, sid, source_sha, style):
    if not (work / "done.jsonl").is_file():
        return None
    try:
        path = work / "accepted.jsonl"
        (meta,) = read(work / "done.jsonl")
        if meta["sha"] != sha(path):
            return None
        rows = read(path)
        if meta["count"] != len(rows):
            return None
        for row in rows:
            if (
                row["speaker_id"] != sid
                or row["source_sha"] != source_sha
                or row["style"] != style
                or not re.fullmatch(r"[a-f0-9]{24}", row["id"])
            ):
                return None
            clip = work / "work" / str(sid) / "clips" / (row["id"] + ".wav")
            pcm, sr = sf.read(clip, dtype="int16")
            if (
                sr != 22050
                or pcm.ndim != 1
                or len(pcm) != round(row["duration"] * 22050)
                or hashlib.sha256(pcm.astype("<i2", copy=False).tobytes()).hexdigest()
                != row["audio_sha"]
            ):
                return None
            row["wav"] = str(clip)
        return rows
    except (OSError, KeyError, ValueError, TypeError, sf.SoundFileError):
        return None


def prepare_media(
    media: Path,
    sid: int,
    style: str,
    folder: Path,
    batch: int,
    device: str,
    max_minutes: int,
) -> list[dict]:
    """Chuẩn bị một tệp. Trả lại WAV cục bộ, split ban đầu là train. 0 phút là toàn bộ."""
    media = Path(media).expanduser().absolute()
    sid = int(sid)
    device = str(device)
    if not media.is_file():
        raise FileNotFoundError("Thiếu tệp audio đầu vào.")
    if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device):
        raise ValueError("device phải là cpu, cuda hoặc cuda:N")
    if (
        sid <= 0
        or int(batch) < 1
        or not 0 <= max_minutes < 1e6
        or not re.fullmatch(r"[a-z0-9_-]{1,64}", style)
    ):
        raise ValueError("Kiểm tra ID, batch, giới hạn phút và style.")
    source_sha = sha(media)
    side = Path(str(media) + ".tsv")
    annotation_sha = sha(side) if side.is_file() else ""
    fingerprint = key(
        "first-a1",
        source_sha,
        annotation_sha,
        sid,
        style,
        float(max_minutes),
        sha(CONFIG),
    )
    work = Path(folder).resolve() / f"{sid}-{fingerprint}"
    work.mkdir(parents=True, exist_ok=True)
    ready = _cached(work, sid, source_sha, style)
    if ready is not None:
        return ready
    (work / "done.jsonl").unlink(missing_ok=True)
    env = os.environ.copy()
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif ":" in device:
        ident = int(device.split(":")[1])
        supplied = env.get("CUDA_VISIBLE_DEVICES")
        env["CUDA_VISIBLE_DEVICES"] = (
            supplied.split(",")[ident] if supplied else str(ident)
        )
    params = dict(
        media=str(media),
        sid=sid,
        style=style,
        source_sha=source_sha,
        annotation_sha=annotation_sha,
        batch=int(batch),
        device=device,
        limit=float(max_minutes),
    )
    cmd = [sys.executable, "-u", str(HERE), "--worker"]
    proc = subprocess.run(cmd, input=json.dumps(params), text=True, cwd=work, env=env)
    if proc.returncode == 2:
        raise MediaError(
            f"Không xử lý được audio/TSV nguồn {source_sha[:10]} của ID {sid}."
        )
    if proc.returncode:
        raise RuntimeError(
            f"Worker ASR ID {sid} dừng (mã {proc.returncode}). Xem lỗi ở trên."
        )
    ready = _cached(work, sid, source_sha, style)
    if ready is None:
        raise RuntimeError("Kết quả xử lý nguồn bị thiếu hoặc sai.")
    return ready


if __name__ == "__main__":
    if sys.argv[1:] != ["--worker"]:
        raise SystemExit("Gọi qua pipeline Clean12.")
    try:
        _worker(**json.load(sys.stdin))
    except Exception as exc:
        print(
            f"[extra] {type(exc).__name__} · {_clean_error(str(exc))}", file=sys.stderr
        )
        raise SystemExit(2 if isinstance(exc, MediaError) else 1) from None
