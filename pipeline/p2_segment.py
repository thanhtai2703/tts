#!/usr/bin/env python3
"""
B2 — Tách nhạc nền (tùy chọn) -> VAD cắt đoạn -> loại đoạn đa giọng.

1. Demucs (nếu run_demucs=true): giữ lại track "vocals"
2. Silero VAD: cắt thành đoạn 2-11 giây, đệm 100ms hai đầu
   - các vùng nói cách nhau < 0,6 s được gộp chung một đoạn (giữ nhịp ngắt nghỉ bên trong)
   - vùng nói liền dài hơn max_duration (không có khoảng lặng >= 300 ms) được cắt ở chỗ
     năng lượng thấp nhất, gắn cờ `cat_cung_db` để bước lọc quyết định giữ hay bỏ
3. pyannote diarization (nếu bật): loại đoạn có >1 người nói / có overlap

Kết quả: data/segments/<speaker_id>/seg_XXXXXX.wav + meta/p2_segments.jsonl
Mỗi dòng manifest ghi cả vị trí của đoạn trong file nguồn (`raw_wav`, `start_s`, `end_s`) để sau này
gộp các đoạn liền nhau thành câu dài hơn mà không phải chạy lại ASR.
"""
import argparse
import sys
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _asr import pth, resample  # noqa: E402

# Console Windows mac dinh cp1252, khong in duoc tieng Viet
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

GOP_KHOANG_LANG_S = 0.6     # vùng nói cách nhau ít hơn ngần này thì gộp chung một đoạn


# ----------------------------------------------------------------------------
# Demucs
# ----------------------------------------------------------------------------
def separate_vocals(wav_path: Path, sr: int) -> Path:
    """Tách vocal bằng Demucs. Trả về đường dẫn file vocal (hoặc file gốc nếu lỗi)."""
    tmp = Path(tempfile.mkdtemp(prefix="demucs_"))
    cmd = [sys.executable, "-m", "demucs", "--two-stems=vocals",
           "-n", "htdemucs", "-o", str(tmp), str(wav_path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  [CẢNH BÁO] Demucs lỗi, dùng audio gốc: {(r.stderr or '')[-200:]}")
        return wav_path

    found = list(tmp.rglob("vocals.wav"))
    if not found:
        return wav_path

    # resample về sr
    out = tmp / "vocals_rs.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-i", str(found[0]), "-ar", str(sr), "-ac", "1", str(out)],
        capture_output=True,
    )
    return out if out.exists() else found[0]


# ----------------------------------------------------------------------------
# Silero VAD
# ----------------------------------------------------------------------------
_vad_cache = {}


def get_vad():
    if "m" not in _vad_cache:
        model, utils = torch.hub.load(
            "snakers4/silero-vad", "silero_vad", force_reload=False, onnx=False, trust_repo=True
        )
        _vad_cache["m"] = model
        _vad_cache["ts"] = utils[0]  # get_speech_timestamps
    return _vad_cache["m"], _vad_cache["ts"]


def tach_doan_dai(audio: np.ndarray, sr: int, s: float, e: float, min_d: float, max_d: float):
    """Cắt vùng nói liền [s, e] (giây) dài hơn max_d ở chỗ năng lượng thấp nhất, đệ quy tới khi <= max_d.

    Trả về [(s, e, do_sau_db)] với do_sau_db là năng lượng tại các điểm cắt của mảnh, so với trung vị
    năng lượng của cả vùng (lấy mép nông hơn). Rất âm (-25 dB) = cắt trúng chỗ ngừng ngắn, ổn;
    gần 0 dB = cắt giữa tiếng, nhiều khả năng cắt giữa một từ.
    """
    frame, hop = int(0.03 * sr), int(0.01 * sr)
    x = audio[int(s * sr): int(e * sr)].astype(np.float64)
    n = (len(x) - frame) // hop + 1
    c = np.concatenate([[0.0], np.cumsum(x * x)])
    st = np.arange(n) * hop
    en = (c[st + frame] - c[st]) / frame + 1e-12
    ref = float(np.median(en))

    def chia(a: int, b: int) -> list[tuple[int, int]]:
        """a, b là chỉ số khung; trả về các mảnh [a, b) sau khi chia."""
        if (b - a) * hop / sr <= max_d:
            return [(a, b)]
        lo, hi = a + int(min_d * sr / hop), b - int(min_d * sr / hop)
        k = lo + int(np.argmin(en[lo:hi]))
        return chia(a, k) + chia(k, b)

    out = []
    for a, b in chia(0, n):
        # mép trong (không phải mép đầu/cuối của vùng gốc) là điểm cắt cứng
        mep = [en[k] for k in (a, b) if 0 < k < n]
        do_sau = round(float(max(10 * np.log10(v / ref) for v in mep)), 1) if mep else None
        out.append((s + (a * hop + frame / 2) / sr if a else s,
                    s + (b * hop + frame / 2) / sr if b < n else e,
                    do_sau))
    return out


def vad_segments(audio: np.ndarray, sr: int, cfg_seg: dict):
    """Trả về list (start_sample, end_sample, cat_cung_db hoặc None) đã gộp/cắt theo min/max duration."""
    model, get_speech_timestamps = get_vad()

    # Silero yêu cầu 16k. Đổi tần số từ mảng đã đọc thay vì gọi read_audio của silero:
    # read_audio dựa vào backend của torchaudio, và torchaudio bản mới trên Colab không còn tự đọc file.
    audio16 = resample(audio, sr, 16000)
    stamps = get_speech_timestamps(
        torch.from_numpy(audio16), model,
        sampling_rate=16000,
        threshold=cfg_seg["vad_threshold"],
        min_speech_duration_ms=500,
        min_silence_duration_ms=300,
        speech_pad_ms=cfg_seg["pad_ms"],
    )
    del audio16

    min_d, max_d = cfg_seg["min_duration"], cfg_seg["max_duration"]
    out = []
    buf = None  # đoạn đang gộp, đơn vị giây

    def flush(b):
        if b is None:
            return
        s, e = b
        dur = e - s
        if dur < min_d:
            return
        if dur <= max_d:
            out.append((s, e, None))
            return
        # Chỉ xảy ra khi MỘT vùng nói liền đã dài hơn max_d (vì gộp luôn giữ tổng <= max_d).
        # Bản cũ chia đều theo thời gian -> điểm cắt rơi bừa vào giữa từ.
        out.extend(tach_doan_dai(audio, sr, s, e, min_d, max_d))

    for st in stamps:
        s, e = st["start"] / 16000.0, st["end"] / 16000.0
        if buf is None:
            buf = [s, e]
        elif (e - buf[0]) <= max_d and (s - buf[1]) < GOP_KHOANG_LANG_S:
            # gộp nếu khoảng lặng ngắn và tổng vẫn trong giới hạn
            buf[1] = e
        else:
            flush(buf)
            buf = [s, e]
    flush(buf)

    return [(int(s * sr), int(e * sr), d) for s, e, d in out]


# ----------------------------------------------------------------------------
# Diarization filter
# ----------------------------------------------------------------------------
_dia_cache = {}


def get_diarizer(hf_token: str | None):
    if "p" in _dia_cache:
        return _dia_cache["p"]
    try:
        from pyannote.audio import Pipeline
        # pyannote.audio 4.x đổi tên tham số use_auth_token -> token (env phoemo đang là 4.0.7)
        try:
            pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=hf_token)
        except TypeError:
            pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
        if torch.cuda.is_available():
            pipe.to(torch.device("cuda"))
        _dia_cache["p"] = pipe
    except Exception as e:
        print(f"  [CẢNH BÁO] Không tải được pyannote ({e}). Bỏ qua bước lọc đa giọng.")
        _dia_cache["p"] = None
    return _dia_cache["p"]


def is_single_speaker(wav_path: Path, hf_token: str | None) -> bool:
    pipe = get_diarizer(hf_token)
    if pipe is None:
        return True
    try:
        ann = pipe(str(wav_path))
        return len(set(ann.labels())) <= 1
    except Exception:
        return True


# ----------------------------------------------------------------------------
def main():
    import os

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/voices.yaml")
    ap.add_argument("--only", default=None)
    ap.add_argument("--xoa-doan-cu", action="store_true",
                    help="Xóa các đoạn cũ của giọng này trước khi chạy (dùng khi lần trước bị ngắt)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    sr = cfg["audio"]["sample_rate"]
    seg_cfg = cfg["segmentation"]
    filt = cfg["filtering"]
    seg_root = Path(cfg["paths"]["segments"])
    meta_root = Path(cfg["paths"]["meta"])
    hf_token = os.environ.get("HF_TOKEN")

    raw_rows = [
        json.loads(l)
        for l in (meta_root / "p1_raw.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    raw_rows = [r for r in raw_rows if not args.only or r["speaker_id"] == args.only]
    if not raw_rows:
        sys.exit(f"[LỖI] p1_raw.jsonl không có file nào"
                 + (f" của {args.only}" if args.only else "") + " — chạy bước cắt audio trước")

    voice_by_id = {v["speaker_id"]: v for v in cfg["voices"]}
    out_rows = []
    counters = {}
    n_cat_cung = 0

    for row in raw_rows:
        spk = row["speaker_id"]
        voice = voice_by_id[spk]
        use_demucs = voice.get("run_demucs", filt.get("run_demucs", False))
        src = Path(pth(row["raw_wav"]))
        print(f"\n[{spk}] {src.name}", flush=True)

        work = separate_vocals(src, sr) if use_demucs else src

        try:
            audio, file_sr = sf.read(str(work), dtype="float32", always_2d=False)
        except Exception as e:
            print(f"  [LỖI] đọc file: {e}")
            continue
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        spans = vad_segments(audio, file_sr, seg_cfg)
        n_cung = sum(d is not None for _, _, d in spans)
        n_cat_cung += n_cung
        print(f"  VAD -> {len(spans)} đoạn ({n_cung} đoạn có điểm cắt cứng giữa vùng nói liền)")

        out_dir = seg_root / spk
        out_dir.mkdir(parents=True, exist_ok=True)
        if spk not in counters:
            cu_doan = sorted(out_dir.glob("seg_*.wav"))
            if cu_doan and not args.xoa_doan_cu:
                # Đánh số tiếp để không ghi đè. Nếu lần trước bị ngắt giữa đường thì các đoạn cũ
                # sẽ thành rác không có trong manifest -> chạy lại với --xoa-doan-cu cho sạch.
                print(f"  [CHÚ Ý] đã có {len(cu_doan)} đoạn cũ trong {out_dir}, đánh số tiếp. "
                      f"Muốn làm lại từ đầu thì chạy với --xoa-doan-cu")
                counters[spk] = max(int(p.stem.split("_")[1]) for p in cu_doan)
            else:
                for p in cu_doan:
                    p.unlink()
                counters[spk] = 0

        n_kept = 0
        for (s, e, cat_cung_db) in spans:
            chunk = audio[s:e]
            if chunk.size == 0:
                continue
            counters[spk] += 1
            name = f"seg_{counters[spk]:06d}.wav"
            dst = out_dir / name
            sf.write(str(dst), chunk, file_sr, subtype="PCM_16")

            if filt.get("run_diarization", True) and not is_single_speaker(dst, hf_token):
                dst.unlink(missing_ok=True)
                continue

            out_rows.append({
                "id": f"{spk}_{name[:-4]}",
                "speaker_id": spk,
                "style": row["style"],
                # as_posix(): manifest phải chạy được cả trên Windows lẫn Linux (Colab)
                "wav": Path(dst).as_posix(),
                "duration": round(chunk.size / file_sr, 3),
                "source_file": src.name,
                "raw_wav": src.as_posix(),
                "start_s": round(s / file_sr, 3),
                "end_s": round(e / file_sr, 3),
                "cat_cung_db": cat_cung_db,
            })
            n_kept += 1

        print(f"  giữ lại {n_kept}")

    # Gộp manifest: thay toàn bộ dòng của các giọng xử lý lần này, giữ nguyên các giọng khác.
    # Xét theo giọng ĐÃ XỬ LÝ chứ không theo giọng có đoạn đầu ra: một giọng chạy lại mà không ra
    # đoạn nào thì dòng cũ của nó phải mất theo, vì file wav cũ đã bị xóa.
    out = meta_root / "p2_segments.jsonl"
    da_chay = {r["speaker_id"] for r in raw_rows}
    cu = []
    if out.is_file():
        cu = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
        cu = [r for r in cu if r["speaker_id"] not in da_chay]
    with out.open("w", encoding="utf-8") as fh:
        for r in cu + out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    total_h = sum(r["duration"] for r in out_rows) / 3600
    print(f"\n[XONG] {len(out_rows)} đoạn, {total_h:.2f} giờ của {len(da_chay)} giọng -> {out}")
    if n_cat_cung:
        print(f"  {n_cat_cung} đoạn có điểm cắt cứng (cột cat_cung_db), p4 lọc theo filtering.max_cat_cung_db")
    if cu:
        print(f"  giữ nguyên {len(cu)} đoạn của các giọng khác đã chạy trước")


if __name__ == "__main__":
    main()
