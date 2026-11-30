#!/usr/bin/env python3
"""
B1 — Tải audio nguồn và chuẩn hóa.

Cho mỗi giọng trong voices.yaml:
  1. yt-dlp tải audio tốt nhất
  2. ffmpeg -> 22050 Hz, mono, WAV 16-bit
  3. loudness normalize -23 LUFS (đồng nhất mức âm giữa các nguồn)

Kết quả: data/raw/<speaker_id>/*.wav

Chạy lại được: file đã tồn tại sẽ bị bỏ qua.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

# Console Windows mac dinh cp1252, khong in duoc tieng Viet
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")



def check_tools():
    missing = [t for t in ("yt-dlp", "ffmpeg") if shutil.which(t) is None]
    if missing:
        sys.exit(f"[LỖI] Thiếu công cụ: {', '.join(missing)}\n"
                 f"  yt-dlp: pip install yt-dlp\n"
                 f"  ffmpeg: apt install ffmpeg / brew install ffmpeg")


def download(url: str, out_dir: Path) -> None:
    """Tải audio về out_dir dưới dạng .m4a/.webm (chưa chuẩn hóa)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "yt-dlp",
        "-x", "--audio-format", "best",
        "--no-playlist-reverse",
        "--download-archive", str(out_dir / ".archive.txt"),
        "-o", str(out_dir / "%(id)s.%(ext)s"),
        "--no-warnings",
        url,
    ]
    print(f"  [tải] {url}")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  [CẢNH BÁO] yt-dlp trả về {r.returncode}")
        print("  " + (r.stderr or "").strip()[-600:])


def normalize(src: Path, dst: Path, sr: int, lufs: float) -> bool:
    """Chuẩn hóa 1 file -> WAV mono sr Hz, loudness lufs. True nếu thành công."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src),
        "-af", f"loudnorm=I={lufs}:TP=-1.5:LRA=11",
        "-ar", str(sr), "-ac", "1",
        "-c:a", "pcm_s16le",
        str(dst),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  [CẢNH BÁO] ffmpeg lỗi trên {src.name}: {(r.stderr or '').strip()[:300]}")
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/voices.yaml")
    ap.add_argument("--only", default=None, help="Chỉ xử lý một speaker_id")
    args = ap.parse_args()

    check_tools()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    sr = cfg["audio"]["sample_rate"]
    lufs = cfg["audio"]["target_lufs"]
    raw_root = Path(cfg["paths"]["raw_audio"])
    meta_root = Path(cfg["paths"]["meta"])
    meta_root.mkdir(parents=True, exist_ok=True)

    manifest = []

    for voice in cfg["voices"]:
        spk = voice["speaker_id"]
        if args.only and spk != args.only:
            continue

        sources = [s for s in voice.get("sources", []) if "PLACEHOLDER" not in str(s)]
        if not sources:
            print(f"[BỎ QUA] {spk}: chưa khai báo URL thật trong voices.yaml")
            continue

        print(f"\n=== {spk} ({voice.get('style')}) ===")
        dl_dir = raw_root / spk / "_download"
        for url in sources:
            download(url, dl_dir)

        # Chuẩn hóa mọi file vừa tải
        out_dir = raw_root / spk
        exts = {".m4a", ".webm", ".mp3", ".opus", ".wav", ".ogg", ".mp4", ".aac"}
        files = sorted(p for p in dl_dir.iterdir() if p.suffix.lower() in exts)

        n_ok = 0
        for f in files:
            dst = out_dir / f"{f.stem}.wav"
            if dst.exists():
                n_ok += 1
                continue
            if normalize(f, dst, sr, lufs):
                n_ok += 1

        print(f"  -> {n_ok} file đã chuẩn hóa tại {out_dir}")

        for p in sorted(out_dir.glob("*.wav")):
            manifest.append({
                "speaker_id": spk,
                "style": voice.get("style"),
                "raw_wav": str(p),
            })

    out = meta_root / "p1_raw.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for row in manifest:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\n[XONG] {len(manifest)} file audio gốc -> {out}")
    if not manifest:
        print("[CHÚ Ý] Không có file nào. Kiểm tra lại URL trong config/voices.yaml")


if __name__ == "__main__":
    main()
