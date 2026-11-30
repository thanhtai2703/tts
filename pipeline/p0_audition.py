#!/usr/bin/env python3
"""
B0 — THẨM ĐỊNH NGUỒN. Chạy TRƯỚC p1_fetch.py.

Mục đích: loại nguồn xấu khi mới mất 2 phút, thay vì sau khi đã tải 20 giờ.
Chất lượng nguồn quyết định chất lượng model và KHÔNG sửa được về sau.

  # thẩm định một URL
  python pipeline/p0_audition.py --url "https://youtube.com/watch?v=..."

  # thẩm định cả playlist (tải mẫu 3 video)
  python pipeline/p0_audition.py --url "https://youtube.com/playlist?list=..." --samples 3

  # thẩm định mọi nguồn trong voices.yaml
  python pipeline/p0_audition.py --config config/voices.yaml

  # thẩm định file đã có sẵn trên máy (mp3/aac/m4a/wav... — giải mã bằng ffmpeg)
  python3 pipeline/p0_audition.py --file "data/Raw/Audiobook/X/tap-01.mp3"

  # thẩm định cả thư mục: mỗi thư mục con là một nhóm nguồn, có bảng từng file
  python3 pipeline/p0_audition.py --dir data/Raw/Audiobook --csv audition_audiobook.csv

  # lấy 5 cửa sổ 90 giây rải đều mỗi file thay vì 3
  python3 pipeline/p0_audition.py --dir data/Raw/Audiobook --samples 5 --seconds 90

Năm phép đo:
  1. Băng tần hữu dụng — phát hiện audio bị nén rồi upsample (nguyên nhân
     giọng nghe "đục" mà không hiểu tại sao)
  2. Nhạc nền / nhiễu — đo năng lượng còn lại trong các khoảng lặng
  3. Dải động — audio bị nén động quá mạnh làm mất prosody
  4. Clipping — méo không thể sửa
  5. Độ dài khả dụng — playlist có đủ giờ không

Kết quả: NHẬN / CÂN NHẮC / LOẠI cho từng nguồn.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

# Console Windows mặc định là cp1252, không in được tiếng Việt
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

# Ngưỡng đánh giá
TH = {
    "bandwidth_good": 9000.0,     # Hz — nguồn tốt phải có nội dung tới ~9kHz+
    "bandwidth_ok": 7500.0,       # dưới mức này giọng sẽ nghe đục
    "noise_floor_good": -50.0,    # dB — sàn nhiễu trong khoảng lặng
    "noise_floor_ok": -38.0,      # cao hơn = có nhạc nền / nhiễu
    "dyn_range_good": 30.0,       # dB — dải động (prosody cần dải động)
    "dyn_range_ok": 22.0,
    "clip_ratio_max": 0.001,      # tỉ lệ mẫu bị clip cho phép
    "silence_ratio_min": 0.05,    # phải có ít nhất 5% khoảng lặng
    "silence_ratio_max": 0.55,    # quá nhiều lặng = audio rời rạc
}


# ---------------------------------------------------------------------------
def probe_playlist(url: str) -> dict:
    """Lấy số video và tổng thời lượng playlist mà KHÔNG tải audio."""
    cmd = ["yt-dlp", "--flat-playlist", "-J", "--no-warnings", url]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        return {}
    try:
        data = json.loads(r.stdout)
    except Exception:
        return {}

    entries = data.get("entries") or [data]
    durs = [e.get("duration") or 0 for e in entries if isinstance(e, dict)]
    return {
        "title": data.get("title") or data.get("uploader") or "?",
        "n_videos": len(entries),
        "total_hours": sum(durs) / 3600.0,
        "mean_minutes": (np.mean(durs) / 60.0) if durs else 0.0,
    }


def download_sample(url: str, out_dir: Path, n_samples: int, seconds: int) -> list[Path]:
    """Tải một đoạn ngắn của n_samples video để nghe thử."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "yt-dlp", "-x", "--audio-format", "wav",
        "--playlist-items", f"1:{n_samples}",
        "--download-sections", f"*30-{30 + seconds}",
        "--force-keyframes-at-cuts",
        "-o", str(out_dir / "%(playlist_index)s_%(id)s.%(ext)s"),
        "--no-warnings", url,
    ]
    subprocess.run(cmd, capture_output=True, text=True, timeout=900)

    files = sorted(out_dir.glob("*.wav"))
    if files:
        return files

    # Dự phòng: một số nguồn không hỗ trợ --download-sections
    print("    (cắt đoạn thất bại, tải trọn video đầu tiên)")
    subprocess.run(
        ["yt-dlp", "-x", "--audio-format", "wav", "--playlist-items", "1",
         "-o", str(out_dir / "full.%(ext)s"), "--no-warnings", url],
        capture_output=True, text=True, timeout=1200,
    )
    return sorted(out_dir.glob("*.wav"))


# --- File có sẵn trên máy -------------------------------------------------
AUDIO_EXT = {".mp3", ".aac", ".m4a", ".mp4", ".wav", ".flac", ".ogg", ".opus", ".wma", ".webm"}


def ffprobe_info(path: Path) -> dict:
    """Định dạng THẬT của file. Đuôi file hay nói dối: nhiều .mp3 thực ra là AAC."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "a:0",
           "-show_entries", "stream=codec_name,sample_rate,channels:format=duration,bit_rate",
           "-of", "json", str(path)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        d = json.loads(r.stdout)
    except Exception:
        return {}
    st = (d.get("streams") or [{}])[0]
    fm = d.get("format") or {}
    return {
        "codec": st.get("codec_name", "?"),
        "sr": int(st.get("sample_rate") or 0),
        "channels": int(st.get("channels") or 0),
        "dur": float(fm.get("duration") or 0.0),
        "kbps": int(fm.get("bit_rate") or 0) // 1000,
    }


def decode_window(src: Path, start: float, seconds: int, out_wav: Path) -> bool:
    """Giải mã một cửa sổ về wav PCM, GIỮ NGUYÊN tần số lấy mẫu gốc.

    Không resample: phép đo băng tần phải nhìn thấy đúng phổ của nguồn.
    `-vn -map a:0` để bỏ ảnh bìa nhúng (mjpeg/png) mà nhiều file sách nói có.
    """
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.2f}", "-t", str(seconds),
           "-i", str(src), "-vn", "-map", "a:0", "-ac", "1", "-c:a", "pcm_s16le",
           str(out_wav)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except Exception:
        return False
    return r.returncode == 0 and out_wav.is_file() and out_wav.stat().st_size > 1024


def window_starts(duration: float, n: int, seconds: int) -> list[float]:
    """Vị trí các cửa sổ, rải đều trong khoảng 10%–90% để tránh nhạc hiệu đầu/cuối."""
    if duration <= seconds:
        return [0.0]
    lo, hi = 0.10 * duration, max(0.10 * duration, 0.90 * duration - seconds)
    if n <= 1 or hi <= lo:
        return [lo]
    step = (hi - lo) / (n - 1)
    return [lo + i * step for i in range(n)]


def analyze_media(path: Path, n_samples: int, seconds: int, keep_dir: Path | None) -> tuple[list[dict], dict]:
    """Giải mã vài cửa sổ của một file bất kỳ rồi đo. Trả về (metrics, thông tin định dạng)."""
    info = ffprobe_info(path)
    if not info or info.get("dur", 0) < 5:
        print(f"    [LỖI] không đọc được {path.name}")
        return [], info

    tmp = Path(tempfile.mkdtemp(prefix="audition_"))
    metrics = []
    try:
        for start in window_starts(info["dur"], n_samples, seconds):
            w = tmp / f"{path.stem[:40]}_{int(start):06d}.wav"
            if not decode_window(path, start, seconds, w):
                continue
            m = analyze(w)
            if m:
                m["file"] = f"{path.name} @{int(start // 60):02d}:{int(start % 60):02d}"
                metrics.append(m)
            if keep_dir is not None:
                keep_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(w, keep_dir / w.name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return metrics, info


def mean_metrics(metrics: list[dict]) -> dict:
    keys = ("bandwidth_hz", "noise_floor_db", "dyn_range_db", "clip_ratio",
            "silence_ratio", "tonality_in_silence", "speech_level_std")
    out = {}
    for k in keys:
        vals = [m[k] for m in metrics if m.get(k) is not None]
        out[k] = float(np.mean(vals)) if vals else None
    return out


def audition_files(paths: list[Path], group: str, n_samples: int, seconds: int,
                   keep: bool, rows: list[dict]) -> str:
    """Thẩm định một nhóm file: bảng từng file + kết luận chung cho nhóm.

    Bảng từng file là phần quan trọng nhất: một thư mục người đọc thường gồm
    nhiều bộ thu khác nhau (bitrate khác, phòng thu khác) và phải tách ra.
    """
    print(f"\n{'=' * 78}")
    print(f"NHÓM: {group}  ({len(paths)} file)")
    print("=" * 78)
    print(f"  {'File':<34}{'Codec':>7}{'kHz':>6}{'kbps':>6}{'Giờ':>6}"
          f"{'BW kHz':>8}{'Nhiễu':>7}{'Âm sắc':>8}{'Kết luận':>11}")
    print("  " + "-" * 76)

    all_metrics = []
    verdicts = []
    for p in sorted(paths):
        keep_dir = Path("audition_samples") / group if keep else None
        metrics, info = analyze_media(p, n_samples, seconds, keep_dir)
        if not metrics:
            print(f"  {p.name[:33]:<34}{'—':>7}{'—':>6}{'—':>6}{'—':>6}{'—':>8}{'—':>7}{'—':>8}{'LỖI':>11}")
            verdicts.append("LOẠI")
            continue

        agg = mean_metrics(metrics)
        v, notes = verdict(agg)
        verdicts.append(v)
        all_metrics.extend(metrics)
        ton = f"{agg['tonality_in_silence']:.2f}" if agg["tonality_in_silence"] is not None else "—"
        print(f"  {p.name[:33]:<34}{info.get('codec', '?'):>7}"
              f"{info.get('sr', 0) / 1000:>6.1f}{info.get('kbps', 0):>6}"
              f"{info.get('dur', 0) / 3600:>6.2f}"
              f"{agg['bandwidth_hz'] / 1000:>8.1f}{agg['noise_floor_db']:>7.0f}{ton:>8}{v:>11}")
        for n in notes:
            print(f"      · {n}")

        rows.append({
            "nhom": group, "file": p.name, "codec": info.get("codec", "?"),
            "sr": info.get("sr", 0), "kbps": info.get("kbps", 0),
            "gio": round(info.get("dur", 0) / 3600, 3),
            "bang_tan_hz": round(agg["bandwidth_hz"], 0),
            "san_nhieu_db": round(agg["noise_floor_db"], 1),
            "am_sac": round(agg["tonality_in_silence"], 3) if agg["tonality_in_silence"] is not None else "",
            "dai_dong_db": round(agg["dyn_range_db"], 1),
            "clip_pct": round(agg["clip_ratio"] * 100, 4),
            "bien_thien_muc_db": round(agg["speech_level_std"], 2) if agg["speech_level_std"] is not None else "",
            "ket_luan": v,
        })

    if not all_metrics:
        print("\n  >>> KẾT LUẬN NHÓM: LOẠI (không phân tích được file nào)")
        return "LOẠI"

    total_h = sum(r["gio"] for r in rows if r["nhom"] == group)
    print(f"\n  Tổng {total_h:.2f} giờ thô "
          f"· NHẬN {verdicts.count('NHẬN')} · CÂN NHẮC {verdicts.count('CÂN NHẮC')} · LOẠI {verdicts.count('LOẠI')}")
    print("  Kết luận nhóm dưới đây tính trên TRUNG BÌNH các file — quyết định nhận/loại")
    print("  phải dựa vào bảng từng file ở trên, vì một thư mục thường gồm nhiều bộ thu.")
    v = report(group, {}, all_metrics)
    if keep:
        print(f"\n      Mẫu audio giữ tại audition_samples/{group}/ — HÃY NGHE THỬ trước khi quyết định")
    return v


# ---------------------------------------------------------------------------
def analyze(wav_path: Path) -> dict | None:
    """Năm phép đo trên một file audio."""
    try:
        x, sr = sf.read(str(wav_path), dtype="float64", always_2d=False)
    except Exception as e:
        print(f"    [LỖI] đọc {wav_path.name}: {e}")
        return None
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.size < sr * 3:
        return None

    # giới hạn 120 giây cho nhanh
    x = x[: sr * 120]
    peak = np.abs(x).max() + 1e-12
    xn = x / peak

    res = {"file": wav_path.name, "sr": sr, "dur": round(x.size / sr, 1)}

    # --- (1) Băng tần hữu dụng ---
    n_fft = 2048
    hop = 512
    n_frames = max(1, (xn.size - n_fft) // hop)
    n_frames = min(n_frames, 400)
    win = np.hanning(n_fft)
    acc = np.zeros(n_fft // 2 + 1)
    for i in range(n_frames):
        seg = xn[i * hop: i * hop + n_fft]
        if seg.size < n_fft:
            break
        acc += np.abs(np.fft.rfft(seg * win)) ** 2
    acc /= max(1, n_frames)
    spec_db = 10 * np.log10(acc + 1e-20)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    # bỏ qua < 100Hz (rumble), lấy đỉnh làm mốc
    band = freqs >= 100
    ref = spec_db[band].max()
    above = np.where(spec_db > ref - 45.0)[0]
    res["bandwidth_hz"] = float(freqs[above[-1]]) if above.size else 0.0

    # --- (2)(3) Sàn nhiễu và dải động ---
    fl = int(0.025 * sr)
    nf = xn.size // fl
    rms = np.sqrt((xn[: nf * fl].reshape(nf, fl) ** 2).mean(axis=1)) + 1e-10
    rms_db = 20 * np.log10(rms)

    p90 = float(np.percentile(rms_db, 90))
    thresh = p90 - 25.0
    silent = rms_db < thresh
    res["silence_ratio"] = float(silent.mean())

    if silent.sum() >= 5:
        res["noise_floor_db"] = float(np.percentile(rms_db[silent], 60))
    else:
        res["noise_floor_db"] = float(np.percentile(rms_db, 5))
    res["speech_level_db"] = p90
    res["dyn_range_db"] = p90 - res["noise_floor_db"]

    # Độ biến thiên mức thoại — phát hiện NÉN ĐỘNG.
    # Giọng tự nhiên: std ~5-10 dB giữa các frame có tiếng.
    # Bị nén động (phát thanh/mastering): std < 3 dB, prosody bị san phẳng.
    voiced = rms_db[~silent]
    res["speech_level_std"] = float(voiced.std()) if voiced.size >= 20 else None

    # --- (2b) Cấu trúc âm sắc ở vùng năng lượng thấp => dấu hiệu NHẠC ---
    # Nhạc có đỉnh phổ rõ (flatness thấp); nhiễu phòng/hiss thì phổ phẳng.
    # QUAN TRỌNG: lấy các frame năng lượng THẤP NHẤT, không dùng ngưỡng "lặng".
    # Nếu nhạc nền to, nó lấp hết khoảng lặng và ngưỡng sẽ không tìm ra frame nào —
    # đúng lúc ta cần phép đo này nhất.
    tonal = None
    k_low = max(8, int(0.15 * nf))
    low_idx = np.argsort(rms_db)[:k_low]
    flats = []
    for k in low_idx[:16]:
        s = k * fl
        seg = xn[s: s + n_fft]
        if seg.size < n_fft:
            continue
        if 20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-12) < -90:
            continue  # im lặng số tuyệt đối, phổ vô nghĩa
        mag = np.abs(np.fft.rfft(seg * win)) + 1e-12
        mag = mag[(freqs >= 150) & (freqs <= 6000)]
        if mag.size:
            gm = np.exp(np.mean(np.log(mag)))
            flats.append(gm / mag.mean())
    if flats:
        tonal = float(1.0 - np.mean(flats))  # càng cao càng có cấu trúc nhạc
    res["tonality_in_silence"] = tonal

    # --- (4) Clipping ---
    res["clip_ratio"] = float((np.abs(x) >= 0.999 * peak).mean())

    return res


def verdict(m: dict) -> tuple[str, list[str]]:
    """
    Trả về (NHẬN|CÂN NHẮC|LOẠI, danh sách ghi chú).

    Tách hai loại vấn đề:
      - NGHIÊM TRỌNG (critical): không sửa được bằng xử lý -> buộc LOẠI
      - Cảnh báo (warning): dùng được nhưng cần lọc mạnh hơn -> hạ xuống CÂN NHẮC
    Không dùng tổng điểm để "bù trừ" cho lỗi nghiêm trọng — một nguồn băng tần
    4 kHz thì sàn nhiễu tốt cũng không cứu được.
    """
    critical, warning = [], []

    # --- Băng tần: không sửa được, thông tin đã mất ---
    bw = m.get("bandwidth_hz", 0)
    if bw < TH["bandwidth_ok"]:
        critical.append(f"BĂNG TẦN QUÁ HẸP ({bw / 1000:.1f} kHz) — audio đã bị nén "
                        f"nặng rồi upsample. Thông tin tần số cao đã mất vĩnh viễn, "
                        f"giọng sinh ra sẽ nghe đục.")
    elif bw < TH["bandwidth_good"]:
        warning.append(f"băng tần hơi hẹp ({bw / 1000:.1f} kHz) — dùng được nhưng "
                       f"không nên trộn với nguồn băng rộng trong cùng một giọng")

    # --- Sàn nhiễu: có thể giảm bằng demucs nếu là nhạc, không nếu là nhiễu phòng ---
    nf = m.get("noise_floor_db", 0)
    ton = m.get("tonality_in_silence")
    if nf > TH["noise_floor_ok"]:
        if ton is not None and ton > 0.55:
            warning.append(f"SÀN NHIỄU CAO ({nf:.0f} dB) kèm âm sắc có cấu trúc "
                           f"(tonality {ton:.2f}) — gần như chắc chắn là NHẠC NỀN. "
                           f"Bật run_demucs cho giọng này và thẩm định lại.")
        else:
            critical.append(f"SÀN NHIỄU CAO ({nf:.0f} dB), phổ phẳng — nhiễu phòng "
                            f"hoặc hiss. Demucs KHÔNG xử lý được loại này.")
    elif nf > TH["noise_floor_good"]:
        warning.append(f"sàn nhiễu hơi cao ({nf:.0f} dB)")

    # --- Clipping: méo vĩnh viễn ---
    cr = m.get("clip_ratio", 0)
    if cr > TH["clip_ratio_max"] * 10:
        critical.append(f"CLIPPING {cr * 100:.2f}% mẫu — méo vĩnh viễn, không sửa được")
    elif cr > TH["clip_ratio_max"]:
        warning.append(f"có clipping nhẹ ({cr * 100:.3f}%)")

    # --- Nén động: làm mất chính cái bạn cần học (prosody) ---
    sls = m.get("speech_level_std")
    if sls is not None and sls < 2.5:
        critical.append(f"NÉN ĐỘNG NẶNG (biến thiên mức thoại chỉ {sls:.1f} dB) — "
                        f"prosody đã bị san phẳng. Đây là thứ bạn cần học, "
                        f"nguồn này không còn nó.")
    elif sls is not None and sls < 5.0:
        warning.append(f"mức thoại khá đều ({sls:.1f} dB) — có nén động, "
                       f"biến thiên phong cách bị giảm. Dùng được nhưng đừng "
                       f"trộn với nguồn không nén trong cùng một giọng.")

    dr = m.get("dyn_range_db", 0)
    if dr < TH["dyn_range_ok"]:
        warning.append(f"dải động thấp ({dr:.0f} dB)")

    # --- Tỉ lệ khoảng lặng ---
    sr_ratio = m.get("silence_ratio", 0)
    if sr_ratio < TH["silence_ratio_min"]:
        warning.append(f"quá ít khoảng lặng ({sr_ratio * 100:.0f}%) — nói liên tục "
                       f"không ngắt, hoặc có nền phủ kín")
    elif sr_ratio > TH["silence_ratio_max"]:
        warning.append(f"quá nhiều khoảng lặng ({sr_ratio * 100:.0f}%) — audio rời rạc, "
                       f"VAD sẽ cắt vụn")

    notes = critical + warning
    if critical:
        return "LOẠI", notes
    if warning:
        return "CÂN NHẮC", notes
    return "NHẬN", notes


def report(name: str, pl: dict, metrics: list[dict]):
    print(f"\n{'=' * 70}")
    print(f"NGUỒN: {name}")
    print("=" * 70)

    if pl:
        print(f"  {pl.get('n_videos', '?')} video · {pl.get('total_hours', 0):.1f} giờ tổng "
              f"· trung bình {pl.get('mean_minutes', 0):.0f} phút/video")
        if pl.get("total_hours", 0) < 3:
            print(f"  [CHÚ Ý] chỉ {pl['total_hours']:.1f} giờ — có thể không đủ cho một giọng")

    if not metrics:
        print("  [LỖI] không phân tích được audio nào")
        return "LOẠI"

    agg = {}
    for k in ("bandwidth_hz", "noise_floor_db", "dyn_range_db", "clip_ratio",
              "silence_ratio", "tonality_in_silence", "speech_level_std"):
        vals = [m[k] for m in metrics if m.get(k) is not None]
        agg[k] = float(np.mean(vals)) if vals else None

    print(f"\n  {'Phép đo':<28}{'Giá trị':>12}   Đánh giá")
    print("  " + "-" * 64)
    rows = [
        ("Băng tần hữu dụng", f"{agg['bandwidth_hz'] / 1000:.1f} kHz",
         agg["bandwidth_hz"] >= TH["bandwidth_ok"]),
        ("Sàn nhiễu (khoảng lặng)", f"{agg['noise_floor_db']:.0f} dB",
         agg["noise_floor_db"] <= TH["noise_floor_ok"]),
        ("Dải động", f"{agg['dyn_range_db']:.0f} dB",
         agg["dyn_range_db"] >= TH["dyn_range_ok"]),
        ("Tỉ lệ clipping", f"{agg['clip_ratio'] * 100:.3f} %",
         agg["clip_ratio"] <= TH["clip_ratio_max"]),
        ("Tỉ lệ khoảng lặng", f"{agg['silence_ratio'] * 100:.0f} %",
         TH["silence_ratio_min"] <= agg["silence_ratio"] <= TH["silence_ratio_max"]),
    ]
    if agg["speech_level_std"] is not None:
        rows.append(("Biến thiên mức thoại", f"{agg['speech_level_std']:.1f} dB",
                     agg["speech_level_std"] >= 5.0))
    if agg["tonality_in_silence"] is not None:
        rows.append(("Âm sắc vùng năng lượng thấp", f"{agg['tonality_in_silence']:.2f}",
                     agg["tonality_in_silence"] <= 0.55))
    for label, val, ok in rows:
        print(f"  {label:<28}{val:>12}   {'ok' if ok else 'VẤN ĐỀ'}")

    v, notes = verdict(agg)
    print(f"\n  >>> KẾT LUẬN: {v}")
    if not notes:
        print("      - không phát hiện vấn đề đáng kể")
    for n in notes:
        print(f"      - {n}")
    return v


# ---------------------------------------------------------------------------
def audition_url(url: str, name: str, n_samples: int, seconds: int, keep: bool):
    pl = probe_playlist(url)
    tmp = Path(tempfile.mkdtemp(prefix="audition_"))
    try:
        files = download_sample(url, tmp, n_samples, seconds)
        if not files:
            print(f"\n[LỖI] không tải được mẫu từ {url}")
            return "LOẠI"
        metrics = [m for m in (analyze(f) for f in files) if m]
        v = report(name or pl.get("title", url), pl, metrics)
        if keep:
            dest = Path("audition_samples") / (name or "src")
            dest.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, dest / f.name)
            print(f"\n      Mẫu audio giữ tại {dest}/ — HÃY NGHE THỬ trước khi quyết định")
        return v
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None)
    ap.add_argument("--file", default=None, nargs="+",
                    help="Thẩm định file có sẵn trên máy (nhiều file cũng được)")
    ap.add_argument("--dir", default=None,
                    help="Thẩm định thư mục: mỗi thư mục con là một nhóm nguồn")
    ap.add_argument("--csv", default=None, help="Ghi bảng từng file ra CSV (cho bảng theo dõi nguồn)")
    ap.add_argument("--config", default=None, help="Thẩm định mọi nguồn trong voices.yaml")
    ap.add_argument("--samples", type=int, default=2, help="Số video/cửa sổ lấy mẫu")
    ap.add_argument("--seconds", type=int, default=90, help="Số giây mỗi mẫu")
    ap.add_argument("--keep", action="store_true", default=True,
                    help="Giữ mẫu audio lại để nghe (mặc định bật)")
    ap.add_argument("--no-keep", dest="keep", action="store_false")
    args = ap.parse_args()

    if args.file or args.dir:
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            sys.exit("[LỖI] cần ffmpeg và ffprobe trong PATH")

        rows: list[dict] = []
        groups: dict[str, list[Path]] = {}
        if args.file:
            groups["file_le"] = [Path(f) for f in args.file]
        if args.dir:
            root = Path(args.dir)
            if not root.is_dir():
                sys.exit(f"[LỖI] không thấy thư mục {root}")
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix.lower() in AUDIO_EXT:
                    rel = p.relative_to(root).parent
                    groups.setdefault(str(rel) if str(rel) != "." else root.name, []).append(p)
            if not groups:
                sys.exit(f"[LỖI] không thấy file audio nào trong {root}")

        results = {g: audition_files(ps, g, args.samples, args.seconds, args.keep, rows)
                   for g, ps in groups.items()}

        if args.csv and rows:
            import csv
            out = Path(args.csv)
            with out.open("w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            print(f"\n  Bảng từng file: {out}")

        if len(results) > 1:
            print(f"\n\n{'=' * 78}")
            print("TỔNG HỢP THEO NHÓM")
            print("=" * 78)
            for g, v in results.items():
                h = sum(r["gio"] for r in rows if r["nhom"] == g)
                print(f"  {g:<44}{h:>7.2f} giờ   {v}")
        return

    if args.url:
        audition_url(args.url, "", args.samples, args.seconds, args.keep)
        return

    if args.config:
        if shutil.which("yt-dlp") is None:
            sys.exit("[LỖI] cần yt-dlp: pip install yt-dlp")
        import yaml
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        results = {}
        for voice in cfg["voices"]:
            spk = voice["speaker_id"]
            srcs = [s for s in voice.get("sources", []) if "PLACEHOLDER" not in str(s)]
            if not srcs:
                print(f"\n[BỎ QUA] {spk}: chưa khai báo URL thật")
                continue
            vs = [audition_url(u, spk, args.samples, args.seconds, args.keep)
                  for u in srcs]
            results[spk] = "LOẠI" if "LOẠI" in vs else (
                "CÂN NHẮC" if "CÂN NHẮC" in vs else "NHẬN")

        print(f"\n\n{'=' * 70}")
        print("TỔNG HỢP")
        print("=" * 70)
        for spk, v in results.items():
            print(f"  {spk:<26} {v}")
        n_ok = sum(1 for v in results.values() if v == "NHẬN")
        print(f"\n  {n_ok}/{len(results)} nguồn đạt mức NHẬN")
        if n_ok < len(results):
            print("  Nguồn CÂN NHẮC: dùng được nhưng bật run_demucs và lọc mạnh hơn.")
            print("  Nguồn LOẠI: tìm nguồn khác, đừng cố xử lý.")
        return

    ap.print_help()


if __name__ == "__main__":
    main()
