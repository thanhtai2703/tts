#!/usr/bin/env python3
"""
Quét file sách nói THÔ trước khi dựng dataset — mọi kết luận đều kèm số đo.

Trả lời bốn câu hỏi mà `pipeline/p0_audition.py` không trả lời được (p0 chỉ lấy vài cửa sổ mẫu):

  1. Nhạc hiệu đầu/cuối kết thúc ở giây thứ mấy?
     -> So khớp dạng sóng GIỮA CÁC FILE cùng bộ. Nhạc hiệu là cùng một đoạn audio nên
        tương quan ≈ 1 cho tới khi vào nội dung riêng thì rơi về ~0. Điểm rơi = mốc cắt.
  2. Có nhạc nền / nhiễu ở đoạn nào không?
     -> Dòng thời gian từng khối 30 s: sàn nhiễu, âm sắc vùng năng lượng thấp, băng tần.
  3. Có dấu hiệu đổi người đọc hoặc đóng vai mạnh không?
     -> Dòng thời gian F0 (trung vị, IQR) + đánh dấu khối lệch xa theo thống kê robust (MAD).
        Đây là DẤU HIỆU để nghe kiểm tra, không phải kết luận — phải nghe mới chắc.
  4. Độ to giữa các tập có đồng đều không?
     -> LUFS từng khối (ITU-R BS.1770 qua pyloudnorm) và LUFS cả file (trung bình có trọng số năng lượng).

Cách đo sàn nhiễu / âm sắc / băng tần giữ NGUYÊN như p0_audition.py để số liệu so sánh được với nhau.

  # quét một bộ (các file cùng một nguồn thu)
  python3 matcha_prep/audiobook_scan.py --files "data/Raw/Audiobook/X"/tap-*.mp3 --out reports/x

  # quét cả thư mục, mỗi thư mục con là một bộ
  python3 matcha_prep/audiobook_scan.py --dir data/Raw/Audiobook --out reports/audiobook

Kết quả trong --out:
  blocks.csv      dòng thời gian từng khối 30 s của từng file
  summary.csv     một dòng mỗi file: độ dài, LUFS, mốc nhạc hiệu, số khối bị đánh dấu
  intro_pairs.csv bằng chứng so khớp từng cặp file: độ lệch, tương quan, điểm rơi
  trim.tsv        mốc cắt đề xuất (file, bỏ đầu, bỏ cuối) — đầu vào cho bước dựng dataset
  nghe/           các đoạn 20 s để nghe kiểm tra: ranh giới nhạc hiệu, khối bị đánh dấu, mẫu ngẫu nhiên
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):          # console Windows mặc định cp1252
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

# Phân tích ở 44 100 Hz: đo băng tần tới 22 kHz (giải mã ở 22 050 Hz thì Nyquist chặn ở 11 kHz
# và mọi nguồn đều ra ~10,9 kHz). Dataset về sau vẫn dựng ở 22 050 Hz.
SR = 44100
FRAME_S = 0.025          # như p0_audition.py
N_FFT = 2048
BLOCK_S = 30.0           # độ phân giải dòng thời gian
AUDIO_EXT = {".mp3", ".aac", ".m4a", ".mp4", ".wav", ".flac", ".ogg", ".opus", ".wma", ".webm"}

# Ngưỡng
TONALITY_FLAG = 0.55     # giống ngưỡng "nhạc nền" của p0_audition.py
MAD_Z = 4.0              # khối lệch > 4 MAD so với trung vị F0 của file => đánh dấu để nghe
CORR_THRESH = 0.70       # dưới mức này coi là hai file đã khác nhau (đo ở dải < 2 kHz)
CORR_HOLD_S = 1.0        # phải thấp liên tục ngần này giây mới tính là điểm rơi


# --- Giải mã ----------------------------------------------------------------
def ffprobe_duration(path: Path) -> float:
    """CHÚ Ý: với AAC thô (ADTS) ffprobe chỉ ƯỚC LƯỢNG độ dài từ kích thước/bitrate.

    Đo trên nhung-dieu-1.aac: ffprobe báo 4594,5 s trong khi giải mã thật chỉ 4236,2 s (lệch 8,5%).
    Tua tới mốc vượt quá điểm kết thúc thật thì ffmpeg trả 0 mẫu và vẫn báo thành công.
    Vì vậy mọi mốc tính từ cuối file phải dùng độ dài ĐẾM ĐƯỢC khi quét (`scan_file`), không dùng hàm này.
    """

    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
           "-of", "default=nw=1:nk=1", str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def _decode_cmd(path: Path, start: float | None = None, dur: float | None = None) -> list[str]:
    cmd = ["ffmpeg", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.3f}"]
    # -vn -map a:0: bỏ ảnh bìa nhúng (nhiều file sách nói có mjpeg/png)
    cmd += ["-i", str(path), "-vn", "-map", "a:0", "-ac", "1",
            "-af", "aresample=resampler=soxr:precision=28", "-ar", str(SR),
            "-f", "s16le", "-"]
    return cmd


def decode_window(path: Path, start: float, dur: float) -> np.ndarray:
    raw = subprocess.run(_decode_cmd(path, start, dur), capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def decode_blocks(path: Path, block_samples: int):
    """Đọc file theo khối, không giữ cả file trong RAM (file dài tới 6 giờ)."""
    proc = subprocess.Popen(_decode_cmd(path), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    nbytes = block_samples * 2
    try:
        while True:
            buf = proc.stdout.read(nbytes)
            if not buf:
                break
            yield np.frombuffer(buf, dtype=np.int16).astype(np.float32) / 32768.0
    finally:
        proc.stdout.close()
        proc.wait()


# --- Phép đo trên một khối --------------------------------------------------
_WIN = np.hanning(N_FFT)
_FREQS = np.fft.rfftfreq(N_FFT, 1.0 / SR)


def frame_rms_db(x: np.ndarray) -> np.ndarray:
    fl = int(FRAME_S * SR)
    n = x.size // fl
    if n == 0:
        return np.array([])
    rms = np.sqrt((x[: n * fl].reshape(n, fl).astype(np.float64) ** 2).mean(axis=1)) + 1e-10
    return 20 * np.log10(rms)


def bandwidth_hz(x: np.ndarray) -> float:
    """Tần số cao nhất còn cao hơn đỉnh phổ 45 dB — cùng định nghĩa với p0_audition.py."""
    hop = N_FFT // 4
    n = max(0, (x.size - N_FFT) // hop)
    if n == 0:
        return 0.0
    n = min(n, 200)
    peak = np.abs(x).max() + 1e-12
    acc = np.zeros(N_FFT // 2 + 1)
    for i in range(n):
        seg = x[i * hop: i * hop + N_FFT] / peak
        acc += np.abs(np.fft.rfft(seg * _WIN)) ** 2
    spec_db = 10 * np.log10(acc / n + 1e-20)
    ref = spec_db[_FREQS >= 100].max()
    above = np.where(spec_db > ref - 45.0)[0]
    return float(_FREQS[above[-1]]) if above.size else 0.0


def tonality_low_energy(x: np.ndarray, rms_db: np.ndarray) -> float | None:
    """1 − độ phẳng phổ ở các frame năng lượng THẤP NHẤT (150–6000 Hz).

    Cao = có cấu trúc hài => nhạc. Thấp = phổ phẳng => nhiễu phòng/hiss.
    Lấy frame thấp nhất thay vì ngưỡng "lặng": khi nhạc nền to, nó lấp hết khoảng lặng.
    Giống hệt p0_audition.py để hai bên so được với nhau.
    """
    if rms_db.size < 10:
        return None
    fl = int(FRAME_S * SR)
    peak = np.abs(x).max() + 1e-12
    band = (_FREQS >= 150) & (_FREQS <= 6000)
    k_low = max(8, int(0.15 * rms_db.size))
    flats = []
    for k in np.argsort(rms_db)[:k_low][:16]:
        seg = x[k * fl: k * fl + N_FFT]
        if seg.size < N_FFT:
            continue
        if 20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-12) < -90:
            continue                      # im lặng số tuyệt đối, phổ vô nghĩa
        mag = np.abs(np.fft.rfft(seg / peak * _WIN))[band] + 1e-12
        flats.append(np.exp(np.mean(np.log(mag))) / mag.mean())
    return float(1.0 - np.mean(flats)) if flats else None


def mod_ratio(x: np.ndarray) -> float:
    """Tỉ lệ năng lượng điều biến 2–8 Hz trên toàn dải 0.2–20 Hz của đường bao.

    Tiếng nói có nhịp âm tiết ~4 Hz nên tỉ lệ này cao; nhạc nền liên tục thì thấp.
    Dùng để tìm đoạn nhạc hiệu KHÔNG có lời, kể cả khi nhạc hiệu mỗi tập một khác
    (lúc đó cách so khớp giữa các file không dùng được).
    """
    e = envelope(x, rate=100)
    if e.size < 100:
        return float("nan")
    e = np.log(e) - np.log(e).mean()
    spec = np.abs(np.fft.rfft(e * np.hanning(e.size))) ** 2
    f = np.fft.rfftfreq(e.size, 1 / 100.0)
    tot = spec[(f >= 0.2) & (f <= 20.0)].sum()
    return float(spec[(f >= 2.0) & (f <= 8.0)].sum() / (tot + 1e-12))


def f0_stats(x: np.ndarray, rms_db: np.ndarray, yin, seconds: float = 5.0) -> dict:
    """F0 trên đoạn to nhất của khối (tiết kiệm thời gian), lọc theo dải giọng người.

    Đây là DẤU HIỆU để nghe kiểm tra: F0 lệch xa = có thể đổi người đọc, đóng vai,
    hoặc hát. Không dùng làm kết luận.
    """
    fl = int(FRAME_S * SR)
    need = int(seconds * SR)
    if x.size <= need or rms_db.size < 4:
        seg = x
    else:                                  # cửa sổ có mức trung bình cao nhất
        w = max(1, need // fl)
        run = np.convolve(rms_db, np.ones(w) / w, mode="valid")
        seg = x[int(np.argmax(run)) * fl:][:need]
    if seg.size < SR:
        return {"f0_median": None, "f0_iqr": None, "voiced_ratio": None}
    f0 = yin(y=seg.astype(np.float64), fmin=60, fmax=400, sr=SR, frame_length=2048, hop_length=256)
    ok = f0[np.isfinite(f0) & (f0 > 65) & (f0 < 380)]
    if ok.size < 20:
        return {"f0_median": None, "f0_iqr": None, "voiced_ratio": float(ok.size / max(1, f0.size))}
    return {"f0_median": float(np.median(ok)),
            "f0_iqr": float(np.percentile(ok, 75) - np.percentile(ok, 25)),
            "voiced_ratio": float(ok.size / f0.size)}


def scan_file(path: Path, meter_cls, yin) -> tuple[list[dict], dict]:
    """Dòng thời gian từng khối + tổng hợp cả file."""
    dur = ffprobe_duration(path)
    block_n = int(BLOCK_S * SR)
    meter = meter_cls(SR) if meter_cls else None
    rows = []
    n_total = 0
    for i, x in enumerate(decode_blocks(path, block_n)):
        n_total += x.size
        if x.size < SR:                    # khối cuối quá ngắn để đo
            break
        rms_db = frame_rms_db(x)
        p90 = float(np.percentile(rms_db, 90))
        silent = rms_db < p90 - 25.0
        noise = float(np.percentile(rms_db[silent], 60)) if silent.sum() >= 5 else float(np.percentile(rms_db, 5))
        lufs = None
        if meter is not None:
            try:
                v = float(meter.integrated_loudness(x.astype(np.float64)))
                lufs = v if np.isfinite(v) else None
            except Exception:
                lufs = None
        row = {
            "file": path.name,
            "t_start": round(i * BLOCK_S, 1),
            "speech_db": round(p90, 1),
            "noise_db": round(noise, 1),
            "dyn_db": round(p90 - noise, 1),
            "silence_ratio": round(float(silent.mean()), 3),
            "tonality": tonality_low_energy(x, rms_db),
            "mod_2_8": round(mod_ratio(x), 3),
            "bandwidth_hz": round(bandwidth_hz(x)),
            "lufs": round(lufs, 2) if lufs is not None else None,
        }
        row.update(f0_stats(x, rms_db, yin) if yin else {})
        for k in ("tonality", "f0_median", "f0_iqr", "voiced_ratio"):
            if row.get(k) is not None:
                row[k] = round(row[k], 3)
        rows.append(row)

    dur_thuc = n_total / SR
    summary = {"file": path.name, "path": str(path),
               "gio": round(dur_thuc / 3600, 3),          # đếm mẫu khi giải mã — con số tin được
               "gio_ffprobe": round(dur / 3600, 3),
               "giay_thuc": round(dur_thuc, 1), "n_block": len(rows)}
    if dur > 0 and abs(dur - dur_thuc) / dur > 0.01:
        print(f"      [CHÚ Ý] {path.name}: ffprobe báo {dur:.0f} s nhưng giải mã được {dur_thuc:.0f} s "
              f"(lệch {abs(dur - dur_thuc):.0f} s) — dùng độ dài đếm được")
    if rows:
        def col(k):
            return np.array([r[k] for r in rows if r.get(k) is not None], dtype=float)

        sp, lf = col("speech_db"), col("lufs")
        summary.update({
            "speech_db_med": round(float(np.median(sp)), 1) if sp.size else None,
            "noise_db_med": round(float(np.median(col("noise_db"))), 1),
            "bandwidth_med": int(np.median(col("bandwidth_hz"))),
            "tonality_med": round(float(np.median(col("tonality"))), 3) if col("tonality").size else None,
            "mod_med": round(float(np.median(col("mod_2_8"))), 3) if col("mod_2_8").size else None,
            "mod_mad": round(float(np.median(np.abs(col("mod_2_8") - np.median(col("mod_2_8"))))), 3)
            if col("mod_2_8").size else None,
            # LUFS cả file: trung bình theo năng lượng (mọi khối dài bằng nhau)
            "lufs_file": round(float(10 * np.log10(np.mean(10 ** (lf / 10)))), 2) if lf.size else None,
            "lufs_spread": round(float(np.percentile(lf, 90) - np.percentile(lf, 10)), 2) if lf.size else None,
        })
    return rows, summary


# --- Nhạc hiệu đầu/cuối: so khớp giữa các file ------------------------------
def envelope(x: np.ndarray, rate: int = 100) -> np.ndarray:
    fl = max(1, SR // rate)
    n = x.size // fl
    return np.sqrt((x[: n * fl].reshape(n, fl).astype(np.float64) ** 2).mean(axis=1)) + 1e-10


def best_offset(a: np.ndarray, b: np.ndarray, max_shift_s: float = 5.0) -> tuple[int, float]:
    """Độ lệch (mẫu) của b so với a, tìm bằng tương quan chéo trên đường bao 100 Hz."""
    ea, eb = envelope(a), envelope(b)
    n = min(ea.size, eb.size)
    if n < 10:                              # tín hiệu rỗng/quá ngắn: không đồng bộ được
        return 0, 0.0
    ea, eb = ea[:n] - ea[:n].mean(), eb[:n] - eb[:n].mean()
    c = np.correlate(ea, eb, mode="full")
    lags = np.arange(-n + 1, n)
    m = np.abs(lags) <= int(max_shift_s * 100)
    k = int(np.argmax(c[m]))
    lag_frames = int(lags[m][k])
    denom = np.linalg.norm(ea) * np.linalg.norm(eb) + 1e-12
    return lag_frames * (SR // 100), float(c[m][k] / denom)


def lowband_corr(a: np.ndarray, b: np.ndarray, cutoff: float = 2000.0) -> float:
    """Tương quan ở dải < cutoff. Dải cao khác nhau giữa các lần giải mã nén mất dữ liệu,
    nên chỉ so dải thấp (cùng cách làm với matcha_prep/recut_nnn.py)."""
    n = min(a.size, b.size)
    if n < SR // 10:
        return 0.0
    f = np.fft.rfftfreq(n, 1 / SR) < cutoff
    fa, fb = np.fft.rfft(a[:n]) * f, np.fft.rfft(b[:n]) * f
    return float(np.real(np.vdot(fa, fb)) / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-12))


def divergence_time(a: np.ndarray, b: np.ndarray, win_s: float = 0.5, hop_s: float = 0.25) -> tuple[float, list[float]]:
    """Giây đầu tiên mà hai tín hiệu thôi giống nhau (tương quan thấp liên tục CORR_HOLD_S)."""
    win, hop = int(win_s * SR), int(hop_s * SR)
    n = min(a.size, b.size)
    if n < win:
        return 0.0, []
    corrs = [lowband_corr(a[s: s + win], b[s: s + win]) for s in range(0, n - win, hop)]
    need = max(1, int(CORR_HOLD_S / hop_s))
    low = 0
    for i, c in enumerate(corrs):
        low = low + 1 if c < CORR_THRESH else 0
        if low >= need:
            return (i - need + 1) * hop_s, corrs
    return float(len(corrs) * hop_s), corrs


def speech_onset(path: Path, head_s: float, ref: float, mad: float,
                 win: float = 4.0, hop: float = 1.0, hold: float = 5.0) -> tuple[float, list[float], float]:
    """Giây đầu tiên mà tín hiệu trở nên GIỐNG TIẾNG NÓI và giữ như vậy `hold` giây.

    Ngưỡng tự hiệu chỉnh theo chính file đó (trung vị − 1,5 MAD của chỉ số điều biến
    trên toàn file), nên không phụ thuộc vào một con số cố định đoán trước.
    Bắt được nhạc hiệu KHÔNG lời; không bắt được lời giới thiệu do chính người đọc nói
    (phần đó phải dựa vào transcript ở bước sau).
    """
    x = decode_window(path, 0.0, head_s)
    thr = ref - 1.5 * mad
    n = int((min(head_s, x.size / SR) - win) / hop)
    vals = [mod_ratio(x[int(i * hop * SR): int(i * hop * SR) + int(win * SR)]) for i in range(max(0, n))]
    need = max(1, int(hold / hop))
    run = 0
    for i, v in enumerate(vals):
        run = run + 1 if (np.isfinite(v) and v >= thr) else 0
        if run >= need:
            return (i - need + 1) * hop, vals, thr
    return 0.0, vals, thr


def floor_curve(x: np.ndarray, res: float = 1.0) -> np.ndarray:
    """Sàn nhiễu theo từng `res` giây: phân vị 10 của mức frame 25 ms."""
    fl = int(FRAME_S * SR)
    per = max(1, int(res / FRAME_S))
    db = frame_rms_db(x)
    n = db.size // per
    if n == 0:
        return np.array([])
    return np.percentile(db[: n * per].reshape(n, per), 10, axis=1)


def rolling_pct(c: np.ndarray, win: int = 21, q: float = 20.0) -> np.ndarray:
    """Phân vị trượt. Cần thiết vì sàn nhiễu đo theo TỪNG GIÂY không đáng tin:

    giây nào người đọc nói liên tục không nghỉ thì phân vị 10 vẫn là mức giọng, không phải sàn nhiễu.
    Đo trên dan-huong-01: sau mốc chuyển ở giây 384, vẫn có các giây lẻ ở −37..−48 dB xen giữa
    các giây −90 dB. Lấy phân vị trượt trên cửa sổ ~20 s thì các giây lẻ đó không còn chi phối.
    """
    from numpy.lib.stride_tricks import sliding_window_view
    if c.size < win:
        return c
    p = np.percentile(sliding_window_view(c, win), q, axis=1)
    pad = win // 2
    return np.concatenate([np.full(pad, p[0]), p, np.full(c.size - p.size - pad, p[-1])])


def bed_boundary(path: Path, clean_floor_db: float, head_s: float = 900.0, tail_s: float = 600.0,
                 res: float = 1.0, hold_s: float = 3.0, min_step_db: float = 10.0,
                 dur: float | None = None) -> dict:
    """Mốc kết thúc/bắt đầu của NỀN NHẠC, dựa trên bậc sàn nhiễu.

    Khi có nhạc nền phủ lên lời, sàn nhiễu trong các khoảng nghỉ bị nâng lên hàng chục dB.
    Ngưỡng lấy ở GIỮA mức nền và sàn nhiễu sạch của chính file đó, nên không cần hằng số đoán trước.
    Cách này bắt được cả đoạn nhạc CÓ lời đọc đè lên — hai cách dò kia không bắt được.
    """
    res_out = {}
    if dur is None:
        dur = ffprobe_duration(path)
    for side, (start, length) in (("dau", (0.0, head_s)),
                                  ("cuoi", (max(0.0, dur - tail_s), tail_s))):
        x = decode_window(path, start, length)
        c = floor_curve(x, res)
        if c.size < hold_s / res + 5:
            res_out[side] = None
            continue
        if side == "cuoi":
            c = c[::-1]                                  # dò ngược từ cuối file
        k = max(3, int(30.0 / res))
        bed = float(np.median(c[:k]))                    # mức nền ở rìa
        step = clean_floor_db - bed                      # âm nếu rìa bẩn hơn phần sạch
        if not np.isfinite(step) or step > -min_step_db:
            res_out[side] = 0.0                          # không có bậc => không có nền ở rìa
            res_out[f"{side}_bac_db"] = round(float(step), 1)
            continue
        thr = (bed + clean_floor_db) / 2.0
        c = rolling_pct(c, win=max(3, int(21 / res)))
        need = max(1, int(hold_s / res))
        run, cross = 0, None
        for i, v in enumerate(c):
            run = run + 1 if v < thr else 0
            if run >= need:
                cross = (i - need + 1) * res
                break
        # None = nền nhạc còn kéo dài quá cửa sổ quét; KHÔNG trả về độ dài cửa sổ,
        # vì con số đó trông như một mốc đã đo được.
        # Phân vị trượt (cửa sổ 21 s, căn giữa) báo sớm hơn mốc thật vài giây:
        # đo trên dan-huong-01, bậc thật ở giây 384, bộ dò báo 379. Cộng biên 10 s
        # (nửa cửa sổ) để mốc cắt chắc chắn nằm SAU phần nhạc.
        res_out[side] = float(cross) + 10.0 if cross is not None else None
        res_out[f"{side}_cross_tho_s"] = float(cross) if cross is not None else None
        res_out[f"{side}_bac_db"] = round(float(step), 1)
        res_out[f"{side}_nguong_db"] = round(float(thr), 1)
        res_out[f"{side}_het_cua_so"] = cross is None
    return res_out


def detect_shared_edges(paths: list[Path], head_s: float, tail_s: float, out: Path,
                        durs: dict | None = None) -> dict:
    """Mốc nhạc hiệu đầu/cuối, suy ra từ phần TRÙNG NHAU giữa các file cùng bộ."""
    if len(paths) < 2:
        print("  [BỎ QUA] cần ít nhất 2 file cùng bộ mới dò được nhạc hiệu chung")
        return {}

    durs = durs or {}
    heads, tails = {}, {}
    for p in paths:
        h = decode_window(p, 0.0, head_s)
        d = durs.get(p) or ffprobe_duration(p)
        t = decode_window(p, max(0.0, d - tail_s), tail_s)
        if h.size < SR or t.size < SR:
            print(f"  [BỎ QUA so khớp] {p.name}: giải mã được {h.size / SR:.1f} s đầu, "
                  f"{t.size / SR:.1f} s cuối")
            continue
        heads[p] = h
        tails[p] = t[::-1].copy()          # đảo thời gian để dùng chung hàm dò
    paths = [p for p in paths if p in heads]
    if len(paths) < 2:
        return {}

    pair_rows, res = [], {}
    for kind, sigs in (("dau", heads), ("cuoi", tails)):
        for p in paths:
            vals = []
            for q in paths:
                if q is p:
                    continue
                off, env_corr = best_offset(sigs[p], sigs[q])
                a = sigs[p][max(0, off):] if off >= 0 else sigs[p]
                b = sigs[q][max(0, -off):] if off < 0 else sigs[q]
                t, corrs = divergence_time(a, b)
                c0 = float(np.median(corrs[:4])) if len(corrs) >= 4 else 0.0
                # c0 thấp = hai file KHÔNG dùng chung đoạn audio nào ở phía này.
                # Không tính vào trung vị, nếu không sẽ báo nhầm "mốc 0 s" như thể đã đo được.
                if c0 >= CORR_THRESH:
                    vals.append(t)
                pair_rows.append({"phia": kind, "file": p.name, "doi_chieu": q.name,
                                  "lech_ms": round(off / SR * 1000, 1),
                                  "tuong_quan_dau": round(c0, 3),
                                  "diem_roi_s": round(t, 2),
                                  "tuong_quan_env": round(env_corr, 3)})
            # None = không có cặp nào trùng nhau ở phía này (khác với "trùng 0 giây")
            res.setdefault(p, {})[kind] = float(np.median(vals)) if vals else None
            res[p][f"{kind}_n_cap"] = len(vals)

    with (out / "intro_pairs.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pair_rows[0].keys()))
        w.writeheader()
        w.writerows(pair_rows)
    return res


# --- Đóng gói để nghe -------------------------------------------------------
def cut_for_listening(path: Path, start: float, out_wav: Path, seconds: float = 20.0):
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0.0, start):.2f}", "-t", f"{seconds:.2f}",
           "-i", str(path), "-vn", "-map", "a:0", "-ac", "1", "-ar", str(SR),
           "-c:a", "pcm_s16le", str(out_wav)]
    subprocess.run(cmd, capture_output=True, timeout=300)


def flag_blocks(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Khối nghi có nhạc (âm sắc cao) và khối F0 lệch xa (MAD robust)."""
    music = [r for r in rows if r.get("tonality") is not None and r["tonality"] >= TONALITY_FLAG]
    f0 = np.array([r["f0_median"] for r in rows if r.get("f0_median") is not None], dtype=float)
    outlier = []
    if f0.size >= 10:
        med = float(np.median(f0))
        mad = float(np.median(np.abs(f0 - med))) or 1e-6
        for r in rows:
            if r.get("f0_median") is None:
                continue
            z = abs(r["f0_median"] - med) / (1.4826 * mad)
            if z >= MAD_Z:
                outlier.append({**r, "f0_z": round(z, 1), "f0_file_med": round(med, 1)})
    return music, outlier


# --- Chạy -------------------------------------------------------------------
def scan_group(group: str, paths: list[Path], out_root: Path, args, meter_cls, yin) -> list[dict]:
    out = out_root / group.replace("/", "_").replace("\\", "_")
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n{'=' * 78}\nBỘ: {group}  ({len(paths)} file) -> {out}\n{'=' * 78}")

    all_rows, summaries = [], []
    for p in sorted(paths):
        rows, s = scan_file(p, meter_cls, yin)
        music, outlier = flag_blocks(rows)
        s["khoi_nghi_nhac"] = len(music)
        s["khoi_f0_lech"] = len(outlier)
        all_rows += rows
        summaries.append(s)
        print(f"  {p.name[:44]:<46}{s['gio']:>6.2f}h  {s['n_block']:>5} khối  "
              f"BW {(s.get('bandwidth_med') or 0) / 1000:>5.1f}kHz  nhiễu {s.get('noise_db_med') or float('nan'):>6.1f}dB  "
              f"LUFS {s.get('lufs_file') or float('nan'):>6.1f}  nhạc? {len(music):>3}  F0 lệch {len(outlier):>3}")
        for r in outlier[:3]:
            print(f"      · F0 lệch tại {int(r['t_start']) // 60:02d}:{int(r['t_start']) % 60:02d} "
                  f"— {r['f0_median']:.0f} Hz so với trung vị {r['f0_file_med']:.0f} Hz (z={r['f0_z']})")
        for r in music[:3]:
            print(f"      · âm sắc cao tại {int(r['t_start']) // 60:02d}:{int(r['t_start']) % 60:02d} "
                  f"— {r['tonality']:.2f} (ngưỡng {TONALITY_FLAG})")

        if args.nghe:
            rng = np.random.default_rng(0)
            for r in (music[:2] + outlier[:2]):
                tag = "nhac" if r in music else "f0"
                cut_for_listening(p, r["t_start"], out / "nghe" / f"{p.stem[:30]}_{tag}_{int(r['t_start']):06d}.wav")
            for t in rng.uniform(0.15, 0.85, size=2) * s["gio"] * 3600:
                cut_for_listening(p, float(t), out / "nghe" / f"{p.stem[:30]}_mau_{int(t):06d}.wav")

    durs = {Path(s["path"]): s["giay_thuc"] for s in summaries}      # độ dài ĐẾM ĐƯỢC, không tin ffprobe
    edges = detect_shared_edges(sorted(paths), args.head, args.tail, out, durs) if not args.no_edges else {}

    # Cách dò thứ hai, không cần file khác: tìm chỗ tín hiệu bắt đầu giống tiếng nói.
    onset_rows = []
    for s in summaries:
        p = Path(s["path"])
        if args.no_edges or s.get("mod_med") is None:
            s["bat_dau_co_loi_s"] = ""
            continue
        t0, curve, thr = speech_onset(p, args.head, s["mod_med"], s["mod_mad"] or 0.01)
        s["bat_dau_co_loi_s"] = round(t0, 1)
        s["nguong_mod"] = round(thr, 3)
        onset_rows += [{"file": p.name, "t": round(i * 1.0, 1), "mod_2_8": round(v, 3), "nguong": round(thr, 3)}
                       for i, v in enumerate(curve) if np.isfinite(v)]

        bed = bed_boundary(p, s["noise_db_med"], args.bed_window, args.bed_window * 2 / 3,
                           dur=s["giay_thuc"])
        s["nen_nhac_dau_s"] = round(bed["dau"], 1) if bed.get("dau") is not None else (
            f">{args.bed_window:.0f}" if bed.get("dau_het_cua_so") else "")
        s["nen_nhac_cuoi_s"] = round(bed["cuoi"], 1) if bed.get("cuoi") is not None else (
            f">{args.bed_window * 2 / 3:.0f}" if bed.get("cuoi_het_cua_so") else "")
        s["bac_san_nhieu_dau_db"] = bed.get("dau_bac_db", "")
        s["bac_san_nhieu_cuoi_db"] = bed.get("cuoi_bac_db", "")

    trim = []
    for s in summaries:
        p = Path(s["path"])
        e = edges.get(p, {})
        dau, cuoi = e.get("dau"), e.get("cuoi")
        s["nhac_hieu_dau_s"] = round(dau, 2) if dau is not None else ""
        s["nhac_hieu_cuoi_s"] = round(cuoi, 2) if cuoi is not None else ""
        s["so_cap_trung_dau"] = e.get("dau_n_cap", "")
        s["so_cap_trung_cuoi"] = e.get("cuoi_n_cap", "")
        def as_num(v):
            try:
                return float(v)
            except (TypeError, ValueError):
                return None            # "" hoặc ">900" (nền còn dài hơn cửa sổ quét)

        # Mốc đề xuất: lấy giá trị LỚN NHẤT trong ba cách dò (an toàn hơn — thà cắt thừa)
        bo_dau = max([v for v in (dau, as_num(s.get("bat_dau_co_loi_s")),
                                  as_num(s.get("nen_nhac_dau_s"))) if v is not None], default="")
        bo_cuoi = max([v for v in (cuoi, as_num(s.get("nen_nhac_cuoi_s"))) if v is not None], default="")
        trim.append((p.name, bo_dau if bo_dau != "" else "", bo_cuoi if bo_cuoi != "" else ""))
        if args.nghe and bo_dau not in ("", None):
            cut_for_listening(p, max(0.0, float(bo_dau) - 5), out / "nghe" / f"{p.stem[:30]}_ranh_gioi_dau.wav")
        if args.nghe and bo_cuoi not in ("", None):
            cut_for_listening(p, max(0.0, s["giay_thuc"] - float(bo_cuoi) - 10),
                              out / "nghe" / f"{p.stem[:30]}_ranh_gioi_cuoi.wav")

    print("\n  Mốc cắt đề xuất — PHẢI NGHE nghe/*_ranh_gioi_* để xác nhận trước khi dùng:")
    print(f"    {'File':<34}{'trùng file':>11}{'có lời':>8}{'bậc nền đầu':>13}{'nền nhạc':>10}"
          f"{'-> bỏ đầu':>11}{'bỏ cuối':>9}")
    for s, (name, bo_dau, bo_cuoi) in zip(summaries, trim):
        print(f"    {name[:33]:<34}{str(s['nhac_hieu_dau_s']):>11}{str(s.get('bat_dau_co_loi_s', '')):>8}"
              f"{str(s.get('bac_san_nhieu_dau_db', '')):>13}{str(s.get('nen_nhac_dau_s', '')):>10}"
              f"{str(bo_dau):>11}{str(bo_cuoi):>9}")
    if onset_rows:
        with (out / "onset_mod.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(onset_rows[0].keys()))
            w.writeheader()
            w.writerows(onset_rows)

    with (out / "blocks.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        keys = sorted({k for r in all_rows for k in r}, key=lambda k: (k != "file", k != "t_start", k))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(all_rows)
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        keys = sorted({k for r in summaries for k in r}, key=lambda k: (k != "file", k))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(summaries)
    with (out / "trim.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("file\tbo_dau_s\tbo_cuoi_s\n")
        for name, a, b in trim:
            fh.write(f"{name}\t{a}\t{b}\n")
    print(f"\n  -> {out}/blocks.csv · summary.csv · trim.tsv"
          + (" · intro_pairs.csv" if edges else "")
          + (f" · nghe/ ({len(list((out / 'nghe').glob('*.wav')))} đoạn)" if args.nghe and (out / "nghe").is_dir() else ""))
    return summaries


def selftest() -> int:
    """Kiểm chứng bộ dò trên tín hiệu tự tạo, nơi ĐÃ BIẾT trước đáp án.

    Không có bước này thì không phân biệt được "bộ dò báo 0 giây vì hai file thật sự
    khác nhau" với "bộ dò hỏng".
    """
    rng = np.random.default_rng(0)

    def noise(sec, seed):
        r = np.random.default_rng(seed)
        x = r.standard_normal(int(sec * SR)).astype(np.float32)
        k = np.hanning(64) / np.hanning(64).sum()          # lọc bớt dải cao cho giống audio thật
        return np.convolve(x, k, mode="same") * 0.2

    shared, tail_a, tail_b = noise(20, 1), noise(15, 2), noise(15, 3)
    a = np.concatenate([shared, tail_a])
    b = np.concatenate([shared, tail_b])
    cases, fails = [], 0

    t, _ = divergence_time(a, a.copy())
    cases.append(("hai tín hiệu giống hệt -> không có điểm rơi", t, t >= 34.0, "≥34 s"))

    t, _ = divergence_time(a, b)
    cases.append(("trùng 20 s đầu -> điểm rơi ≈ 20 s", t, 19.0 <= t <= 21.0, "19–21 s"))

    t, _ = divergence_time(noise(30, 4), noise(30, 5))
    cases.append(("hoàn toàn khác nhau -> rơi ngay", t, t <= 1.5, "≤1,5 s"))

    shift = int(0.4 * SR)
    b_shift = np.concatenate([np.zeros(shift, dtype=np.float32), b])
    off, env_c = best_offset(a, b_shift)
    cases.append(("lệch 400 ms -> tìm đúng độ lệch", -off / SR, abs(-off / SR - 0.4) <= 0.03, "0,40 ± 0,03 s"))
    t, _ = divergence_time(a, b_shift[max(0, -off):] if off < 0 else b_shift)
    cases.append(("sau khi đồng bộ -> vẫn ≈ 20 s", t, 19.0 <= t <= 21.0, "19–21 s"))

    # mod_ratio: tiếng nói có nhịp ~4 Hz, nhạc/nền liên tục thì không
    t_axis = np.arange(int(10 * SR)) / SR
    carrier = rng.standard_normal(t_axis.size).astype(np.float32) * 0.2
    speechy = carrier * (0.55 + 0.45 * np.sign(np.sin(2 * np.pi * 4.0 * t_axis)))
    cases.append(("điều biến 4 Hz > tín hiệu đều", mod_ratio(speechy) - mod_ratio(carrier),
                  mod_ratio(speechy) > mod_ratio(carrier) * 3, ">3 lần"))

    print("KIỂM CHỨNG BỘ DÒ")
    print("-" * 78)
    for name, val, ok, expect in cases:
        fails += (not ok)
        print(f"  {'ĐẠT ' if ok else 'HỎNG'}  {name:<48} đo {val:>8.2f}   kỳ vọng {expect}")
    print("-" * 78)
    print(f"  {len(cases) - fails}/{len(cases)} đạt")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description="Quét sách nói thô, xuất dòng thời gian và mốc nhạc hiệu")
    ap.add_argument("--selftest", action="store_true", help="Kiểm chứng bộ dò rồi thoát")
    ap.add_argument("--files", nargs="+", help="Các file CÙNG MỘT BỘ (cùng nguồn thu)")
    ap.add_argument("--dir", help="Thư mục; mỗi thư mục con là một bộ")
    ap.add_argument("--out", default=None, help="Thư mục kết quả (bắt buộc, trừ khi --selftest)")
    ap.add_argument("--head", type=float, default=240.0, help="Số giây đầu dùng để dò nhạc hiệu")
    ap.add_argument("--tail", type=float, default=180.0, help="Số giây cuối dùng để dò nhạc hiệu")
    ap.add_argument("--bed-window", type=float, default=900.0,
                    help="Số giây quét tìm mốc kết thúc nền nhạc ở đầu file (cuối file lấy 2/3 số này)")
    ap.add_argument("--no-edges", action="store_true", help="Bỏ bước dò nhạc hiệu")
    ap.add_argument("--no-f0", action="store_true", help="Bỏ F0 (nhanh hơn, mất dấu hiệu đổi giọng)")
    ap.add_argument("--nghe", action="store_true", default=True, help="Xuất đoạn nghe kiểm tra (mặc định bật)")
    ap.add_argument("--no-nghe", dest="nghe", action="store_false")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(selftest())

    if not args.out:
        sys.exit("[LỖI] thiếu --out")

    for exe in ("ffmpeg", "ffprobe"):
        if subprocess.run(["where" if sys.platform == "win32" else "which", exe],
                          capture_output=True).returncode != 0:
            sys.exit(f"[LỖI] cần {exe} trong PATH")

    try:
        import pyloudnorm
        meter_cls = pyloudnorm.Meter
    except ImportError:
        meter_cls = None
        print("[CHÚ Ý] không có pyloudnorm -> bỏ cột LUFS (pip install pyloudnorm)")
    yin = None
    if not args.no_f0:
        try:
            import librosa
            yin = librosa.yin
        except ImportError:
            print("[CHÚ Ý] không có librosa -> bỏ cột F0 (pip install librosa)")

    groups: dict[str, list[Path]] = {}
    if args.files:
        groups["bo"] = [Path(f) for f in args.files]
    if args.dir:
        root = Path(args.dir)
        if not root.is_dir():
            sys.exit(f"[LỖI] không thấy thư mục {root}")
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in AUDIO_EXT:
                rel = p.relative_to(root).parent
                groups.setdefault(str(rel) if str(rel) != "." else root.name, []).append(p)
    if not groups:
        sys.exit("[LỖI] cần --files hoặc --dir")

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    for g, ps in groups.items():
        scan_group(g, ps, out_root, args, meter_cls, yin)


if __name__ == "__main__":
    main()
