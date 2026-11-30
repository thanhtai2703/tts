#!/usr/bin/env python3
"""
Thay `pipeline/p1_fetch.py` khi audio đã có sẵn trên đĩa (không tải từ YouTube).

Việc của script này:
  1. Cắt bỏ nhạc đầu/cuối theo `trim.tsv` mà `audiobook_scan.py` sinh ra.
  2. Cắt bỏ các khối nghi có nhạc ở GIỮA file theo `blocks.csv` (tùy chọn `--bo-khoi-nhac`).
     Mỗi vùng sạch còn lại được ghi thành MỘT file riêng, không nối lại với nhau:
     nối hai mép cắt sẽ tạo chỗ đứt đột ngột mà VAD ở bước sau đọc thành ranh giới giả.
  3. Chuyển 22 050 Hz mono (soxr), chuẩn hóa độ to về mức trong config.
  4. Ghi `<paths.raw_audio>/<speaker_id>/*.wav` (data/cut) + `meta/p1_raw.jsonl` đúng định dạng p2_segment.py chờ đợi.

  # chạy thử một tập
  python3 matcha_prep/audiobook_cut.py --src-dir "data/Raw/Audiobook/Mạnh Tuấn" \\
      --trim reports/dan_huong/bo/trim.tsv --blocks reports/dan_huong/bo/blocks.csv \\
      --only dan-huong-04.mp3 --spk narrative_01 --style narrative

  # cả bộ
  python3 matcha_prep/audiobook_cut.py --src-dir "data/Raw/Audiobook/Mạnh Tuấn" \\
      --trim reports/dan_huong/bo/trim.tsv --spk narrative_01 --style narrative

Chạy lại được: file đã có thì bỏ qua, trừ khi có `--ghi-de`. File được ghi ra tên tạm rồi mới đổi tên,
nên phiên Colab bị ngắt giữa chừng không để lại file cụt mang tên thật.

Bộ nhớ: audio giữ ở int16 (6,2 giờ = 1 GB), đo độ to và ghi file theo từng khúc 60 s. Bản cũ chuyển cả
vùng sang float64 để đo độ to, với chien-tranh-1 (6,2 giờ, một vùng duy nhất) cần ~15 GB, quá RAM Colab.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

TONALITY_FLAG = 0.55     # giống audiobook_scan.py và p0_audition.py
BLOCK_S = 30.0           # độ dài khối trong blocks.csv
LE_KHOI_S = 2.0          # nới thêm mỗi đầu khối nhạc khi cắt bỏ
MIN_VUNG_S = 20.0        # vùng sạch ngắn hơn ngần này thì bỏ, không đáng dựng
PEAK_MAX = 0.97          # trần biên độ sau khi chuẩn hóa độ to
KHUC_S = 60.0            # độ dài khúc khi đo độ to / ghi file


def decode(path: Path, sr: int) -> np.ndarray:
    """Giải mã cả file về mono int16 (giữ int16 cho nhẹ). `-vn -map a:0` để bỏ ảnh bìa nhúng."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-map", "a:0", "-ac", "1",
           "-af", "aresample=resampler=soxr:precision=28", "-ar", str(sr), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16)


def khuc_float(x: np.ndarray, sr: int):
    """Duyệt mảng int16 theo từng khúc, mỗi khúc đổi sang float32 [-1, 1]."""
    n = int(KHUC_S * sr)
    for i in range(0, x.size, n):
        yield x[i:i + n].astype(np.float32) / 32768.0


def do_lufs(x: np.ndarray, sr: int, meter) -> float:
    """Độ to tích hợp (BS.1770) của tín hiệu mono, tính theo từng khúc thay vì nạp cả mảng.

    Dùng đúng bộ lọc K-weighting của pyloudnorm (lọc từng khúc, mang trạng thái bộ lọc sang khúc sau
    nên kết quả lọc y hệt lọc cả mảng một lần), rồi gate như meter.integrated_loudness: khối 400 ms
    chồng 75 %, ngưỡng tuyệt đối -70 LUFS, ngưỡng tương đối -10 dB.
    """
    from scipy.signal import lfilter
    filters = list(meter._filters.values())
    zi = [np.zeros(max(len(f.a), len(f.b)) - 1) for f in filters]
    hop = int(round(0.1 * sr))                 # bước 100 ms; khối 400 ms = 4 bước
    tong_buoc, du = [], np.zeros(0)
    for c in khuc_float(x, sr):
        y = c.astype(np.float64)
        for k, f in enumerate(filters):
            y, zi[k] = lfilter(f.b, f.a, y, zi=zi[k])
            y = y * f.passband_gain
        y = np.concatenate([du, y * y])
        m = y.size // hop
        tong_buoc.append(y[:m * hop].reshape(m, hop).sum(axis=1))
        du = y[m * hop:]
    s = np.concatenate(tong_buoc) if tong_buoc else np.zeros(0)
    if s.size < 4:
        return float("-inf")
    z = (s[:-3] + s[1:-2] + s[2:-1] + s[3:]) / (4 * hop)
    with np.errstate(divide="ignore"):
        l = -0.691 + 10 * np.log10(z)
        g = l >= -70.0
        if not g.any():
            return float("-inf")
        nguong = -0.691 + 10 * np.log10(z[g].mean()) - 10.0
        g = (l > nguong) & (l > -70.0)
        return float(-0.691 + 10 * np.log10(z[g].mean())) if g.any() else float("-inf")


def doc_trim(path: Path) -> dict:
    out = {}
    for r in csv.DictReader(path.open(encoding="utf-8"), delimiter="\t"):
        def num(v):
            try:
                return float(v)
            except (TypeError, ValueError):
                return 0.0          # "" hoặc ">900": không dò được mốc -> không cắt
        out[r["file"]] = (num(r.get("bo_dau_s")), num(r.get("bo_cuoi_s")))
    return out


def khoi_nhac(path: Path, ten_file: str) -> list[tuple[float, float]]:
    """Các khoảng thời gian bị đánh dấu nghi có nhạc, đã gộp khoảng liền nhau."""
    kho = []
    for r in csv.DictReader(path.open(encoding="utf-8-sig")):
        if r["file"] != ten_file or not r.get("tonality"):
            continue
        if float(r["tonality"]) >= TONALITY_FLAG:
            t = float(r["t_start"])
            kho.append((t - LE_KHOI_S, t + BLOCK_S + LE_KHOI_S))
    kho.sort()
    gop = []
    for a, b in kho:
        if gop and a <= gop[-1][1]:
            gop[-1] = (gop[-1][0], max(gop[-1][1], b))
        else:
            gop.append((a, b))
    return gop


def vung_sach(t0: float, t1: float, bo: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """[t0, t1] trừ đi các khoảng trong `bo`."""
    vung = [(t0, t1)]
    for a, b in bo:
        moi = []
        for x, y in vung:
            if b <= x or a >= y:
                moi.append((x, y))
                continue
            if a > x:
                moi.append((x, min(a, y)))
            if b < y:
                moi.append((max(b, x), y))
        vung = moi
    return [(a, b) for a, b in vung if b - a >= MIN_VUNG_S]


def tinh_gain(x: np.ndarray, sr: int, lufs_dich: float, meter) -> tuple[float, dict]:
    """Hệ số khuếch đại để đạt độ to đích, nhưng không để vượt trần biên độ
    (thà nhỏ hơn mức đích còn hơn méo). `x` là int16."""
    info = {"lufs_truoc": None, "lufs_sau": None, "gain_db": 0.0, "bi_gioi_han": False}
    if meter is None or x.size < sr:
        return 1.0, info
    try:
        lufs = do_lufs(x, sr, meter)
    except Exception as e:
        print(f"    [CẢNH BÁO] không đo được độ to ({e}), giữ nguyên mức")
        return 1.0, info
    if not np.isfinite(lufs):
        return 1.0, info
    gain = 10 ** ((lufs_dich - lufs) / 20)
    peak = max(int(x.max()), -int(x.min())) / 32768.0 + 1e-12   # int(): -(-32768) tràn int16
    if peak * gain > PEAK_MAX:
        gain = PEAK_MAX / peak
        info["bi_gioi_han"] = True
    info.update(lufs_truoc=round(lufs, 2), gain_db=round(20 * np.log10(gain), 2),
                lufs_sau=round(lufs + 20 * np.log10(gain), 2))
    return gain, info


def ghi_wav(dst: Path, x: np.ndarray, sr: int, gain: float) -> None:
    """Ghi từng khúc ra file tạm rồi đổi tên: bị ngắt giữa chừng thì không có file cụt mang tên thật."""
    tmp = dst.with_name(dst.name + ".part")
    with sf.SoundFile(str(tmp), "w", samplerate=sr, channels=1, subtype="PCM_16", format="WAV") as f:
        for c in khuc_float(x, sr):
            f.write(c * gain)
    os.replace(tmp, dst)


def main():
    ap = argparse.ArgumentParser(description="Cắt audio sách nói theo trim.tsv, ghi vào paths.raw_audio cho p2")
    ap.add_argument("--src-dir", required=True, help="Thư mục chứa file gốc")
    ap.add_argument("--trim", required=True, help="trim.tsv do audiobook_scan.py sinh ra")
    ap.add_argument("--blocks", default=None, help="blocks.csv — để cắt cả khối nhạc giữa file")
    ap.add_argument("--bo-khoi-nhac", action="store_true", default=True,
                    help="Cắt bỏ khối nghi có nhạc giữa file (mặc định bật khi có --blocks)")
    ap.add_argument("--giu-khoi-nhac", dest="bo_khoi_nhac", action="store_false")
    ap.add_argument("--only", nargs="+", default=None, help="Chỉ xử lý các file này")
    ap.add_argument("--spk", required=True, help="speaker_id, phải khớp config/voices.yaml")
    ap.add_argument("--style", default=None, help="Nhãn phong cách (mặc định lấy từ voices.yaml)")
    ap.add_argument("--config", default="config/voices.yaml")
    ap.add_argument("--ghi-de", action="store_true", help="Ghi đè file đã có")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    sr = int(cfg["audio"]["sample_rate"])
    lufs_dich = float(cfg["audio"]["target_lufs"])
    raw_root = Path(cfg["paths"]["raw_audio"])
    meta_root = Path(cfg["paths"]["meta"])

    voice = next((v for v in cfg.get("voices", []) if v["speaker_id"] == args.spk), None)
    if voice is None:
        print(f"[CHÚ Ý] chưa có '{args.spk}' trong {args.config}. p2_segment.py sẽ báo lỗi.\n"
              f"        Thêm vào mục voices:\n"
              f"          - speaker_id: {args.spk}\n"
              f"            style: {args.style or 'narrative'}\n"
              f"            display_name: \"...\"\n"
              f"            run_demucs: false\n"
              f"            sources: []")
    style = args.style or (voice or {}).get("style")

    try:
        import pyloudnorm
        meter = pyloudnorm.Meter(sr)
    except ImportError:
        meter = None
        print("[CHÚ Ý] không có pyloudnorm -> bỏ qua chuẩn hóa độ to")

    trim = doc_trim(Path(args.trim))
    src_dir = Path(args.src_dir)
    ten_files = args.only or sorted(trim)
    out_dir = raw_root / args.spk
    out_dir.mkdir(parents=True, exist_ok=True)

    if not src_dir.is_dir():
        sys.exit(f"[LỖI] không thấy thư mục {src_dir}")
    # Tên trong trim.tsv và tên trên đĩa có thể khác dạng chuẩn hóa Unicode (NFC/NFD) sau khi qua Drive
    tren_dia = {unicodedata.normalize("NFC", p.name): p for p in src_dir.iterdir() if p.is_file()}

    manifest, tong_vao, tong_ra = [], 0.0, 0.0
    for ten in ten_files:
        src = tren_dia.get(unicodedata.normalize("NFC", ten), src_dir / ten)
        if not src.is_file():
            print(f"[BỎ QUA] không thấy {src}")
            continue
        if ten not in trim:
            print(f"[BỎ QUA] {ten} không có trong {args.trim}")
            continue

        x = decode(src, sr)
        dur = x.size / sr
        tong_vao += dur
        bo_dau, bo_cuoi = trim[ten]
        t0, t1 = bo_dau, max(bo_dau, dur - bo_cuoi)

        bo = []
        if args.blocks and args.bo_khoi_nhac:
            bo = [(a, b) for a, b in khoi_nhac(Path(args.blocks), ten) if b > t0 and a < t1]
        vung = vung_sach(t0, t1, bo)

        print(f"\n{ten}  ({dur / 60:.1f} phút)", flush=True)
        print(f"  cắt đầu {bo_dau:.0f}s · cắt cuối {bo_cuoi:.0f}s · "
              f"{len(bo)} khối nhạc giữa file · {len(vung)} vùng giữ lại")
        for i, (a, b) in enumerate(vung, 1):
            dst = out_dir / f"{src.stem}_p{i:02d}.wav"
            # as_posix(): manifest phải đọc được cả trên Windows lẫn Linux (Colab).
            # src/src_start_s/src_end_s: vị trí trong file gốc, để cắt lại được từ đầu (vd. ở tần số khác).
            row = {"speaker_id": args.spk, "style": style, "raw_wav": dst.as_posix(),
                   "src": src.as_posix(), "src_start_s": round(a, 3), "src_end_s": round(b, 3)}
            if dst.exists() and not args.ghi_de:
                print(f"    [có rồi] {dst.name}")
                manifest.append(row)
                tong_ra += sf.info(str(dst)).duration
                continue
            seg = x[int(a * sr): int(b * sr)]        # view, không sao chép
            gain, info = tinh_gain(seg, sr, lufs_dich, meter)
            ghi_wav(dst, seg, sr, gain)
            tong_ra += seg.size / sr
            manifest.append({**row, "gain_db": info["gain_db"], "lufs_truoc": info["lufs_truoc"],
                             "bi_gioi_han": info["bi_gioi_han"]})
            print(f"    {dst.name}  {a / 60:6.1f}–{b / 60:.1f} phút  ({(b - a) / 60:.1f} phút)  "
                  f"LUFS {info['lufs_truoc']} -> {info['lufs_sau']} (gain {info['gain_db']:+.1f} dB"
                  + (", chạm trần biên độ" if info["bi_gioi_han"] else "") + ")", flush=True)
        del x

    if not manifest:
        # Không ghi manifest rỗng: chay_audiobook.py sẽ hiểu nhầm là đã cắt xong
        sys.exit(f"[LỖI] không cắt được file nào cho {args.spk}. Thư mục {src_dir} có: "
                 f"{sorted(tren_dia)[:10]}; trim.tsv cần: {ten_files[:10]}")

    # Gộp manifest: giữ các giọng khác, thay toàn bộ dòng của giọng này
    meta_root.mkdir(parents=True, exist_ok=True)
    mf = meta_root / "p1_raw.jsonl"
    cu = []
    if mf.is_file():
        cu = [json.loads(l) for l in mf.read_text(encoding="utf-8").splitlines() if l.strip()]
        cu = [r for r in cu if r.get("speaker_id") != args.spk]
    # Ghi ở cuối, sau khi mọi file đã xong: chay_audiobook.py coi dòng của giọng này trong manifest là dấu
    # "đã cắt xong", nên phiên bị ngắt giữa chừng sẽ được cắt tiếp ở lần sau thay vì bị bỏ qua.
    tmp = mf.with_name(mf.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in cu + manifest:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, mf)

    print(f"\n[XONG] {len(manifest)} file -> {out_dir}")
    print(f"  vào {tong_vao / 60:.1f} phút · ra {tong_ra / 60:.1f} phút "
          f"(bỏ {(tong_vao - tong_ra) / 60:.1f} phút = {(tong_vao - tong_ra) / max(tong_vao, 1) * 100:.1f}%)")
    print(f"  manifest: {mf} ({len(cu) + len(manifest)} dòng, {len(cu)} dòng của giọng khác giữ nguyên)")
    print(f"\nBước tiếp: python3 pipeline/p2_segment.py --config {args.config} --only {args.spk}")


if __name__ == "__main__":
    main()
