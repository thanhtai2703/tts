#!/usr/bin/env python3
"""
Gom kết quả của audiobook_scan.py thành một bảng để so sánh các bộ nguồn.

  python3 matcha_prep/scan_report.py                 # mọi bộ trong reports/
  python3 matcha_prep/scan_report.py --root reports  # chỉ định thư mục khác
  python3 matcha_prep/scan_report.py --trim          # kèm bảng mốc cắt

Cột cần nhìn nhất:
  nhieu   sàn nhiễu trung vị. Thu studio khoảng −85 dB; quanh −45 dB là có nền phủ suốt.
  nhac    số khối 30 s vượt ngưỡng âm sắc 0,55 trên tổng số khối. Quá nửa = nền chạy suốt file.
  bo dau  mốc cắt đề xuất; trống nghĩa là không dò được bậc sàn nhiễu (thường vì cả file đều có nền).
"""
import argparse
import csv
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")


def num(v, default=float("nan")):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="reports", help="Thư mục chứa kết quả các lần quét")
    ap.add_argument("--trim", action="store_true", help="In thêm bảng mốc cắt và số giờ còn lại")
    args = ap.parse_args()

    files = sorted(Path(args.root).glob("*/*/summary.csv"))
    if not files:
        sys.exit(f"[LỖI] không thấy */*/summary.csv trong {args.root} — đã chạy audiobook_scan.py chưa?")

    tong_tho = tong_con = 0.0
    for f in files:
        bo = f.parent.parent.name                      # reports/<bộ>/bo/summary.csv
        rows = list(csv.DictReader(f.open(encoding="utf-8-sig")))
        gio = sum(num(r["gio"], 0) for r in rows)
        print(f"\n=== {bo}  ({len(rows)} file, {gio:.2f} giờ)")
        print(f"  {'file':<38}{'giờ':>6}{'BW kHz':>8}{'nhiễu':>8}{'âm sắc':>8}{'LUFS':>8}"
              f"{'nhạc':>10}{'F0 lệch':>9}{'bỏ đầu':>8}{'bỏ cuối':>9}")
        for r in rows:
            nhac = f"{r.get('khoi_nghi_nhac', '')}/{r.get('n_block', '')}"
            print(f"  {r['file'][:37]:<38}{num(r['gio']):>6.2f}{num(r.get('bandwidth_med')) / 1000:>8.1f}"
                  f"{num(r.get('noise_db_med')):>8.1f}{num(r.get('tonality_med')):>8.2f}"
                  f"{num(r.get('lufs_file')):>8.1f}{nhac:>10}{r.get('khoi_f0_lech', ''):>9}"
                  f"{str(r.get('nen_nhac_dau_s', '')):>8}{str(r.get('nen_nhac_cuoi_s', '')):>9}")
            if r.get("gio_ffprobe") and abs(num(r["gio"]) - num(r["gio_ffprobe"])) > 0.01:
                print(f"      [CHÚ Ý] ffprobe báo {num(r['gio_ffprobe']):.2f} h, giải mã được "
                      f"{num(r['gio']):.2f} h — container không có chỉ mục thời lượng")

        trim_f = f.parent / "trim.tsv"
        if args.trim and trim_f.is_file():
            trim = {t["file"]: t for t in csv.DictReader(trim_f.open(encoding="utf-8"), delimiter="\t")}
            con = 0.0
            for r in rows:
                t = trim.get(r["file"], {})
                a, b = num(t.get("bo_dau_s"), 0), num(t.get("bo_cuoi_s"), 0)
                con += max(0.0, num(r["gio"], 0) * 3600 - a - b)
            mat = gio * 3600 - con
            print(f"  -> sau khi cắt đầu/cuối: còn {con / 3600:.2f} giờ "
                  f"(bỏ {mat / 60:.1f} phút = {mat / max(gio * 3600, 1) * 100:.1f}%)")
            tong_con += con
        tong_tho += gio * 3600

    print(f"\nTỔNG: {tong_tho / 3600:.2f} giờ thô"
          + (f" -> {tong_con / 3600:.2f} giờ sau khi cắt đầu/cuối" if args.trim else ""))
    print("Đây mới là cắt nhạc đầu/cuối. Lọc đoạn ở các bước sau sẽ còn giảm tiếp.")


if __name__ == "__main__":
    main()
