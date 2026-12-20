#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Xem nhanh loss train của một lần chạy Matcha từ tensorboard (bước Z3, THUE_MAY.md mục 19): mỗi loss một dòng, trung bình
theo từng khúc bước, để thấy loss căn chỉnh giọng (tla_loss) của nhánh S có giảm, và diff_loss của S có đi cùng K không.
Chỉ dùng CPU, chạy được lúc đang train. Chạy từ thư mục Matcha-TTS:

  python3 tools_vi/xem_loss.py logs/pho_nen_z3_s
  python3 tools_vi/xem_loss.py logs/pho_nen_z3_k logs/pho_nen_z3_s --khuc 500 --den 2000   # so K, S ở 2 000 bước đầu

Đọc mọi <lần chạy>/tensorboard/version_* (resume tạo thư mục mới; bản sau ghi đè bản trước ở cùng bước), lấy các scalar
sub_loss/train_<tên>_step.
"""
import argparse
import glob
import sys
from pathlib import Path


def doc(run: Path) -> dict:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ra = {}
    for d in sorted(glob.glob(str(run / "tensorboard" / "version_*")), key=lambda p: int(p.rsplit("_", 1)[-1])):
        ea = EventAccumulator(d, size_guidance={"scalars": 0})
        ea.Reload()
        for k in ea.Tags().get("scalars", []):
            if k.startswith("sub_loss/train_") and k.endswith("_step"):
                ten = k[len("sub_loss/train_"):-len("_step")]
                ra.setdefault(ten, {}).update({e.step: e.value for e in ea.Scalars(k)})
    return ra


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="+", help="Thư mục lần chạy (logs/<tên>), có tensorboard/version_*")
    ap.add_argument("--khuc", type=int, default=0, help="Độ dài khúc (bước); 0 = tự chọn để có khoảng 8 khúc")
    ap.add_argument("--den", type=int, default=0, help="Chỉ xét các bước nhỏ hơn số này; 0 = tất cả")
    a = ap.parse_args()
    for r in a.run:
        run = Path(r)
        loss = {k: {b: v for b, v in d.items() if not a.den or b < a.den} for k, d in doc(run).items()}
        loss = {k: d for k, d in loss.items() if d}
        if not loss:
            print(f"[{run.name}] chưa có scalar sub_loss/train_*_step trong {run / 'tensorboard'}")
            continue
        cuoi = max(max(v) for v in loss.values())
        khuc = a.khuc or max(50, -(-(cuoi + 1) // 8 // 50) * 50)
        print(f"[{run.name}] tới bước {cuoi}; trung bình mỗi khúc {khuc} bước (bước đầu khúc: giá trị)")
        for ten in sorted(loss):
            nhom = {}
            for b, v in loss[ten].items():
                nhom.setdefault(b // khuc * khuc, []).append(v)
            print(f"  {ten:>14}: " + "  ".join(f"{k}: {sum(v) / len(v):.4f}" for k, v in sorted(nhom.items())))


if __name__ == "__main__":
    main()
