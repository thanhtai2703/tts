#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Xuất loss theo epoch từ tensorboard của một lần train Matcha ra CSV — số liệu / hình cho báo cáo. Chỉ dùng CPU.

  python3 tools_vi/xuat_tensorboard.py --logdir logs/da_giong/tensorboard

Matcha log mỗi loss với on_step=True, on_epoch=True nên Lightning ghi hai bản "<tên>_step" và "<tên>_epoch"; ở đây lấy
bản _epoch (trung bình cả epoch), đổi step -> epoch bằng scalar "epoch". Các thư mục version_* (resume tạo thư mục mới)
được gộp, bản sau ghi đè bản trước ở cùng step.

Kết quả: <logdir>/../loss_theo_epoch.csv
  epoch, step, gio (giờ tính từ cuối epoch 0), train_loss, train_dur, train_prior, train_diff, val_loss, val_dur, val_prior, val_diff
  (val chỉ có ở epoch có validation, mặc định mỗi 5 epoch)
"""
import argparse
import csv
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

COT = {"train_loss": "loss/train_epoch", "train_dur": "sub_loss/train_dur_loss_epoch",
       "train_prior": "sub_loss/train_prior_loss_epoch", "train_diff": "sub_loss/train_diff_loss_epoch",
       "val_loss": "loss/val_epoch", "val_dur": "sub_loss/val_dur_loss_epoch",
       "val_prior": "sub_loss/val_prior_loss_epoch", "val_diff": "sub_loss/val_diff_loss_epoch"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", required=True, help="Thư mục tensorboard của lần chạy (chứa version_*)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    logdir = Path(args.logdir)
    versions = sorted((p for p in logdir.glob("version_*") if p.is_dir()), key=lambda p: int(p.name.split("_")[-1]))
    if not versions:
        versions = [logdir]
    scal = {}                                   # tag -> {step: (wall_time, value)}
    for v in versions:
        ea = EventAccumulator(str(v), size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags()["scalars"]:
            if tag == "epoch" or tag in COT.values():
                scal.setdefault(tag, {}).update({e.step: (e.wall_time, e.value) for e in ea.Scalars(tag)})
    if "epoch" not in scal or COT["train_loss"] not in scal:
        sys.exit(f"[LỖI] {logdir} không có scalar epoch / loss/train_epoch — đúng thư mục tensorboard của Matcha chưa?")

    epoch_of = {s: int(round(v)) for s, (_, v) in scal["epoch"].items()}
    t0 = min(w for w, _ in scal["epoch"].values())
    rows = {}
    for col, tag in COT.items():
        for step, (wall, val) in scal.get(tag, {}).items():
            ep = epoch_of.get(step)
            if ep is None:
                continue
            r = rows.setdefault(ep, {"epoch": ep, "step": step, "gio": 0.0})
            r[col] = val
            r["gio"] = max(r["gio"], (wall - t0) / 3600)
    out = Path(args.out) if args.out else logdir.parent / "loss_theo_epoch.csv"
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["epoch", "step", "gio", *COT])
        w.writeheader()
        for ep in sorted(rows):
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in rows[ep].items()})

    eps = sorted(rows)
    val = [(rows[e]["val_loss"], e) for e in eps if "val_loss" in rows[e]]
    gio = rows[eps[-1]]["gio"]
    print(f"[XONG] {out}: {len(eps)} epoch (0–{eps[-1]}), {gio:.2f} giờ ≈ {gio * 60 / max(len(eps) - 1, 1):.1f} phút/epoch, "
          f"bước cuối {rows[eps[-1]]['step']}")
    print(f"  train_loss: epoch 0 {rows[eps[0]]['train_loss']:.3f} -> epoch {eps[-1]} {rows[eps[-1]]['train_loss']:.3f}")
    if val:
        best = min(val)
        print(f"  val_loss  : thấp nhất {best[0]:.3f} ở epoch {best[1]}, cuối {val[-1][0]:.3f} ở epoch {val[-1][1]}"
              f" | val_dur cuối {rows[val[-1][1]].get('val_dur', float('nan')):.3f}")


if __name__ == "__main__":
    main()
