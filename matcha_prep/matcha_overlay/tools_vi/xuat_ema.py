#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Xuất checkpoint dùng trọng số EMA (callback tools_vi/ema.py; H3, docs/KE_HOACH_KHOA_LUAN.md mục 3.8) để đo và sinh. Mỗi
checkpoint vào <tên>_ema.ckpt cạnh nó (hoặc trong --out): state_dict thay bằng bản EMA, bỏ trạng thái optimizer và callback
(nhẹ hơn khoảng ba lần), giữ hyper_parameters nên MatchaTTS.load_from_checkpoint, sinh_audio_mau.py, app.py nạp như thường.

  python3 tools_vi/xuat_ema.py logs/pho_nen_h1/checkpoints/pho_nen_h1_step={024999,049999,074999,099999}.ckpt   # 25k-100k
  python3 tools_vi/xuat_ema.py "logs/pho_nen_h1/checkpoints/pho_nen_h1_step=*.ckpt" --out ~/keo/h1
"""
import argparse
import glob
import sys
from pathlib import Path

import torch

KHOA_GIU = ("epoch", "global_step", "pytorch-lightning_version", "state_dict", "hyper_parameters", "hparams_name")


def xuat(nguon: Path, dich: Path) -> dict:
    ck = torch.load(nguon, map_location="cpu", weights_only=False)
    cb = ck.get("callbacks") or {}
    khoa = [k for k in cb if k == "EMA" or str(k).startswith("EMA")]
    if len(khoa) != 1 or not cb[khoa[0]].get("bong"):
        raise ValueError(f"{nguon}: không có (hoặc có nhiều) trạng thái callback EMA ({list(cb)}); experiment có callbacks.ema?")
    ema = cb[khoa[0]]
    sd = ck["state_dict"]
    thieu = sorted(set(ema["bong"]) - set(sd))
    if thieu:
        raise ValueError(f"{nguon}: EMA có tham số không có trong state_dict: {thieu[:5]}")
    for k, v in ema["bong"].items():
        if tuple(v.shape) != tuple(sd[k].shape):
            raise ValueError(f"{nguon}: {k} EMA {tuple(v.shape)} khác state_dict {tuple(sd[k].shape)}")
        sd[k] = v.to(dtype=sd[k].dtype)
    ra = {k: ck[k] for k in KHOA_GIU if k in ck}
    ra["ema"] = {"decay": ema["decay"], "so_buoc": ema["so_buoc"], "nguon": str(nguon), "so_tensor": len(ema["bong"])}
    dich.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ra, dich)
    return ra["ema"]


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", nargs="+", help="Checkpoint hoặc glob (trong ngoặc kép)")
    ap.add_argument("--out", default=None, help="Thư mục ghi (mặc định: cạnh checkpoint gốc)")
    a = ap.parse_args()
    ds = sorted({Path(p) for g in a.ckpt for p in (glob.glob(str(Path(g).expanduser())) or [g])})
    ds = [p for p in ds if not p.stem.endswith("_ema") and p.name != "last.ckpt"] or ds
    thieu = [str(p) for p in ds if not p.is_file()]
    if thieu:
        sys.exit(f"[LỖI] không thấy {thieu}")
    for p in ds:
        dich = (Path(a.out).expanduser() if a.out else p.parent) / f"{p.stem}_ema.ckpt"
        tt = xuat(p, dich)
        print(f"[XONG] {p} -> {dich} (EMA decay {tt['decay']}, {tt['so_buoc']} lần cập nhật, {tt['so_tensor']} tensor)")


if __name__ == "__main__":
    main()
