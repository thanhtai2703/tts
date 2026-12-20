#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Trung bình trọng số của vài checkpoint cùng một lần train (vòng chẩn đoán sau bước 3, docs/KE_HOACH_KHOA_LUAN.md mục
3.8.4). Mục đích: xấp xỉ EMA cho các lần train không có EMA (mô hình nền, ct_abc); bước 3 đo được bản EMA hơn trọng số thô
+0,015 SECS. Mọi tensor số thực của state_dict được lấy trung bình cộng (tính bằng float64 rồi đưa về kiểu gốc); tensor
không phải số thực lấy của checkpoint cuối và phải giống nhau ở mọi checkpoint. Bỏ trạng thái optimizer và callback, giữ
hyper_parameters (như tools_vi/xuat_ema.py), nên MatchaTTS.load_from_checkpoint, sinh_audio_mau.py, app.py nạp như thường.

  python tools_vi/trung_binh_ckpt.py --vao "E:/Research/Final/runs/matcha_ct_abc/checkpoints/ct_abc_step=009999.ckpt" \
      "E:/Research/Final/runs/matcha_ct_abc/checkpoints/ct_abc_step=014999.ckpt" \
      "E:/Research/Final/runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt" \
      --ra "E:/Research/Final/runs/matcha_ct_abc/checkpoints/ct_abc_tb3_009999_014999_019999.ckpt"
"""
import argparse
import json
import re
import sys
from pathlib import Path

import torch

KHOA_GIU = ("epoch", "global_step", "pytorch-lightning_version", "state_dict", "hyper_parameters", "hparams_name")


def trung_binh(nguon: list[Path], dich: Path) -> dict:
    if len(nguon) < 2:
        raise ValueError("cần ít nhất hai checkpoint")
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in nguon]
    sds = [ck["state_dict"] for ck in cks]
    khoa = list(sds[-1])
    for p, sd in zip(nguon, sds):
        if set(sd) != set(khoa):
            lech = sorted(set(sd) ^ set(khoa))
            raise ValueError(f"{p}: state_dict khác khóa với {nguon[-1]}: {lech[:5]}")
        for k in khoa:
            if tuple(sd[k].shape) != tuple(sds[-1][k].shape):
                raise ValueError(f"{p}: {k} có cỡ {tuple(sd[k].shape)}, khác {tuple(sds[-1][k].shape)}")
    # hyper_parameters có đối tượng (functools.partial của optimizer...) không so bằng giá trị được: so chuỗi JSON (repr
    # cho đối tượng, bỏ địa chỉ bộ nhớ); khác thì chỉ cảnh báo, vì khóa và cỡ state_dict đã được kiểm ở trên
    def chuoi(h) -> str:
        return re.sub(r"0x[0-9a-fA-F]+", "0x", json.dumps(h, default=repr, sort_keys=True, ensure_ascii=False))

    hp = [chuoi(ck.get("hyper_parameters")) for ck in cks]
    if any(h != hp[-1] for h in hp):
        print("[CHÚ Ý] hyper_parameters khác nhau giữa các checkpoint: kiểm lại có đúng cùng một lần train không")
    moi, so_thuc = {}, 0
    for k in khoa:
        t = sds[-1][k]
        if torch.is_floating_point(t):
            moi[k] = (sum(sd[k].to(torch.float64) for sd in sds) / len(sds)).to(t.dtype)
            so_thuc += 1
        else:
            if any(not torch.equal(sd[k], t) for sd in sds):
                raise ValueError(f"{k}: tensor không phải số thực nhưng khác nhau giữa các checkpoint")
            moi[k] = t.clone()
    ra = {k: cks[-1][k] for k in KHOA_GIU if k in cks[-1]}
    ra["state_dict"] = moi
    ra["trung_binh"] = {"nguon": [str(p) for p in nguon], "so_ckpt": len(nguon), "so_tensor_trung_binh": so_thuc,
                        "global_step": [ck.get("global_step") for ck in cks]}
    dich.parent.mkdir(parents=True, exist_ok=True)
    tam = dich.with_name(dich.name + ".tmp")
    torch.save(ra, tam)
    tam.replace(dich)
    return ra["trung_binh"]


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vao", nargs="+", required=True, help="Các checkpoint (cùng một lần train)")
    ap.add_argument("--ra", required=True, help="Checkpoint trung bình ghi ra")
    a = ap.parse_args()
    nguon = [Path(p) for p in a.vao]
    thieu = [str(p) for p in nguon if not p.is_file()]
    if thieu:
        sys.exit(f"[LỖI] không thấy {thieu}")
    tt = trung_binh(nguon, Path(a.ra))
    print(f"[XONG] {a.ra}: trung bình {tt['so_ckpt']} checkpoint (bước {tt['global_step']}), {tt['so_tensor_trung_binh']} "
          f"tensor số thực")


if __name__ == "__main__":
    main()
