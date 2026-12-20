#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chuẩn bị nguồn tăng cường cho H3 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8; matcha/data/tang_cuong.py), chạy MỘT lần trên máy
thuê, từ thư mục gốc Matcha-TTS:

  # tải (THUE_MAY.md): MUSAN (OpenSLR 17, musan.tar.gz) và RIRS_NOISES (OpenSLR 28, rirs_noises.zip), giải nén vào ~/tai
  python3 tools_vi/chuan_bi_tang_cuong.py --musan ~/tai/musan --rir ~/tai/RIRS_NOISES --ra data/tang_cuong

Ghi ra (đều mono, PCM 16 bit, 22 050 Hz như dữ liệu train, nên lúc train không phải đổi tần số):
  <ra>/nhieu/   mọi file trong musan/noise (nhiễu nền: máy móc, đường phố, quạt...). Không dùng musan/speech và musan/music:
                tiếng người khác trong audio mẫu làm lẫn giọng; nhạc nền đã bị Demucs bỏ ở dữ liệu dự án.
  <ra>/vang/    tối đa --toi-da-vang đáp ứng xung phòng mô phỏng, lấy đều có seed trong simulated_rirs/{smallroom,
                mediumroom}. Không dùng largeroom: vang quá dài so với phòng thu ở nhà.
  <ra>/thong_tin.txt   số file, tổng thời lượng.
"""
import argparse
import random
import sys
from pathlib import Path

import soundfile as sf
import torch
import torchaudio as ta
import torchaudio.functional as taf

SR = 22050


def chep(src: Path, dst: Path) -> float:
    a, sr = ta.load(str(src))
    a = a.mean(0, keepdim=True)
    if sr != SR:
        a = taf.resample(a, sr, SR)
    a = a.clamp(-1.0, 1.0)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, a.squeeze(0).numpy(), SR, subtype="PCM_16")
    return a.shape[-1] / SR


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--musan", required=True, help="Thư mục musan đã giải nén (có noise/)")
    ap.add_argument("--rir", required=True, help="Thư mục RIRS_NOISES đã giải nén (có simulated_rirs/)")
    ap.add_argument("--ra", default="data/tang_cuong")
    ap.add_argument("--toi-da-vang", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    musan, rir, ra = Path(a.musan).expanduser(), Path(a.rir).expanduser(), Path(a.ra)
    nhieu = sorted((musan / "noise").rglob("*.wav"))
    vang = sorted(p for phong in ("smallroom", "mediumroom") for p in (rir / "simulated_rirs" / phong).rglob("*.wav"))
    if not nhieu or not vang:
        sys.exit(f"[LỖI] không thấy wav: {musan / 'noise'} ({len(nhieu)} file), {rir / 'simulated_rirs'} ({len(vang)} file)")
    if len(vang) > a.toi_da_vang:
        vang = sorted(random.Random(a.seed).sample(vang, a.toi_da_vang))
    torch.set_num_threads(4)
    tong = {}
    for ten, ds, goc in (("nhieu", nhieu, musan / "noise"), ("vang", vang, rir / "simulated_rirs")):
        giay = 0.0
        for i, p in enumerate(ds, 1):
            dst = ra / ten / p.relative_to(goc).with_suffix(".wav")
            giay += chep(p, dst) if not dst.is_file() else sf.info(str(dst)).duration
            if i % 500 == 0 or i == len(ds):
                print(f"  {ten}: {i}/{len(ds)} file, {giay / 60:.1f} phút", flush=True)
        tong[ten] = (len(ds), giay)
    dong = [f"{ten}: {n} file, {g / 3600:.2f} giờ" for ten, (n, g) in tong.items()]
    (ra / "thong_tin.txt").write_text("\n".join(dong) + "\n", encoding="utf-8")
    print("[XONG] " + "; ".join(dong) + f" -> {ra}")


if __name__ == "__main__":
    main()
