#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Trích x-vector cho bước 2 của lộ trình 07/12/2026, thử nghiệm "vector người nói" (docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4).
Mô hình speechbrain/spkrec-xvect-voxceleb (TDNN x-vector học trên VoxCeleb 1+2, khoảng 7 000 người; khác ECAPA-TDNN dùng để
đo). Mỗi wav: trộn mono, đổi về 16 kHz, vector 512 chiều chuẩn hóa L2, rồi TRỪ VECTOR TRUNG BÌNH và chuẩn hóa lại: x-vector
thô có một thành phần chung rất lớn (cos giữa hai người khác nhau khoảng 0,95), trừ trung bình để phần mang giọng chiếm
chỗ (cách xử lý x-vector thường dùng trước khi so). Trung bình tính trên chính các wav được trích (tập train) và ghi ra
<ra>/tb.npy; khi trích ở chỗ khác (câu nguồn audio mẫu lúc sinh) phải truyền --tb <tb.npy của tập train> để trừ đúng
trung bình đó. Ghi <ra>/xvector.npy (float16 [N, 512]) và <ra>/chi_muc.tsv (wav, hang): cột wav đúng như trong file vào,
để data.vector_ngoai (datamodule) và sinh_audio_mau.py --vector-ngoai tra theo đường dẫn.

Bước Z3 (mục 3.8.4, loss căn chỉnh giọng): --nguon speechbrain/spkrec-resnet-voxceleb (ResNet, VoxCeleb 1+2, EER 1,05 %,
256 chiều) trích đích cho data.muc_tieu_giong; cùng cách trừ trung bình, cùng tên file ra (xvector.npy, tb.npy, chi_muc.tsv)
trong thư mục --ra riêng (data/pho_nen/resnet). --gioi-han N: chỉ N wav đầu, để đo tốc độ trước khi trích cả tập.

Vào: filelist Matcha (wav|...) hoặc TSV có cột wav; nhiều file thì gộp, bỏ trùng.
  # máy thuê (GPU), từ thư mục Matcha-TTS, trong .venv đã cài speechbrain:
  python3 tools_vi/trich_xvector.py data/pho_nen/filelists/train.txt data/pho_nen/filelists/val.txt --ra data/pho_nen/xvector
  # máy nhà (CPU, env danh_gia): câu nguồn audio mẫu của val_zs, trừ trung bình của tập train (kéo về từ máy thuê)
  python tools_vi/trich_xvector.py E:/Research/Final/do_zs_h1/val_zs_nha.tsv --ra E:/Research/Final/do_zs_buoc2/xvector       --tb E:/Research/Final/runs/xvector_pho_nen/tb.npy --cpu
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

NGUON = "speechbrain/spkrec-xvect-voxceleb"
KENH = {"speechbrain/spkrec-xvect-voxceleb": 512, "speechbrain/spkrec-resnet-voxceleb": 256}
SR_SV = 16000


def doc_danh_sach(ps: list[str]) -> list[str]:
    ra, da = [], set()
    for p in ps:
        if p.endswith(".tsv"):
            with open(p, encoding="utf-8", newline="") as fh:
                ds = [r["wav"] for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)]
        else:
            with open(p, encoding="utf-8") as fh:
                ds = [ln.split("|", 1)[0] for ln in fh if ln.strip()]
        for w in ds:
            if w not in da:
                da.add(w)
                ra.append(w)
    return ra


class DuLieu(torch.utils.data.Dataset):
    def __init__(self, wavs):
        self.wavs = wavs

    def __len__(self):
        return len(self.wavs)

    def __getitem__(self, i):
        import torchaudio.functional as taf

        x, sr = sf.read(self.wavs[i], dtype="float32", always_2d=True)
        x = torch.from_numpy(x.mean(axis=1))
        if sr != SR_SV:
            x = taf.resample(x, sr, SR_SV)
        return i, x


def gom(lo):
    n = max(x.shape[-1] for _, x in lo)
    b = torch.zeros(len(lo), n)
    for k, (_, x) in enumerate(lo):
        b[k, : x.shape[-1]] = x
    return torch.tensor([i for i, _ in lo]), b, torch.tensor([x.shape[-1] / n for _, x in lo])


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vao", nargs="+", help="Filelist Matcha hoặc TSV có cột wav")
    ap.add_argument("--ra", required=True, help="Thư mục ghi xvector.npy, chi_muc.tsv")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--worker", type=int, default=8)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--tb", default=None, help="Vector trung bình (tb.npy của tập train) để trừ; không có thì tính từ wav vào")
    ap.add_argument("--nguon", choices=sorted(KENH), default=NGUON,
                    help="Mô hình nhận dạng người nói (mặc định x-vector của bước 2; bước Z3: ResNet)")
    ap.add_argument("--gioi-han", type=int, default=0, help="Chỉ N wav đầu (đo tốc độ); 0 = tất cả")
    a = ap.parse_args()
    kenh = KENH[a.nguon]
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:          # speechbrain < 1.0
        from speechbrain.pretrained import EncoderClassifier
    kw = {}
    try:                         # Windows chưa bật Developer Mode không tạo được symlink (WinError 1314)
        from speechbrain.utils.fetching import LocalStrategy
        kw["local_strategy"] = LocalStrategy.COPY
    except ImportError:
        pass
    wavs = doc_danh_sach(a.vao)
    if a.gioi_han:
        wavs = wavs[: a.gioi_han]
    thieu = [w for w in wavs[:2000] if not Path(w).is_file()]
    if thieu:
        sys.exit(f"[LỖI] không thấy {len(thieu)} wav (kiểm 2 000 file đầu), ví dụ {thieu[:2]}; chạy từ đúng thư mục")
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    clf = EncoderClassifier.from_hparams(source=a.nguon, savedir=str(Path.home() / ".cache" / a.nguon.split("/")[-1]),
                                         run_opts={"device": dev}, **kw)
    thu_tu = sorted(range(len(wavs)), key=lambda i: Path(wavs[i]).stat().st_size)   # gần dài nhau trong một batch
    ds = torch.utils.data.Subset(DuLieu(wavs), thu_tu)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=0 if a.cpu else a.worker, collate_fn=gom)
    bang = np.zeros((len(wavs), kenh), dtype=np.float16)
    t0 = time.time()
    xong = 0
    with torch.inference_mode():
        for idx, b, lens in dl:
            e = clf.encode_batch(b.to(dev), lens.to(dev)).squeeze(1).float()
            if e.shape[-1] != kenh:
                sys.exit(f"[LỖI] vector {tuple(e.shape)}, cần {kenh} chiều ({a.nguon})")
            e = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
            bang[idx.numpy()] = e.astype(np.float16)
            xong += len(idx)
            if xong % (a.batch * 200) < a.batch or xong == len(wavs):
                con = (time.time() - t0) / xong * (len(wavs) - xong)
                print(f"  {xong}/{len(wavs)} wav, {(time.time() - t0) / 60:.1f} phút, còn khoảng {con / 60:.0f} phút", flush=True)
    tho = bang.astype(np.float32)
    if not np.isfinite(tho).all() or (np.abs(tho).sum(1) == 0).any():
        sys.exit("[LỖI] có vector hỏng (không hữu hạn hoặc bằng 0)")
    tb = np.load(a.tb).astype(np.float32) if a.tb else tho.mean(0)
    if tb.shape != (kenh,):
        sys.exit(f"[LỖI] vector trung bình {tb.shape}, cần ({kenh},)")
    tam = tho - tb
    tam /= np.maximum(np.linalg.norm(tam, axis=1, keepdims=True), 1e-8)
    ra = Path(a.ra)
    ra.mkdir(parents=True, exist_ok=True)
    np.save(ra / "xvector.npy", tam.astype(np.float16))
    np.save(ra / "tb.npy", tb)
    print(f"  cos trung bình giữa hai câu bất kỳ: trước khi trừ trung bình {float((tho[:2000] @ tho[:2000].T).mean()):.3f}, "
          f"sau {float((tam[:2000] @ tam[:2000].T).mean()):.3f}" + (f" (trừ trung bình của {a.tb})" if a.tb else ""))
    with open(ra / "chi_muc.tsv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("wav\thang\n" + "".join(f"{w}\t{i}\n" for i, w in enumerate(wavs)))
    print(f"[XONG] {len(wavs)} vector ({a.nguon}, {dev}, {(time.time() - t0) / 60:.1f} phút) -> {ra / 'xvector.npy'}, "
          f"{ra / 'chi_muc.tsv'}")


if __name__ == "__main__":
    main()
