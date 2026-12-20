#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chạy thử batch NẶNG NHẤT của H1 trên GPU máy thuê, TRƯỚC khi train thật (docs/KE_HOACH_KHOA_LUAN.md mục 3.8,
configs/experiment/pho_nen_h1.yaml). Thay cho bước 8 của setup_rental.sh khi train H1: bước đó lấy các câu dài nhất
(~15,6 s), mà ghép hai câu như vậy vượt trần 25 s nên không ra cặp nào; nvidia-smi của nó lại đọc sau khi train đã thoát.

  1. Lọc từ filelist train các câu có số khung mel trong [--khung-tu, --khung-den] (mặc định 1062–1077, tức 12,3–12,5 s),
     giữ người có từ 2 câu như vậy: mọi cặp cùng người dài 24,7–25 s, sát trần data.tien_to.khung_toi_da (2154 khung).
  2. Dựng datamodule đúng config, lấy thử 2 batch mẫu: phải đều là câu ghép gần 25 s.
  3. Chạy matcha/train.py experiment=pho_nen_h1 với data.tien_to.p_khong=0, p_cap=1 (mọi mẫu là câu ghép; tăng cường,
     InitWeights, EMA bật như lúc train thật) trong --so-batch batch; trong lúc đó đọc nvidia-smi mỗi 0,5 s.
ĐẠT khi train thoát bình thường và đỉnh bộ nhớ GPU dưới --nguong (90 %) bộ nhớ. Xong (kể cả khi lỗi hay bấm Ctrl+C) thì xóa
logs/pho_nen_h1_smoke và filelist tạm. Mã thoát: 0 ĐẠT, 1 HỎNG (train lỗi, thường là CUDA out of memory), 2 lỗi đầu vào,
3 SÁT (chạy được nhưng quá ngưỡng).

Từ thư mục Matcha-TTS trên máy thuê, trong .venv:
  python3 tools_vi/chay_thu_h1_gpu.py
  python3 tools_vi/chay_thu_h1_gpu.py --batch 12      # chỉ khi batch 16 HỎNG hoặc SÁT; train thật khi đó thêm data.batch_size=12
  python3 tools_vi/chay_thu_h1_gpu.py --experiment pho_nen_h1_buoc   # G1 lần 2 (H1 buộc, mục 3.8.4), không tăng cường
Đối số không bắt đầu bằng "-" được chuyển nguyên cho Hydra (ví dụ data.num_workers=8). Đường dẫn có ":" hoặc dấu cách thì
đặt trong nháy đơn: "data.tang_cuong.thu_muc_nhieu='/duong/dan'".
"""
import argparse
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path

HOP = 256
KHUNG_GIAY = 22050 / HOP
RUN_NAME = "pho_nen_h1_smoke"


def doc_filelist(p: Path, du_lieu: Path):
    """Filelist của data/pho_nen (đường dẫn wav tính từ thư mục Matcha) -> dòng có đường dẫn tuyệt đối dưới du_lieu."""
    out = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = line.rstrip("\n").split("|")
                q = Path(r[0])
                try:
                    q = du_lieu / q.relative_to("data/pho_nen")
                except ValueError:
                    q = q if q.is_absolute() else Path.cwd() / q
                r[0] = q.as_posix()
                out.append(r)
    return out


def so_khung(dong):
    """Số khung mel THẬT của từng câu (số mẫu // hop + 1, như get_mel) từ cỡ file: không đọc audio (~280 000 file).
    Cỡ phần đầu file và số byte mỗi mẫu lấy từ file đầu tiên, như TextMelDataset._lap_chi_muc."""
    import torchaudio as ta
    f0 = dong[0][0]
    info = ta.info(f0)
    byte_mau = max(1, int(info.bits_per_sample) // 8) * int(info.num_channels)
    dau = os.path.getsize(f0) - int(info.num_frames) * byte_mau
    return [(os.path.getsize(r[0]) - dau) // byte_mau // HOP + 1 for r in dong]


def nvidia_smi():
    """[(MiB đã dùng, MiB tổng)] của từng GPU, [] khi không đọc được."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout
        return [tuple(float(v) for v in l.split(",")) for l in out.splitlines() if l.strip()]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--du-lieu", default="data/pho_nen", help="Thư mục ứng với data/pho_nen trong filelist")
    ap.add_argument("--filelist", default=None, help="Filelist train (mặc định <du-lieu>/filelists/train.txt)")
    ap.add_argument("--batch", type=int, default=16, help="Bằng data.batch_size của pho_nen_h1.yaml")
    ap.add_argument("--so-batch", type=int, default=30, help="Số batch train thử")
    ap.add_argument("--khung-tu", type=int, default=1062)
    ap.add_argument("--khung-den", type=int, default=1077, help="2 x khung-den phải <= data.tien_to.khung_toi_da")
    ap.add_argument("--nguong", type=float, default=0.90, help="Tỉ lệ bộ nhớ GPU tối đa để ĐẠT")
    ap.add_argument("--train", default="matcha/train.py", help="Script train (mặc định matcha/train.py)")
    ap.add_argument("--experiment", default="pho_nen_h1",
                    help="Cấu hình trong configs/experiment (mặc định pho_nen_h1; G1 lần 2: pho_nen_h1_buoc)")
    ap.add_argument("--giu", action="store_true", help="Giữ logs/pho_nen_h1_smoke và filelist tạm")
    a, them = ap.parse_known_args()
    la = [v for v in them if v.startswith("-")]
    if la:
        ap.error(f"tùy chọn không biết: {la}")
    if not (Path("matcha/train.py").is_file() and Path(f"configs/experiment/{a.experiment}.yaml").is_file()):
        print(f"[LỖI] chạy từ thư mục Matcha-TTS đã chép overlay (cần matcha/train.py, configs/experiment/{a.experiment}.yaml)")
        sys.exit(2)
    t0 = time.time()
    du_lieu = Path(a.du_lieu).expanduser().resolve()
    fl = Path(a.filelist).expanduser() if a.filelist else du_lieu / "filelists/train.txt"

    # ---- 1. lọc câu để mọi cặp cùng người sát trần 25 s ----
    dong = doc_filelist(fl, du_lieu)
    khung = so_khung(dong)
    theo = defaultdict(list)
    for r, k in zip(dong, khung):
        if a.khung_tu <= k <= a.khung_den:
            theo[r[1]].append(r)
    chon = [r for _, ds in sorted(theo.items()) if len(ds) >= 2 for r in ds]
    so_nguoi = sum(len(ds) >= 2 for ds in theo.values())
    print(f"[1] {fl}: {len(dong)} câu; {len(chon)} câu dài {a.khung_tu}–{a.khung_den} khung "
          f"({a.khung_tu / KHUNG_GIAY:.2f}–{a.khung_den / KHUNG_GIAY:.2f} s) của {so_nguoi} người có từ 2 câu như vậy")
    if len(chon) < a.batch * a.so_batch:
        print(f"[LỖI] cần ít nhất {a.batch * a.so_batch} câu (batch x số batch): nới --khung-tu hoặc giảm --so-batch")
        sys.exit(2)
    import soundfile as sf
    uoc = {r[0]: k for r, k in zip(dong, khung)}
    kiem = random.Random(0).sample(chon, min(20, len(chon)))
    lech = [sf.info(r[0]).frames // HOP + 1 - uoc[r[0]] for r in kiem]   # giả định: mọi file cùng cỡ phần đầu với file đầu
    if any(lech):
        print(f"[CHÚ Ý] số khung ước theo cỡ file lệch số khung thật ở {sum(map(bool, lech))}/{len(kiem)} file: "
              f"{sorted(set(lech))}")

    tmp = Path(tempfile.mkdtemp(prefix="chay_thu_h1_"))
    try:
        ma = chay(a, them, chon, tmp, t0)
    finally:                          # mọi lối thoát sau khi đã tạo thư mục tạm, cả lỗi và Ctrl+C: dọn log thử, filelist tạm
        if not a.giu:
            shutil.rmtree(Path("logs") / RUN_NAME, ignore_errors=True)
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(f"[GIỮ] logs/{RUN_NAME}, {tmp}")
    sys.exit(ma)


def chay(a, them, chon, tmp: Path, t0: float) -> int:
    """Bước 2–3. Trả mã thoát (0 ĐẠT, 1 HỎNG, 2 lỗi đầu vào, 3 SÁT)."""
    fl_train, fl_val = tmp / "train_nang_nhat.txt", tmp / "val_nho.txt"
    fl_train.write_text("".join("|".join(r) + "\n" for r in chon), encoding="utf-8")
    fl_val.write_text("".join("|".join(r) + "\n" for r in chon[: 2 * a.batch]), encoding="utf-8")
    ghi_de = [f"experiment={a.experiment}", f"run_name={RUN_NAME}",
              f"data.train_filelist_path='{fl_train.as_posix()}'", f"data.valid_filelist_path='{fl_val.as_posix()}'",
              f"data.batch_size={a.batch}", "data.tien_to.p_khong=0", "data.tien_to.p_cap=1",
              "trainer.max_epochs=1", "trainer.check_val_every_n_epoch=1", "trainer.val_check_interval=1.0",
              f"+trainer.limit_train_batches={a.so_batch}", "+trainer.limit_val_batches=2", *them]

    # ---- 2. datamodule đúng config: mẫu phải là câu ghép gần 25 s ----
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    sys.path.insert(0, str(Path.cwd()))
    with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base="1.3"):
        cfg = compose(config_name="train.yaml", overrides=ghi_de)
    tran = int(cfg.data.tien_to.khung_toi_da)
    if 2 * a.khung_den > tran:
        print(f"[LỖI] 2 x --khung-den = {2 * a.khung_den} > data.tien_to.khung_toi_da = {tran}: cặp sẽ bị loại")
        return 2
    dm = instantiate(cfg.data)
    dm.setup()
    n = min(len(dm.trainset), 2 * a.batch)
    dai = [it["y"].shape[-1] for it in (dm.trainset[i] for i in range(n)) if it["tt_khung"] > 0 and "cau_ghep" in it]
    print(f"[2] datamodule (batch {cfg.data.batch_size}, {cfg.data.num_workers} worker, tăng cường "
          f"{'bật' if dm.trainset.tang_cuong is not None else 'TẮT'}): {len(dai)}/{n} mẫu thử là câu ghép"
          + (f", dài {min(dai) / KHUNG_GIAY:.2f}–{max(dai) / KHUNG_GIAY:.2f} s (trần {tran / KHUNG_GIAY:.2f} s)" if dai else ""))
    if not dai:
        print("[LỖI] không mẫu nào là câu ghép: data.tien_to chưa được áp")
        return 2
    if len(dai) < n:
        print(f"[CHÚ Ý] {n - len(dai)} mẫu không ghép được (người chỉ còn một câu hợp lệ sau khi trừ chính nó?)")
    del dm

    # ---- 3. train thật vài chục batch, đo đỉnh bộ nhớ GPU trong lúc chạy ----
    co_gpu = torch.cuda.is_available() and bool(nvidia_smi())
    truoc = nvidia_smi()
    dinh = {"dung": 0.0, "tong": 0.0}
    dung_lai = threading.Event()

    def theo_doi():
        while not dung_lai.is_set():
            for u, t in nvidia_smi():
                if u > dinh["dung"]:
                    dinh["dung"], dinh["tong"] = u, t
            dung_lai.wait(0.5)

    lenh = [sys.executable, a.train, *ghi_de]
    print(f"[3] {' '.join(lenh)}", flush=True)
    th = threading.Thread(target=theo_doi, daemon=True)
    if co_gpu:
        th.start()
    try:
        ma = subprocess.call(lenh)
    finally:
        dung_lai.set()
        if co_gpu:
            th.join()
    giay = time.time() - t0
    if ma != 0:
        print(f"[HỎNG] train thoát mã {ma} sau {giay:.0f} s: xem lỗi phía trên. Nếu là CUDA out of memory: chạy lại với "
              f"--batch {max(1, a.batch - 4)}")
        return 1
    if not co_gpu:
        print(f"[XONG, KHÔNG GPU] luồng train chạy hết {a.so_batch} batch câu ghép ({giay:.0f} s); không đo bộ nhớ GPU")
        return 0
    nen = max((u for u, _ in truoc), default=0.0)
    ti_le = dinh["dung"] / dinh["tong"] if dinh["tong"] else 1.0
    mo_ta = (f"đỉnh {dinh['dung'] / 1024:.1f} / {dinh['tong'] / 1024:.1f} GiB ({100 * ti_le:.0f} %; trước khi chạy "
             f"{nen / 1024:.1f} GiB), batch {a.batch} x ~{max(dai) / KHUNG_GIAY:.1f} s, {giay:.0f} s")
    if ti_le >= a.nguong:
        print(f"[SÁT] {mo_ta}: dưới {100 * (1 - ti_le):.0f} % dư, dễ hết bộ nhớ giữa chừng. Chạy lại với --batch "
              f"{max(1, a.batch - 4)}; nếu ĐẠT thì train thật thêm data.batch_size={max(1, a.batch - 4)}")
        return 3
    print(f"[ĐẠT] {mo_ta}")
    return 0


if __name__ == "__main__":
    main()
