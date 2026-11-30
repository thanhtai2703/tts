#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tinh chỉnh HiFi-GAN V1 (universal của Matcha, hifigan_univ_v1) cho 5 giọng dự án, trên mel khớp nhịp do Matcha sinh
(tools_vi/gta_mel.py) và audio thật tương ứng (THUE_MAY.md mục 12). Một GPU, không DDP. Chạy từ thư mục gốc Matcha-TTS.
Loss, tỉ lệ và tối ưu theo jik876/hifi-gan train.py: mel L1 x 45 (mel toàn dải của audio thật) + feature matching +
adversarial (MPD + MSD, bình phương tối thiểu); AdamW (0,8; 0,99); lr nhân lr_decay sau mỗi epoch.

  python3 tools_vi/train_hifigan.py --gta ~/gta --out logs/hifigan_ft --do ~/hifigan_univ/do_02500000 \
      --mel-nghe ~/so_vocoder/_mel
  python3 tools_vi/train_hifigan.py --gta ~/gta --out logs/hifigan_ft --tiep          # bị ngắt: chạy tiếp mốc mới nhất
  python3 tools_vi/train_hifigan.py --tu-kiem                                          # kiểm thử CPU, dữ liệu giả

Khởi tạo: bộ sinh từ hifigan_univ_v1 (tự tải như Matcha, hoặc --g); bộ phân biệt từ --do (do_02500000 của UNIVERSAL_V1,
cùng lần huấn luyện với bộ sinh). Không có --do: bộ phân biệt khởi tạo ngẫu nhiên, --khoi-dong-d bước đầu chỉ train bộ
phân biệt (bộ sinh đứng yên) để bộ phân biệt non không phá bộ sinh đã tốt.
--nguon-mel that: dùng mel của chính audio thật thay cho mel GTA (đối chứng cho báo cáo).

Kết quả trong --out:
  g_<bước 8 số>     {"generator": state_dict}: cùng dạng hifigan_univ_v1, nạp bằng matcha.cli.load_hifigan,
                    tools_vi/vocoders.py (hifigan_ft), app.py --hifigan-ft
  do_<bước 8 số>    bộ phân biệt + trạng thái tối ưu để chạy tiếp (chỉ giữ --giu-do bản mới nhất, mỗi bản ~1 GB)
  log.tsv           loss theo bước; val.tsv: mel L1 trên câu val (mel GTA -> audio, so với mel audio thật)
  nghe/<bước>/      audio từ mel suy luận thật của Matcha (--mel-nghe, như trên web) ở mỗi mốc lưu, để nghe tiến triển;
                    nghe/00000000_univ/ và nghe/00000000_univ_kr0.02/ = HiFi-GAN universal trước khi tinh chỉnh
"""
import argparse
import csv

import itertools
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SR, HOP, N_FFT, WIN, N_MELS, FMIN, FMAX = 22050, 256, 1024, 1024, 80, 0, 8000


def mel(y, fmax=FMAX):
    from matcha.utils.audio import mel_spectrogram
    return mel_spectrogram(y, N_FFT, N_MELS, SR, HOP, WIN, FMIN, fmax, center=False)


def doc_tsv(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


class DuLieu(torch.utils.data.Dataset):
    """Mỗi mẫu: đoạn segment mẫu ngẫu nhiên của một câu + đúng các khung mel tương ứng (khung i <-> mẫu 256 i ...)."""

    def __init__(self, rows, gta_dir, segment, nguon):
        self.rows, self.gta, self.f, self.nguon = rows, Path(gta_dir), segment // HOP, nguon

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        t = int(r["so_khung"])
        s = random.randint(0, max(t - self.f, 0))
        y, sr = sf.read(r["wav"], start=s * HOP, stop=(s + self.f) * HOP, dtype="float32", always_2d=False)
        y = np.pad(y, (0, self.f * HOP - len(y)))
        if self.nguon == "gta":
            m = np.load(self.gta / r["mel"], mmap_mode="r")[:, s:s + self.f]
            m = np.pad(np.asarray(m, dtype=np.float32), ((0, 0), (0, self.f - m.shape[1])), constant_values=-11.5129)
        else:
            m = np.zeros((N_MELS, self.f), dtype=np.float32)     # mel tính trên GPU từ chính đoạn audio
        return torch.from_numpy(m), torch.from_numpy(y)


def tai_univ():
    from matcha.cli import VOCODER_URLS
    from matcha.utils.utils import assert_model_downloaded, get_user_data_dir
    p = get_user_data_dir() / "hifigan_univ_v1"
    assert_model_downloaded(p, VOCODER_URLS["hifigan_univ_v1"])
    return p


def nap(p, tin_cay=False):
    try:
        return torch.load(p, map_location="cpu", weights_only=True)
    except Exception as e:  # noqa: BLE001
        if not tin_cay:
            sys.exit(f"[LỖI] không nạp được {p} với weights_only=True ({type(e).__name__}: {e}). File tải về là dữ liệu "
                     f"không tin cậy; chỉ khi chắc nguồn (Drive chính thức của jik876/hifi-gan) mới thêm --tin-cay")
        return torch.load(p, map_location="cpu", weights_only=False)


def moc_moi_nhat(out):
    gs = {int(p.name[2:]) for p in out.glob("g_" + "[0-9]" * 8)}
    ds = {int(p.name[3:]) for p in out.glob("do_" + "[0-9]" * 8)}
    chung = sorted(gs & ds)
    return chung[-1] if chung else None


def chon_val(rows, n):
    """n câu val rải đều các giọng (cố định giữa các lần chạy)."""
    theo = {}
    for r in sorted(rows, key=lambda r: r["id"]):
        theo.setdefault(r["spk"], []).append(r)
    chon, k = [], 0
    while len(chon) < min(n, len(rows)):
        for s in sorted(theo):
            if k < len(theo[s]) and len(chon) < n:
                chon.append(theo[s][k])
        k += 1
    return chon


@torch.no_grad()   # không inference_mode: bộ đệm mel_basis/cửa sổ của matcha.utils.audio dùng lại khi train
def danh_gia(G, rows, gta_dir, nguon, device):
    G.eval()
    l1 = []
    for r in rows:
        y, _ = sf.read(r["wav"], dtype="float32", always_2d=False)
        t = int(r["so_khung"])
        y = torch.from_numpy(y[:t * HOP])[None].to(device)
        m = (torch.from_numpy(np.load(Path(gta_dir) / r["mel"]))[None].to(device) if nguon == "gta" else mel(y))
        y_hat = G(m).squeeze(1)
        l1.append(F.l1_loss(mel(y_hat, None), mel(y, None)).item())
    G.train()
    return float(np.mean(l1))


@torch.no_grad()   # không inference_mode: bộ đệm mel_basis/cửa sổ của matcha.utils.audio dùng lại khi train
def nghe(G, mel_dir, ra, device, n=10, khu_re=0.0):
    """Mel suy luận thật của Matcha (tools_vi/so_vocoder.py mel) -> audio; lấy 2 câu đầu mỗi giọng (tên <giọng>_v2_...)."""
    from matcha.hifigan.denoiser import Denoiser
    ps = sorted(Path(mel_dir).glob("*.npy"))
    theo = {}
    for p in ps:
        theo.setdefault(p.stem.rsplit("_v2_", 1)[0], []).append(p)
    chon = [p for g in sorted(theo) for p in theo[g][:2]][:n]
    G.eval()
    dn = Denoiser(G, mode="zeros").to(device) if khu_re > 0 else None
    ra.mkdir(parents=True, exist_ok=True)
    for p in chon:
        y = G(torch.from_numpy(np.load(p))[None].to(device)).clamp(-1, 1)
        if dn is not None:
            y = dn(y.squeeze(1), strength=khu_re)
        sf.write(ra / f"{p.stem}.wav", y.squeeze().float().cpu().numpy(), SR, subtype="PCM_16")
    G.train()


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gta", help="Thư mục kết quả của gta_mel.py (train.tsv, val.tsv, mel/)")
    ap.add_argument("--out", help="Thư mục lưu mốc, log")
    ap.add_argument("--nguon-mel", choices=["gta", "that"], default="gta")
    ap.add_argument("--g", default=None, help="Bộ sinh khởi tạo (mặc định hifigan_univ_v1, tự tải)")
    ap.add_argument("--do", default=None, help="Bộ phân biệt khởi tạo (do_02500000 của UNIVERSAL_V1)")
    ap.add_argument("--tin-cay", action="store_true", help="Cho nạp --g/--do bằng pickle đầy đủ nếu weights_only lỗi")
    ap.add_argument("--tiep", action="store_true", help="Chạy tiếp từ mốc mới nhất trong --out")
    ap.add_argument("--so-buoc", type=int, default=100000, help="Tổng số bước (tính cả phần đã chạy)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--segment", type=int, default=8192, help="Số mẫu mỗi đoạn (bội của 256)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-decay", type=float, default=0.999)
    ap.add_argument("--b1", type=float, default=0.8)
    ap.add_argument("--b2", type=float, default=0.99)
    ap.add_argument("--khoi-dong-d", type=int, default=None,
                    help="Số bước đầu chỉ train bộ phân biệt (mặc định 0 khi có --do, 2000 khi không)")
    ap.add_argument("--luu-moi", type=int, default=5000)
    ap.add_argument("--val-moi", type=int, default=1000)
    ap.add_argument("--log-moi", type=int, default=100)
    ap.add_argument("--so-cau-val", type=int, default=50)
    ap.add_argument("--tq-min", type=float, default=0.8,
                    help="Bỏ câu train có tương quan năng lượng GTA/thật (cột tuong_quan của gta_mel.py) thấp hơn")
    ap.add_argument("--giu-do", type=int, default=2)
    ap.add_argument("--mel-nghe", default=None, help="Thư mục mel suy luận (so_vocoder.py mel: <out>/_mel)")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--tu-kiem", action="store_true")
    a = ap.parse_args(argv)
    if a.tu_kiem:
        return tu_kiem()
    if not a.gta or not a.out:
        ap.error("cần --gta và --out (hoặc --tu-kiem)")
    if a.segment % HOP:
        ap.error("--segment phải là bội của 256")

    from matcha.hifigan.config import v1
    from matcha.hifigan.env import AttrDict
    from matcha.hifigan.models import (Generator, MultiPeriodDiscriminator, MultiScaleDiscriminator, discriminator_loss,
                                       feature_loss, generator_loss)

    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gta = Path(a.gta)
    rows_tr, rows_val = doc_tsv(gta / "train.tsv"), doc_tsv(gta / "val.tsv")
    if a.nguon_mel == "gta":                             # mel GTA lệch nhịp với audio (tương quan năng lượng thấp): bỏ
        def tq(r):
            v = float(r["tuong_quan"])
            return v if v == v else -1.0                 # nan -> bỏ
        bo = [r["id"] for r in rows_tr if tq(r) < a.tq_min]
        rows_tr = [r for r in rows_tr if tq(r) >= a.tq_min]
        if bo:
            print(f"[LỌC] bỏ {len(bo)} câu train có tương quan năng lượng GTA/thật < {a.tq_min}: {bo[:10]}"
                  + (" ..." if len(bo) > 10 else ""))
    val = chon_val(rows_val, a.so_cau_val)

    G = Generator(AttrDict(v1)).to(device)
    mpd, msd = MultiPeriodDiscriminator().to(device), MultiScaleDiscriminator().to(device)
    optim_g = torch.optim.AdamW(G.parameters(), a.lr, betas=(a.b1, a.b2))
    optim_d = torch.optim.AdamW(itertools.chain(msd.parameters(), mpd.parameters()), a.lr, betas=(a.b1, a.b2))
    buoc, epoch = 0, 0
    moc = moc_moi_nhat(out) if a.tiep else None
    if a.tiep and moc is None:
        sys.exit(f"[LỖI] --tiep: {out} chưa có cặp g_/do_ nào")
    if moc is not None:
        G.load_state_dict(torch.load(out / f"g_{moc:08d}", map_location=device, weights_only=True)["generator"])
        st = torch.load(out / f"do_{moc:08d}", map_location=device, weights_only=True)
        mpd.load_state_dict(st["mpd"])
        msd.load_state_dict(st["msd"])
        optim_g.load_state_dict(st["optim_g"])
        optim_d.load_state_dict(st["optim_d"])
        buoc, epoch = int(st["steps"]), int(st["epoch"])
        khoi_dong = int(st.get("khoi_dong_d", 0))
        print(f"[TIẾP] từ bước {buoc}, epoch {epoch}")
    else:
        if any(out.glob("g_*")):
            sys.exit(f"[LỖI] {out} đã có mốc: thêm --tiep để chạy tiếp, hoặc chọn --out khác")
        p_g = Path(a.g) if a.g else tai_univ()
        G.load_state_dict(nap(p_g, a.tin_cay)["generator"])
        print(f"[KHỞI TẠO] bộ sinh: {p_g}")
        if a.do:
            st = nap(a.do, a.tin_cay)
            try:
                mpd.load_state_dict(st["mpd"])
                msd.load_state_dict(st["msd"])
            except (KeyError, RuntimeError) as e:
                sys.exit(f"[LỖI] {a.do} không khớp MPD/MSD của matcha.hifigan.models: {e}\n"
                         f"  bỏ --do để khởi tạo bộ phân biệt ngẫu nhiên (khởi động {2000} bước)")
            print(f"[KHỞI TẠO] bộ phân biệt: {a.do} (bước {st.get('steps', '?')} của lần train gốc; bỏ trạng thái tối ưu)")
        khoi_dong = a.khoi_dong_d if a.khoi_dong_d is not None else (0 if a.do else 2000)
        (out / "cau_hinh.json").write_text(json.dumps({**vars(a), "khoi_dong_d": khoi_dong, "g_khoi_tao": str(p_g),
                                                        "so_cau_train": len(rows_tr)}, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
        if a.mel_nghe:
            nghe(G, a.mel_nghe, out / "nghe" / "00000000_univ", device)
            nghe(G, a.mel_nghe, out / "nghe" / "00000000_univ_kr0.02", device, khu_re=0.02)
        v0 = danh_gia(G, val, gta, a.nguon_mel, device)
        print(f"[VAL] bước 0 (universal): mel L1 {v0:.4f}")
        with (out / "val.tsv").open("w", encoding="utf-8") as fh:
            fh.write(f"buoc\tmel_l1\n0\t{v0:.5f}\n")
    def dat_lr():                                        # = ExponentialLR của jik876: lr * lr_decay^epoch, cả G và D
        for o in (optim_g, optim_d):
            for gr in o.param_groups:
                gr["lr"] = a.lr * a.lr_decay ** epoch
    dat_lr()

    dl = torch.utils.data.DataLoader(DuLieu(rows_tr, gta, a.segment, a.nguon_mel), batch_size=a.batch, shuffle=True,
                                     num_workers=a.num_workers, drop_last=True, pin_memory=device.type == "cuda",
                                     persistent_workers=a.num_workers > 0)
    print(f"[DỮ LIỆU] {len(rows_tr)} câu train ({len(dl)} bước/epoch), {len(val)} câu val | mel: {a.nguon_mel} | "
          f"{device} | bước {buoc} -> {a.so_buoc} | khởi động bộ phân biệt: {khoi_dong} bước")
    moi = not (out / "log.tsv").exists()
    flog = (out / "log.tsv").open("a", encoding="utf-8")
    if moi:
        flog.write("buoc\tepoch\tlr\tloss_g\tmel_l1\tfm\tadv_g\tloss_d\tit_s\n")
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(str(out / "tb"))
    except Exception:  # noqa: BLE001
        tb = None
    G.train(); mpd.train(); msd.train()
    t0, b0, cong = time.time(), buoc, {}

    def luu():
        torch.save({"generator": G.state_dict()}, out / f"g_{buoc:08d}")
        torch.save({"mpd": mpd.state_dict(), "msd": msd.state_dict(), "optim_g": optim_g.state_dict(),
                    "optim_d": optim_d.state_dict(), "steps": buoc, "epoch": epoch, "khoi_dong_d": khoi_dong},
                   out / f"do_{buoc:08d}")
        dos = sorted(out.glob("do_" + "[0-9]" * 8))
        for p in dos[:-a.giu_do]:
            p.unlink()
        print(f"[LƯU] {out / f'g_{buoc:08d}'}", flush=True)

    try:
        while buoc < a.so_buoc:
            for x, y in dl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                if a.nguon_mel == "that":
                    x = mel(y)
                y_mel = mel(y, None)
                y = y.unsqueeze(1)
                y_g = G(x)
                y_g_mel = mel(y_g.squeeze(1), None)

                optim_d.zero_grad(set_to_none=True)
                r, g, _, _ = mpd(y, y_g.detach())
                loss_d_f, _, _ = discriminator_loss(r, g)
                r, g, _, _ = msd(y, y_g.detach())
                loss_d_s, _, _ = discriminator_loss(r, g)
                loss_d = loss_d_s + loss_d_f
                loss_d.backward()
                optim_d.step()

                mel_l1 = F.l1_loss(y_mel, y_g_mel)
                if buoc >= khoi_dong:
                    optim_g.zero_grad(set_to_none=True)
                    _, g_f, fr_f, fg_f = mpd(y, y_g)
                    _, g_s, fr_s, fg_s = msd(y, y_g)
                    fm = feature_loss(fr_f, fg_f) + feature_loss(fr_s, fg_s)
                    adv = generator_loss(g_f)[0] + generator_loss(g_s)[0]
                    loss_g = adv + fm + 45 * mel_l1
                    loss_g.backward()
                    optim_g.step()
                else:
                    fm = adv = loss_g = torch.zeros((), device=device)
                buoc += 1
                for k, v in (("loss_g", loss_g), ("mel_l1", mel_l1), ("fm", fm), ("adv_g", adv), ("loss_d", loss_d)):
                    cong[k] = cong.get(k, 0.0) + float(v)
                if buoc % a.log_moi == 0:
                    n = a.log_moi
                    tg = time.time() - t0
                    its = (buoc - b0) / max(tg, 1e-9)
                    tb_ = {k: v / n for k, v in cong.items()}
                    lr = optim_g.param_groups[0]["lr"]
                    flog.write(f"{buoc}\t{epoch}\t{lr:.3g}\t{tb_['loss_g']:.4f}\t{tb_['mel_l1']:.4f}\t{tb_['fm']:.4f}\t"
                               f"{tb_['adv_g']:.4f}\t{tb_['loss_d']:.4f}\t{its:.2f}\n")
                    flog.flush()
                    con = (a.so_buoc - buoc) / max(its, 1e-9) / 3600
                    print(f"bước {buoc} | epoch {epoch} | mel L1 {tb_['mel_l1']:.4f} | G {tb_['loss_g']:.3f} | "
                          f"D {tb_['loss_d']:.3f} | {its:.2f} it/s | còn ~{con:.1f} giờ", flush=True)
                    if tb is not None:
                        for k, v in tb_.items():
                            tb.add_scalar(f"train/{k}", v, buoc)
                    cong = {}
                if buoc % a.val_moi == 0:
                    v = danh_gia(G, val, gta, a.nguon_mel, device)
                    with (out / "val.tsv").open("a", encoding="utf-8") as fh:
                        fh.write(f"{buoc}\t{v:.5f}\n")
                    print(f"[VAL] bước {buoc}: mel L1 {v:.4f}", flush=True)
                    if tb is not None:
                        tb.add_scalar("val/mel_l1", v, buoc)
                if buoc % a.luu_moi == 0:
                    luu()
                    if a.mel_nghe:
                        nghe(G, a.mel_nghe, out / "nghe" / f"{buoc:08d}", device)
                if buoc >= a.so_buoc:
                    break
            else:
                epoch += 1
                dat_lr()
    except KeyboardInterrupt:
        print("\n[NGẮT] lưu mốc hiện tại rồi dừng")
        luu()
        raise
    if buoc % a.luu_moi:
        luu()
    flog.close()
    print(f"[XONG] {buoc} bước -> {out}")


def tu_kiem():
    """CPU, dữ liệu giả: gta_mel-giả (2 câu train, 2 câu val) -> 3 bước train -> lưu -> chạy tiếp 2 bước -> nạp g_ bằng
    matcha.cli.load_hifigan. Khởi tạo bộ sinh/phân biệt ngẫu nhiên (không tải gì)."""
    import tempfile

    from matcha.hifigan.config import v1
    from matcha.hifigan.env import AttrDict
    from matcha.hifigan.models import Generator, MultiPeriodDiscriminator, MultiScaleDiscriminator
    d = Path(tempfile.mkdtemp(prefix="thu_hifigan_"))
    (d / "gta" / "mel").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for split, n in (("train", 3), ("val", 2)):
        with (d / "gta" / f"{split}.tsv").open("w", encoding="utf-8") as fh:
            fh.write("id\twav\tmel\tso_khung\tspk\tl1\ttuong_quan\n")
            for i in range(n):
                uid = f"giong{i % 2}_v2_{split}{i}"
                y = (0.1 * rng.standard_normal(SR // 2 + 77)).astype(np.float32)
                sf.write(d / f"{uid}.wav", y, SR)
                m = mel(torch.from_numpy(y)[None])[0].numpy()
                np.save(d / "gta" / "mel" / f"{uid}.npy", m)
                fh.write(f"{uid}\t{d / f'{uid}.wav'}\tmel/{uid}.npy\t{m.shape[-1]}\t{i % 2}\t0\t1\n")
    torch.save({"generator": Generator(AttrDict(v1)).state_dict()}, d / "g_khoi")
    torch.save({"mpd": MultiPeriodDiscriminator().state_dict(), "msd": MultiScaleDiscriminator().state_dict(),
                "steps": 7}, d / "do_khoi")
    chung = ["--gta", str(d / "gta"), "--out", str(d / "run"), "--cpu", "--batch", "2", "--segment", "2048",
             "--num-workers", "0", "--log-moi", "1", "--val-moi", "2", "--luu-moi", "3", "--so-cau-val", "2",
             "--mel-nghe", str(d / "gta" / "mel")]
    main(chung + ["--g", str(d / "g_khoi"), "--do", str(d / "do_khoi"), "--so-buoc", "3"])
    assert (d / "run" / "g_00000003").is_file() and (d / "run" / "do_00000003").is_file()
    assert len(list((d / "run" / "nghe" / "00000003").glob("*.wav"))) == 4
    main(chung + ["--tiep", "--so-buoc", "5"])
    assert (d / "run" / "g_00000005").is_file()
    st = torch.load(d / "run" / "do_00000005", weights_only=True)
    assert st["steps"] == 5, st["steps"]
    from matcha.cli import load_hifigan
    G = load_hifigan(d / "run" / "g_00000005", torch.device("cpu"))
    with torch.inference_mode():
        y = G(torch.from_numpy(np.load(next((d / "gta" / "mel").glob("*.npy"))))[None])
    assert y.shape[-1] % HOP == 0
    print(f"[XONG] kiểm thử train_hifigan đạt (thư mục thử: {d})")


if __name__ == "__main__":
    main()
