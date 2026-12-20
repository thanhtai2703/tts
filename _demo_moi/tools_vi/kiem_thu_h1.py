#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kiểm thử CPU cho mã H1 và phần rẻ của H3 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8): decoder có mel cho sẵn, MatchaTTS (vùng cho
sẵn, mặt nạ loss, audio mẫu của encoder), datamodule (ghép hai câu cùng người, đoạn đầu, tăng cường), InitWeights (nới kênh),
EMA và xuất EMA, sinh có audio mẫu đặt trước, config pho_nen_h1. Chạy từ thư mục gốc cây Matcha của máy nhà (_demo_moi), conda
env matcha_demo, vài phút:

  python tools_vi/kiem_thu_h1.py --ckpt E:/Research/Final/runs/matcha_pho_nen_tiep/checkpoints/pho_nen_step=399999.ckpt \
      --du-lieu E:/Research/Final/data/matcha/pho_nen --goc-cu <bản sao cây Matcha TRƯỚC khi sửa>

--goc-cu: cây Matcha (matcha/, tools_vi/) trước khi có H1, làm mốc cho mục 1–2. Datamodule nằm trong thư mục data/ bị
.gitignore bỏ qua nên không lấy được từ git; chép _demo_moi sang chỗ khác TRƯỚC khi chép mã mới vào. Không có thì bỏ mục 1–2.

Các mục (dừng ở mục hỏng đầu tiên):
  1. Datamodule không bật data.tien_to = bản cũ: từng mẫu và batch y hệt; tập val của datamodule bật tien_to không có khóa mới.
  2. Mô hình cũ, cờ mới tắt = mã cũ (chạy cây cũ trong tiến trình riêng): mel của synthesise và loss, quyết định bỏ của
     get_losses y hệt từng bit.
  3. InitWeights nạp mô hình nền vào mô hình H1: hai conv đầu vào có đúng phần cũ + n_feats kênh 0; tensor khác y hệt.
  4. H1 mới khởi tạo sinh gần như y hệt mô hình nền (chỉ khác thứ tự cộng); cond = 0 y hệt cond None.
  5. Tăng cường: cùng độ dài, giữ độ to, không vỡ tiếng; đọc được file khác tần số; p = 0 thì không tăng cường.
  6. Datamodule bật tien_to: đủ ba chế độ; câu ghép cùng người, văn bản nối đúng, độ dài trong giới hạn, phần câu đích y hệt
     mel sạch; đoạn đầu trong giới hạn; tăng cường chỉ đổi vùng cho sẵn; collate đúng.
  7. Forward có mel cho sẵn: decoder nhận đúng cond; audio mẫu của encoder nằm trong vùng cho sẵn; loss không tính vùng đó.
  8. Vài bước train trên CPU (datamodule -> get_losses -> Adam) với tien_to và tăng cường; EMA cập nhật đúng công thức; xuất EMA
     nạp lại được và đúng trọng số EMA.
  9. Sinh có audio mẫu đặt trước: ghép ký hiệu, MAS phần audio mẫu, cắt đúng số khung; chế độ cửa sổ cắt đúng ranh giới từ.
 10. Config: compose experiment=pho_nen_h1, pho_nen_h1_thuan; instantiate model, datamodule, InitWeights, EMA.
 11. sinh_audio_mau.py --tien-to cau / cua_so chạy được với checkpoint H1 (2 câu, 2 bước ODE).
 12. Lightning Trainer thật (CPU) với config pho_nen_h1 trên bộ dữ liệu nhỏ: InitWeights ở on_fit_start, EMA trong vòng train,
     checkpoint có trạng thái EMA; train tiếp từ checkpoint thì EMA chạy tiếp, InitWeights bỏ qua; xuất EMA từ checkpoint thật.
"""
import argparse
import importlib.util
import math
import os
import random
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

GOC_DEMO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC_DEMO))

from matcha.data.tang_cuong import TangCuong  # noqa: E402
from matcha.data.text_mel_datamodule import (  # noqa: E402
    CauHinhTienToDuLieu,
    TextMelBatchCollate,
    TextMelDataModule,
    TextMelDataset,
)
from matcha.models.matcha_tts import MatchaTTS  # noqa: E402
from tools_vi.ema import EMA  # noqa: E402
from tools_vi.init_weights import KHOA_H1, InitWeights  # noqa: E402
from tools_vi.synth_checkpoints import ghep_tien_to, mas_tien_to, synthesise_rounded, tien_to_cua_so  # noqa: E402
from tools_vi.xuat_ema import xuat  # noqa: E402

SO_KHUNG = 259
SR = 22050
TIEN_TO = {"bat": True, "p_khong": 0.3, "p_cap": 0.6, "ti_le": [0.2, 0.5], "khung_toi_thieu": SO_KHUNG,
           "khung_dich_toi_thieu": 172, "khung_toi_da": 2154, "so_lan_thu_cap": 8}

TIEN_TRINH_CU = r'''
import sys, torch
sys.path.insert(0, {goc!r})
import matcha.utils.monotonic_align as ma
if ma.maximum_path_c is None:
    from tools_vi.gta_mel import maximum_path as mp
    ma.maximum_path = mp
from matcha.models.matcha_tts import MatchaTTS
torch.set_num_threads({luong})
m = MatchaTTS.load_from_checkpoint({ckpt!r}, map_location="cpu")
vao = torch.load({vao!r})
m.eval()
torch.manual_seed(11)
mel = m.synthesise(vao["x"], vao["xl"], 4, temperature=0.3, spks=None, audio_mau=vao["am"])["mel"]
m.train()
torch.manual_seed(5)
loss = {{k: v.detach() for k, v in m.get_losses(vao["batch"]).items()}}
torch.save({{"mel": mel, "loss": loss, "lan_cuoi": {{k: v.detach() for k, v in m.audio_mau_lan_cuoi.items()}}}}, {ra!r})
'''


def dat(dieu_kien, ten):
    if not dieu_kien:
        raise SystemExit(f"[HỎNG] {ten}")
    print(f"  [OK] {ten}")


def giong_het(a, b) -> bool:
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(giong_het(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(giong_het(u, v) for u, v in zip(a, b))
    return a == b


def doc_filelist(p, du_lieu: Path) -> list[list[str]]:
    """Filelist của data/pho_nen (đường dẫn wav tính từ thư mục Matcha) -> đường dẫn tuyệt đối dưới du_lieu."""
    out = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = line.rstrip("\n").split("|")
                r[0] = str(du_lieu / Path(r[0]).relative_to("data/pho_nen"))
                out.append(r)
    return out


def ghi_filelist(dong, thu_muc: Path, ten: str) -> str:
    p = thu_muc / ten
    p.write_text("".join("|".join(r) + "\n" for r in dong), encoding="utf-8")
    return str(p)


def tao_nguon_tang_cuong(thu_muc: Path):
    """Nguồn giả cho tăng cường: nhiễu trắng, đáp ứng xung tắt dần; mỗi loại một file 22 050 Hz và một file 16 000 Hz."""
    g = np.random.default_rng(0)
    for ten, sr, giay in (("a", SR, 2.0), ("b", 16000, 1.5)):
        (thu_muc / "nhieu").mkdir(parents=True, exist_ok=True)
        sf.write(thu_muc / "nhieu" / f"{ten}.wav", (0.1 * g.standard_normal(int(sr * giay))).astype(np.float32), sr)
        (thu_muc / "vang").mkdir(parents=True, exist_ok=True)
        n = int(sr * 0.3)
        rir = g.standard_normal(n) * np.exp(-np.arange(n) / (0.05 * sr))
        rir[0] = 3.0
        sf.write(thu_muc / "vang" / f"{ten}.wav", (rir / np.abs(rir).max() * 0.9).astype(np.float32), sr)
    return {"bat": True, "thu_muc_nhieu": str(thu_muc / "nhieu"), "thu_muc_vang": str(thu_muc / "vang"), "p": 0.5,
            "snr": [10, 30], "p_vang": 0.5, "p_loc": 0.3}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="Mô hình nền (pho_nen_step=399999.ckpt)")
    ap.add_argument("--du-lieu", required=True, help="Thư mục có filelists/train_thu.txt và wavs/ của data/pho_nen")
    ap.add_argument("--goc-cu", default=None, help="Cây Matcha trước khi có H1 (mốc cho mục 1–2)")
    ap.add_argument("--tsv", default=str(GOC_DEMO.parent / "do_zs_tang1/val_zs_nha.tsv"),
                    help="val_zs có đường dẫn tuyệt đối (zs_tang1.py sinh tạo), cho mục 9 và 11")
    ap.add_argument("--bo-train", action="store_true", help="Bỏ mục 8 (chậm nhất)")
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    t0 = time.time()
    luong = max(1, min(8, (os.cpu_count() or 2) - 2))
    torch.set_num_threads(luong)
    import matcha.utils.monotonic_align as ma
    if ma.maximum_path_c is None:       # máy nhà không build Cython: MAS numpy của gta_mel (cùng kết quả, chậm hơn)
        from tools_vi.gta_mel import maximum_path as mas_numpy
        ma.maximum_path = mas_numpy
        print("[CHÚ Ý] chưa build monotonic_align.core: forward lúc train dùng MAS numpy của tools_vi/gta_mel.py")
    ckpt = str(Path(a.ckpt).resolve())
    du_lieu = Path(a.du_lieu).resolve()
    tmp = Path(tempfile.mkdtemp(prefix="kiem_thu_h1_"))
    nen = MatchaTTS.load_from_checkpoint(ckpt, map_location="cpu").eval()
    hp = dict(nen.hparams)
    tk = dict(hp["data_statistics"])
    ts = dict(n_spks=hp["n_spks"], cleaners=["ipa_passthrough"], add_blank=True, n_fft=1024, n_mels=80, sample_rate=SR,
              hop_length=256, win_length=1024, f_min=0, f_max=8000, data_parameters=tk, seed=1234, load_durations=False)
    print(f"[NẠP] {ckpt} (CPU), n_spks {hp['n_spks']}, tien_to {hp.get('tien_to')}, {luong} luồng; tạm {tmp}")
    tat_ca = doc_filelist(du_lieu / "filelists/train_thu.txt", du_lieu)
    theo = {}
    for r in tat_ca:
        theo.setdefault(r[1], []).append(r)
    ba_nguoi = [s for s, ds in sorted(theo.items()) if len(ds) >= 8][:3]
    dong = [r for s in ba_nguoi for r in theo[s][:8]]
    fl = ghi_filelist(dong, tmp, "mau.txt")
    print(f"[DỮ LIỆU] {len(dong)} câu của người {ba_nguoi} (train_thu.txt có {len(tat_ca)} câu)")
    tc_cfg = tao_nguon_tang_cuong(tmp / "tang_cuong")

    # ---- 1. datamodule tắt tien_to = bản cũ ----
    if a.goc_cu:
        print("1. Datamodule không bật data.tien_to = bản cũ")
        spec = importlib.util.spec_from_file_location("dm_cu", Path(a.goc_cu) / "matcha/data/text_mel_datamodule.py")
        dm_cu = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dm_cu)
        dat(not hasattr(dm_cu, "CauHinhTienToDuLieu"), "bản cũ chưa có H1 (đúng mốc)")
        ds_cu, ds_moi = dm_cu.TextMelDataset(fl, **ts), TextMelDataset(fl, **ts)
        dat(giong_het(ds_cu.filepaths_and_text, ds_moi.filepaths_and_text), "cùng thứ tự sau khi xáo")
        it_cu = [ds_cu[i] for i in range(12)]
        it_moi = [ds_moi[i] for i in range(12)]
        dat(all(giong_het(u, v) for u, v in zip(it_cu, it_moi)), "12 mẫu y hệt (qua __getitem__)")
        for i in range(0, 12, 4):
            if not giong_het(dm_cu.TextMelBatchCollate(ts["n_spks"])(it_cu[i:i + 4]),
                             TextMelBatchCollate(ts["n_spks"])(it_moi[i:i + 4])):
                dat(False, f"batch {i // 4} y hệt")
        dat(True, "3 batch 4 mẫu y hệt")
        dm = TextMelDataModule(name="thu", train_filelist_path=fl, valid_filelist_path=fl, batch_size=4, num_workers=0,
                               pin_memory=False, cleaners=["ipa_passthrough"], add_blank=True, n_spks=ts["n_spks"],
                               n_fft=1024, n_feats=80, sample_rate=SR, hop_length=256, win_length=1024, f_min=0, f_max=8000,
                               data_statistics=tk, seed=1234, load_durations=False, tien_to=TIEN_TO, tang_cuong=tc_cfg)
        dm.setup()
        dat(dm.validset.tien_to is None and dm.validset.tang_cuong is None and dm.trainset.tien_to is not None,
            "datamodule bật tien_to: chỉ tập train có, tập val như cũ")
        b_val = next(iter(dm.val_dataloader()))
        dat("tt_khung" not in b_val and "y_tt" not in b_val, "batch val không có khóa mới")
    else:
        print("1. (bỏ qua: không có --goc-cu)")

    # ---- 2. mô hình cũ, cờ mới tắt = mã cũ ----
    r_mau = dong[0]
    x = TextMelDataset(fl, **ts).get_text(r_mau[2])[0].long()[None]
    xl = torch.tensor([x.shape[1]])
    am = TextMelDataset(fl, **ts).get_mel(r_mau[0])[:, :SO_KHUNG][None]
    batch_cu = TextMelBatchCollate(ts["n_spks"])([TextMelDataset(fl, **ts).get_datapoint(r) for r in dong[:4]])
    if a.goc_cu:
        print("2. Mô hình cũ, cờ mới tắt = mã cũ (tiến trình riêng chạy cây cũ)")
        vao, ra = tmp / "vao.pt", tmp / "ra_cu.pt"
        torch.save({"x": x, "xl": xl, "am": am, "batch": batch_cu}, vao)
        f = tmp / "chay_cu.py"
        f.write_text(TIEN_TRINH_CU.format(goc=str(Path(a.goc_cu).resolve()), luong=luong, ckpt=ckpt, vao=str(vao),
                                          ra=str(ra)), encoding="utf-8")
        r = subprocess.run([sys.executable, str(f)], cwd=str(tmp), capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8"))
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-4000:])
            dat(False, "tiến trình cây cũ chạy được")
        cu = torch.load(ra)
        m = MatchaTTS.load_from_checkpoint(ckpt, map_location="cpu").eval()
        torch.manual_seed(11)
        mel = m.synthesise(x, xl, 4, temperature=0.3, spks=None, audio_mau=am)["mel"]
        m.train()
        torch.manual_seed(5)
        loss = {k: v.detach() for k, v in m.get_losses(batch_cu).items()}
        lan_cuoi = {k: v.detach() for k, v in m.audio_mau_lan_cuoi.items()}
        dat(giong_het(mel, cu["mel"]), f"mel của synthesise y hệt mã cũ ({tuple(mel.shape)})")
        dat(giong_het(loss, cu["loss"]) and giong_het(lan_cuoi, cu["lan_cuoi"]),
            f"loss và quyết định bỏ y hệt mã cũ ({ {k: round(float(v), 4) for k, v in loss.items()} })")
        del m
    else:
        print("2. (bỏ qua: không có --goc-cu)")

    # ---- 3. InitWeights nới kênh ----
    print("3. InitWeights: mô hình nền -> mô hình H1")
    sd_ckpt = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]

    def tao_h1():
        torch.manual_seed(0)
        m_ = MatchaTTS(**{**hp, "tien_to": {"bat": True}})
        InitWeights(ckpt).on_fit_start(types.SimpleNamespace(ckpt_path=None), m_)
        return m_.eval()

    h1 = tao_h1()
    sd = h1.state_dict()
    dat(set(sd) == set(sd_ckpt), "cùng tập khóa với mô hình nền (không thêm lớp mới)")
    for k in KHOA_H1:
        cu_, moi_ = sd_ckpt[k], sd[k]
        dat(moi_.shape[1] == cu_.shape[1] + 80 and torch.equal(moi_[:, : cu_.shape[1]], cu_)
            and float(moi_[:, cu_.shape[1]:].abs().max()) == 0, f"{k.split('estimator.')[1]}: {tuple(cu_.shape)} -> "
            f"{tuple(moi_.shape)}, phần cũ y hệt, 80 kênh mới bằng 0")
    khac = [k for k in sd_ckpt if k not in KHOA_H1 and not torch.equal(sd[k], sd_ckpt[k])]
    dat(not khac, f"mọi tensor khác y hệt mô hình nền ({khac[:3]})")

    # ---- 4. H1 mới khởi tạo ~ mô hình nền ----
    print("4. H1 mới khởi tạo sinh như mô hình nền")
    torch.manual_seed(11)
    mel_nen = nen.synthesise(x, xl, 4, temperature=0.3, spks=None, audio_mau=am)["mel"]
    torch.manual_seed(11)
    mel_h1 = h1.synthesise(x, xl, 4, temperature=0.3, spks=None, audio_mau=am)["mel"]
    lech = float((mel_nen - mel_h1).abs().max())
    dat(mel_nen.shape == mel_h1.shape and lech < 1e-3, f"mel lệch tối đa {lech:.2e} (chỉ do thứ tự cộng của conv nhiều kênh "
        f"hơn)")
    est = h1.decoder.estimator
    g = torch.Generator().manual_seed(3)
    xx, mu, sp = (torch.randn(1, 80, 64, generator=g), torch.randn(1, 80, 64, generator=g),
                  torch.randn(1, 64, generator=g))
    mk, tt = torch.ones(1, 1, 64), torch.tensor([0.4])
    with torch.no_grad():
        o0 = est(xx, mk, mu, tt, sp, None, giong=None)
        o1 = est(xx, mk, mu, tt, sp, torch.zeros(1, 80, 64), giong=None)
    dat(torch.equal(o0, o1), "decoder H1: cond = 0 y hệt cond None")
    try:
        nen.decoder.estimator(xx, mk, mu, tt, sp, torch.zeros(1, 80, 64), giong=None)
        dat(False, "decoder không có H1 phải từ chối cond")
    except ValueError:
        dat(True, "decoder không có H1 từ chối cond")

    # ---- 5. tăng cường ----
    print("5. Tăng cường")
    random.seed(1)
    tc = TangCuong.tu({**tc_cfg, "p": 1.0, "p_vang": 1.0, "p_loc": 1.0}, SR)
    a0 = TextMelDataset(fl, **ts)._doc_audio(r_mau[0])
    ok = True
    for _ in range(6):
        y_ = tc(a0)
        r0, r1 = float(a0.pow(2).mean().sqrt()), float(y_.pow(2).mean().sqrt())
        ok &= y_.shape == a0.shape and float(y_.abs().max()) <= 0.99 + 1e-6 and not torch.equal(y_, a0)
        ok &= abs(r1 / r0 - 1) < 0.02 or float(y_.abs().max()) >= 0.98
    dat(ok, "6 lần: cùng độ dài, khác bản gốc, giữ độ to (RMS lệch < 2 % trừ khi phải chặn đỉnh), đỉnh <= 0,99")
    dat(TangCuong.tu({**tc_cfg, "p": 0.0}, SR)(a0) is None, "p = 0: không tăng cường")
    dat(TangCuong.tu({**tc_cfg, "bat": False}, SR) is None, "bat: false -> None")
    try:
        CauHinhTienToDuLieu.tu({**TIEN_TO, "la": 1})
        dat(False, "khóa lạ phải bị từ chối")
    except ValueError:
        dat(True, "data.tien_to: khóa lạ bị từ chối")

    # ---- 6. datamodule bật tien_to ----
    print("6. Datamodule bật tien_to")
    random.seed(7)
    ds_tt = TextMelDataset(fl, **ts, tien_to=TIEN_TO, tang_cuong=tc_cfg)
    ds_sach = TextMelDataset(fl, **ts)
    dem = {"khong": 0, "dau": 0, "cap": 0}
    sai = []
    co_tc = 0
    van_ban = {r[0]: r[2] for r in ds_tt.filepaths_and_text}
    nguoi = {r[0]: r[1] for r in ds_tt.filepaths_and_text}
    for lan in range(48):
        i = lan % len(ds_tt)
        it = ds_tt[i]
        r = ds_tt.filepaths_and_text[i]
        mel_b = ds_sach.get_mel(r[0])
        tt_ = it["tt_khung"]
        if tt_ == 0:
            dem["khong"] += 1
            sai += [] if torch.equal(it["y"], mel_b) and it["y_tt"] is None else [f"khong {i}"]
        elif "cau_ghep" in it:
            dem["cap"] += 1
            fa = it["cau_ghep"]
            mel_a = ds_sach.get_mel(fa)
            ok = (nguoi[fa] == r[1] and fa != r[0] and tt_ == mel_a.shape[-1] and tt_ >= SO_KHUNG
                  and it["y"].shape[-1] == tt_ + mel_b.shape[-1] <= TIEN_TO["khung_toi_da"]
                  and it["x_text"] == van_ban[fa] + " " + r[2] and torch.equal(it["y"][:, :tt_], mel_a)
                  and torch.equal(it["y"][:, tt_:], mel_b))
            if it["y_tt"] is not None:
                co_tc += 1
                ok &= (it["y_tt"].shape == it["y"].shape and torch.equal(it["y_tt"][:, tt_:], it["y"][:, tt_:])
                       and not torch.equal(it["y_tt"][:, :tt_], it["y"][:, :tt_]))
            sai += [] if ok else [f"cap {i}"]
        else:
            dem["dau"] += 1
            ok = SO_KHUNG <= tt_ <= mel_b.shape[-1] - 172 and torch.equal(it["y"], mel_b)
            if it["y_tt"] is not None:
                co_tc += 1
                ok &= it["y_tt"].shape == it["y"].shape and not torch.equal(it["y_tt"][:, :tt_], it["y"][:, :tt_])
            sai += [] if ok else [f"dau {i}"]
    dat(not sai and all(v > 0 for v in dem.values()), f"48 mẫu: {dem}, {co_tc} mẫu có tăng cường, lỗi {sai[:3]}")
    b_tt = TextMelBatchCollate(ts["n_spks"])([ds_tt[i] for i in range(6)])
    ok = b_tt["tt_khung"].shape == (6,) and b_tt["y_tt"].shape == b_tt["y"].shape
    for i in range(6):
        k = int(b_tt["tt_khung"][i])
        ok &= k == 0 or (bool(torch.isfinite(b_tt["y_tt"][i, :, :k]).all()) and float(b_tt["y_tt"][i, :, :k].abs().sum()) > 0)
        ok &= k == 0 or float(b_tt["y_tt"][i, :, int(b_tt["y_lengths"][i]):].abs().sum()) == 0
    dat(ok, f"collate: tt_khung {b_tt['tt_khung'].tolist()}, y_tt cùng cỡ y, vùng cho sẵn có số liệu, đệm = 0")

    # ---- 7. forward có mel cho sẵn ----
    print("7. Forward có mel cho sẵn")
    r_a, r_b = [r for r in dong if r[1] == ba_nguoi[0]][:2]
    r_c, r_d, r_e = dong[8], dong[9], dong[16]
    mel_a, mel_b2 = ds_sach.get_mel(r_a[0]), ds_sach.get_mel(r_b[0])
    a_tc = tc(ds_sach._doc_audio(r_a[0]))
    items = [
        {"x": ds_sach.get_text(r_a[2] + " " + r_b[2])[0], "y": torch.cat([mel_a, mel_b2], -1), "spk": int(r_a[1]),
         "filepath": r_b[0], "x_text": "", "durations": None, "tt_khung": mel_a.shape[-1],
         "y_tt": torch.cat([ds_sach._mel(a_tc), mel_b2], -1)},
        {**ds_sach.get_datapoint(r_c), "tt_khung": 300, "y_tt": None},
        {**ds_sach.get_datapoint(r_d), "tt_khung": 0, "y_tt": None},
        {**ds_sach.get_datapoint(r_e), "tt_khung": 0, "y_tt": None},
    ]
    b7 = TextMelBatchCollate(ts["n_spks"])(items)
    bat = {}
    h_a = h1.decoder.estimator.register_forward_pre_hook(lambda mod, ar, kw: bat.update(cond=ar[5].detach().clone()),
                                                         with_kwargs=True)
    h_b = h1.encoder.register_forward_pre_hook(lambda mod, ar, kw: bat.update(am=ar[3].detach().clone()), with_kwargs=True)
    try:
        h1.train()
        torch.manual_seed(5)
        l7 = h1.get_losses(b7)
    finally:
        h_a.remove()
        h_b.remove()
    lc = h1.audio_mau_lan_cuoi
    ok = all(bool(torch.isfinite(v)) for v in l7.values())
    for i in range(4):
        k = int(b7["tt_khung"][i])
        c_ = bat["cond"][i]
        ok &= torch.equal(c_[:, :k], b7["y_tt"][i, :, :k]) and float(c_[:, k:].abs().sum()) == 0
        lm = lc["loss_mask"][i, 0]
        ok &= float(lm[:k].sum()) == 0
        if k:
            ok &= int(lm[k:int(b7["y_lengths"][i])].sum()) == int(b7["y_lengths"][i]) - k
    dat(ok, "decoder nhận cond = y_tt ở vùng cho sẵn, 0 ở phần còn lại; loss_mask = 0 trên vùng cho sẵn, 1 ở phần câu đích")
    dat(lc["ngoai"].tolist() == [True, True, False, False], f"audio mẫu của encoder lấy trong vùng cho sẵn: {lc['ngoai'].tolist()}")
    ok = True
    for i in range(2):
        k = int(b7["tt_khung"][i])
        if bool(lc["dung_audio_mau"][i]):
            ok &= any(torch.equal(bat["am"][i], b7["y_tt"][i, :, s:s + SO_KHUNG]) for s in range(0, k - SO_KHUNG + 1))
    dat(ok, "đoạn audio mẫu encoder nhận nằm trọn trong vùng cho sẵn của y_tt")
    dat(all(math.isfinite(float(v)) for v in l7.values()), f"loss hữu hạn ({ {k: round(float(v), 4) for k, v in l7.items()} })")
    h1.eval()

    # ---- 8. vài bước train, EMA, xuất EMA ----
    h1_ckpt = tmp / "h1_thu.ckpt"
    if a.bo_train:
        print("8. (bỏ qua: --bo-train)")
        torch.save({"state_dict": h1.state_dict(), "hyper_parameters": dict(h1.hparams), "epoch": 0, "global_step": 0,
                    "callbacks": {"EMA": {"decay": 0.9, "so_buoc": 0,
                                          "bong": {k: p.detach().clone() for k, p in h1.named_parameters()}}}}, h1_ckpt)
    else:
        print("8. Vài bước train trên CPU (batch 4, 2 bước) với tien_to và tăng cường; EMA")
        import lightning

        m8 = tao_h1()
        dm = TextMelDataModule(name="thu", train_filelist_path=fl, valid_filelist_path=fl, batch_size=4, num_workers=0,
                               pin_memory=False, cleaners=["ipa_passthrough"], add_blank=True, n_spks=ts["n_spks"],
                               n_fft=1024, n_feats=80, sample_rate=SR, hop_length=256, win_length=1024, f_min=0, f_max=8000,
                               data_statistics=tk, seed=1234, load_durations=False, tien_to=TIEN_TO, tang_cuong=tc_cfg)
        dm.setup()
        m8.train()
        opt = torch.optim.Adam([p for p in m8.parameters() if p.requires_grad], lr=1e-4)
        ema = EMA(decay=0.9)
        tr = types.SimpleNamespace(global_step=0)
        p_truoc = None
        for buoc, b in enumerate(dm.train_dataloader()):
            t1 = time.time()
            opt.zero_grad()
            out = m8.get_losses(b)
            tong = sum(out.values())
            tong.backward()
            opt.step()
            tr.global_step += 1
            p_sau = {k: p.detach().clone() for k, p in m8.named_parameters()}
            ema.on_train_batch_end(tr, m8, None, b, buoc)
            dat(bool(torch.isfinite(tong)) and "tt_khung" in b, f"bước {buoc + 1}: loss {float(tong):.4f} "
                f"({ {k: round(float(v), 3) for k, v in out.items()} }), tt_khung {b['tt_khung'].tolist()}, "
                f"{time.time() - t1:.0f}s")
            if buoc == 0:
                k0 = KHOA_H1[0].replace(".weight", "")
                w = dict(m8.named_parameters())[KHOA_H1[0]]
                dat(float(w[:, -80:].abs().max()) > 0, f"kênh mel cho sẵn ({k0}) đã học, khác 0 sau bước đầu")
                dat(all(torch.equal(ema.bong[k], v) for k, v in p_sau.items()), "EMA bắt đầu bằng trọng số sau bước đầu")
            else:
                dat(all(torch.allclose(ema.bong[k], 0.9 * p_truoc[k] + 0.1 * v, atol=1e-7) for k, v in p_sau.items()),
                    "EMA bước 2 = 0,9 x bước 1 + 0,1 x trọng số mới")
            p_truoc = p_sau
            ema.on_train_batch_end(tr, m8, None, b, buoc)      # cùng global_step: không cập nhật lần nữa
            if buoc == 1:
                break
        sd_ema = ema.state_dict()
        ema2 = EMA(decay=0.5)
        ema2.load_state_dict(sd_ema)
        dat(ema2.decay == 0.9 and ema2.so_buoc == ema.so_buoc and giong_het(ema2.bong, sd_ema["bong"]),
            "EMA state_dict -> load_state_dict giữ nguyên")
        torch.save({"state_dict": m8.state_dict(), "hyper_parameters": dict(m8.hparams), "epoch": 0, "global_step": 2,
                    "pytorch-lightning_version": lightning.__version__, "callbacks": {"EMA": sd_ema},
                    "optimizer_states": [opt.state_dict()]}, h1_ckpt)
        h1 = m8.eval()
    dst = tmp / "h1_thu_ema.ckpt"
    tt_x = xuat(h1_ckpt, dst)
    m_ema = MatchaTTS.load_from_checkpoint(str(dst), map_location="cpu").eval()
    bong = torch.load(h1_ckpt, map_location="cpu", weights_only=False)["callbacks"]["EMA"]["bong"]
    dat(m_ema.tien_to_cfg.bat and all(torch.equal(dict(m_ema.named_parameters())[k], v) for k, v in bong.items()),
        f"xuất EMA: nạp lại được, có H1, trọng số = bản EMA ({tt_x['so_tensor']} tensor)")
    dat("optimizer_states" not in torch.load(dst, map_location="cpu", weights_only=False), "bản xuất bỏ trạng thái optimizer")

    # ---- 9. sinh có audio mẫu đặt trước ----
    print("9. Sinh có audio mẫu đặt trước")
    ipa_am, ipa = r_a[2], r_b[2]
    x9, n_am = ghep_tien_to(ipa_am, ipa)
    from matcha.text import text_to_sequence
    from matcha.utils.utils import intersperse
    dat(x9[0].tolist() == intersperse(text_to_sequence(ipa_am + " " + ipa, ["ipa_passthrough"])[0], 0)
        and n_am == 2 * len(text_to_sequence(ipa_am, ["ipa_passthrough"])[0]) + 1, f"ghép ký hiệu: n_am {n_am} / {x9.shape[1]}")
    xl9 = torch.tensor([x9.shape[1]])
    mel_am = mel_a[None]
    with torch.no_grad():
        sp9, am9 = m_ema.chuan_bi_sinh(x9, None, am)
        mu9 = m_ema.encoder(x9, xl9, m_ema.spk_emb(sp9), am9)[0]
    d = mas_tien_to(m_ema, mu9[:, :, :n_am], mel_am)
    dat(int(d.sum()) == mel_am.shape[-1] and int(d.min()) >= 1, f"MAS phần audio mẫu: tổng {int(d.sum())} = "
        f"{mel_am.shape[-1]} khung, mỗi ký hiệu >= 1")
    o9 = synthesise_rounded(m_ema, x9, xl9, 2, 0.3, None, 1.0, audio_mau=am, cach_do_dai="tb", seed=17,
                            tien_to=(mel_am, n_am))
    dat(o9["tien_to_khung"] == mel_am.shape[-1] and o9["mel"].shape[-1] == int(o9["mel_lengths"][0])
        and int(o9["do_dai"].sum()) == int(o9["mel_lengths"][0]) and o9["do_dai"].shape[1] == x9.shape[1] - n_am
        and bool(torch.isfinite(o9["mel"]).all()),
        f"đầu ra bỏ đúng {o9['tien_to_khung']} khung audio mẫu, còn {int(o9['mel_lengths'][0])} khung của câu cần đọc")
    o9b = synthesise_rounded(m_ema, x9, xl9, 2, 0.3, None, 1.0, audio_mau=am, cach_do_dai="tb", seed=17, cfg_w=2.0,
                             cfg_kieu="giong", tien_to=(mel_am, n_am))
    dat(o9b["mel"].shape == o9["mel"].shape and bool(torch.isfinite(o9b["mel"]).all()), "CFG cùng mel cho sẵn chạy được")
    mel_cau = ds_sach.get_mel(r_a[0])
    bd = 40
    m_cs, ipa_cs, f0, f1 = tien_to_cua_so(m_ema, r_a[2], mel_cau, mel_cau[:, bd:bd + SO_KHUNG], bd, SO_KHUNG)
    tu_cau = r_a[2].split(" ")
    dat(bd <= f0 < f1 <= bd + SO_KHUNG and m_cs.shape == (80, f1 - f0) and ipa_cs and " " + ipa_cs + " " in
        " " + " ".join(tu_cau) + " ", f"cửa sổ [{bd}, {bd + SO_KHUNG}): lấy khung {f0}..{f1}, {len(ipa_cs.split())} từ liền nhau")
    try:
        synthesise_rounded(nen, x9, xl9, 2, 0.3, None, 1.0, audio_mau=am, tien_to=(mel_am, n_am))
        dat(False, "mô hình không có H1 phải từ chối tien_to")
    except ValueError:
        dat(True, "mô hình không có H1 từ chối tien_to")

    # ---- 10. config ----
    print("10. Config Hydra")
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    with initialize_config_dir(config_dir=str(GOC_DEMO / "configs"), version_base="1.3"):
        nen_cfg = compose(config_name="train.yaml", overrides=["experiment=pho_nen"])
        for exp, cap, tc_bat in (("pho_nen_h1", 0.5, True), ("pho_nen_h1_thuan", 0.0, False)):
            cfg = compose(config_name="train.yaml", overrides=[f"experiment={exp}"])
            d_ = cfg.data
            ok = (bool(cfg.model.tien_to.bat) and d_.tien_to.bat and float(d_.tien_to.p_cap) == cap
                  and int(d_.tien_to.khung_toi_thieu) == SO_KHUNG and bool(d_.tang_cuong.bat) == tc_bat
                  and d_.batch_size == 16 and int(d_.tien_to.khung_toi_da) == 2154 and cfg.trainer.max_steps == 100000
                  and cfg.run_name == exp
                  and cfg.callbacks.model_checkpoint.filename == f"{exp}_{{step:06d}}"
                  and str(cfg.callbacks.init_weights.ckpt_path).endswith("nen/pho_nen_step=399999.ckpt")
                  and float(cfg.callbacks.ema.decay) == 0.9999 and d_.train_filelist_path == nen_cfg.data.train_filelist_path
                  and cfg.trainer.val_check_interval == nen_cfg.trainer.val_check_interval and cfg.seed == nen_cfg.seed)
            dat(ok, f"{exp}: tien_to (p_cap {cap}, trần ghép 25 s), tang_cuong {tc_bat}, batch 16, 100 000 bước, InitWeights "
                f"400k, EMA, dữ liệu và val như pho_nen")
            mdl = instantiate(cfg.model)
            dm_ = instantiate(cfg.data)
            cb = [instantiate(cfg.callbacks[k]) for k in ("init_weights", "ema")]
            dat(mdl.tien_to_cfg.bat and mdl.decoder.estimator.tien_to_kenh == 80 and dm_.hparams.tien_to.bat
                and isinstance(cb[0], InitWeights) and isinstance(cb[1], EMA), f"{exp}: instantiate model (H1), datamodule, "
                f"InitWeights, EMA")

    # ---- 11. sinh_audio_mau.py --tien-to ----
    print("11. sinh_audio_mau.py --tien-to (2 câu, 2 bước ODE)")
    if not Path(a.tsv).is_file():
        print(f"  (bỏ qua: không thấy {a.tsv})")
    else:
        for kieu, hau in (("cau", "_tt-cau"), ("cua_so", "_tt-cs")):
            out = tmp / f"sinh_{kieu}"
            cmd = [sys.executable, str(GOC_DEMO / "tools_vi/sinh_audio_mau.py"), "--ckpt", str(dst), "--tsv", a.tsv, "--n",
                   "2", "--out", str(out), "--cach-do-dai", "tb", "--seed-theo-cau", "--khu-re", "0.02", "--temperature",
                   "0.3", "--steps", "2", "--khong-khac", "--cpu", "--tien-to", kieu]
            r = subprocess.run(cmd, cwd=str(GOC_DEMO), capture_output=True, text=True, encoding="utf-8", errors="replace",
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8"))
            tag = f"h1_thu_ema_round_s2_t0.3_k1_sc{hau}_kr0.02"
            wavs = sorted((out / tag).glob("*.wav")) if (out / tag).is_dir() else []
            ok = r.returncode == 0 and len(wavs) == 2 and all(sf.info(str(w)).duration > 0.3 for w in wavs)
            if kieu == "cua_so":
                ok &= len(list((out / "_audio_mau").glob("*_tt-cs.wav"))) >= 1
            if not ok:
                print(r.stdout[-1500:], r.stderr[-3000:])
            dat(ok, f"--tien-to {kieu}: 2 file trong {tag}" + (", đoạn cửa sổ ghi trong _audio_mau" if kieu == "cua_so" else ""))

    # ---- 12. Lightning Trainer thật ----
    if a.bo_train:
        print("12. (bỏ qua: --bo-train)")
    else:
        print("12. Lightning Trainer thật (CPU, config pho_nen_h1, bộ dữ liệu nhỏ, 3 + 2 bước)")
        import lightning as L
        from omegaconf import open_dict

        fl_nho = ghi_filelist([r for s in ba_nguoi[:2] for r in theo[s][:6]], tmp, "nho.txt")
        with initialize_config_dir(config_dir=str(GOC_DEMO / "configs"), version_base="1.3"):
            cfg = compose(config_name="train.yaml", overrides=["experiment=pho_nen_h1"])
        with open_dict(cfg):   # đường dẫn có "=" không ghi được trên dòng lệnh Hydra: đặt sau khi compose
            cfg.data.train_filelist_path = fl_nho
            cfg.data.valid_filelist_path = fl_nho
            cfg.data.batch_size = 2
            cfg.data.num_workers = 0
            cfg.data.pin_memory = False
            cfg.data.tang_cuong.thu_muc_nhieu = tc_cfg["thu_muc_nhieu"]
            cfg.data.tang_cuong.thu_muc_vang = tc_cfg["thu_muc_vang"]
            cfg.callbacks.init_weights.ckpt_path = ckpt
            cfg.callbacks.model_checkpoint.dirpath = str(tmp / "ckpt_that")
            cfg.callbacks.model_checkpoint.every_n_train_steps = 3

        def chay(max_steps, tiep=None):
            L.seed_everything(1234, workers=True)
            dm_ = instantiate(cfg.data)
            mdl_ = instantiate(cfg.model)
            cbs = [instantiate(cfg.callbacks[k]) for k in ("init_weights", "ema", "model_checkpoint")]
            tr_ = L.Trainer(accelerator="cpu", devices=1, max_steps=max_steps, limit_val_batches=0, logger=False,
                            enable_progress_bar=False, enable_model_summary=False, callbacks=cbs, num_sanity_val_steps=0)
            tr_.fit(mdl_, datamodule=dm_, ckpt_path=tiep)
            return mdl_, cbs[1], tr_

        m12, ema12, tr12 = chay(3)
        ds_ck = sorted((tmp / "ckpt_that").glob("pho_nen_h1_step=*.ckpt"))
        dat(tr12.global_step == 3 and ds_ck and ema12.so_buoc == 2, f"train 3 bước: {[p.name for p in ds_ck]}, EMA cập "
            f"nhật {ema12.so_buoc} lần (bước đầu là khởi tạo)")
        ck = torch.load(ds_ck[-1], map_location="cpu", weights_only=False)
        dat("EMA" in ck.get("callbacks", {}) and ck["callbacks"]["EMA"]["so_buoc"] == 2
            and m12.tien_to_cfg.bat and ck["hyper_parameters"]["tien_to"]["bat"],
            "checkpoint có trạng thái EMA (callbacks['EMA']) và hyper_parameters có tien_to")
        w_moi = ck["state_dict"][KHOA_H1[0]]
        id_la = 500                       # ID PhoAudiobook không có trong bộ nhỏ: không nhận gradient, phải y hệt mô hình nền
        dat(str(id_la) not in {ln.split("|")[1] for ln in Path(fl_nho).read_text(encoding="utf-8").splitlines() if ln}
            and torch.equal(ck["state_dict"]["spk_emb.weight"][id_la], sd_ckpt["spk_emb.weight"][id_la])
            and float(w_moi[:, -80:].abs().max()) > 0,
            f"InitWeights đã nạp mô hình nền trong Trainer (hàng ID {id_la} không dùng tới y hệt mô hình nền); kênh mel cho sẵn "
            f"đã học")
        m13, ema13, tr13 = chay(5, tiep=str(ds_ck[-1]))
        dat(tr13.global_step == 5 and ema13.so_buoc == 4, f"train tiếp tới bước 5: EMA khôi phục và chạy tiếp ({ema13.so_buoc} "
            f"lần cập nhật)")
        dst12 = tmp / "that_ema.ckpt"
        xuat(ds_ck[-1], dst12)
        m14 = MatchaTTS.load_from_checkpoint(str(dst12), map_location="cpu")
        dat(all(torch.equal(dict(m14.named_parameters())[k], v) for k, v in ck["callbacks"]["EMA"]["bong"].items()),
            "xuất EMA từ checkpoint của Trainer thật: nạp được, trọng số = bản EMA")
    print(f"\n[ĐẠT] mọi mục, {time.time() - t0:.0f} s (thư mục tạm {tmp})")


if __name__ == "__main__":
    main()
