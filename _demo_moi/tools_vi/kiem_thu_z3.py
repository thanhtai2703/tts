#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kiểm thử CPU cho bước Z3 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4, phần "Bước Z3"): sway sampling (Z3-0) và loss căn chỉnh
giọng TLA-SA (Z3-B: model.tla_sa, data.muc_tieu_giong, config pho_nen_z3_k, pho_nen_z3_s). Chạy từ thư mục gốc cây Matcha
của máy nhà (_demo_moi), conda env matcha_demo, vài phút:

  python tools_vi/kiem_thu_z3.py --ckpt E:/Research/Final/runs/matcha_pho_nen_tiep/checkpoints/pho_nen_step=399999.ckpt \
      --du-lieu E:/Research/Final/data/matcha/pho_nen

Các mục (dừng ở mục hỏng đầu tiên):
  1. Cấu hình: khóa mới mặc định tắt; giá trị sai bị từ chối; muc_tieu_giong không dùng chung với tien_to.
  2. Sway: s = 0 y hệt không truyền; s = -1 khác, lưới t' = 1 - cos(pi t / 2) (đầu 0, cuối 1, tăng dần); s ngoài khoảng bị từ chối.
  3. Bộ giải khi train: compute_loss tắt gom = đúng công thức cũ; bật gom cùng loss, thêm 6 nhóm đặc trưng [B, 256] và t [B],
     trạng thái decoder trả về như cũ; decoder bật gom cho đầu ra y hệt tắt gom, đặc trưng đổi theo mask_gom.
  4. Datamodule: cờ tắt = như cũ; bật thì mỗi mẫu nhận đúng vector của chính câu; collate [B, kenh]; thiếu vector bị từ chối;
     tập val không có.
  5. Mô hình: cờ tắt không có tensor mới; bật thì InitWeights nạp 400k, sinh y hệt mô hình nền; get_losses có tla_loss hữu
     hạn khi batch có đích, không có khi không; loss căn chỉnh tạo gradient ở decoder; mô hình tắt cờ từ chối đích.
  6. Vài bước Adam chỉ trên đầu TLA-SA (cùng batch, cùng seed): loss căn chỉnh giảm.
  7. Config: compose experiment=pho_nen_z3_k = pho_nen_h2_dc (khác tên); pho_nen_z3_s = z3_k + tla_sa + muc_tieu_giong.
  8. Lightning Trainer thật (CPU) cho K và S, 3 bước: InitWeights, EMA, checkpoint; xuất EMA của S rồi sinh_audio_mau.py
     (2 câu, 2 bước ODE, cách sinh của web, có sway) chạy được.
  9. Chuỗi ct_z3 (chỉ khi B2 đạt): nạp S (EMA) vào mô hình không bật TLA-SA (bỏ đầu đó); config pho_nen_c_z3 =
     pho_nen_c_moi, ct_abc_z3 = ct_abc_moi, chỉ khác tên và điểm khởi tạo; mô hình C nạp được S.
"""
import argparse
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
import torch.nn.functional as F

GOC_DEMO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC_DEMO))

from matcha.data.text_mel_datamodule import (  # noqa: E402
    CauHinhMucTieuGiong,
    TextMelBatchCollate,
    TextMelDataset,
)
from matcha.models.matcha_tts import CauHinhTLASA, MatchaTTS  # noqa: E402
from tools_vi.init_weights import InitWeights  # noqa: E402
from tools_vi.kiem_thu_h1 import SO_KHUNG, SR, dat, doc_filelist, ghi_filelist, giong_het  # noqa: E402
from tools_vi.synth_checkpoints import synthesise_rounded  # noqa: E402
from tools_vi.xuat_ema import xuat  # noqa: E402

KENH = 256


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="Mô hình nền (pho_nen_step=399999.ckpt)")
    ap.add_argument("--du-lieu", required=True, help="Thư mục có filelists/train_thu.txt và wavs/ của data/pho_nen")
    ap.add_argument("--tsv", default=str(GOC_DEMO.parent / "do_zs_chan_doan/val_zs_nha.tsv"), help="câu đo, cho mục 8")
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    t0 = time.time()
    torch.set_num_threads(max(1, min(8, (os.cpu_count() or 2) - 2)))
    import matcha.utils.monotonic_align as ma
    if ma.maximum_path_c is None:
        from tools_vi.gta_mel import maximum_path as mas_numpy
        ma.maximum_path = mas_numpy
    ckpt = str(Path(a.ckpt).resolve())
    du_lieu = Path(a.du_lieu).resolve()
    tmp = Path(tempfile.mkdtemp(prefix="kiem_thu_z3_"))
    nen = MatchaTTS.load_from_checkpoint(ckpt, map_location="cpu").eval()
    hp = dict(nen.hparams)
    tk = dict(hp["data_statistics"])
    ts = dict(n_spks=hp["n_spks"], cleaners=["ipa_passthrough"], add_blank=True, n_fft=1024, n_mels=80, sample_rate=SR,
              hop_length=256, win_length=1024, f_min=0, f_max=8000, data_parameters=tk, seed=1234, load_durations=False)
    print(f"[NẠP] {ckpt} (CPU), n_spks {hp['n_spks']}; tạm {tmp}")
    tat_ca = doc_filelist(du_lieu / "filelists/train_thu.txt", du_lieu)
    theo = {}
    for r in tat_ca:
        theo.setdefault(r[1], []).append(r)
    ba_nguoi = [s for s, ds in sorted(theo.items()) if len(ds) >= 8][:3]
    dong = [r for s in ba_nguoi for r in theo[s][:8]]
    fl = ghi_filelist(dong, tmp, "mau.txt")
    g = np.random.default_rng(0)                       # vector giả, chuẩn hóa L2, mỗi câu một vector khác nhau
    bang = g.standard_normal((len(dong), KENH)).astype(np.float32)
    bang /= np.linalg.norm(bang, axis=1, keepdims=True)
    (tmp / "mt").mkdir()
    np.save(tmp / "mt" / "xvector.npy", bang.astype(np.float16))
    (tmp / "mt" / "chi_muc.tsv").write_text("wav\thang\n" + "".join(f"{r[0]}\t{i}\n" for i, r in enumerate(dong)),
                                            encoding="utf-8")
    hang_cua = {r[0]: i for i, r in enumerate(dong)}
    MT = {"bat": True, "tep": str(tmp / "mt" / "xvector.npy"), "chi_muc": str(tmp / "mt" / "chi_muc.tsv")}
    TLA = {"bat": True, "he_so": 0.5, "alpha": 0.01, "kenh": KENH}
    print(f"[DỮ LIỆU] {len(dong)} câu của người {ba_nguoi}")

    # ---- 1. cấu hình ----
    print("1. Cấu hình")
    dat(CauHinhTLASA.tu(None).bat is False and CauHinhMucTieuGiong.tu(None) is None
        and CauHinhMucTieuGiong.tu({"bat": False}) is None, "khóa mới mặc định tắt")
    for f, cfg in ((CauHinhTLASA.tu, {"bat": True, "he_so": -1}), (CauHinhTLASA.tu, {"bat": True, "kenh_t": 63}),
                   (CauHinhTLASA.tu, {"bat": True, "la": 1}), (CauHinhMucTieuGiong.tu, {"bat": True, "tep": ""})):
        try:
            f(cfg)
            dat(False, f"{cfg} phải bị từ chối")
        except ValueError:
            pass
    dat(True, "giá trị sai bị từ chối")
    try:
        TextMelDataset(fl, **ts, tien_to={"bat": True}, muc_tieu_giong=MT)
        dat(False, "muc_tieu_giong cùng tien_to phải bị từ chối")
    except ValueError:
        dat(True, "muc_tieu_giong không dùng chung với tien_to")

    # ---- 2. sway ----
    print("2. Sway sampling")
    cfm = nen.decoder
    mu = torch.randn(1, 80, 64)
    mask = torch.ones(1, 1, 64)
    spk = nen.spk_emb(torch.tensor([nen.audio_mau_cfg.id_rong]))
    torch.manual_seed(1)
    o_cu = cfm(mu, mask, 4, 1.0, spk)
    torch.manual_seed(1)
    o_0 = cfm(mu, mask, 4, 1.0, spk, sway=0.0)
    torch.manual_seed(1)
    o_s = cfm(mu, mask, 4, 1.0, spk, sway=-1.0)
    dat(torch.equal(o_cu, o_0) and not torch.equal(o_cu, o_s) and bool(torch.isfinite(o_s).all()),
        "s = 0 y hệt không truyền; s = -1 khác, hữu hạn")
    t = torch.linspace(0, 1, 11)
    ts_ = t + (-1.0) * (torch.cos(math.pi / 2 * t) - 1 + t)
    dat(float(ts_[0]) == 0.0 and abs(float(ts_[-1]) - 1.0) < 1e-6 and bool((ts_[1:] > ts_[:-1]).all())
        and torch.allclose(ts_, 1 - torch.cos(math.pi / 2 * t), atol=1e-6),
        f"lưới s = -1: 1 - cos(pi t / 2), bước đầu {float(ts_[1]):.4f}, bước cuối {float(ts_[-1] - ts_[-2]):.4f}")
    try:
        cfm(mu, mask, 4, 1.0, spk, sway=-1.5)
        dat(False, "sway -1,5 phải bị từ chối")
    except ValueError:
        dat(True, "sway ngoài [-1; 0,876] bị từ chối")

    # ---- 3. bộ giải khi train ----
    print("3. compute_loss và decoder gom đặc trưng")
    x1 = torch.randn(2, 80, 96)
    m2 = torch.ones(2, 1, 96)
    m2[1, :, 80:] = 0
    lm = m2.clone()
    lm[:, :, 10:30] = 0                                # vùng audio mẫu: bỏ khỏi loss
    mu2 = torch.randn(2, 80, 96)
    sp2 = nen.spk_emb(torch.tensor([150, nen.audio_mau_cfg.id_rong]))
    with torch.no_grad():
        torch.manual_seed(3)
        l_moi, y_moi = cfm.compute_loss(x1, m2, mu2, spks=sp2, loss_mask=lm)
        torch.manual_seed(3)
        tt = torch.rand([2, 1, 1], dtype=mu2.dtype)
        z = torch.randn_like(x1)
        y_cu = (1 - (1 - cfm.sigma_min) * tt) * z + tt * x1
        u = x1 - (1 - cfm.sigma_min) * z
        l_cu = F.mse_loss(cfm.estimator(y_cu, m2, mu2, tt.squeeze(), sp2, None, giong=None) * lm, u * lm,
                          reduction="sum") / (torch.sum(lm) * u.shape[1])
        torch.manual_seed(3)
        ra = cfm.compute_loss(x1, m2, mu2, spks=sp2, loss_mask=lm, gom=True)
    dat(torch.equal(l_moi, l_cu) and torch.equal(y_moi, y_cu), "tắt gom: đúng công thức cũ (cùng loss, cùng y)")
    dat(len(ra) == 4 and torch.equal(ra[0], l_moi) and len(ra[2]) == 6
        and all(tuple(d.shape) == (2, 256) for d in ra[2]) and tuple(ra[3].shape) == (2,)
        and torch.allclose(ra[3], tt.reshape(2)) and cfm.estimator.gom_giong is False and cfm.estimator.dac_trung_giong == [],
        f"bật gom: cùng loss, 6 nhóm [2, 256] (kenh_gom {cfm.estimator.kenh_gom}), t [2]; decoder trả về trạng thái cũ")
    est = cfm.estimator
    with torch.no_grad():
        tt5 = torch.tensor([0.3, 0.7])
        o_tat = est(y_cu, m2, mu2, tt5, sp2)
        est.gom_giong = True
        try:
            o_bat = est(y_cu, m2, mu2, tt5, sp2, mask_gom=lm)
            d_lm = [d.clone() for d in est.dac_trung_giong]
            est(y_cu, m2, mu2, tt5, sp2)
            d_m = [d.clone() for d in est.dac_trung_giong]
        finally:
            est.gom_giong, est.dac_trung_giong = False, []
    dat(torch.equal(o_tat, o_bat) and not all(torch.allclose(p, q) for p, q in zip(d_lm, d_m)),
        "decoder bật gom: đầu ra y hệt tắt gom; đặc trưng đổi theo mask_gom")

    # ---- 4. datamodule ----
    print("4. Datamodule")
    random.seed(3)
    ds_cu = TextMelDataset(fl, **ts)
    random.seed(3)
    ds_tat = TextMelDataset(fl, **ts, muc_tieu_giong=None)
    dat(all(giong_het(ds_cu[i], ds_tat[i]) for i in range(6)), "cờ tắt: 6 mẫu y hệt, không khóa mới")
    ds_mt = TextMelDataset(fl, **ts, muc_tieu_giong=MT)
    ok = all(np.allclose(bang[hang_cua[ds_mt.filepaths_and_text[i][0]]].astype(np.float16).astype(np.float32),
                         ds_mt[i]["muc_tieu_giong"].numpy()) for i in range(len(ds_mt)))
    dat(ok, f"mỗi mẫu nhận đúng vector của chính câu ({len(ds_mt)} mẫu)")
    b_mt = TextMelBatchCollate(ts["n_spks"])([ds_mt[i] for i in range(4)])
    dat(tuple(b_mt["muc_tieu_giong"].shape) == (4, KENH), f"collate: muc_tieu_giong {tuple(b_mt['muc_tieu_giong'].shape)}")
    (tmp / "mt_thieu").mkdir()
    np.save(tmp / "mt_thieu" / "v.npy", bang[:3].astype(np.float16))
    (tmp / "mt_thieu" / "c.tsv").write_text("wav\thang\n" + "".join(f"{r[0]}\t{i}\n" for i, r in enumerate(dong[:3])),
                                            encoding="utf-8")
    try:
        TextMelDataset(fl, **ts, muc_tieu_giong={"bat": True, "tep": str(tmp / "mt_thieu" / "v.npy"),
                                                 "chi_muc": str(tmp / "mt_thieu" / "c.tsv")})
        dat(False, "thiếu vector phải bị từ chối")
    except ValueError:
        dat(True, "câu không có vector bị từ chối")

    # ---- 5. mô hình ----
    print("5. Mô hình có loss căn chỉnh giọng")
    dat(not any(k.startswith("tla.") for k in nen.state_dict()), "cờ tắt: không có tensor mới")

    def tao(bat=True):
        torch.manual_seed(0)
        m_ = MatchaTTS(**{**hp, "tla_sa": {**TLA, "bat": bat}})
        InitWeights(ckpt).on_fit_start(types.SimpleNamespace(ckpt_path=None), m_)
        return m_

    m5 = tao().eval()
    r0 = dong[0]
    x = ds_cu.get_text(r0[2])[0].long()[None]
    xl = torch.tensor([x.shape[1]])
    am = ds_cu.get_mel(r0[0])[:, :SO_KHUNG][None]
    o5 = synthesise_rounded(m5, x, xl, 2, 1.0, None, 1.0, audio_mau=am, cfg_w=2.0, cfg_kieu="mu_tb", cach_do_dai="tb",
                            seed=7)
    o_nen = synthesise_rounded(nen, x, xl, 2, 1.0, None, 1.0, audio_mau=am, cfg_w=2.0, cfg_kieu="mu_tb", cach_do_dai="tb",
                               seed=7)
    dat(torch.equal(o5["mel"], o_nen["mel"]), "InitWeights nạp 400k; sinh y hệt mô hình nền (đầu TLA-SA không vào đường sinh)")
    m5.train()
    torch.manual_seed(5)
    l5 = m5.get_losses(b_mt)
    dat(set(l5) == {"dur_loss", "prior_loss", "diff_loss", "tla_loss"} and all(bool(torch.isfinite(v)) for v in l5.values())
        and 0 < float(l5["tla_loss"]) < 2 * TLA["he_so"] + 1, f"get_losses có tla_loss {float(l5['tla_loss']):.4f}, hữu hạn")
    m5.zero_grad()
    l5["tla_loss"].backward()
    g_dec = m5.decoder.estimator.mid_blocks[0][1][0].attn1.to_q.weight.grad
    g_tla = m5.tla.thich_lop[0][0].weight.grad
    dat(g_dec is not None and float(g_dec.abs().max()) > 0 and g_tla is not None and float(g_tla.abs().max()) > 0,
        "loss căn chỉnh tạo gradient ở decoder (attention khối giữa) và ở đầu TLA-SA")
    w = m5.tla_trong_so_lan_cuoi
    dat(w is not None and tuple(w.shape) == (6,) and abs(float(w.sum()) - 1) < 1e-5, f"trọng số 6 nhóm {w.numpy().round(3)}")
    m5.zero_grad()
    b_khong = {k: v for k, v in b_mt.items() if k != "muc_tieu_giong"}
    torch.manual_seed(5)
    l_khong = m5.get_losses(b_khong)
    dat(set(l_khong) == {"dur_loss", "prior_loss", "diff_loss"}, "batch không có đích (tập val): không có tla_loss")
    nen.train()
    try:
        nen.get_losses(b_mt)
        dat(False, "mô hình tắt cờ phải từ chối muc_tieu_giong")
    except ValueError:
        dat(True, "mô hình tắt cờ từ chối muc_tieu_giong")
    nen.eval()

    # ---- 6. vài bước Adam trên đầu TLA-SA ----
    print("6. Vài bước Adam chỉ trên đầu TLA-SA (cùng batch, cùng seed)")
    opt = torch.optim.Adam(m5.tla.parameters(), lr=1e-3)
    ds_l = []
    for _ in range(15):
        opt.zero_grad()
        torch.manual_seed(11)
        lt = m5.get_losses(b_mt)["tla_loss"]
        lt.backward()
        opt.step()
        ds_l.append(float(lt))
    dat(ds_l[-1] < ds_l[0] - 0.05, f"tla_loss {ds_l[0]:.4f} -> {ds_l[-1]:.4f}")

    # ---- 7. config ----
    print("7. Config Hydra")
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    with initialize_config_dir(config_dir=str(GOC_DEMO / "configs"), version_base="1.3"):
        c_dc = compose(config_name="train.yaml", overrides=["experiment=pho_nen_h2_dc"])
        c_k = compose(config_name="train.yaml", overrides=["experiment=pho_nen_z3_k"])
        c_s = compose(config_name="train.yaml", overrides=["experiment=pho_nen_z3_s"])

    def bo_ten(c):
        from omegaconf import OmegaConf
        d = OmegaConf.to_container(c, resolve=False)
        for k in ("run_name", "tags"):
            d.pop(k, None)
        d["callbacks"]["model_checkpoint"].pop("filename", None)
        d.get("hydra", {}).pop("run", None)
        return d

    dat(bo_ten(c_k) == bo_ten(c_dc) and c_k.run_name == "pho_nen_z3_k"
        and c_k.callbacks.model_checkpoint.filename == "pho_nen_z3_k_{step:06d}" and not bool(c_k.model.tla_sa.bat),
        "pho_nen_z3_k = pho_nen_h2_dc (K của bước 3) chỉ khác tên")
    ok = (bool(c_s.model.tla_sa.bat) and float(c_s.model.tla_sa.he_so) == 0.5 and int(c_s.model.tla_sa.kenh) == KENH
          and bool(c_s.data.muc_tieu_giong.bat) and c_s.data.train_filelist_path == c_k.data.train_filelist_path
          and c_s.data.batch_size == c_k.data.batch_size == 32 and c_s.seed == c_k.seed
          and dict(c_s.model.optimizer) == dict(c_k.model.optimizer)
          and c_s.callbacks.init_weights.ckpt_path == c_k.callbacks.init_weights.ckpt_path
          and float(c_s.callbacks.ema.decay) == 0.9999 and c_s.trainer.max_steps == 50000
          and c_s.callbacks.model_checkpoint.filename == "pho_nen_z3_s_{step:06d}")
    dat(ok, "pho_nen_z3_s = z3_k + tla_sa + data.muc_tieu_giong (cùng dữ liệu, batch, optimizer, seed, EMA, 50k)")
    for ten, c_ in (("pho_nen_z3_k", c_k), ("pho_nen_z3_s", c_s)):
        mdl = instantiate(c_.model)
        dat(isinstance(mdl, MatchaTTS) and (mdl.tla is not None) == (ten == "pho_nen_z3_s"), f"{ten}: instantiate model")

    # ---- 8. Lightning Trainer thật ----
    print("8. Lightning Trainer thật (CPU, bộ dữ liệu nhỏ, 3 bước) rồi sinh bằng bản EMA của S")
    import lightning as L
    from omegaconf import open_dict

    fl_nho = ghi_filelist([r for s in ba_nguoi[:2] for r in theo[s][:6]], tmp, "nho.txt")
    nen_sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    ck_s = None
    for ten, c_ in (("pho_nen_z3_k", c_k), ("pho_nen_z3_s", c_s)):
        with open_dict(c_):
            c_.data.train_filelist_path = fl_nho
            c_.data.valid_filelist_path = fl_nho
            c_.data.batch_size = 2
            c_.data.num_workers = 0
            c_.data.pin_memory = False
            if ten == "pho_nen_z3_s":
                c_.data.muc_tieu_giong.tep = MT["tep"]
                c_.data.muc_tieu_giong.chi_muc = MT["chi_muc"]
            c_.callbacks.init_weights.ckpt_path = ckpt
            c_.callbacks.model_checkpoint.dirpath = str(tmp / f"ck_{ten}")
            c_.callbacks.model_checkpoint.every_n_train_steps = 3
        L.seed_everything(1234, workers=True)
        dm8 = instantiate(c_.data)
        mdl8 = instantiate(c_.model)
        cbs = [instantiate(c_.callbacks[k]) for k in ("init_weights", "ema", "model_checkpoint")]
        tr = L.Trainer(accelerator="cpu", devices=1, max_steps=3, limit_val_batches=0, logger=False,
                       enable_progress_bar=False, enable_model_summary=False, callbacks=cbs, num_sanity_val_steps=0)
        tr.fit(mdl8, datamodule=dm8)
        ds_ck = sorted((tmp / f"ck_{ten}").glob(f"{ten}_step=*.ckpt"))
        ck = torch.load(ds_ck[-1], map_location="cpu", weights_only=False) if ds_ck else {}
        hpk = ck.get("hyper_parameters", {})
        ok = tr.global_step == 3 and ds_ck and "EMA" in ck.get("callbacks", {}) and torch.equal(
            ck["state_dict"]["spk_emb.weight"][500], nen_sd["spk_emb.weight"][500])
        ok &= (bool(hpk["tla_sa"]["bat"]) and any(k.startswith("tla.") for k in ck["state_dict"])
               and dm8.trainset.muc_tieu_giong is not None and dm8.validset.muc_tieu_giong is None) \
            if ten == "pho_nen_z3_s" else not bool(hpk.get("tla_sa", {}).get("bat", False))
        dat(ok, f"{ten}: train 3 bước, {[p.name for p in ds_ck]}; InitWeights 400k, EMA, cấu hình trong checkpoint")
        if ten == "pho_nen_z3_s":
            ck_s = ds_ck[-1]
    ema_ck = tmp / f"{ck_s.stem}_ema.ckpt"
    xuat(ck_s, ema_ck)
    if not Path(a.tsv).is_file():
        print(f"  (bỏ qua phần sinh: không thấy {a.tsv})")
    else:
        out = tmp / "sinh_s"
        cmd = [sys.executable, str(GOC_DEMO / "tools_vi/sinh_audio_mau.py"), "--ckpt", str(ema_ck), "--tsv", a.tsv, "--n", "2",
               "--out", str(out), "--cach-do-dai", "tb", "--seed-theo-cau", "--khu-re", "0.02", "--temperature", "1",
               "--cfg-w", "2", "--cfg-kieu", "mu_tb", "--sway", "-1", "--steps", "2", "--khong-khac", "--cpu"]
        r = subprocess.run(cmd, cwd=str(GOC_DEMO), capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8"))
        thu_muc = [d for d in out.iterdir() if d.is_dir() and "_sw-1" in d.name] if out.is_dir() else []
        wavs = sorted(thu_muc[0].glob("*.wav")) if thu_muc else []
        ok = r.returncode == 0 and len(wavs) == 2 and all(sf.info(str(w)).duration > 0.3 for w in wavs)
        if not ok:
            print(r.stdout[-1500:], r.stderr[-3000:])
        dat(ok, f"sinh bằng bản EMA của S: 2 file trong {thu_muc[0].name if thu_muc else '(không có thư mục)'}")

    # ---- 9. chuỗi ct_z3 (chỉ khi B2 đạt) ----
    print("9. Chuỗi ct_z3: nạp S (EMA) vào mô hình không bật TLA-SA; config pho_nen_c_z3, ct_abc_z3")
    m9 = MatchaTTS(**hp)
    InitWeights(str(ema_ck)).on_fit_start(types.SimpleNamespace(ckpt_path=None), m9)
    sd_s = torch.load(ema_ck, map_location="cpu", weights_only=False)["state_dict"]
    k9 = "decoder.estimator.mid_blocks.0.1.0.attn1.to_q.weight"
    dat(not any(k.startswith("tla.") for k in m9.state_dict()) and torch.equal(m9.state_dict()[k9], sd_s[k9]),
        "mô hình không bật TLA-SA nạp được S: bỏ đầu TLA-SA, phần còn lại đúng trọng số EMA của S")
    with initialize_config_dir(config_dir=str(GOC_DEMO / "configs"), version_base="1.3"):
        c_c = compose(config_name="train.yaml", overrides=["experiment=pho_nen_c_z3"])
        c_cm = compose(config_name="train.yaml", overrides=["experiment=pho_nen_c_moi"])
        c_ct = compose(config_name="train.yaml", overrides=["experiment=ct_abc_z3"])
        c_ctm = compose(config_name="train.yaml", overrides=["experiment=ct_abc_moi"])

    def bo_ten2(c):
        from omegaconf import OmegaConf
        d = OmegaConf.to_container(c, resolve=False)
        for k in ("run_name", "tags"):
            d.pop(k, None)
        d["callbacks"]["model_checkpoint"].pop("filename", None)
        d["callbacks"]["init_weights"].pop("ckpt_path", None)
        d.get("hydra", {}).pop("run", None)
        return d

    dat(bo_ten2(c_c) == bo_ten2(c_cm) and bo_ten2(c_ct) == bo_ten2(c_ctm)
        and str(c_c.callbacks.init_weights.ckpt_path).endswith("pho_nen_z3_s_step=049999_ema.ckpt")
        and str(c_ct.callbacks.init_weights.ckpt_path).endswith("pho_nen_c_z3_step=049999.ckpt"),
        "pho_nen_c_z3 = pho_nen_c_moi, ct_abc_z3 = ct_abc_moi, chỉ khác tên và điểm khởi tạo (S 50k EMA, rồi C của nó)")
    m9c = instantiate(c_c.model)
    InitWeights(str(ema_ck)).on_fit_start(types.SimpleNamespace(ckpt_path=None), m9c)
    dat(m9c.tla is None and bool(m9c.do_dai_cfg.flow), "mô hình C (bộ độ dài flow) nạp được S: thiếu đủ bộ flow, bỏ đầu TLA-SA")
    print(f"\n[ĐẠT] mọi mục, {time.time() - t0:.0f} s (thư mục tạm {tmp})")


if __name__ == "__main__":
    main()
