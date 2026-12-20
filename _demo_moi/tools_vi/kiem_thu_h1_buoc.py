#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kiểm thử CPU cho "H1 buộc" (G1 lần 2, docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4): cờ model.tien_to.bo_giong_khi_co (mẫu có mel
cho sẵn thì encoder không nhận audio mẫu, dùng ID rỗng), đặt lại vùng mel cho sẵn của x_t khi sinh (thay_dau), config
pho_nen_h1_buoc. Chạy SAU tools_vi/kiem_thu_h1.py (mã H1 chung), từ thư mục gốc cây Matcha của máy nhà (_demo_moi), conda env
matcha_demo, vài phút:

  python tools_vi/kiem_thu_h1_buoc.py --ckpt E:/Research/Final/runs/matcha_pho_nen_tiep/checkpoints/pho_nen_step=399999.ckpt \
      --du-lieu E:/Research/Final/data/matcha/pho_nen

Các mục (dừng ở mục hỏng đầu tiên):
  1. CauHinhTienTo: khóa mới mặc định tắt; checkpoint cũ (không có khóa) đọc ra tắt; bật mà không bật H1 bị từ chối.
  2. Forward, cùng seed, cờ tắt và bật: mẫu không có mel cho sẵn có mọi quyết định bỏ, đoạn audio mẫu, loss mask y hệt nhau
     (thứ tự rút số không đổi); mẫu có mel cho sẵn: encoder nhận ID rỗng và audio mẫu bị che hoàn toàn, decoder nhận ID rỗng,
     cond đúng, loss không tính vùng cho sẵn; bỏ mu giữ nguyên quyết định ngẫu nhiên.
  3. Vài bước Adam với datamodule tien_to (không tăng cường), cờ bật: loss hữu hạn, kênh mel cho sẵn học.
  4. thay_dau trong CFM: trước mỗi lần gọi estimator, K khung đầu của x đúng bằng (1 - (1 - sigma_min) t) z + t mel; phần sau
     ở bước đầu là nhiễu ban đầu; thay_dau None y hệt không truyền; sai kích thước bị từ chối.
  5. synthesise_rounded: mô hình buộc + tien_to -> encoder không nhận audio mẫu, ID rỗng; không tien_to -> encoder nhận audio
     mẫu như cũ; mô hình G1 (cờ tắt) + tien_to -> encoder vẫn nhận audio mẫu; thay_dau chạy được, khác bản không thay;
     thay_dau không có tien_to bị từ chối.
  6. Config: compose experiment=pho_nen_h1_buoc = pho_nen_h1 + bo_giong_khi_co + tắt tăng cường; instantiate được; script chạy
     thử GPU nhận --experiment.
  7. sinh_audio_mau.py --tien-to cau --thay-dau với checkpoint buộc (2 câu, 2 bước ODE): đúng tên thư mục -td.
  8. Lightning Trainer thật (CPU) với config pho_nen_h1_buoc trên bộ dữ liệu nhỏ: InitWeights, EMA, checkpoint ghi
     hyper_parameters có bo_giong_khi_co.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import soundfile as sf
import torch

GOC_DEMO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC_DEMO))

from matcha.data.text_mel_datamodule import TextMelBatchCollate, TextMelDataModule, TextMelDataset  # noqa: E402
from matcha.models.matcha_tts import CauHinhTienTo, MatchaTTS  # noqa: E402
from tools_vi.init_weights import KHOA_H1, InitWeights  # noqa: E402
from tools_vi.kiem_thu_h1 import SO_KHUNG, SR, TIEN_TO, dat, doc_filelist, ghi_filelist  # noqa: E402
from tools_vi.synth_checkpoints import ghep_tien_to, synthesise_rounded  # noqa: E402
from tools_vi.xuat_ema import xuat  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="Mô hình nền (pho_nen_step=399999.ckpt)")
    ap.add_argument("--du-lieu", required=True, help="Thư mục có filelists/train_thu.txt và wavs/ của data/pho_nen")
    ap.add_argument("--tsv", default=str(GOC_DEMO.parent / "do_zs_tang1/val_zs_nha.tsv"),
                    help="val_zs có đường dẫn tuyệt đối, cho mục 7")
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    t0 = time.time()
    luong = max(1, min(8, (os.cpu_count() or 2) - 2))
    torch.set_num_threads(luong)
    import matcha.utils.monotonic_align as ma
    if ma.maximum_path_c is None:
        from tools_vi.gta_mel import maximum_path as mas_numpy
        ma.maximum_path = mas_numpy
    ckpt = str(Path(a.ckpt).resolve())
    du_lieu = Path(a.du_lieu).resolve()
    tmp = Path(tempfile.mkdtemp(prefix="kiem_thu_h1_buoc_"))
    nen = MatchaTTS.load_from_checkpoint(ckpt, map_location="cpu").eval()
    hp = dict(nen.hparams)
    tk = dict(hp["data_statistics"])
    ts = dict(n_spks=hp["n_spks"], cleaners=["ipa_passthrough"], add_blank=True, n_fft=1024, n_mels=80, sample_rate=SR,
              hop_length=256, win_length=1024, f_min=0, f_max=8000, data_parameters=tk, seed=1234, load_durations=False)
    id_rong = nen.audio_mau_cfg.id_rong
    print(f"[NẠP] {ckpt} (CPU), n_spks {hp['n_spks']}, ID rỗng {id_rong}, {luong} luồng; tạm {tmp}")
    tat_ca = doc_filelist(du_lieu / "filelists/train_thu.txt", du_lieu)
    theo = {}
    for r in tat_ca:
        theo.setdefault(r[1], []).append(r)
    ba_nguoi = [s for s, ds in sorted(theo.items()) if len(ds) >= 8][:3]
    dong = [r for s in ba_nguoi for r in theo[s][:8]]
    fl = ghi_filelist(dong, tmp, "mau.txt")
    print(f"[DỮ LIỆU] {len(dong)} câu của người {ba_nguoi}")
    sd_nen = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]

    def tao(bo: bool):
        torch.manual_seed(0)
        m_ = MatchaTTS(**{**hp, "tien_to": {"bat": True, "bo_giong_khi_co": bo}})
        InitWeights(ckpt).on_fit_start(types.SimpleNamespace(ckpt_path=None), m_)
        return m_

    # ---- 1. cấu hình ----
    print("1. CauHinhTienTo")
    dat(CauHinhTienTo.tu({"bat": True}).bo_giong_khi_co is False and CauHinhTienTo.tu(None).bo_giong_khi_co is False,
        "khóa mới mặc định tắt; checkpoint cũ (không có khóa) đọc ra tắt")
    dat(CauHinhTienTo.tu({"bat": True, "bo_giong_khi_co": True}).bo_giong_khi_co, "bật được khi có H1")
    try:
        CauHinhTienTo.tu({"bat": False, "bo_giong_khi_co": True})
        dat(False, "bật mà không có H1 phải bị từ chối")
    except ValueError:
        dat(True, "bo_giong_khi_co không có H1 bị từ chối")

    # ---- 2. forward cờ tắt / bật cùng seed ----
    print("2. Forward cùng seed, cờ tắt và bật")
    ds_sach = TextMelDataset(fl, **ts)
    r_a, r_b = [r for r in dong if r[1] == ba_nguoi[0]][:2]
    r_c, r_d, r_e = dong[8], dong[9], dong[16]
    mel_a, mel_b = ds_sach.get_mel(r_a[0]), ds_sach.get_mel(r_b[0])
    items = [
        {"x": ds_sach.get_text(r_a[2] + " " + r_b[2])[0], "y": torch.cat([mel_a, mel_b], -1), "spk": int(r_a[1]),
         "filepath": r_b[0], "x_text": "", "durations": None, "tt_khung": mel_a.shape[-1], "y_tt": None},
        {**ds_sach.get_datapoint(r_c), "tt_khung": 300, "y_tt": None},
        {**ds_sach.get_datapoint(r_d), "tt_khung": 0, "y_tt": None},
        {**ds_sach.get_datapoint(r_e), "tt_khung": 0, "y_tt": None},
    ]
    b2 = TextMelBatchCollate(ts["n_spks"])(items)
    co_tt = (b2["tt_khung"] > 0).tolist()
    ket = {}
    for bo in (False, True):
        m_ = tao(bo).train()
        bat = {}
        h_e = m_.encoder.register_forward_pre_hook(
            lambda mod, ar, kw: bat.update(spks=ar[2].detach().clone(), am_mask=ar[4].detach().clone()), with_kwargs=True)
        h_d = m_.decoder.estimator.register_forward_pre_hook(
            lambda mod, ar, kw: bat.update(spks_dec=ar[4].detach().clone(), cond=ar[5].detach().clone()), with_kwargs=True)
        try:
            torch.manual_seed(5)
            loss = m_.get_losses(b2)
        finally:
            h_e.remove()
            h_d.remove()
        ket[bo] = (loss, {k: v.detach().clone() for k, v in m_.audio_mau_lan_cuoi.items()}, bat,
                   m_.spk_emb(torch.tensor([id_rong]))[0].detach())
    (l_tat, lc_tat, _, _), (l_bat, lc_bat, bat_b, e_rong) = ket[False], ket[True]
    ok = True
    for i, co in enumerate(co_tt):
        if not co:
            ok &= all(bool(lc_tat[k][i] == lc_bat[k][i]) for k in ("bo_id", "bo_audio_mau", "bo_mu", "dung_audio_mau",
                                                                 "bat_dau"))
            ok &= torch.equal(lc_tat["loss_mask"][i], lc_bat["loss_mask"][i])
    dat(ok, f"mẫu không có mel cho sẵn: quyết định bỏ, đoạn audio mẫu, loss mask y hệt khi tắt cờ (mẫu {co_tt})")
    dat(torch.equal(lc_tat["bat_dau"], lc_bat["bat_dau"]) and torch.equal(lc_tat["bo_mu"], lc_bat["bo_mu"]),
        "thứ tự rút số không đổi: đoạn audio mẫu và quyết định bỏ mu y hệt ở mọi mẫu")
    ok = all(bool(lc_bat["bo_id"][i]) and bool(lc_bat["bo_audio_mau"][i]) and not bool(lc_bat["dung_audio_mau"][i])
             for i, co in enumerate(co_tt) if co)
    dat(ok, "mẫu có mel cho sẵn: bỏ ID và audio mẫu ở encoder (dung_audio_mau = False)")
    ok = all(torch.equal(bat_b["spks"][i], e_rong) and float(bat_b["am_mask"][i].abs().sum()) == 0
             and torch.equal(bat_b["spks_dec"][i], e_rong) for i, co in enumerate(co_tt) if co)
    dat(ok, "encoder nhận ID rỗng và mặt nạ audio mẫu toàn 0; decoder nhận ID rỗng")
    ok = True
    for i, co in enumerate(co_tt):
        k = int(b2["tt_khung"][i])
        lm = lc_bat["loss_mask"][i, 0]
        ok &= torch.equal(bat_b["cond"][i][:, :k], b2["y"][i, :, :k]) and float(bat_b["cond"][i][:, k:].abs().sum()) == 0
        if co:
            ok &= float(lm[:k].sum()) == 0 and int(lm[k:int(b2["y_lengths"][i])].sum()) == int(b2["y_lengths"][i]) - k
    dat(ok, "cond = mel thật ở vùng cho sẵn (không tăng cường), 0 ở phần sau; loss bỏ đúng vùng cho sẵn")
    dat(all(bool(torch.isfinite(v)) for v in l_bat.values()),
        f"loss hữu hạn (cờ bật { {k: round(float(v), 4) for k, v in l_bat.items()} }, tắt "
        f"{ {k: round(float(v), 4) for k, v in l_tat.items()} })")

    # ---- 3. vài bước Adam ----
    print("3. Vài bước train (batch 4, 2 bước), datamodule tien_to không tăng cường, cờ bật")
    m3 = tao(True).train()
    dm = TextMelDataModule(name="thu", train_filelist_path=fl, valid_filelist_path=fl, batch_size=4, num_workers=0,
                           pin_memory=False, cleaners=["ipa_passthrough"], add_blank=True, n_spks=ts["n_spks"], n_fft=1024,
                           n_feats=80, sample_rate=SR, hop_length=256, win_length=1024, f_min=0, f_max=8000,
                           data_statistics=tk, seed=1234, load_durations=False, tien_to=TIEN_TO, tang_cuong=None)
    dm.setup()
    dat(dm.trainset.tang_cuong is None, "datamodule không tăng cường")
    opt = torch.optim.Adam([p for p in m3.parameters() if p.requires_grad], lr=1e-4)
    for buoc, b in enumerate(dm.train_dataloader()):
        opt.zero_grad()
        out = m3.get_losses(b)
        tong = sum(out.values())
        tong.backward()
        opt.step()
        lc = m3.audio_mau_lan_cuoi
        co = b["tt_khung"] > 0
        dat(bool(torch.isfinite(tong)) and bool((~lc["dung_audio_mau"][co]).all()),
            f"bước {buoc + 1}: loss {float(tong):.4f}, tt_khung {b['tt_khung'].tolist()}, mẫu có mel cho sẵn không có audio "
            f"mẫu ở encoder")
        if buoc == 1:
            break
    w = dict(m3.named_parameters())[KHOA_H1[0]]
    dat(float(w[:, -80:].abs().max()) > 0, "kênh mel cho sẵn đã học")
    m3.eval()

    # ---- 4. thay_dau trong CFM ----
    print("4. thay_dau trong CFM")
    cfm = m3.decoder
    g = torch.Generator().manual_seed(3)
    T, K = 120, 50
    mu = torch.randn(1, 80, T, generator=g)
    mask = torch.ones(1, 1, T)
    sp = m3.spk_emb(torch.tensor([id_rong])).detach()
    mel_dau = torch.randn(1, 80, K, generator=g)
    cond = torch.zeros(1, 80, T)
    cond[:, :, :K] = mel_dau
    xs = []
    h = cfm.estimator.register_forward_pre_hook(lambda mod, ar, kw: xs.append((ar[0].clone(), float(ar[3]))),
                                                with_kwargs=True)
    try:
        torch.manual_seed(9)
        o_td = cfm(mu, mask, 4, temperature=0.3, spks=sp, cond=cond, thay_dau=mel_dau)
    finally:
        h.remove()
    torch.manual_seed(9)
    z0 = torch.randn_like(mu) * 0.3
    sm = cfm.sigma_min
    ok = len(xs) == 4 and torch.equal(xs[0][0][:, :, K:], z0[:, :, K:])
    for x_, t_ in xs:
        ok &= torch.allclose(x_[:, :, :K], (1 - (1 - sm) * t_) * z0[:, :, :K] + t_ * mel_dau, atol=1e-6)
    dat(ok, f"4 lần gọi estimator (t = {[round(t_, 2) for _, t_ in xs]}): K khung đầu đúng công thức; phần sau ở bước đầu là "
        f"nhiễu ban đầu")
    torch.manual_seed(9)
    o_0 = cfm(mu, mask, 4, temperature=0.3, spks=sp, cond=cond)
    torch.manual_seed(9)
    o_1 = cfm(mu, mask, 4, temperature=0.3, spks=sp, cond=cond, thay_dau=None)
    dat(torch.equal(o_0, o_1) and not torch.equal(o_0[:, :, K:], o_td[:, :, K:]),
        "thay_dau None y hệt không truyền; có thay_dau thì phần cần sinh khác")
    try:
        cfm(mu, mask, 2, temperature=0.3, spks=sp, cond=cond, thay_dau=torch.zeros(1, 80, T + 1))
        dat(False, "thay_dau dài hơn x phải bị từ chối")
    except ValueError:
        dat(True, "thay_dau sai kích thước bị từ chối")

    # ---- 5. synthesise_rounded ----
    print("5. synthesise_rounded với mô hình buộc và mô hình G1")
    ipa_am, ipa = r_a[2], r_b[2]
    x5, n_am = ghep_tien_to(ipa_am, ipa)
    xl5 = torch.tensor([x5.shape[1]])
    x_don = TextMelDataset(fl, **ts).get_text(ipa)[0].long()[None]
    xl_don = torch.tensor([x_don.shape[1]])
    am = mel_a[:, :SO_KHUNG][None]
    mel_am = mel_a[None]

    def sinh(m_, x_, xl_, **kw):
        bat_ = {}
        h_ = m_.encoder.register_forward_pre_hook(lambda mod, ar, kw_: bat_.update(spks=ar[2].detach().clone(), am=ar[3]),
                                                  with_kwargs=True)
        try:
            o_ = synthesise_rounded(m_, x_, xl_, 2, 0.3, None, 1.0, audio_mau=am, cach_do_dai="tb", seed=17, **kw)
        finally:
            h_.remove()
        return o_, bat_

    e_rong3 = m3.spk_emb(torch.tensor([id_rong])).detach()
    o5, b5 = sinh(m3, x5, xl5, tien_to=(mel_am, n_am))
    dat(b5["am"] is None and torch.equal(b5["spks"][0], e_rong3[0]) and bool(torch.isfinite(o5["mel"]).all())
        and o5["tien_to_khung"] == mel_am.shape[-1],
        "mô hình buộc + mel cho sẵn: encoder không nhận audio mẫu, ID rỗng; đầu ra bỏ đúng phần audio mẫu")
    o5b, b5b = sinh(m3, x_don, xl_don)
    dat(b5b["am"] is not None and bool(torch.isfinite(o5b["mel"]).all()),
        "mô hình buộc, không mel cho sẵn: encoder nhận audio mẫu như cũ")
    o5t, _ = sinh(m3, x5, xl5, tien_to=(mel_am, n_am), thay_dau=True)
    dat(o5t["mel"].shape == o5["mel"].shape and bool(torch.isfinite(o5t["mel"]).all())
        and not torch.equal(o5t["mel"], o5["mel"]), "thay_dau chạy được, khác bản để vùng đầu tự trôi")
    g1 = tao(False).eval()
    _, b5g = sinh(g1, x5, xl5, tien_to=(mel_am, n_am))
    dat(b5g["am"] is not None, "mô hình G1 (cờ tắt) + mel cho sẵn: encoder vẫn nhận audio mẫu như lúc đo G1")
    try:
        synthesise_rounded(m3, x_don, xl_don, 2, 0.3, None, 1.0, audio_mau=am, thay_dau=True)
        dat(False, "thay_dau không có tien_to phải bị từ chối")
    except ValueError:
        dat(True, "thay_dau không có mel cho sẵn bị từ chối")

    # ---- 6. config ----
    print("6. Config Hydra")
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    with initialize_config_dir(config_dir=str(GOC_DEMO / "configs"), version_base="1.3"):
        g1_cfg = compose(config_name="train.yaml", overrides=["experiment=pho_nen_h1"])
        cfg = compose(config_name="train.yaml", overrides=["experiment=pho_nen_h1_buoc"])
    d_, d1 = cfg.data, g1_cfg.data
    ok = (bool(cfg.model.tien_to.bat) and bool(cfg.model.tien_to.bo_giong_khi_co)
          and not bool(g1_cfg.model.tien_to.bo_giong_khi_co) and not bool(d_.tang_cuong.bat) and bool(d1.tang_cuong.bat)
          and dict(d_.tien_to) == dict(d1.tien_to) and d_.batch_size == d1.batch_size == 16
          and d_.train_filelist_path == d1.train_filelist_path and d_.valid_filelist_path == d1.valid_filelist_path
          and cfg.trainer.max_steps == g1_cfg.trainer.max_steps == 100000
          and cfg.trainer.val_check_interval == g1_cfg.trainer.val_check_interval and cfg.seed == g1_cfg.seed
          and cfg.callbacks.init_weights.ckpt_path == g1_cfg.callbacks.init_weights.ckpt_path
          and float(cfg.callbacks.ema.decay) == float(g1_cfg.callbacks.ema.decay) == 0.9999
          and dict(cfg.model.optimizer) == dict(g1_cfg.model.optimizer) and cfg.run_name == "pho_nen_h1_buoc"
          and cfg.callbacks.model_checkpoint.filename == "pho_nen_h1_buoc_{step:06d}"
          and cfg.callbacks.model_checkpoint.every_n_train_steps == g1_cfg.callbacks.model_checkpoint.every_n_train_steps)
    dat(ok, "pho_nen_h1_buoc = pho_nen_h1 + bo_giong_khi_co, tắt tăng cường (cùng dữ liệu, ba kiểu mẫu, batch 16, 100 000 bước, "
        "InitWeights 400k, EMA 0,9999, optimizer, seed)")
    mdl = instantiate(cfg.model)
    dm6 = instantiate(cfg.data)
    dat(mdl.tien_to_cfg.bo_giong_khi_co and mdl.decoder.estimator.tien_to_kenh == 80 and dm6.hparams.tang_cuong.bat is False,
        "instantiate model (H1 buộc) và datamodule (không tăng cường)")
    r = subprocess.run([sys.executable, str(GOC_DEMO / "tools_vi/chay_thu_h1_gpu.py"), "--help"], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    dat(r.returncode == 0 and "--experiment" in r.stdout, "chay_thu_h1_gpu.py nhận --experiment")

    # ---- 7. sinh_audio_mau.py --thay-dau ----
    print("7. sinh_audio_mau.py --tien-to cau --thay-dau (2 câu, 2 bước ODE)")
    import lightning

    b_ckpt = tmp / "buoc_thu.ckpt"
    torch.save({"state_dict": m3.state_dict(), "hyper_parameters": dict(m3.hparams), "epoch": 0, "global_step": 2,
                "pytorch-lightning_version": lightning.__version__,
                "callbacks": {"EMA": {"decay": 0.9, "so_buoc": 1,
                                      "bong": {k: p.detach().clone() for k, p in m3.named_parameters()}}}}, b_ckpt)
    b_ema = tmp / "buoc_thu_ema.ckpt"
    xuat(b_ckpt, b_ema)
    if not Path(a.tsv).is_file():
        print(f"  (bỏ qua: không thấy {a.tsv})")
    else:
        out = tmp / "sinh_td"
        cmd = [sys.executable, str(GOC_DEMO / "tools_vi/sinh_audio_mau.py"), "--ckpt", str(b_ema), "--tsv", a.tsv, "--n", "2",
               "--out", str(out), "--cach-do-dai", "tb", "--seed-theo-cau", "--khu-re", "0.02", "--temperature", "0.3",
               "--steps", "2", "--khong-khac", "--cpu", "--tien-to", "cau", "--thay-dau"]
        r = subprocess.run(cmd, cwd=str(GOC_DEMO), capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8"))
        tag = "buoc_thu_ema_round_s2_t0.3_k1_sc_tt-cau-td_kr0.02"
        wavs = sorted((out / tag).glob("*.wav")) if (out / tag).is_dir() else []
        ok = r.returncode == 0 and len(wavs) == 2 and all(sf.info(str(w)).duration > 0.3 for w in wavs)
        if not ok:
            print(r.stdout[-1500:], r.stderr[-3000:])
        dat(ok, f"2 file trong {tag}")

    # ---- 8. Lightning Trainer thật ----
    print("8. Lightning Trainer thật (CPU, config pho_nen_h1_buoc, bộ dữ liệu nhỏ, 3 bước)")
    import lightning as L
    from omegaconf import open_dict

    fl_nho = ghi_filelist([r for s in ba_nguoi[:2] for r in theo[s][:6]], tmp, "nho.txt")
    with open_dict(cfg):
        cfg.data.train_filelist_path = fl_nho
        cfg.data.valid_filelist_path = fl_nho
        cfg.data.batch_size = 2
        cfg.data.num_workers = 0
        cfg.data.pin_memory = False
        cfg.callbacks.init_weights.ckpt_path = ckpt
        cfg.callbacks.model_checkpoint.dirpath = str(tmp / "ckpt_that")
        cfg.callbacks.model_checkpoint.every_n_train_steps = 3
    L.seed_everything(1234, workers=True)
    dm8 = instantiate(cfg.data)
    mdl8 = instantiate(cfg.model)
    cbs = [instantiate(cfg.callbacks[k]) for k in ("init_weights", "ema", "model_checkpoint")]
    tr = L.Trainer(accelerator="cpu", devices=1, max_steps=3, limit_val_batches=0, logger=False, enable_progress_bar=False,
                   enable_model_summary=False, callbacks=cbs, num_sanity_val_steps=0)
    tr.fit(mdl8, datamodule=dm8)
    ds_ck = sorted((tmp / "ckpt_that").glob("pho_nen_h1_buoc_step=*.ckpt"))
    ck = torch.load(ds_ck[-1], map_location="cpu", weights_only=False) if ds_ck else {}
    id_la = 500
    dat(tr.global_step == 3 and ds_ck and ck["hyper_parameters"]["tien_to"]["bo_giong_khi_co"] is True
        and "EMA" in ck.get("callbacks", {})
        and torch.equal(ck["state_dict"]["spk_emb.weight"][id_la], sd_nen["spk_emb.weight"][id_la]),
        f"train 3 bước: {[p.name for p in ds_ck]}; hyper_parameters có bo_giong_khi_co; EMA lưu; InitWeights đã nạp 400k")
    print(f"\n[ĐẠT] mọi mục, {time.time() - t0:.0f} s (thư mục tạm {tmp})")


if __name__ == "__main__":
    main()
