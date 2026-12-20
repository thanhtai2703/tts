#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kiểm thử CPU cho bước 2 của lộ trình 07/12/2026 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4): thử nghiệm "vector người nói"
(model.vector_ngoai, data.vector_ngoai) và "audio mẫu dài cho encoder" (data.audio_mau_dai, audio_mau_ngoai độ dài thay
đổi), config pho_nen_sv, pho_nen_am_dai. Chạy SAU tools_vi/kiem_thu_h1.py và kiem_thu_h1_buoc.py, từ thư mục gốc cây Matcha
của máy nhà (_demo_moi), conda env matcha_demo, vài phút:

  python tools_vi/kiem_thu_buoc2.py --ckpt E:/Research/Final/runs/matcha_pho_nen_tiep/checkpoints/pho_nen_step=399999.ckpt \
      --du-lieu E:/Research/Final/data/matcha/pho_nen

Các mục (dừng ở mục hỏng đầu tiên):
  1. Cấu hình: khóa mới mặc định tắt; giá trị sai bị từ chối; datamodule không dùng chung với tien_to.
  2. Datamodule cờ tắt = như cũ (cùng mẫu, không khóa mới). vector_ngoai: vector là của một câu KHÁC cùng người; audio_mau_dai
     (p = 1): đoạn dài 259–861 khung (hoặc cả câu khi ngắn hơn) lấy đúng từ một câu khác cùng người; collate đệm đúng.
  3. Mô hình: cờ vector tắt không có tensor mới; bật thì InitWeights nạp 400k, lớp chiếu = 0, sinh có vector y hệt không vector;
     forward có sv: loss hữu hạn, lớp chiếu nhận gradient; mô hình không bật từ chối sv.
  4. audio_mau_ngoai độ dài thay đổi: mặt nạ encoder đúng độ dài từng mẫu (0 khi bị bỏ); không che loss ở mẫu dùng đoạn ngoài;
     mọi độ dài bằng so_khung thì y hệt đường độ dài cố định (P3).
  5. Vài bước Adam với từng datamodule: loss hữu hạn, lớp chiếu học.
  6. Config: compose experiment=pho_nen_sv, pho_nen_am_dai = pho_nen + đúng một thay đổi; instantiate được.
  7. Lightning Trainer thật (CPU) cho cả hai config trên bộ dữ liệu nhỏ: InitWeights, EMA, checkpoint có cấu hình mới.
  8. sinh_audio_mau.py --vector-ngoai (mô hình có vector) và --giay-audio-mau 10 (mô hình audio mẫu dài), 2 câu, 2 bước ODE.
"""
import argparse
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

from matcha.data.text_mel_datamodule import (  # noqa: E402
    CauHinhAudioMauDai,
    CauHinhVectorNgoaiDuLieu,
    TextMelBatchCollate,
    TextMelDataModule,
    TextMelDataset,
)
from matcha.models.matcha_tts import CauHinhVectorNgoai, MatchaTTS  # noqa: E402
from tools_vi.init_weights import InitWeights  # noqa: E402
from tools_vi.kiem_thu_h1 import SO_KHUNG, SR, dat, doc_filelist, ghi_filelist, giong_het  # noqa: E402
from tools_vi.synth_checkpoints import synthesise_rounded  # noqa: E402
from tools_vi.xuat_ema import xuat  # noqa: E402

KENH = 512


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="Mô hình nền (pho_nen_step=399999.ckpt)")
    ap.add_argument("--du-lieu", required=True, help="Thư mục có filelists/train_thu.txt và wavs/ của data/pho_nen")
    ap.add_argument("--tsv", default=str(GOC_DEMO.parent / "do_zs_tang1/val_zs_nha.tsv"), help="val_zs, cho mục 8")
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
    tmp = Path(tempfile.mkdtemp(prefix="kiem_thu_buoc2_"))
    nen = MatchaTTS.load_from_checkpoint(ckpt, map_location="cpu").eval()
    hp = dict(nen.hparams)
    tk = dict(hp["data_statistics"])
    ts = dict(n_spks=hp["n_spks"], cleaners=["ipa_passthrough"], add_blank=True, n_fft=1024, n_mels=80, sample_rate=SR,
              hop_length=256, win_length=1024, f_min=0, f_max=8000, data_parameters=tk, seed=1234, load_durations=False)
    print(f"[NẠP] {ckpt} (CPU), n_spks {hp['n_spks']}, {luong} luồng; tạm {tmp}")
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
    (tmp / "xv").mkdir()
    np.save(tmp / "xv" / "xvector.npy", bang.astype(np.float16))
    (tmp / "xv" / "chi_muc.tsv").write_text("wav\thang\n" + "".join(f"{r[0]}\t{i}\n" for i, r in enumerate(dong)),
                                            encoding="utf-8")
    hang_cua = {r[0]: i for i, r in enumerate(dong)}
    nguoi_cua = {r[0]: r[1] for r in dong}
    VN = {"bat": True, "tep": str(tmp / "xv" / "xvector.npy"), "chi_muc": str(tmp / "xv" / "chi_muc.tsv")}
    AMD = {"bat": True, "p": 1.0, "khung_min": SO_KHUNG, "khung_max": 861}
    print(f"[DỮ LIỆU] {len(dong)} câu của người {ba_nguoi}")

    # ---- 1. cấu hình ----
    print("1. Cấu hình")
    dat(CauHinhVectorNgoai.tu(None).bat is False and CauHinhVectorNgoaiDuLieu.tu(None) is None
        and CauHinhAudioMauDai.tu({"bat": False}) is None, "khóa mới mặc định tắt")
    for f, cfg in ((CauHinhVectorNgoai.tu, {"bat": True, "p_bo": 1.5}), (CauHinhAudioMauDai.tu, {"bat": True, "p": 2}),
                   (CauHinhAudioMauDai.tu, {"bat": True, "khung_min": 900, "khung_max": 800}),
                   (CauHinhVectorNgoaiDuLieu.tu, {"bat": True, "tep": ""})):
        try:
            f(cfg)
            dat(False, f"{cfg} phải bị từ chối")
        except ValueError:
            pass
    dat(True, "giá trị sai bị từ chối")
    try:
        TextMelDataset(fl, **ts, tien_to={"bat": True}, vector_ngoai=VN)
        dat(False, "vector_ngoai cùng tien_to phải bị từ chối")
    except ValueError:
        dat(True, "vector_ngoai, audio_mau_dai không dùng chung với tien_to")

    # ---- 2. datamodule ----
    print("2. Datamodule")
    random.seed(3)
    ds_cu = TextMelDataset(fl, **ts)
    random.seed(3)
    ds_tat = TextMelDataset(fl, **ts, vector_ngoai=None, audio_mau_dai=None)
    dat(all(giong_het(ds_cu[i], ds_tat[i]) for i in range(6)), "cờ tắt: 6 mẫu y hệt, không khóa mới")
    ds_vn = TextMelDataset(fl, **ts, vector_ngoai=VN)
    ok, khac_cau = True, 0
    for i in range(len(ds_vn)):
        it = ds_vn[i]
        r = ds_vn.filepaths_and_text[i]
        j = [k for k in range(len(bang)) if np.allclose(bang[k].astype(np.float16).astype(np.float32), it["sv"].numpy())]
        ok &= len(j) == 1 and nguoi_cua[dong[j[0]][0]] == r[1]
        khac_cau += int(len(j) == 1 and j[0] != hang_cua[r[0]])
    dat(ok and khac_cau == len(ds_vn), f"vector_ngoai: {khac_cau}/{len(ds_vn)} mẫu nhận vector của một câu khác cùng người")
    b_vn = TextMelBatchCollate(ts["n_spks"])([ds_vn[i] for i in range(4)])
    dat(b_vn["sv"].shape == (4, KENH), f"collate: sv {tuple(b_vn['sv'].shape)}")
    random.seed(5)
    ds_am = TextMelDataset(fl, **ts, audio_mau_dai=AMD)
    mel_cua = {r[0]: ds_cu.get_mel(r[0]) for r in dong}
    ok = True
    dai_ds = []
    for i in range(8):
        it = ds_am[i]
        r = ds_am.filepaths_and_text[i]
        am = it["audio_mau_ngoai"]
        L = it["am_ngoai_len"]
        dai_ds.append(L)
        nguon = [w for w in mel_cua if nguoi_cua[w] == r[1] and w != r[0]
                 and any(torch.equal(mel_cua[w][:, s: s + L], am) for s in range(mel_cua[w].shape[-1] - L + 1))]
        ok &= am.shape == (80, L) and len(nguon) >= 1 and (SO_KHUNG <= L <= 861 or L == mel_cua[nguon[0]].shape[-1])
    dat(ok, f"audio_mau_dai: đoạn dài {dai_ds} khung lấy đúng từ một câu khác cùng người")
    b_am = TextMelBatchCollate(ts["n_spks"])([ds_am[i] for i in range(4)])
    L = b_am["am_ngoai_len"]
    dat(b_am["audio_mau_ngoai"].shape[-1] == int(L.max()) and bool(b_am["co_ngoai"].all())
        and all(float(b_am["audio_mau_ngoai"][i, :, int(L[i]):].abs().sum()) == 0 for i in range(4)),
        f"collate: audio_mau_ngoai đệm tới {int(L.max())} khung, am_ngoai_len {L.tolist()}")

    # ---- 3. mô hình có vector người nói ----
    print("3. Mô hình có vector người nói")
    dat(not any(k.startswith("vector_ngoai_proj") for k in nen.state_dict()), "cờ tắt: không có tensor mới")

    def tao(vn=True):
        torch.manual_seed(0)
        m_ = MatchaTTS(**{**hp, "vector_ngoai": {"bat": vn, "kenh": KENH, "p_bo": 0.2}})
        InitWeights(ckpt).on_fit_start(types.SimpleNamespace(ckpt_path=None), m_)
        return m_

    m3 = tao().eval()
    dat(float(m3.vector_ngoai_proj.weight.abs().max()) == 0, "InitWeights nạp 400k, lớp chiếu = 0")
    r0 = dong[0]
    x = ds_cu.get_text(r0[2])[0].long()[None]
    xl = torch.tensor([x.shape[1]])
    am = mel_cua[r0[0]][:, :SO_KHUNG][None]
    sv = torch.from_numpy(bang[1])
    o_khong = synthesise_rounded(m3, x, xl, 2, 0.3, None, 1.0, audio_mau=am, cach_do_dai="tb", seed=7)
    o_co = synthesise_rounded(m3, x, xl, 2, 0.3, None, 1.0, audio_mau=am, cach_do_dai="tb", seed=7, vector_ngoai=sv)
    o_nen = synthesise_rounded(nen, x, xl, 2, 0.3, None, 1.0, audio_mau=am, cach_do_dai="tb", seed=7)
    dat(torch.equal(o_khong["mel"], o_co["mel"]) and float((o_khong["mel"] - o_nen["mel"]).abs().max()) < 1e-4,
        "lớp chiếu = 0: sinh có vector y hệt không vector, và như mô hình nền")
    try:
        synthesise_rounded(nen, x, xl, 2, 0.3, None, 1.0, audio_mau=am, vector_ngoai=sv)
        dat(False, "mô hình không bật vector_ngoai phải từ chối vector")
    except ValueError:
        dat(True, "mô hình không bật vector_ngoai từ chối vector")
    m3.train()
    b3 = TextMelBatchCollate(ts["n_spks"])([ds_vn[i] for i in range(4)])
    torch.manual_seed(5)
    l3 = m3.get_losses(b3)
    sum(l3.values()).backward()
    gr = m3.vector_ngoai_proj.weight.grad
    dat(all(bool(torch.isfinite(v)) for v in l3.values()) and gr is not None and float(gr.abs().max()) > 0
        and "bo_sv" in m3.audio_mau_lan_cuoi, f"forward có sv: loss hữu hạn, lớp chiếu nhận gradient, bỏ "
        f"{m3.audio_mau_lan_cuoi['bo_sv'].tolist()}")
    m3.zero_grad()

    # ---- 4. audio mẫu ngoài độ dài thay đổi ----
    print("4. audio_mau_ngoai độ dài thay đổi")
    m4 = tao(False).train()
    bat_dc = {}
    h = m4.encoder.register_forward_pre_hook(lambda mod, ar, kw: bat_dc.update(am=ar[3].detach().clone(),
                                                                              mk=ar[4].detach().clone()), with_kwargs=True)
    try:
        items = [{**ds_cu.get_datapoint(dong[i]), **({"audio_mau_ngoai": mel_cua[dong[8 + i][0]][:, :L_],
                                                      "am_ngoai_len": L_} if L_ else {})}
                 for i, L_ in enumerate([500, 0, 300, 861])]
        b4 = TextMelBatchCollate(ts["n_spks"])(items)
        torch.manual_seed(5)
        l4 = m4.get_losses(b4)
    finally:
        h.remove()
    lc = m4.audio_mau_lan_cuoi
    mong = [500, SO_KHUNG, 300, 861]
    ok = bat_dc["am"].shape[-1] == 861
    for i, L_ in enumerate(mong):
        dung = bool(lc["dung_audio_mau"][i])
        ok &= int(bat_dc["mk"][i].sum()) == (L_ if dung else 0) and int(lc["dai_am"][i]) == L_
    dat(ok, f"mặt nạ encoder đúng độ dài từng mẫu {mong} (0 nếu bị bỏ: {lc['bo_audio_mau'].tolist()})")
    lm = lc["loss_mask"]
    ok = all(int(lm[i, 0, : int(b4["y_lengths"][i])].sum()) == int(b4["y_lengths"][i]) for i in (0, 2, 3))
    dat(ok and all(bool(torch.isfinite(v)) for v in l4.values()), "mẫu dùng đoạn ngoài không bị che loss; loss hữu hạn")
    items_k = [{**ds_cu.get_datapoint(dong[i]), "audio_mau_ngoai": mel_cua[dong[8 + i][0]][:, :SO_KHUNG]} for i in range(3)]
    b_c = TextMelBatchCollate(ts["n_spks"])(items_k)
    b_b = {**b_c, "am_ngoai_len": torch.full((3,), SO_KHUNG, dtype=torch.long)}
    torch.manual_seed(9)
    l_c = m4.get_losses(b_c)
    lc_c = {k: v.clone() for k, v in m4.audio_mau_lan_cuoi.items() if k != "dai_am"}
    torch.manual_seed(9)
    l_b = m4.get_losses(b_b)
    lc_b = {k: v.clone() for k, v in m4.audio_mau_lan_cuoi.items() if k != "dai_am"}
    dat(giong_het(l_c, l_b) and giong_het(lc_c, lc_b), "mọi độ dài = so_khung: y hệt đường độ dài cố định (P3)")

    # ---- 5. vài bước Adam ----
    print("5. Vài bước train (batch 4, 2 bước) với từng datamodule")
    for ten, kw, vn in (("vector_ngoai", {"vector_ngoai": VN}, True), ("audio_mau_dai", {"audio_mau_dai": AMD}, False)):
        m5 = tao(vn).train()
        dm = TextMelDataModule(name="thu", train_filelist_path=fl, valid_filelist_path=fl, batch_size=4, num_workers=0,
                               pin_memory=False, cleaners=["ipa_passthrough"], add_blank=True, n_spks=ts["n_spks"],
                               n_fft=1024, n_feats=80, sample_rate=SR, hop_length=256, win_length=1024, f_min=0, f_max=8000,
                               data_statistics=tk, seed=1234, load_durations=False, **kw)
        dm.setup()
        opt = torch.optim.Adam([p for p in m5.parameters() if p.requires_grad], lr=1e-4)
        for buoc, b in enumerate(dm.train_dataloader()):
            opt.zero_grad()
            out = m5.get_losses(b)
            tong = sum(out.values())
            tong.backward()
            opt.step()
            dat(bool(torch.isfinite(tong)) and (("sv" in b) if vn else ("am_ngoai_len" in b)),
                f"{ten} bước {buoc + 1}: loss {float(tong):.4f}")
            if buoc == 1:
                break
        if vn:
            dat(float(m5.vector_ngoai_proj.weight.abs().max()) > 0, "lớp chiếu vector người nói đã học, khác 0")
        dat(dm.validset.vector_ngoai is None and dm.validset.audio_mau_dai is None, f"{ten}: chỉ tập train có, val như cũ")

    # ---- 6. config ----
    print("6. Config Hydra")
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    with initialize_config_dir(config_dir=str(GOC_DEMO / "configs"), version_base="1.3"):
        nen_cfg = compose(config_name="train.yaml", overrides=["experiment=pho_nen"])
        c_sv = compose(config_name="train.yaml", overrides=["experiment=pho_nen_sv"])
        c_am = compose(config_name="train.yaml", overrides=["experiment=pho_nen_am_dai"])
    for ten, c_, chk in (("pho_nen_sv", c_sv, lambda c: bool(c.model.vector_ngoai.bat) and bool(c.data.vector_ngoai.bat)
                                                  and "audio_mau_dai" not in c.data),
                         ("pho_nen_am_dai", c_am, lambda c: bool(c.data.audio_mau_dai.bat)
                          and float(c.data.audio_mau_dai.p) == 0.5 and not bool(c.model.vector_ngoai.bat)
                          and "vector_ngoai" not in c.data)):
        ok = (chk(c_) and c_.data.batch_size == nen_cfg.data.batch_size == 32
              and c_.data.train_filelist_path == nen_cfg.data.train_filelist_path and c_.seed == nen_cfg.seed
              and str(c_.callbacks.init_weights.ckpt_path).endswith("nen/pho_nen_step=399999.ckpt")
              and dict(c_.model.optimizer) == dict(nen_cfg.model.optimizer) and c_.run_name == ten
              and c_.callbacks.model_checkpoint.filename == f"{ten}_{{step:06d}}"
              and c_.callbacks.model_checkpoint.every_n_train_steps == 5000 and "tien_to" not in c_.data
              and not bool(c_.model.tien_to.bat))
        dat(ok, f"{ten}: = pho_nen + đúng một thay đổi (batch 32, dữ liệu, optimizer, seed, InitWeights 400k, mốc mỗi 5 000 bước)")
        mdl = instantiate(c_.model)
        dat(isinstance(mdl, MatchaTTS) and (mdl.vector_ngoai_proj is not None) == (ten == "pho_nen_sv"),
            f"{ten}: instantiate model")

    # ---- 7. Lightning Trainer thật ----
    print("7. Lightning Trainer thật (CPU, bộ dữ liệu nhỏ, 3 bước)")
    import lightning as L
    from omegaconf import open_dict

    fl_nho = ghi_filelist([r for s in ba_nguoi[:2] for r in theo[s][:6]], tmp, "nho.txt")
    nen_sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    for ten, c_ in (("pho_nen_sv", c_sv), ("pho_nen_am_dai", c_am)):
        with open_dict(c_):
            c_.data.train_filelist_path = fl_nho
            c_.data.valid_filelist_path = fl_nho
            c_.data.batch_size = 2
            c_.data.num_workers = 0
            c_.data.pin_memory = False
            if ten == "pho_nen_sv":
                c_.data.vector_ngoai.tep = VN["tep"]
                c_.data.vector_ngoai.chi_muc = VN["chi_muc"]
            c_.callbacks.init_weights.ckpt_path = ckpt
            c_.callbacks.model_checkpoint.dirpath = str(tmp / f"ck_{ten}")
            c_.callbacks.model_checkpoint.every_n_train_steps = 3
        L.seed_everything(1234, workers=True)
        dm7 = instantiate(c_.data)
        mdl7 = instantiate(c_.model)
        cbs = [instantiate(c_.callbacks[k]) for k in ("init_weights", "ema", "model_checkpoint")]
        tr = L.Trainer(accelerator="cpu", devices=1, max_steps=3, limit_val_batches=0, logger=False,
                       enable_progress_bar=False, enable_model_summary=False, callbacks=cbs, num_sanity_val_steps=0)
        tr.fit(mdl7, datamodule=dm7)
        ds_ck = sorted((tmp / f"ck_{ten}").glob(f"{ten}_step=*.ckpt"))
        ck = torch.load(ds_ck[-1], map_location="cpu", weights_only=False) if ds_ck else {}
        hpk = ck.get("hyper_parameters", {})
        ok = tr.global_step == 3 and ds_ck and "EMA" in ck.get("callbacks", {}) and torch.equal(
            ck["state_dict"]["spk_emb.weight"][500], nen_sd["spk_emb.weight"][500])
        ok &= bool(hpk["vector_ngoai"]["bat"]) if ten == "pho_nen_sv" else bool(dm7.hparams.audio_mau_dai["bat"])
        dat(ok, f"{ten}: train 3 bước, {[p.name for p in ds_ck]}; InitWeights 400k, EMA, cấu hình mới trong checkpoint")
        if ten == "pho_nen_sv":
            sv_ck = ds_ck[-1]
        else:
            am_ck = ds_ck[-1]

    # ---- 8. sinh_audio_mau.py ----
    print("8. sinh_audio_mau.py --vector-ngoai, --giay-audio-mau 10 (2 câu, 2 bước ODE)")
    if not Path(a.tsv).is_file():
        print(f"  (bỏ qua: không thấy {a.tsv})")
    else:
        import csv

        with open(a.tsv, encoding="utf-8", newline="") as fh:
            wav_tsv = [r["wav"] for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)]
        (tmp / "xv_tsv").mkdir()
        bv = g.standard_normal((len(wav_tsv), KENH)).astype(np.float32)
        np.save(tmp / "xv_tsv" / "xvector.npy", (bv / np.linalg.norm(bv, axis=1, keepdims=True)).astype(np.float16))
        (tmp / "xv_tsv" / "chi_muc.tsv").write_text("wav\thang\n" + "".join(f"{w}\t{i}\n" for i, w in enumerate(wav_tsv)),
                                                    encoding="utf-8")
        for ten, ck_, them, hau in (("vector", sv_ck, ["--vector-ngoai", str(tmp / "xv_tsv")], "_vn"),
                                    ("audio mẫu 10 s", am_ck, ["--giay-audio-mau", "10"], "_am10s")):
            ema_ck = tmp / f"{ck_.stem}_ema.ckpt"
            xuat(ck_, ema_ck)
            out = tmp / f"sinh_{hau}"
            cmd = [sys.executable, str(GOC_DEMO / "tools_vi/sinh_audio_mau.py"), "--ckpt", str(ema_ck), "--tsv", a.tsv, "--n",
                   "2", "--out", str(out), "--cach-do-dai", "tb", "--seed-theo-cau", "--khu-re", "0.02", "--temperature",
                   "0.3", "--steps", "2", "--khong-khac", "--cpu", *them]
            r = subprocess.run(cmd, cwd=str(GOC_DEMO), capture_output=True, text=True, encoding="utf-8", errors="replace",
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8"))
            thu_muc = [d for d in out.iterdir() if d.is_dir() and hau in d.name] if out.is_dir() else []
            wavs = sorted(thu_muc[0].glob("*.wav")) if thu_muc else []
            ok = r.returncode == 0 and len(wavs) == 2 and all(sf.info(str(w)).duration > 0.3 for w in wavs)
            if not ok:
                print(r.stdout[-1500:], r.stderr[-3000:])
            dat(ok, f"{ten}: 2 file trong {thu_muc[0].name if thu_muc else '(không có thư mục)'}")
    print(f"\n[ĐẠT] mọi mục, {time.time() - t0:.0f} s (thư mục tạm {tmp})")


if __name__ == "__main__":
    main()
