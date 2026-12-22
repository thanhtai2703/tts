#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kiểm thử mô hình lai ID + audio mẫu trên CPU (matcha_prep/CODE_MO_HINH_LAI.md mục 5 và 6).

Chạy trong một cây Matcha đã chép overlay (matcha_prep/dung_cay_thu.py dựng cây đó giống hệt máy thuê). Không cần GPU,
không cần MAS đã biên dịch: file này thay tạm matcha.utils.monotonic_align.maximum_path bằng bản numpy (chỉ trong tiến
trình kiểm thử, mã train không đổi). Mô hình dựng bằng Hydra từ configs/ của cây, đúng như matcha/train.py.

  # Mốc hồi quy (bước 1): chạy trên cây có file mô hình GỐC (dung_cay_thu.py --goc), ghi loss, gradient, mel
  CUDA_VISIBLE_DEVICES=-1 python <cây gốc>/tools_vi/kiem_thu_lai.py moc --out <thư mục mốc>
  # So mã đang sửa (cờ audio mẫu tắt) với mốc: phải y hệt từng bit
  CUDA_VISIBLE_DEVICES=-1 python <cây>/tools_vi/kiem_thu_lai.py so --moc <thư mục mốc>/moc.pt
  # 6 kiểm thử bắt buộc (CODE_MO_HINH_LAI.md mục 6) + kiểm thử 7 (CFG khi sinh, sửa đổi B) + kiểm thử 8 (vector giọng
  # vào mọi khối decoder, sửa đổi A) + kiểm thử 9 (bộ độ dài flow, sửa đổi C) trên mô hình bật cờ, n_spks 1024;
  # --chi 2 3 để chạy một phần
  CUDA_VISIBLE_DEVICES=-1 python <cây>/tools_vi/kiem_thu_lai.py kiem --moc <thư mục mốc>/moc.pt
  # Bước 7: Hydra dựng mô hình + datamodule + Trainer từ experiment=pho_nen, pho_nen_thu, pho_nen_c, ct_doi_chung, ct_a,
  # ct_abc (không cần rootutils); --goc-du-lieu cần data/pho_nen và data/ct đã dựng
  CUDA_VISIBLE_DEVICES=-1 python <cây>/tools_vi/kiem_thu_lai.py cau_hinh [--goc-du-lieu <thư mục có data/pho_nen>]
  # Checkpoint khởi tạo ngẫu nhiên để thử synth_checkpoints.py, app.py, sinh_audio_mau.py trên CPU
  CUDA_VISIBLE_DEVICES=-1 python <cây>/tools_vi/kiem_thu_lai.py ckpt --out <file.ckpt> [--tat]
  # Bước 10: datamodule thật + 1 bước train Lightning (fast_dev_run, CPU) + checkpoint (matcha_prep/chay_thu_dau_cuoi.sh)
  CUDA_VISIBLE_DEVICES=-1 python <cây>/tools_vi/kiem_thu_lai.py dau_cuoi --goc <gốc có data/> --ckpt-out <file.ckpt>

"Audio mẫu" (speech prompt) là đoạn mel khoảng 3 s (259 khung) của giọng cần bắt chước, không phải mô tả bằng chữ.
"""
import argparse
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]      # gốc cây Matcha (chứa matcha/, configs/, tools_vi/)
sys.path.insert(0, str(ROOT))

SEED_INIT = 1234        # khởi tạo trọng số (= seed của configs/train.yaml)
SEED_DATA = 7           # batch giả
SEED_TRAIN = 11         # forward ở chế độ train (dropout, t và z của flow matching)
SEED_EVAL = 12          # forward ở chế độ eval
# Batch giả của mốc: (số ký hiệu trước khi chèn blank, số khung mel), ID giọng trong bảng 16 hàng của da_giong.
# Câu 0 dài 400 khung (> 259 + 86, sẽ có audio mẫu khi bật cờ), câu 1 dài 300 khung (không đủ dài).
BATCH_MOC = [(60, 400), (45, 300)]
SPKS_MOC = [3, 6]


# --------------------------------------------------------------------------------------------------------------------
# MAS bản numpy: dịch từng dòng matcha/utils/monotonic_align/core.pyx, vector hóa theo trục văn bản (cột y-1 đã xong
# trước khi tính cột y nên vector hóa không đổi kết quả). Tính bằng float32 như bản Cython.
def _mas_mot_cau(path, value, t_x, t_y, max_neg_val):
    for y in range(t_y):
        x0, x1 = max(0, t_x + y - t_y), min(t_x, y + 1)
        if x0 >= x1:
            continue
        xs = np.arange(x0, x1)
        if y == 0:
            v_cur = np.full(xs.shape, max_neg_val, dtype=np.float32)
        else:
            v_cur = value[xs, y - 1].copy()
        v_cur[xs == y] = max_neg_val
        v_prev = np.empty(xs.shape, dtype=np.float32)
        co_truoc = xs > 0
        if y > 0:
            v_prev[co_truoc] = value[xs[co_truoc] - 1, y - 1]
        v_prev[~co_truoc] = np.float32(0.0) if y == 0 else max_neg_val
        value[xs, y] = np.maximum(v_cur, v_prev) + value[xs, y]
    index = t_x - 1
    for y in range(t_y - 1, -1, -1):
        path[index, y] = 1
        if index != 0 and (index == y or value[index, y - 1] < value[index - 1, y - 1]):
            index -= 1


def _mas_tham_chieu(value, t_x, t_y, max_neg_val=-1e9):
    """Bản dịch thẳng (hai vòng lặp) của core.pyx, chỉ để kiểm bản vector hóa."""
    value = value.copy()
    path = np.zeros_like(value, dtype=np.int32)
    for y in range(t_y):
        for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
            v_cur = max_neg_val if x == y else value[x, y - 1]
            if x == 0:
                v_prev = 0.0 if y == 0 else max_neg_val
            else:
                v_prev = value[x - 1, y - 1]
            value[x, y] = np.float32(max(v_cur, v_prev)) + value[x, y]
    index = t_x - 1
    for y in range(t_y - 1, -1, -1):
        path[index, y] = 1
        if index != 0 and (index == y or value[index, y - 1] < value[index - 1, y - 1]):
            index -= 1
    return path


def maximum_path_numpy(value, mask):
    """Cùng giao diện với matcha.utils.monotonic_align.maximum_path. value, mask: [b, t_x, t_y]."""
    value = value * mask
    device, dtype = value.device, value.dtype
    value = value.data.cpu().numpy().astype(np.float32)
    path = np.zeros_like(value).astype(np.int32)
    mask = mask.data.cpu().numpy()
    t_x_max = mask.sum(1)[:, 0].astype(np.int32)
    t_y_max = mask.sum(2)[:, 0].astype(np.int32)
    for i in range(value.shape[0]):
        _mas_mot_cau(path[i], value[i], int(t_x_max[i]), int(t_y_max[i]), np.float32(-1e9))
    return torch.from_numpy(path).to(device=device, dtype=dtype)


def va_mas():
    import matcha.utils.monotonic_align as ma

    ma.maximum_path = maximum_path_numpy


def kiem_mas():
    g = np.random.default_rng(0)
    for t_x, t_y in [(1, 1), (1, 7), (5, 5), (13, 40), (37, 90)]:
        v = g.standard_normal((t_x, t_y)).astype(np.float32) * 3
        ref = _mas_tham_chieu(v, t_x, t_y)
        p = np.zeros_like(v, dtype=np.int32)
        _mas_mot_cau(p, v.copy(), t_x, t_y, np.float32(-1e9))
        assert (p == ref).all(), (t_x, t_y)
        assert (p.sum(0) == 1).all() and (p.sum(1) >= 1).all(), "đường MAS phải phủ mỗi khung đúng một lần"


# --------------------------------------------------------------------------------------------------------------------
def dung_mo_hinh(overrides=(), experiment="da_giong"):
    """Dựng MatchaTTS bằng Hydra như matcha/train.py (hydra.utils.instantiate(cfg.model)), seed khởi tạo cố định."""
    import hydra.utils
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = compose(config_name="train.yaml", overrides=[f"experiment={experiment}", *overrides])
    torch.manual_seed(SEED_INIT)
    model = hydra.utils.instantiate(cfg.model)
    return model, cfg


def batch_gia(spec, spks, seed=SEED_DATA, n_ky_hieu=229, n_feats=80):
    """Batch như TextMelBatchCollate: spec = [(số ký hiệu, số khung mel)]; ký hiệu xen blank 0 như intersperse."""
    from matcha.utils.model import fix_len_compatibility
    from matcha.utils.utils import intersperse

    g = torch.Generator().manual_seed(seed)
    seqs = [intersperse(torch.randint(1, n_ky_hieu, (n,), generator=g).tolist(), 0) for n, _ in spec]
    x = torch.zeros(len(spec), max(len(s) for s in seqs), dtype=torch.long)
    y = torch.zeros(len(spec), n_feats, fix_len_compatibility(max(t for _, t in spec)))
    for i, (s, (_, t)) in enumerate(zip(seqs, spec)):
        x[i, : len(s)] = torch.tensor(s)
        y[i, :, :t] = torch.randn(n_feats, t, generator=g)
    return {
        "x": x,
        "x_lengths": torch.tensor([len(s) for s in seqs], dtype=torch.long),
        "y": y,
        "y_lengths": torch.tensor([t for _, t in spec], dtype=torch.long),
        "spks": torch.tensor(spks, dtype=torch.long),
    }


def _forward(model, b):
    return model(x=b["x"], x_lengths=b["x_lengths"], y=b["y"], y_lengths=b["y_lengths"], spks=b["spks"],
                 out_size=model.out_size, durations=None)


def chay_moc(model, b):
    """Mọi thứ đo được của mô hình trên batch giả. Gồm: trọng số sau khởi tạo, loss và gradient ở chế độ train,
    loss và alignment ở chế độ eval, mel của synthesise và synthesise_rounded (temperature 0 nên tất định)."""
    from tools_vi.synth_checkpoints import synthesise_rounded

    r = {"keys": sorted(model.state_dict())}
    for k, v in model.state_dict().items():
        r[f"init/{k}"] = v.detach().clone()

    model.train()
    torch.manual_seed(SEED_TRAIN)
    dur, prior, diff, attn = _forward(model, b)
    (dur + prior + diff).backward()
    r.update({"train/dur_loss": dur.detach(), "train/prior_loss": prior.detach(), "train/diff_loss": diff.detach(),
              "train/attn": attn.detach()})
    for k, p in model.named_parameters():
        r[f"grad/{k}"] = p.grad.detach().clone() if p.grad is not None else torch.tensor(float("nan"))
    model.zero_grad(set_to_none=True)

    model.eval()
    with torch.no_grad():
        torch.manual_seed(SEED_EVAL)
        dur, prior, diff, attn = _forward(model, b)
    r.update({"eval/dur_loss": dur, "eval/prior_loss": prior, "eval/diff_loss": diff, "eval/attn": attn})

    torch.manual_seed(SEED_EVAL)
    out = model.synthesise(b["x"], b["x_lengths"], n_timesteps=10, temperature=0.0, spks=b["spks"])
    for k in ("encoder_outputs", "decoder_outputs", "attn", "mel", "mel_lengths"):
        r[f"synth/{k}"] = out[k]
    torch.manual_seed(SEED_EVAL)
    out = synthesise_rounded(model, b["x"], b["x_lengths"], 10, 0.0, b["spks"], 1.0)
    r["rounded/mel"], r["rounded/mel_lengths"] = out["mel"], out["mel_lengths"]
    return r


def so_sanh(moc, moi):
    """Bit-exact: trả về danh sách (khóa, mô tả lệch). Rỗng = y hệt."""
    lech = []
    if moc["keys"] != moi["keys"]:
        thieu, thua = sorted(set(moc["keys"]) - set(moi["keys"])), sorted(set(moi["keys"]) - set(moc["keys"]))
        lech.append(("keys", f"thiếu {thieu[:5]} thừa {thua[:5]}"))
    for k in sorted(set(moc) - {"keys"}):
        a, b = moc[k], moi.get(k)
        if b is None:
            lech.append((k, "không có trong lần chạy mới"))
        elif a.shape != b.shape:
            lech.append((k, f"kích thước {tuple(a.shape)} -> {tuple(b.shape)}"))
        elif not torch.equal(a, b) and not (torch.isnan(a).all() and torch.isnan(b).all()):
            d = (a.double() - b.double()).abs().max().item()
            lech.append((k, f"lệch tối đa {d:.3e}"))
    return lech


def tom_tat(r):
    return (f"train dur {r['train/dur_loss']:.6f} prior {r['train/prior_loss']:.6f} diff {r['train/diff_loss']:.6f} | "
            f"eval dur {r['eval/dur_loss']:.6f} prior {r['eval/prior_loss']:.6f} diff {r['eval/diff_loss']:.6f} | "
            f"synth mel {tuple(r['synth/mel'].shape)} độ dài {r['synth/mel_lengths'].tolist()} "
            f"tổng {r['synth/mel'].double().sum().item():.6f} | rounded {r['rounded/mel_lengths'].tolist()}")


# --------------------------------------------------------------------------------------------------------------------
# Kiểm thử bắt buộc (CODE_MO_HINH_LAI.md mục 6) trên mô hình bật cờ. n_spks 1024 như bộ nền (ID rỗng 1023).
OVR_BAT = ["model.audio_mau.bat=true", "data.n_spks=1024"]
# Câu dài, ngắn hơn 259 + 86 khung, dài nhất, rất ngắn; ID dự án, PhoAudiobook, ID rỗng.
BATCH_LAI = [(60, 400), (45, 300), (80, 600), (30, 200)]
SPKS_LAI = [105, 3, 1023, 700]


class Hong(AssertionError):
    pass


def phai(dk, thong_bao):
    if not dk:
        raise Hong(thong_bao)


def kt_1_hoi_quy(model, args):
    """Kiểm thử 1: tắt nhánh audio mẫu (kể cả khi tỉ lệ bỏ = 0 hoặc 0,9): y hệt mốc bước 1 từng bit."""
    phai(args.moc, "cần --moc <thư mục mốc>/moc.pt (lệnh moc chạy trên cây dung_cay_thu.py --goc)")
    moc = torch.load(args.moc, weights_only=False)
    bien_the = {
        "mặc định": [],
        "tỉ lệ bỏ 0": ["model.audio_mau.bat=false", "model.audio_mau.p_bo_id=0", "model.audio_mau.p_bo_audio_mau=0",
                       "model.audio_mau.p_bo_mu=0"],
        "tỉ lệ bỏ 0,9": ["model.audio_mau.bat=false", "model.audio_mau.p_bo_id=0.9",
                         "model.audio_mau.p_bo_audio_mau=0.9", "model.audio_mau.p_bo_mu=0.9"],
    }
    for ten, ovr in bien_the.items():
        m, _ = dung_mo_hinh(ovr)
        phai(not m.audio_mau_cfg.bat, "cờ phải tắt")
        lech = so_sanh(moc, chay_moc(m, batch_gia(BATCH_MOC, SPKS_MOC)))
        phai(not lech, f"[{ten}] {len(lech)} mục khác mốc, ví dụ {lech[:3]}")
    return f"cờ tắt ({', '.join(bien_the)}): y hệt mốc từng bit, {len(moc) - 1} mục"


def kt_2_mask_loss(model, args):
    """Kiểm thử 2: mask loss bỏ đúng đoạn audio mẫu; đổi mel trong đoạn bị che không đổi loss decoder, prior loss."""
    from matcha.utils.model import sequence_mask

    c = model.audio_mau_cfg
    n_am, nguong = c.so_khung, c.so_khung + c.khung_ngoai_toi_thieu
    b = batch_gia(BATCH_LAI, SPKS_LAI)
    n_b, n_y = b["y"].shape[0], b["y"].shape[-1]
    model.eval()

    # a) bộ cắt: audio mẫu đúng là mel của chính câu tại vị trí bắt đầu; vị trí phủ hết [0, độ dài - so_khung]
    torch.manual_seed(30)
    am, du_dai, bat_dau = model._cat_audio_mau(b["y"], b["y_lengths"])
    for i, (_, ty) in enumerate(BATCH_LAI):
        phai(bool(du_dai[i]) == (ty >= nguong), f"câu {i} ({ty} khung): du_dai = {bool(du_dai[i])}")
        if du_dai[i]:
            s = int(bat_dau[i])
            phai(0 <= s <= ty - n_am and torch.equal(am[i], b["y"][i, :, s: s + n_am]), f"câu {i}: cắt sai chỗ")
        else:
            phai(am[i].abs().max().item() == 0, f"câu {i} quá ngắn mà vẫn có audio mẫu")
    y1, l1 = b["y"][:1], b["y_lengths"][:1]
    vt = torch.stack([model._cat_audio_mau(y1, l1)[2][0] for _ in range(2000)])
    phai(int(vt.min()) == 0 and int(vt.max()) == int(l1[0]) - n_am, f"vị trí cắt chỉ trong [{vt.min()}, {vt.max()}]")

    # b) loss mask trong forward: tổng = độ dài - so_khung ở câu có audio mẫu; số 0 nằm liền ở [bắt đầu, + so_khung)
    torch.manual_seed(31)
    with torch.no_grad():
        _, _, _, attn = _forward(model, b)
    tt = model.audio_mau_lan_cuoi
    lm = tt["loss_mask"]
    phai(torch.equal(attn.sum((1, 2)).long(), b["y_lengths"]), "MAS phải phủ cả câu, kể cả đoạn audio mẫu")
    for i, (_, ty) in enumerate(BATCH_LAI):
        dai = ty >= nguong
        phai(bool(tt["dung_audio_mau"][i]) == dai, f"câu {i}: eval mà dùng audio mẫu = {bool(tt['dung_audio_mau'][i])}")
        phai(int(lm[i].sum()) == (ty - n_am if dai else ty), f"câu {i}: tổng mask {int(lm[i].sum())}, độ dài {ty}")
        phai(lm[i, 0, ty:].abs().sum().item() == 0, f"câu {i}: mask khác 0 ở phần đệm")
        if dai:
            khong = (lm[i, 0, :ty] == 0).nonzero().squeeze(-1)
            s = int(tt["bat_dau"][i])
            phai(len(khong) == n_am and int(khong[0]) == s and int(khong[-1]) == s + n_am - 1,
                 f"câu {i}: đoạn bị che không liền hoặc lệch chỗ cắt")

    # c) loss decoder: estimator thấy cả câu, nên kiểm ngay ở compute_loss bằng hook. Giữ nguyên dự đoán của estimator,
    #    đổi mel đích trong đoạn bị che; rồi đổi dự đoán trong đoạn bị che: loss phải y hệt. Đối chứng: đổi ngoài đoạn.
    y_mask = sequence_mask(b["y_lengths"], n_y).unsqueeze(1).float()
    doan = (1 - lm) * y_mask                            # 1 trong đoạn audio mẫu của câu có dùng audio mẫu
    g = torch.Generator().manual_seed(32)
    mu = torch.randn(n_b, model.n_feats, n_y, generator=g) * y_mask
    spk = model.spk_emb(b["spks"]).detach()
    est, luu = model.decoder.estimator, {}

    def loss_dec(y, thay=None):
        h = est.register_forward_hook(lambda mod, inp, out: luu.__setitem__("E", out.detach().clone()) if thay is None
                                      else thay)
        try:
            torch.manual_seed(33)
            with torch.no_grad():
                return model.decoder.compute_loss(x1=y, mask=y_mask, mu=mu, spks=spk, loss_mask=lm)[0]
        finally:
            h.remove()

    l_goc = loss_dec(b["y"])
    e_goc = luu["E"]
    y_doi = b["y"] + doan * torch.randn(b["y"].shape, generator=g) * 5
    l_dich = loss_dec(y_doi, thay=e_goc)
    l_du_doan = loss_dec(b["y"], thay=e_goc + doan * torch.randn(e_goc.shape, generator=g) * 5)
    l_ngoai = loss_dec(b["y"], thay=e_goc + lm * 0.1)
    phai(torch.equal(l_goc, l_dich), f"loss decoder đổi khi đổi mel đích trong đoạn bị che: {l_goc} -> {l_dich}")
    phai(torch.equal(l_goc, l_du_doan), f"loss decoder đổi khi đổi dự đoán trong đoạn bị che: {l_goc} -> {l_du_doan}")
    phai(not torch.equal(l_goc, l_ngoai), "đối chứng: đổi dự đoán ngoài đoạn bị che mà loss decoder không đổi")
    seen = {}
    goc_cl = model.decoder.compute_loss
    model.decoder.compute_loss = lambda **kw: (seen.update(kw), goc_cl(**kw))[1]
    try:
        torch.manual_seed(31)
        with torch.no_grad():
            _forward(model, b)
    finally:
        del model.decoder.compute_loss
    phai(torch.equal(seen.get("loss_mask"), lm) and torch.equal(seen["mask"], y_mask),
         "forward phải đưa loss_mask cho loss decoder và mask cả câu cho estimator")

    # d) prior loss qua forward: độ dài lấy sẵn (bỏ MAS) và audio mẫu giữ nguyên, chỉ đổi mel trong đoạn bị che
    dur_tok = attn.sum(-1)
    torch.manual_seed(34)
    cat_san = model._cat_audio_mau(b["y"], b["y_lengths"])
    doan_d = torch.zeros_like(y_mask)
    for i in range(n_b):
        if cat_san[1][i]:
            doan_d[i, 0, int(cat_san[2][i]): int(cat_san[2][i]) + n_am] = 1
    model._cat_audio_mau = lambda y, y_lengths: cat_san
    model.use_precomputed_durations = True
    try:
        kq = []
        for yy in (b["y"], b["y"] + doan_d * torch.randn(b["y"].shape, generator=g) * 5):
            torch.manual_seed(35)
            with torch.no_grad():
                kq.append(model(x=b["x"], x_lengths=b["x_lengths"], y=yy, y_lengths=b["y_lengths"], spks=b["spks"],
                                durations=dur_tok))
    finally:
        del model._cat_audio_mau
        model.use_precomputed_durations = False
    phai(torch.equal(kq[0][1], kq[1][1]), f"prior loss đổi khi đổi mel trong đoạn bị che: {kq[0][1]} -> {kq[1][1]}")
    phai(torch.equal(kq[0][0], kq[1][0]), "loss độ dài đổi khi đổi mel trong đoạn bị che (độ dài lấy sẵn)")
    return (f"bộ cắt đúng chỗ, phủ hết vị trí; tổng mask = độ dài − {n_am} ở câu ≥ {nguong} khung, = độ dài ở câu "
            f"ngắn; MAS phủ cả câu; đổi mel đích hoặc dự đoán trong đoạn bị che: loss decoder y hệt (đối chứng ngoài "
            f"đoạn thì đổi); prior loss y hệt (loss decoder qua forward đổi {kq[0][2]:.4f} -> {kq[1][2]:.4f} vì "
            f"estimator thấy cả câu, đúng thiết kế)")


def kt_4_ti_le_bo(model, args):
    """Kiểm thử 4: tỉ lệ bỏ trên 10 000 lần rút khớp cấu hình (sai lệch < 1 điểm %); eval() không bỏ gì;
    forward áp đúng các quyết định (ID rỗng vào bảng ID, mask audio mẫu, mu của decoder = 0)."""
    c = model.audio_mau_cfg
    model.train()
    torch.manual_seed(40)
    bo_id, bo_am, bo_mu = model._rut_bo(10_000, torch.device("cpu"))
    ti_le = {"ID": (bo_id, c.p_bo_id), "audio mẫu": (bo_am, c.p_bo_audio_mau), "mu": (bo_mu, c.p_bo_mu)}
    dong = []
    for ten, (bo, p) in ti_le.items():
        r = bo.float().mean().item()
        phai(abs(r - p) < 0.01, f"tỉ lệ bỏ {ten} {r:.4f}, cấu hình {p}")
        dong.append(f"{ten} {100 * r:.2f} % (cấu hình {100 * p:g} %)")
    co_id, co_am = ~bo_id, ~bo_am
    for ten, mask, p in (("cả hai", co_id & co_am, (1 - c.p_bo_id) * (1 - c.p_bo_audio_mau)),
                         ("chỉ audio mẫu", bo_id & co_am, c.p_bo_id * (1 - c.p_bo_audio_mau)),
                         ("chỉ ID", co_id & bo_am, (1 - c.p_bo_id) * c.p_bo_audio_mau),
                         ("không gì", bo_id & bo_am, c.p_bo_id * c.p_bo_audio_mau)):
        r = mask.float().mean().item()
        phai(abs(r - p) < 0.01, f"tỉ lệ {ten} {r:.4f}, kỳ vọng {p:.4f}")
    model.eval()
    phai(not any(t.any() for t in model._rut_bo(10_000, torch.device("cpu"))), "eval() vẫn bỏ")

    # forward áp quyết định: 16 câu đủ dài, theo dõi đầu vào bảng ID, mask audio mẫu của encoder, mu của decoder
    b = batch_gia([(60, 400)] * 16, list(range(100, 116)))
    vao = {}
    h1 = model.spk_emb.register_forward_hook(lambda mod, inp, out: vao.__setitem__("id", inp[0].clone()))
    h2 = model.encoder.register_forward_pre_hook(lambda mod, inp: vao.__setitem__("am_mask", inp[4]))
    goc_cl = model.decoder.compute_loss
    model.decoder.compute_loss = lambda **kw: (vao.__setitem__("mu", kw["mu"].detach()), goc_cl(**kw))[1]
    try:
        for che_do in ("train", "eval"):
            getattr(model, che_do)()
            torch.manual_seed(41)
            with torch.no_grad():
                _forward(model, b)
            tt = model.audio_mau_lan_cuoi
            phai(torch.equal(vao["id"], torch.where(tt["bo_id"], torch.full_like(b["spks"], c.id_rong), b["spks"])),
                 f"[{che_do}] ID vào bảng không khớp quyết định bỏ ID")
            phai(torch.equal(vao["am_mask"][:, 0, 0] > 0, tt["dung_audio_mau"]) and
                 torch.equal(tt["dung_audio_mau"], tt["du_dai"] & ~tt["bo_audio_mau"]),
                 f"[{che_do}] mask audio mẫu không khớp quyết định bỏ")
            mu0 = vao["mu"].flatten(1).abs().amax(1) == 0
            phai(torch.equal(mu0, tt["bo_mu"]), f"[{che_do}] mu của decoder = 0 không khớp quyết định bỏ mu")
            n_lm = tt["loss_mask"].sum((1, 2)).long()
            phai(torch.equal(n_lm, b["y_lengths"] - c.so_khung * tt["dung_audio_mau"].long()),
                 f"[{che_do}] câu bị bỏ audio mẫu phải tính loss trên cả câu")
            if che_do == "train":
                phai(tt["bo_id"].any() and tt["bo_audio_mau"].any() and (~tt["bo_id"]).any(),
                     "16 câu mà không có câu nào bị bỏ (seed?)")
                so_train = (int(tt["bo_id"].sum()), int(tt["bo_audio_mau"].sum()), int(tt["bo_mu"].sum()))
            else:
                phai(not (tt["bo_id"].any() or tt["bo_audio_mau"].any() or tt["bo_mu"].any()), "eval mà forward vẫn bỏ")
    finally:
        h1.remove()
        h2.remove()
        del model.decoder.compute_loss
    return (f"10 000 lần rút: {', '.join(dong)}; tỉ lệ ghép (cả hai / chỉ audio mẫu / chỉ ID / không gì) lệch < 1 "
            f"điểm; eval() không bỏ; forward áp đúng quyết định (train, 16 câu: bỏ ID {so_train[0]}, audio mẫu "
            f"{so_train[1]}, mu {so_train[2]}; eval: không bỏ)")


def kt_5_sinh(model, args):
    """Kiểm thử 5: ba chế độ sinh chạy được, đúng kích thước; chế độ audio dùng đúng ID rỗng; ảnh validation."""
    c = model.audio_mau_cfg
    model.eval()
    b = batch_gia(BATCH_LAI[:2], SPKS_LAI[:2])
    g = torch.Generator().manual_seed(50)
    am = torch.randn(1, model.n_feats, c.so_khung, generator=g)
    ids = []
    h = model.spk_emb.register_forward_hook(lambda mod, inp, out: ids.append(inp[0].clone()))
    mel, dong = {}, []
    try:
        for che_do, spks, a in (("id_audio", b["spks"], am), ("id", b["spks"], None), ("audio", None, am)):
            ids.clear()
            out = model.synthesise(b["x"], b["x_lengths"], n_timesteps=4, temperature=0.0, spks=spks, audio_mau=a)
            n_t = int(out["mel_lengths"].max())
            phai(out["mel"].shape == (2, model.n_feats, n_t) and out["encoder_outputs"].shape == out["mel"].shape and
                 out["decoder_outputs"].shape == out["mel"].shape, f"[{che_do}] kích thước mel {tuple(out['mel'].shape)}")
            phai(out["attn"].shape[:3] == (2, 1, b["x"].shape[1]) and torch.isfinite(out["mel"]).all(),
                 f"[{che_do}] attn {tuple(out['attn'].shape)} hoặc mel không hữu hạn")
            ky_vong = torch.full_like(b["spks"], c.id_rong) if che_do == "audio" else b["spks"]
            phai(len(ids) == 1 and torch.equal(ids[0], ky_vong), f"[{che_do}] ID vào bảng {ids}, cần {ky_vong.tolist()}")
            mel[che_do] = out["mel"]
            dong.append(f"{che_do} {tuple(out['mel'].shape)}")
        out = model.synthesise(b["x"], b["x_lengths"], n_timesteps=4, temperature=0.0, spks=b["spks"], audio_mau=am)
        phai(torch.equal(out["mel"], mel["id_audio"]), "temperature 0 mà hai lần sinh khác nhau")
    finally:
        h.remove()
    phai(not torch.equal(mel["id_audio"], mel["id"]), "audio mẫu không ảnh hưởng mel sinh ra")

    # synthesise_rounded của công cụ sinh (synth_checkpoints.py, app.py): ba chế độ, cùng ID vào bảng như synthesise
    from tools_vi.synth_checkpoints import synthesise_rounded

    h = model.spk_emb.register_forward_hook(lambda mod, inp, out: ids.append(inp[0].clone()))
    try:
        for che_do, spks, a in (("id_audio", b["spks"], am), ("id", b["spks"], None), ("audio", None, am)):
            ids.clear()
            out = synthesise_rounded(model, b["x"], b["x_lengths"], 4, 0.0, spks, 1.0, audio_mau=a)
            ky_vong = torch.full_like(b["spks"], c.id_rong) if che_do == "audio" else b["spks"]
            phai(out["mel"].shape[:2] == (2, model.n_feats) and out["mel"].shape[2] == int(out["mel_lengths"].max())
                 and torch.equal(ids[0], ky_vong), f"[rounded {che_do}] mel {tuple(out['mel'].shape)} ID {ids}")
    finally:
        h.remove()

    # doc_audio_mau trên tín hiệu tổng hợp: 44,1 kHz stereo, 1,5 s lặng + 4 s "tiếng" + 1 s lặng
    from tools_vi.audio_mau import HOP, SR, doc_audio_mau, doc_audio_mau_cho

    rng = np.random.default_rng(0)
    sr0 = 44100
    t = np.arange(int(4.0 * sr0)) / sr0
    tieng = (0.3 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t)) +
             0.05 * rng.standard_normal(t.size))
    sig = np.concatenate([1e-4 * rng.standard_normal(int(1.5 * sr0)), tieng, 1e-4 * rng.standard_normal(sr0)])
    stereo = np.stack([sig, 0.9 * sig], axis=1).astype(np.float32)
    mel_am, tt = doc_audio_mau_cho(model, (sr0, stereo))
    phai(tuple(mel_am.shape) == (model.n_feats, c.so_khung) and not tt["ngan"], f"audio mẫu {tuple(mel_am.shape)}")
    phai(1.45 <= tt["bat_dau_giay"] and tt["bat_dau_giay"] + c.so_khung * HOP / SR <= 5.55 and tt["ti_le_tieng_noi"] > 0.95,
         f"cửa sổ audio mẫu phải nằm trong 1,5–5,5 s có tiếng: {tt}")
    mel_raw, _ = doc_audio_mau((sr0, stereo), 0.0, 1.0, c.so_khung)
    phai(torch.allclose(mel_am, (mel_raw - float(model.mel_mean)) / float(model.mel_std), atol=1e-5),
         "chuẩn hóa audio mẫu phải dùng mel_mean/mel_std của mô hình")
    ngan, tt2 = doc_audio_mau((SR, (0.3 * np.sin(2 * np.pi * 200 * np.arange(SR) / SR)).astype(np.float32)), 0.0, 1.0)
    phai(tt2["ngan"] and ngan.shape[1] < c.so_khung, "audio 1 s phải báo ngắn")
    out = model.synthesise(b["x"][:1], b["x_lengths"][:1], n_timesteps=2, temperature=0.0, spks=None,
                           audio_mau=mel_am)
    phai(torch.isfinite(out["mel"]).all(), "sinh với audio mẫu đọc từ tín hiệu lỗi")

    # ảnh validation: on_validation_end với trainer/logger giả, phải sinh ở chế độ id_audio (3 s đầu của câu val)
    class _Exp:
        def __init__(self):
            self.anh = []

        def add_image(self, ten, anh, buoc, dataformats=None):
            self.anh.append(ten)

    class _Trainer:
        is_global_zero, current_epoch = True, 0

        def __init__(self, batch):
            self.val_dataloaders = [batch]
            self.logger = type("L", (), {"experiment": _Exp()})()

    bv = batch_gia([(60, 400), (30, 200)], [3, 6])
    goi = []
    goc_synth = model.synthesise
    model.synthesise = lambda *a, **k: (goi.append(k), goc_synth(*a, **k))[1]
    tr = _Trainer(bv)
    model._trainer = tr
    try:
        model.on_validation_end()
    finally:
        del model.synthesise
        model._trainer = None
    phai(len(goi) == 2 and torch.equal(goi[0].get("audio_mau"), bv["y"][0:1, :, : c.so_khung]) and
         "audio_mau" not in goi[1], "on_validation_end: câu đủ dài phải sinh với audio mẫu = 3 s đầu, câu ngắn thì không")
    anh = tr.logger.experiment.anh
    phai(len(anh) == 8 and "generated_dec/0" in anh and "alignment/1" in anh, f"ảnh validation: {anh}")
    return (f"{', '.join(dong)}; chế độ audio đưa ID {c.id_rong} vào bảng ID (cả synthesise_rounded); temperature 0 "
            f"tất định; audio mẫu làm đổi mel; doc_audio_mau chọn {tt['bat_dau_giay']:.2f}–"
            f"{tt['bat_dau_giay'] + c.so_khung * HOP / SR:.2f} s trong vùng có tiếng 1,5–5,5 s (44,1 kHz stereo); "
            f"on_validation_end ghi {len(anh)} ảnh, sinh ở chế độ id_audio với 3 s đầu của câu val")


def kt_6_train(model, args):
    """Kiểm thử 6: 50 bước train trên batch giả, cờ bật: loss giảm, không NaN, gradient tới lớp chiếu audio mẫu.
    Chạy trên bản sao để không đổi trọng số của các kiểm thử khác."""
    import copy

    m = copy.deepcopy(model)
    m.train()
    opt = m.configure_optimizers()["optimizer"]
    b = batch_gia([(60, 400), (45, 300), (50, 360)], [105, 3, 1023])
    torch.manual_seed(60)
    tong, gn, n_dung = [], [], 0
    for buoc in range(50):
        opt.zero_grad(set_to_none=True)
        dur, prior, diff, _ = _forward(m, b)
        loss = dur + prior + diff
        phai(bool(torch.isfinite(loss)), f"bước {buoc}: loss {loss.item()}")
        loss.backward()
        if m.audio_mau_lan_cuoi["dung_audio_mau"].any():
            n_dung += 1
            gn.append(m.encoder.audio_mau_proj.weight.grad.norm().item())
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)     # trainer.gradient_clip_val của configs/trainer
        opt.step()
        tong.append([loss.item(), dur.item(), prior.item(), diff.item()])
    t = np.array(tong)
    dau, cuoi = t[:10].mean(0), t[-10:].mean(0)
    phai(all(torch.isfinite(p).all() for p in m.parameters()), "trọng số không hữu hạn sau 50 bước")
    phai(cuoi[0] < dau[0], f"loss không giảm: 10 bước đầu {dau[0]:.4f}, 10 bước cuối {cuoi[0]:.4f}")
    phai(n_dung > 0 and min(gn) > 0, f"gradient lớp chiếu audio mẫu: {n_dung} bước có audio mẫu, nhỏ nhất "
                                     f"{min(gn) if gn else float('nan')}")
    return (f"loss tổng 10 bước đầu {dau[0]:.3f} -> 10 bước cuối {cuoi[0]:.3f} (dur {dau[1]:.3f} -> {cuoi[1]:.3f}, "
            f"prior {dau[2]:.3f} -> {cuoi[2]:.3f}, diff {dau[3]:.3f} -> {cuoi[3]:.3f}); không NaN; {n_dung}/50 bước có "
            f"audio mẫu, chuẩn gradient lớp chiếu {min(gn):.2e}–{max(gn):.2e}")


def kt_3_ma_hoa(model, args):
    """Bước 3 + kiểm thử 3: kích thước với batch câu dài/ngắn; audio mẫu bị che thì đổi nội dung không đổi mu."""
    b = batch_gia(BATCH_LAI, SPKS_LAI)
    n_b, n_x, n_am = len(BATCH_LAI), b["x"].shape[1], model.audio_mau_cfg.so_khung
    c_enc = model.encoder.encoder.hidden_channels
    g = torch.Generator().manual_seed(21)
    am = torch.randn(n_b, model.n_feats, n_am, generator=g)
    m = torch.ones(n_b, 1, n_am)
    m[1], m[3] = 0, 0                                   # câu 1 và 3: audio mẫu bị che
    enc = model.encoder

    def chay(a, mask, seed=5):
        torch.manual_seed(seed)
        with torch.no_grad():
            return enc(b["x"], b["x_lengths"], model.spk_emb(b["spks"]), a, mask)

    for che_do in ("eval", "train"):
        getattr(model, che_do)()
        mu, logw, xm, ra = chay(am, m)
        phai(mu.shape == (n_b, model.n_feats, n_x) and logw.shape == (n_b, 1, n_x) and xm.shape == (n_b, 1, n_x),
             f"kích thước mu {tuple(mu.shape)} logw {tuple(logw.shape)}")
        phai(ra is not None and ra[0].shape == (n_b, c_enc, n_am) and ra[1].shape == (n_b, 1, n_am),
             "đầu ra trên đoạn audio mẫu sai kích thước")
        phai(torch.equal(ra[1], m), "mask trả về khác mask đưa vào")
        phai((mu * (1 - xm)).abs().max().item() == 0 and (logw * (1 - xm)).abs().max().item() == 0,
             "mu/logw khác 0 ở phần đệm")
        am2 = am.clone()
        am2[1] = torch.randn(model.n_feats, n_am, generator=g) * 10
        am2[3] = 1e3
        mu2, logw2, _, ra2 = chay(am2, m)
        phai(torch.equal(mu, mu2) and torch.equal(logw, logw2), f"[{che_do}] audio mẫu bị che vẫn làm đổi mu/logw")
        am3 = am.clone()
        am3[0] = torch.randn(model.n_feats, n_am, generator=g)
        mu3, *_ = chay(am3, m)
        phai(not torch.equal(mu3[0], mu[0]), f"[{che_do}] audio mẫu không bị che mà không ảnh hưởng mu")
        phai(torch.equal(mu3[1:], mu[1:]), f"[{che_do}] đổi audio mẫu câu 0 làm đổi câu khác")

    model.eval()
    mu_che, logw_che, *_ = chay(am, torch.zeros(n_b, 1, n_am))
    mu_khong, logw_khong, _, ra_khong = chay(None, None)
    lech = max((mu_che - mu_khong).abs().max().item(), (logw_che - logw_khong).abs().max().item())
    phai(ra_khong is None and lech < 1e-3, f"che hết audio mẫu và không đưa audio mẫu lệch nhau {lech:.2e}")

    model.train()
    for mask, can_grad in ((m, True), (torch.zeros(n_b, 1, n_am), False)):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(5)
        mu, logw, _, ra = enc(b["x"], b["x_lengths"], model.spk_emb(b["spks"]), am, mask)
        (mu.pow(2).sum() + ra[0].pow(2).sum()).backward()
        gn = enc.audio_mau_proj.weight.grad.norm().item()
        phai((gn > 0) == can_grad, f"gradient lớp chiếu audio mẫu {gn:.3e} (mask {'có' if can_grad else 'che hết'})")
        if not can_grad:
            phai(enc.doan_emb.weight.grad[0].abs().max().item() == 0, "che hết mà embedding đoạn audio mẫu có gradient")
    model.zero_grad(set_to_none=True)
    return (f"kích thước đúng ({n_b} câu, {n_x} ký hiệu, audio mẫu {n_am} khung, encoder {c_enc} kênh); che thì đổi "
            f"nội dung không đổi mu (eval và train); che hết ≈ không đưa (lệch {lech:.1e}, do RoPE ở vị trí lệch "
            f"{n_am}); gradient tới lớp chiếu khi không che, bằng 0 khi che hết")


N_BUOC_CFG, TEMP_CFG = 4, 0.667     # kiểm thử 7, 8: temperature > 0 để nhiễu ban đầu có tác dụng (hai nhánh CFG chung nhiễu)


def _sinh_dem(m, b, goi, rounded, spks, a, **kw):
    """Sinh một lần (seed SEED_EVAL) bằng synthesise hoặc synthesise_rounded. Trả về (kết quả, số lần gọi estimator đếm
    qua danh sách `goi` mà hook của estimator ghi vào; 0 khi không gắn hook)."""
    from tools_vi.synth_checkpoints import synthesise_rounded

    torch.manual_seed(SEED_EVAL)
    goi.clear()
    if rounded:
        out = synthesise_rounded(m, b["x"], b["x_lengths"], N_BUOC_CFG, TEMP_CFG, spks, 1.0, audio_mau=a, **kw)
    else:
        out = m.synthesise(b["x"], b["x_lengths"], n_timesteps=N_BUOC_CFG, temperature=TEMP_CFG, spks=spks, audio_mau=a,
                           **kw)
    return out, len(goi)


def _kiem_cfg(model):
    """Phần a)–d) của kiểm thử 7 trên một mô hình bật cờ audio mẫu, có hoặc không có sửa đổi A (kiểm thử 8 gọi lại trên
    mô hình có A). Hỏng thì ném Hong."""
    import torch.nn.functional as F

    from matcha.models.matcha_tts import CFG_KIEU
    from matcha.utils.model import denormalize, fix_len_compatibility, sequence_mask

    c = model.audio_mau_cfg
    model.eval()
    b = batch_gia(BATCH_LAI[:2], SPKS_LAI[:2])
    am = torch.randn(1, model.n_feats, c.so_khung, generator=torch.Generator().manual_seed(70))
    n_buoc, temp, goi = N_BUOC_CFG, TEMP_CFG, []

    def sinh(rounded, spks, a, **kw):
        return _sinh_dem(model, b, goi, rounded, spks, a, **kw)

    che_do_list = (("id_audio", b["spks"], am), ("id", b["spks"], None), ("audio", None, am))
    h = model.decoder.estimator.register_forward_hook(lambda mod, inp, out: goi.append(1))
    try:
        for rounded in (False, True):                                   # a), b)
            ham = "synthesise_rounded" if rounded else "synthesise"
            for che_do, spks, a in che_do_list:
                goc, n_goc = sinh(rounded, spks, a)
                phai(n_goc == n_buoc, f"[{ham}, {che_do}] không CFG mà estimator gọi {n_goc} lần, cần {n_buoc}")
                for kieu in CFG_KIEU:
                    moi, n_moi = sinh(rounded, spks, a, cfg_w=1.0, cfg_kieu=kieu)
                    phai(torch.equal(moi["mel"], goc["mel"]) and n_moi == n_buoc,
                         f"[{ham}, {che_do}, {kieu}] cfg_w = 1 khác không CFG (estimator {n_moi} lần)")
                    hai, n_hai = sinh(rounded, spks, a, cfg_w=2.0, cfg_kieu=kieu)
                    phai(n_hai == 2 * n_buoc, f"[{ham}, {che_do}, {kieu}] cfg_w = 2: estimator {n_hai} lần")
                    phai(torch.equal(hai["mel_lengths"], goc["mel_lengths"]) and torch.isfinite(hai["mel"]).all() and
                         not torch.equal(hai["mel"], goc["mel"]), f"[{ham}, {che_do}, {kieu}] cfg_w = 2: độ dài đổi, "
                         "mel không hữu hạn hoặc không khác bản không CFG")
        for che_do, spks, a in che_do_list:                             # c), d)
            goc, _ = sinh(False, spks, a)
            n_t = int(goc["mel_lengths"].max())
            n_t_ = fix_len_compatibility(n_t)          # synthesise giải ODE trên n_t_ khung rồi mới cắt về n_t
            y_mask = sequence_mask(goc["mel_lengths"], n_t_).unsqueeze(1).to(goc["encoder_outputs"].dtype)
            attn = F.pad(goc["attn"], (0, n_t_ - goc["attn"].shape[-1]))
            # mu_y dựng lại theo đúng BỐ CỤC BỘ NHỚ của synthesise, nơi mu_y = matmul(...).transpose(1, 2) (bộ nhớ theo
            # [B, T, n_feats]). Bố cục quyết định hai thứ phải y hệt synthesise: nhiễu ban đầu (randn_like sinh số theo bố
            # cục; hai nhánh CFG dùng chung nhiễu rút từ mu_y của nhánh có điều kiện, nên bản đối chứng cũng rút từ mu_y,
            # không từ mu của nhánh không điều kiện) và thứ tự cộng khi lấy trung bình ở mu_tb (khác thứ tự thì lệch bit cuối).
            mu_y = F.pad(goc["encoder_outputs"], (0, n_t_ - goc["encoder_outputs"].shape[-1]))
            mu_y = mu_y.transpose(1, 2).contiguous().transpose(1, 2)
            emb = model.spk_emb(torch.full_like(b["spks"], c.id_rong) if spks is None else spks)
            emb_rong = model.spk_emb(torch.full_like(b["spks"], c.id_rong))
            with torch.inference_mode():               # vector giọng nhánh có điều kiện (sửa đổi A), tính như synthesise
                s_id, a_sinh = model.chuan_bi_sinh(b["x"], spks, a)
                e_sinh = model.spk_emb(s_id.long())
                giong = model.vector_giong(e_sinh, model.encoder(b["x"], b["x_lengths"], e_sinh, a_sinh)[3])
            for kieu in CFG_KIEU:
                ra, _ = sinh(False, spks, a, cfg_w=0.0, cfg_kieu=kieu)
                with torch.inference_mode():
                    mu_k, spks_k, giong_k = model.nhanh_khong_dieu_kien(kieu, b["x"], b["x_lengths"], attn, y_mask, mu_y,
                                                                        emb, giong)
                    torch.manual_seed(SEED_EVAL)
                    z = torch.randn_like(mu_y) * temp
                    dec = model.decoder.solve_euler(z, torch.linspace(0, 1, n_buoc + 1), mu_k, y_mask, spks_k, None,
                                                    giong=giong_k)[:, :, :n_t]
                ky_vong = denormalize(dec, model.mel_mean, model.mel_std)
                phai(ra["mel"].shape == ky_vong.shape and torch.equal(ra["mel"], ky_vong),
                     f"[{che_do}, {kieu}] cfg_w = 0 khác mel sinh riêng từ nhánh không điều kiện")
                phai(mu_k.shape == mu_y.shape and (mu_k * (1 - y_mask)).abs().max().item() == 0,
                     f"[{che_do}, {kieu}] mu nhánh không điều kiện sai kích thước hoặc khác 0 ở khung đệm")
                if kieu == "giong":
                    with torch.inference_mode():
                        mu_x = model.encoder(b["x"], b["x_lengths"], emb_rong, None)[0]
                    mu_ref = torch.matmul(attn.squeeze(1).transpose(1, 2), mu_x.transpose(1, 2)).transpose(1, 2)
                    phai(torch.equal(spks_k, emb_rong) and torch.equal(mu_k, mu_ref),
                         f"[{che_do}] giong: phải là ID rỗng và mu của encoder không audio mẫu")
                elif kieu == "tat_ca":
                    phai(torch.equal(spks_k, emb_rong) and mu_k.abs().max().item() == 0,
                         f"[{che_do}] tat_ca: phải là ID rỗng và mu = 0")
                else:
                    tb = (mu_y * y_mask).sum(-1, keepdim=True) / y_mask.sum(-1, keepdim=True)
                    phai(torch.equal(spks_k, emb) and torch.allclose(mu_k, tb * y_mask, atol=1e-6) and
                         torch.equal(mu_k * y_mask, mu_k[:, :, :1] * y_mask),
                         f"[{che_do}] mu_tb: phải giữ giọng và là trung bình theo thời gian, hằng trên các khung có tiếng")
                if giong is None:                                       # sửa đổi A
                    phai(giong_k is None, f"[{che_do}, {kieu}] mô hình không có A mà nhánh không điều kiện có vector giọng")
                elif kieu == "mu_tb":
                    phai(torch.equal(giong_k, giong), f"[{che_do}] mu_tb: vector giọng phải giữ nguyên")
                else:
                    d_id = emb_rong.shape[1]
                    phai(torch.equal(giong_k[:, :d_id], emb_rong) and giong_k[:, d_id:].abs().max().item() == 0,
                         f"[{che_do}, {kieu}] vector giọng của nhánh không điều kiện phải là [ID rỗng ; 0]")
        try:
            model.nhanh_khong_dieu_kien("la", b["x"], b["x_lengths"], attn, y_mask, mu_y, emb, giong)
            phai(False, "cfg_kieu lạ mà không báo lỗi")
        except ValueError:
            pass
    finally:
        h.remove()


def kt_7_cfg(model, args):
    """Kiểm thử 7 (sửa đổi B: CFG khi sinh, docs/KE_HOACH_KHOA_LUAN.md mục 3.2):
    a) cfg_w = 1 y hệt không CFG, ở synthesise và synthesise_rounded, ba chế độ, ba kiểu nhánh; estimator gọi n lần.
    b) cfg_w = 2 gọi estimator 2n lần, đổi mel, giữ độ dài.
    c) cfg_w = 0 cho đúng mel sinh RIÊNG từ nhánh không điều kiện (cùng nhiễu): nối dây đúng, công thức đúng.
    d) Đầu vào nhánh không điều kiện: giong = ID rỗng + mu của encoder không audio mẫu; tat_ca = mu 0 + ID rỗng;
       mu_tb = trung bình theo thời gian trên y_mask, giữ giọng. Kiểu lạ báo lỗi.
    e) Mô hình tắt cờ (như checkpoint cũ): giong, tat_ca báo lỗi; mu_tb chạy được."""
    from matcha.models.matcha_tts import CFG_KIEU
    from tools_vi.synth_checkpoints import CFG_KIEU as CFG_KIEU_CONG_CU

    phai(tuple(CFG_KIEU_CONG_CU) == tuple(CFG_KIEU), f"CFG_KIEU của synth_checkpoints.py {CFG_KIEU_CONG_CU} khác {CFG_KIEU}")
    _kiem_cfg(model)                                                    # a) - d)
    n_buoc, goi = N_BUOC_CFG, []

    tat, _ = dung_mo_hinh([])                                           # e) như checkpoint cũ: cờ tắt, 16 ID
    tat.eval()
    b = batch_gia(BATCH_MOC, SPKS_MOC)
    h = tat.decoder.estimator.register_forward_hook(lambda mod, inp, out: goi.append(1))
    try:
        for kieu in ("giong", "tat_ca"):
            try:
                _sinh_dem(tat, b, goi, False, b["spks"], None, cfg_w=2.0, cfg_kieu=kieu)
                phai(False, f"mô hình tắt cờ mà cfg_kieu {kieu} không báo lỗi")
            except ValueError:
                pass
        for rounded in (False, True):
            goc, _ = _sinh_dem(tat, b, goi, rounded, b["spks"], None)
            moi, _ = _sinh_dem(tat, b, goi, rounded, b["spks"], None, cfg_w=1.0, cfg_kieu="giong")
            tb, n_tb = _sinh_dem(tat, b, goi, rounded, b["spks"], None, cfg_w=2.0, cfg_kieu="mu_tb")
            phai(torch.equal(moi["mel"], goc["mel"]) and n_tb == 2 * n_buoc and torch.isfinite(tb["mel"]).all() and
                 not torch.equal(tb["mel"], goc["mel"]), f"mô hình tắt cờ ({'rounded' if rounded else 'synthesise'}): "
                 f"cfg_w = 1 khác không CFG, hoặc mu_tb không chạy đúng (estimator {n_tb} lần)")
    finally:
        h.remove()
    return (f"cfg_w = 1 y hệt không CFG (2 hàm × 3 chế độ × 3 kiểu, estimator {n_buoc} lần); cfg_w = 2 gọi "
            f"{2 * n_buoc} lần, đổi mel, giữ độ dài; cfg_w = 0 = sinh riêng từ nhánh không điều kiện (3 chế độ × 3 kiểu); "
            f"đầu vào giong / tat_ca / mu_tb đúng; mô hình tắt cờ chỉ nhận mu_tb")


# Kiểm thử 8: mô hình bật cả audio mẫu lẫn sửa đổi A (vector giọng vào mọi khối decoder)
OVR_A = [*OVR_BAT, "model.giong_moi_khoi.bat=true"]


def kt_8_giong_moi_khoi(model, args):
    """Kiểm thử 8 (sửa đổi A, bước 12: vector giọng vào mọi khối decoder, docs/KE_HOACH_KHOA_LUAN.md mục 3.2):
    a) Bật cờ chỉ thêm 4 tensor của MLP, lớp cuối = 0; cùng seed thì mọi tensor gốc y hệt mô hình tắt cờ. A mà không có
       nhánh audio mẫu, hoặc khóa lạ: báo lỗi. Decoder có A mà thiếu vector giọng, hoặc không có A mà nhận: báo lỗi.
    b) Khởi tạo 0 = mô hình nền: loss train và eval y hệt từng bit; sinh 1 câu y hệt (3 chế độ, synthesise và
       synthesise_rounded); 2 câu chỉ lệch ở bit cuối (time embedding [1, 1024] thành [2, 1024] khi cộng vector giọng nên
       phép nhân ma trận sau đó khác kích thước). Gradient bước đầu: lớp cuối có, lớp đầu bằng 0 (vì lớp cuối = 0).
    c) vector_giong = [ID ; trung bình đầu ra encoder trên khung audio mẫu được dùng], phần audio mẫu = 0 khi không có,
       bị che hoặc bỏ mu; forward khi train áp đúng cả 8 tổ hợp bỏ ID / audio mẫu / mu.
    d) Lớp cuối khác 0: đổi vector giọng thì đổi đầu ra estimator; a)–d) của kiểm thử 7 đạt trên mô hình có A, nhánh không
       điều kiện dùng [ID rỗng ; 0] (giong, tat_ca), giữ vector giọng (mu_tb).
    e) init_weights: checkpoint mô hình nền (không có A) nạp vào mô hình có A: tensor gốc chép đúng, A giữ khởi tạo, sinh 1
       câu y hệt mô hình nền; thừa khóa, thiếu khóa gốc, thiếu một phần A: dừng. Checkpoint có A nạp đủ (tinh chỉnh tiếp).
       load_from_checkpoint: checkpoint có A ra mô hình có A; checkpoint không có khóa giong_moi_khoi (như mô hình nền
       pho_nen) ra mô hình tắt cờ.
    f) 20 bước train từ khởi tạo 0: loss hữu hạn, lớp cuối rời 0, lớp đầu có gradient từ bước 2."""
    import contextlib
    import copy
    import io
    import tempfile

    import lightning

    from matcha.models.matcha_tts import MatchaTTS
    from tools_vi.init_weights import TIEN_TO_A, InitWeights

    c = model.audio_mau_cfg
    ma, _ = dung_mo_hinh([*OVR_A, *args.override])      # cùng SEED_INIT với `model` (mô hình tắt A của lenh_kiem)
    est = ma.decoder.estimator
    mlp = est.giong_mlp
    d_id, d_am = model.spk_emb_dim, model.encoder.encoder.hidden_channels
    d_t = est.time_mlp.linear_2.out_features
    g = torch.Generator().manual_seed(80)
    x_t, mu_t = torch.randn(2, model.n_feats, 64, generator=g), torch.randn(2, model.n_feats, 64, generator=g)
    msk, t_ = torch.ones(2, 1, 64), torch.tensor(0.5)
    with torch.no_grad():
        emb2 = ma.spk_emb(torch.tensor([3, c.id_rong]))
    v1 = torch.cat([emb2, torch.zeros(2, d_am)], 1)

    # a) cấu trúc, khởi tạo, cấu hình sai
    sd0, sd = model.state_dict(), ma.state_dict()
    them = sorted(set(sd) - set(sd0))
    n_ts = sum(p.numel() for p in mlp.parameters())
    phai(set(sd0) <= set(sd) and them == [TIEN_TO_A + k for k in ("0.bias", "0.weight", "2.bias", "2.weight")],
         f"bật A phải thêm đúng 4 tensor MLP {TIEN_TO_A}*, có {them}")
    phai(tuple(mlp[0].weight.shape) == (ma.giong_cfg.an, d_id + d_am) and tuple(mlp[2].weight.shape) == (d_t, ma.giong_cfg.an),
         f"kích thước MLP {tuple(mlp[0].weight.shape)}, {tuple(mlp[2].weight.shape)}")
    phai(mlp[2].weight.abs().max().item() == 0 and mlp[2].bias.abs().max().item() == 0 and
         mlp[0].weight.abs().max().item() > 0, "khởi tạo: lớp cuối MLP phải = 0, lớp đầu khác 0")
    phai(all(torch.equal(sd0[k], sd[k]) for k in sd0),
         "cùng seed mà tensor gốc khác mô hình tắt cờ (lớp của A phải tạo sau initialize_weights)")
    phai(model.decoder.estimator.giong_mlp is None and model.vector_giong(emb2, None) is None,
         "mô hình tắt cờ phải không có MLP và không có vector giọng")
    for ovr, ten, thong_bao in ((["model.giong_moi_khoi.bat=true"], "A mà không có nhánh audio mẫu", "cần model.audio_mau.bat"),
                                ([*OVR_A, "+model.giong_moi_khoi.la=1"], "khóa lạ trong giong_moi_khoi", "khóa không biết")):
        try:
            dung_mo_hinh(ovr)
        except Exception as e:  # noqa: BLE001  (Hydra bọc lỗi của hàm dựng trong InstantiationException)
            phai(thong_bao in str(e), f"{ten}: lỗi khác dự kiến {e!r}")
        else:
            phai(False, f"{ten}: không báo lỗi")
    for m_, gv, ten in ((est, None, "có A mà thiếu vector giọng"), (model.decoder.estimator, v1, "không có A mà nhận vector giọng")):
        try:
            with torch.no_grad():
                m_(x_t, msk, mu_t, t_, emb2, giong=gv)
            phai(False, f"decoder {ten}: không báo lỗi")
        except ValueError:
            pass

    # b) khởi tạo 0 = mô hình nền
    b = batch_gia(BATCH_LAI, SPKS_LAI)

    def ba_loss(m, che_do):
        getattr(m, che_do)()
        torch.manual_seed(SEED_TRAIN)
        with torch.no_grad():
            return _forward(m, b)[:3]

    for che_do in ("train", "eval"):
        l0, l1 = ba_loss(model, che_do), ba_loss(ma, che_do)
        phai(all(torch.equal(p, q) for p, q in zip(l0, l1)), f"[{che_do}] khởi tạo 0 mà loss khác mô hình nền: "
             f"{[float(p) for p in l0]} -> {[float(q) for q in l1]}")
    ma.train()
    ma.zero_grad(set_to_none=True)
    torch.manual_seed(SEED_TRAIN)
    sum(_forward(ma, b)[:3]).backward()
    g_dau, g_cuoi = mlp[0].weight.grad, mlp[2].weight.grad
    phai(g_cuoi is not None and g_cuoi.abs().max().item() > 0 and (g_dau is None or g_dau.abs().max().item() == 0),
         "gradient bước đầu: lớp cuối MLP phải có, lớp đầu phải bằng 0 (lớp cuối = 0)")
    ma.zero_grad(set_to_none=True)
    ma.eval()
    b2 = batch_gia(BATCH_LAI[:2], SPKS_LAI[:2])
    b1 = {k: v[:1] for k, v in b2.items()}
    am = torch.randn(1, model.n_feats, c.so_khung, generator=g)
    lech = 0.0
    for che_do, spks, a in (("id_audio", b2["spks"], am), ("id", b2["spks"], None), ("audio", None, am)):
        for bn in (b1, b2):
            sn = None if spks is None else spks[: bn["x"].shape[0]]
            for rounded in (False, True):
                o0, _ = _sinh_dem(model, bn, [], rounded, sn, a)
                o1, _ = _sinh_dem(ma, bn, [], rounded, sn, a)
                ham = "synthesise_rounded" if rounded else "synthesise"
                phai(o0["mel"].shape == o1["mel"].shape, f"[{che_do}, {ham}] khởi tạo 0 mà kích thước mel khác")
                if bn is b1:
                    phai(torch.equal(o0["mel"], o1["mel"]), f"[{che_do}, {ham}] khởi tạo 0 mà sinh 1 câu khác mô hình nền")
                else:
                    lech = max(lech, (o0["mel"] - o1["mel"]).abs().max().item())
    phai(lech < 1e-3, f"khởi tạo 0, 2 câu: mel lệch {lech:.2e} so với mô hình nền")

    # c) vector giọng, và forward áp đúng các quyết định bỏ
    n_am = c.so_khung
    with torch.no_grad():
        emb4 = ma.spk_emb(torch.tensor([3, 105, c.id_rong, 700]))
    hh, mm = torch.randn(4, d_am, n_am, generator=g), torch.ones(4, 1, n_am)
    mm[1], mm[2, :, 100:] = 0, 0
    v = ma.vector_giong(emb4, (hh, mm))
    phai(v.shape == (4, d_id + d_am) and torch.equal(v[:, :d_id], emb4), f"vector giọng {tuple(v.shape)}: phần ID sai")
    phai(torch.allclose(v[0, d_id:], hh[0].mean(-1), atol=1e-6) and v[1, d_id:].abs().max().item() == 0 and
         torch.allclose(v[2, d_id:], hh[2, :, :100].mean(-1), atol=1e-6),
         "phần audio mẫu phải là trung bình trên các khung được dùng, 0 khi che hết")
    v0 = ma.vector_giong(emb4, None)
    phai(torch.equal(v0[:, :d_id], emb4) and v0[:, d_id:].abs().max().item() == 0, "không có audio mẫu: phần audio mẫu phải 0")
    vb = ma.vector_giong(emb4, (hh, mm), torch.tensor([True, False, False, True]))
    phai(torch.equal(vb[:, :d_id], emb4) and vb[0, d_id:].abs().max().item() == 0 and vb[3, d_id:].abs().max().item() == 0
         and torch.equal(vb[2], v[2]), "bỏ mu: phần audio mẫu phải 0, phần ID giữ nguyên")
    b16 = batch_gia([(60, 400)] * 16, list(range(100, 116)))
    i16 = torch.arange(16)
    bo = ((i16 & 1) > 0, (i16 & 2) > 0, (i16 & 4) > 0)  # (bỏ ID, bỏ audio mẫu, bỏ mu): đủ 8 tổ hợp, mỗi tổ hợp 2 câu
    vao = {}
    goc_cl = ma.decoder.compute_loss
    ma.decoder.compute_loss = lambda **kw: (vao.update(kw), goc_cl(**kw))[1]
    h = ma.spk_emb.register_forward_hook(lambda mod, inp, out: vao.__setitem__("emb", out.detach().clone()))
    try:
        for che_do in ("train", "eval"):
            getattr(ma, che_do)()
            if che_do == "train":
                ma._rut_bo = lambda n, device: bo
            torch.manual_seed(81)
            try:
                with torch.no_grad():
                    _forward(ma, b16)
            finally:
                if "_rut_bo" in ma.__dict__:
                    del ma._rut_bo
            tt, vg = ma.audio_mau_lan_cuoi, vao["giong"]
            co_am = vg[:, d_id:].abs().amax(1) > 0
            phai(torch.equal(vg[:, :d_id], vao["emb"]), f"[{che_do}] phần ID phải là embedding ID sau khi bỏ ID")
            phai(torch.equal(co_am, tt["dung_audio_mau"] & ~tt["bo_mu"]),
                 f"[{che_do}] phần audio mẫu phải khác 0 đúng ở các câu dùng audio mẫu và không bỏ mu")
            if che_do == "train":
                phai(all(torch.equal(tt[k], q) for k, q in zip(("bo_id", "bo_audio_mau", "bo_mu"), bo)) and
                     torch.equal(vg[bo[0], :d_id], ma.spk_emb.weight[c.id_rong].detach().expand(int(bo[0].sum()), -1)),
                     "[train] không áp đúng quyết định bỏ cố định, hoặc câu bỏ ID không dùng hàng ID rỗng")
            else:
                phai(bool(co_am.all()), "[eval] mọi câu đủ dài phải có phần audio mẫu")
    finally:
        h.remove()
        del ma.decoder.compute_loss

    # d) lớp cuối khác 0: A có tác dụng; CFG trên mô hình có A
    mb = copy.deepcopy(ma)
    mb.eval()
    with torch.no_grad():
        for p_ in mb.decoder.estimator.giong_mlp[2].parameters():
            p_.copy_(torch.randn(p_.shape, generator=g) * 0.05)
        v2 = v1.clone()
        v2[:, d_id:] = torch.randn(2, d_am, generator=g)
        e1, e2 = (mb.decoder.estimator(x_t, msk, mu_t, t_, emb2, giong=vv) for vv in (v1, v2))
        z1, z2 = (est(x_t, msk, mu_t, t_, emb2, giong=vv) for vv in (v1, v2))
    phai(not torch.equal(e1, e2) and torch.equal(z1, z2),
         "lớp cuối khác 0 thì đổi vector giọng phải đổi đầu ra estimator; lớp cuối = 0 thì không")
    _kiem_cfg(mb)

    # e) init_weights và nạp checkpoint
    tr = type("TrainerGia", (), {"ckpt_path": None})()

    def nap(state, m):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "nen.ckpt"
            torch.save({"epoch": 0, "global_step": 0, "state_dict": state}, p)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                InitWeights(str(p)).on_fit_start(tr, m)
        return out.getvalue()

    mc = copy.deepcopy(ma)
    with torch.no_grad():
        for k, p_ in mc.named_parameters():
            if not k.startswith(TIEN_TO_A):
                p_.add_(0.01)                                           # khác mô hình nền trước khi nạp
    w_dau = mc.decoder.estimator.giong_mlp[0].weight.detach().clone()
    bao = nap(model.state_dict(), mc)
    sdc = mc.state_dict()
    phai(all(torch.equal(v_, sdc[k]) for k, v_ in model.state_dict().items()),
         "init_weights không chép đúng tensor của mô hình nền")
    phai(torch.equal(mc.decoder.estimator.giong_mlp[0].weight, w_dau) and
         mc.decoder.estimator.giong_mlp[2].weight.abs().max().item() == 0 and "sửa đổi A" in bao,
         "init_weights: tensor của A phải giữ khởi tạo (lớp cuối 0) và có báo")
    mc.eval()
    o0, _ = _sinh_dem(model, b1, [], False, b1["spks"], am)
    o1, _ = _sinh_dem(mc, b1, [], False, b1["spks"], am)
    phai(torch.equal(o0["mel"], o1["mel"]), "sau init_weights, sinh 1 câu phải y hệt mô hình nền")
    sd_nen = model.state_dict()
    me = copy.deepcopy(ma)
    for ten, sd_ in (("thừa khóa", {**sd_nen, "la.weight": torch.zeros(1)}),
                     ("thiếu khóa gốc", {k: v_ for k, v_ in sd_nen.items() if k != "decoder.estimator.final_proj.weight"}),
                     ("thiếu một phần A", {**sd_nen, **{k: v_ for k, v_ in sd.items() if k.startswith(TIEN_TO_A + "0.")}})):
        try:
            nap(sd_, me)
        except RuntimeError:
            continue
        phai(False, f"init_weights: {ten} mà không dừng")
    md = copy.deepcopy(ma)
    nap(mb.state_dict(), md)
    phai(all(torch.equal(v_, md.state_dict()[k]) for k, v_ in mb.state_dict().items()),
         "init_weights: checkpoint đã có A phải nạp đủ (tinh chỉnh tiếp)")
    with tempfile.TemporaryDirectory() as tmp:
        for ten, m_, co_a in (("co_a", mb, True), ("nen", model, False)):
            hp = dict(m_.hparams)
            if not co_a:
                hp.pop("giong_moi_khoi", None)                          # như checkpoint pho_nen: chưa có khóa này
            p = Path(tmp) / f"{ten}.ckpt"
            torch.save({"epoch": 0, "global_step": 0, "pytorch-lightning_version": lightning.__version__,
                        "state_dict": m_.state_dict(), "hyper_parameters": hp}, p)
            lai = MatchaTTS.load_from_checkpoint(p, map_location="cpu")
            phai(lai.giong_cfg.bat == co_a and set(lai.state_dict()) == set(m_.state_dict()) and
                 all(torch.equal(v_, lai.state_dict()[k]) for k, v_ in m_.state_dict().items()),
                 f"load_from_checkpoint ({ten}): cờ A {lai.giong_cfg.bat}, cần {co_a}, hoặc trọng số khác")
    del mb, mc, md, me

    # f) 20 bước train từ khởi tạo 0
    mt = copy.deepcopy(ma)
    mt.train()
    opt = mt.configure_optimizers()["optimizer"]
    bt = batch_gia([(60, 400), (45, 300), (50, 360)], [105, 3, 1023])
    mlp_t = mt.decoder.estimator.giong_mlp
    torch.manual_seed(84)
    gn_dau = []
    for buoc in range(20):
        opt.zero_grad(set_to_none=True)
        dur, prior, diff, _ = _forward(mt, bt)
        loss = dur + prior + diff
        phai(bool(torch.isfinite(loss)), f"bước {buoc}: loss {loss.item()}")
        loss.backward()
        gd = mlp_t[0].weight.grad
        gn_dau.append(0.0 if gd is None else gd.norm().item())
        torch.nn.utils.clip_grad_norm_(mt.parameters(), 5.0)     # trainer.gradient_clip_val của configs/trainer
        opt.step()
    phai(gn_dau[0] == 0 and min(gn_dau[1:]) > 0, f"gradient lớp đầu MLP: bước 1 phải 0, từ bước 2 phải > 0 ({gn_dau[:3]})")
    phai(mlp_t[2].weight.abs().max().item() > 0 and all(torch.isfinite(p_).all() for p_ in mt.parameters()),
         "sau 20 bước: lớp cuối MLP không rời 0 hoặc trọng số không hữu hạn")
    return (f"bật A thêm 4 tensor ({n_ts / 1e6:.2f} triệu tham số, {d_id} + {d_am} -> {ma.giong_cfg.an} -> {d_t}), lớp "
            f"cuối 0, tensor gốc y hệt mô hình tắt cờ; cấu hình sai báo lỗi; khởi tạo 0: loss train/eval y hệt từng bit, "
            f"sinh 1 câu y hệt (3 chế độ × 2 hàm), 2 câu lệch {lech:.1e}; gradient bước đầu chỉ ở lớp cuối; vector giọng "
            f"đúng 8 tổ hợp bỏ; lớp cuối khác 0 thì vector giọng đổi estimator, CFG (a–d kiểm thử 7) đạt; init_weights "
            f"nạp mô hình nền đúng và sinh y hệt, khóa lệch thì dừng; nạp checkpoint có A và mô hình nền đúng cờ; 20 bước "
            f"train: lớp cuối rời 0, lớp đầu có gradient từ bước 2")


# Kiểm thử 9: sửa đổi C (bộ độ dài flow matching thay bộ tất định)
OVR_C = [*OVR_BAT, "model.do_dai.kieu=flow"]


def kt_9_do_dai(model, args):
    """Kiểm thử 9 (sửa đổi C, bước 13: bộ độ dài flow matching, docs/KE_HOACH_KHOA_LUAN.md mục 3.2):
    a) Bật C: encoder có proj_w_flow thay proj_w, mọi tensor khác cùng tên và kích thước với mô hình tắt cờ. Cấu hình sai
       (kiểu lạ, khóa lạ, chi_train khi không phải flow, so_buoc < 1): báo lỗi.
    b) FlowDurationPredictor: loss và mẫu không phụ thuộc phần đệm; mẫu 0 ở phần đệm, temperature 0 tất định, temperature 1
       đổi theo seed. Dữ liệu tổng hợp, log độ dài ~ N(mu(h), 0,6²): sau khi train, mẫu của bộ flow khôi phục được độ dài
       trung bình (tỉ lệ 0,9–1,1) và độ lệch chuẩn, trong khi bộ tất định tốt nhất (dự đoán đúng mu) chỉ được
       exp(-0,18) = 0,835: đúng lý do của C.
    c) forward: loss độ dài = loss flow trên logw_ của MAS (chỉ ký hiệu thật) × trong_so; đầu vào là h đã tách gradient;
       gradient của loss độ dài chỉ tới bộ flow, không tới encoder.
    d) chi_train: chỉ tensor bộ flow cần gradient và vào optimizer; get_losses chỉ có dur_flow_loss, decoder không chạy;
       một bước optimizer chỉ đổi tensor bộ flow. Tên loss: dur_loss (tất định), dur_flow_loss (flow).
    e) Sinh: 3 chế độ × synthesise và synthesise_rounded: temperature độ dài 0 tất định, 1 thì đổi theo seed; None dùng giá
       trị của model.do_dai; CFG giữ độ dài đã lấy mẫu; bật cả A và C chạy được.
    f) init_weights: mô hình nền (bộ tất định) nạp vào mô hình có C: bỏ đúng bộ tất định, bộ flow giữ khởi tạo, mọi tensor
       khác chép đúng; thừa khóa khác, thiếu khóa gốc, thiếu một phần bộ flow, nạp mô hình có C vào mô hình tất định: dừng;
       checkpoint đã có C nạp đủ. load_from_checkpoint: checkpoint có C ra mô hình có C; checkpoint không có khóa do_dai
       (như mô hình nền pho_nen) ra bộ tất định."""
    import contextlib
    import copy
    import io
    import tempfile

    import lightning

    from matcha.models.components.duration_flow import FlowDurationPredictor
    from matcha.models.matcha_tts import MatchaTTS
    from matcha.utils.model import sequence_mask
    from tools_vi.init_weights import TIEN_TO_C, TIEN_TO_C_CU, InitWeights
    from tools_vi.synth_checkpoints import synthesise_rounded

    c = model.audio_mau_cfg
    mc, _ = dung_mo_hinh([*OVR_C, *args.override])
    sd0, sd = model.state_dict(), mc.state_dict()
    k_cu = sorted(k for k in sd0 if k.startswith(TIEN_TO_C_CU))
    k_moi = sorted(k for k in sd if k.startswith(TIEN_TO_C))
    chung = sorted(set(sd0) - set(k_cu))
    n_ts_c = sum(sd[k].numel() for k in k_moi)

    # a) cấu trúc, cấu hình sai
    phai(mc.do_dai_cfg.flow and isinstance(mc.encoder.proj_w_flow, FlowDurationPredictor) and
         not hasattr(mc.encoder, "proj_w") and not model.do_dai_cfg.flow and hasattr(model.encoder, "proj_w"),
         "bật C: encoder phải có proj_w_flow thay cho proj_w; tắt C: như mã gốc")
    phai(bool(k_cu) and bool(k_moi) and sorted(set(sd) - set(k_moi)) == chung and
         all(sd[k].shape == sd0[k].shape for k in chung),
         f"bật C chỉ được thay {len(k_cu)} tensor bộ tất định bằng {len(k_moi)} tensor bộ flow")
    for ovr, thong_bao in (([*OVR_BAT, "model.do_dai.kieu=la"], "model.do_dai.kieu"),
                           ([*OVR_BAT, "+model.do_dai.la=1"], "khóa không biết"),
                           ([*OVR_BAT, "model.do_dai.chi_train=true"], "chi_train"),
                           ([*OVR_C, "model.do_dai.so_buoc=0"], "so_buoc")):
        try:
            dung_mo_hinh(ovr)
        except Exception as e:  # noqa: BLE001  (Hydra bọc lỗi của hàm dựng trong InstantiationException)
            phai(thong_bao in str(e), f"cấu hình {ovr[-1]}: lỗi khác dự kiến {e!r}")
        else:
            phai(False, f"cấu hình {ovr[-1]}: không báo lỗi")
    t_thu = torch.randn(1, 1, 5)
    phai(model.du_doan_logw(t_thu, torch.ones(1, 1, 5), 3, 0.5) is t_thu, "bộ tất định: du_doan_logw phải giữ nguyên logw")

    # b) FlowDurationPredictor riêng lẻ (cỡ nhỏ, không dropout)
    torch.manual_seed(90)
    fd = FlowDurationPredictor(8, 64, 3, 0.0)
    with torch.no_grad():
        torch.nn.init.normal_(fd.estimator.proj.weight, std=0.1)   # lớp cuối khác 0 để mask có tác dụng thật
    g = torch.Generator().manual_seed(91)
    n_b, n_t = 4, 20
    hf, x1f = torch.randn(n_b, 8, n_t, generator=g), torch.randn(n_b, 1, n_t, generator=g)
    mf = sequence_mask(torch.tensor([20, 15, 9, 1]), n_t).unsqueeze(1).float()
    dem = 1 - mf

    def loss_fd(x1_, h_):
        torch.manual_seed(92)
        return fd.compute_loss(x1=x1_, mask=mf, mu=h_, loss_mask=mf)[0]

    with torch.no_grad():
        l0, l1 = loss_fd(x1f * mf, hf), loss_fd(x1f * mf + dem * 5, hf * mf + dem * 3)
    phai(bool(torch.isfinite(l0)) and torch.equal(l0, l1), f"loss bộ flow đổi khi đổi đích hoặc h ở phần đệm: {l0} -> {l1}")
    mau = {}
    for ten, hh, t_mau, hat in (("1a", hf, 1.0, 93), ("1b", hf, 1.0, 94), ("1c", hf * mf + dem * 3, 1.0, 93),
                                ("0a", hf, 0.0, 93), ("0b", hf, 0.0, 94)):
        torch.manual_seed(hat)
        mau[ten] = fd.sample(hh, mf, 5, t_mau)
    phai(mau["1a"].shape == (n_b, 1, n_t) and (mau["1a"] * dem).abs().max().item() == 0 and
         torch.equal(mau["1a"], mau["1c"]), "mẫu độ dài: sai kích thước, khác 0 ở phần đệm hoặc phụ thuộc h ở phần đệm")
    phai(torch.equal(mau["0a"], mau["0b"]) and not torch.equal(mau["1a"], mau["1b"]),
         "mẫu độ dài: temperature 0 phải tất định, temperature 1 phải đổi theo seed")

    torch.manual_seed(95)
    fd = FlowDurationPredictor(8, 64, 3, 0.0)
    opt = torch.optim.Adam(fd.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(96)
    sigma = 0.6

    def lo(n_b_, n_t_):
        h_ = torch.randn(n_b_, 8, n_t_, generator=g)
        mu_ = 1.5 + 0.5 * h_[:, :1]                                 # log độ dài trung bình phụ thuộc h
        return h_, mu_, mu_ + sigma * torch.randn(n_b_, 1, n_t_, generator=g)

    m32 = torch.ones(32, 1, 32)
    for _ in range(1500):
        h_, _, x1_ = lo(32, 32)
        loss = fd.compute_loss(x1=x1_, mask=m32, mu=h_, loss_mask=m32)[0]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    h_, mu_, _ = lo(64, 64)
    torch.manual_seed(97)
    s = fd.sample(h_, torch.ones(64, 1, 64), 10, 1.0)
    ti_le = (s.exp().mean() / (mu_ + sigma**2 / 2).exp().mean()).item()   # E[exp(N(mu, σ²))] = exp(mu + σ²/2)
    do_lech = (s - mu_).std().item()
    ti_le_td = math.exp(-sigma**2 / 2)                                     # bộ tất định tốt nhất: exp(mu)
    phai(0.9 <= ti_le <= 1.1 and 0.45 <= do_lech <= 0.75,
         f"dữ liệu tổng hợp: flow cho độ dài trung bình tỉ lệ {ti_le:.3f} (cần 0,9–1,1; bộ tất định tốt nhất "
         f"{ti_le_td:.3f}), độ lệch chuẩn log {do_lech:.3f} (đích {sigma})")

    # c) forward của mô hình đủ: loss độ dài, đầu vào, gradient
    b = batch_gia(BATCH_LAI, SPKS_LAI)
    vao = {}
    cl = mc.encoder.proj_w_flow.compute_loss

    def bat(**kw):
        vao.update(kw)
        vao["ra"] = cl(**kw)
        return vao["ra"]

    mc.encoder.proj_w_flow.compute_loss = bat
    try:
        mc.train()
        torch.manual_seed(SEED_TRAIN)
        dur, prior, diff, attn = _forward(mc, b)
    finally:
        del mc.encoder.proj_w_flow.compute_loss
    logw_ref = torch.log(1e-8 + torch.sum(attn.unsqueeze(1), -1)) * vao["mask"]
    phai(torch.equal(vao["x1"], logw_ref) and torch.equal(vao["loss_mask"], vao["mask"]) and
         vao["mu"].shape[1] == model.encoder.encoder.hidden_channels and not vao["mu"].requires_grad and
         torch.equal(dur, vao["ra"][0] * mc.do_dai_cfg.trong_so) and bool(torch.isfinite(prior)) and
         bool(torch.isfinite(diff)), "forward: loss độ dài phải là loss flow trên logw_ của MAS, đầu vào h đã tách gradient")
    m2, _ = dung_mo_hinh([*OVR_C, "model.do_dai.trong_so=2", *args.override])
    d12 = []
    for m_ in (mc, m2):
        m_.train()
        torch.manual_seed(SEED_TRAIN)
        with torch.no_grad():
            d12.append(_forward(m_, b)[0])
    phai(torch.equal(d12[1], 2 * d12[0]), f"trong_so = 2 phải nhân đôi loss độ dài: {d12[0]} -> {d12[1]}")
    del m2
    mc.zero_grad(set_to_none=True)
    torch.manual_seed(SEED_TRAIN)
    _forward(mc, b)[0].backward()
    g_c = [p.grad for k, p in mc.named_parameters() if k.startswith(TIEN_TO_C)]
    g_khac = sorted(k for k, p in mc.named_parameters()
                    if not k.startswith(TIEN_TO_C) and p.grad is not None and p.grad.abs().max().item() > 0)
    phai(all(gr is not None for gr in g_c) and sum(gr.norm() ** 2 for gr in g_c).item() > 0 and not g_khac,
         f"gradient loss độ dài: phải tới bộ flow và không tới chỗ khác (có ở {g_khac[:3]})")
    mc.zero_grad(set_to_none=True)

    # d) chi_train: mô hình nền đóng băng, chỉ train bộ flow
    mt, _ = dung_mo_hinh([*OVR_C, "model.do_dai.chi_train=true", *args.override])
    k_c_mt = {k for k, _ in mt.named_parameters() if k.startswith(TIEN_TO_C)}
    phai({k for k, p in mt.named_parameters() if p.requires_grad} == k_c_mt, "chi_train: chỉ bộ flow được cần gradient")
    opt = mt.configure_optimizers()["optimizer"]
    phai({id(p) for gr in opt.param_groups for p in gr["params"]} ==
         {id(p) for k, p in mt.named_parameters() if k in k_c_mt}, "chi_train: optimizer chỉ được nhận tensor bộ flow")
    goi_dec = []
    h = mt.decoder.estimator.register_forward_hook(lambda *a: goi_dec.append(1))
    try:
        mt.train()
        truoc = {k: v.detach().clone() for k, v in mt.state_dict().items()}
        torch.manual_seed(SEED_TRAIN)
        ld = mt.get_losses({**b, "durations": None})
        phai(list(ld) == ["dur_flow_loss"] and not goi_dec, f"chi_train: get_losses {list(ld)}, decoder chạy {len(goi_dec)} lần")
        opt.zero_grad(set_to_none=True)
        ld["dur_flow_loss"].backward()
        opt.step()
    finally:
        h.remove()
    doi = sorted(k for k, v in mt.state_dict().items() if not torch.equal(v, truoc[k]))
    phai(bool(doi) and all(k in k_c_mt for k in doi), f"chi_train: một bước optimizer phải chỉ đổi bộ flow, đổi {doi[:3]}")
    del mt, opt
    with torch.no_grad():
        ten0, ten_c = list(model.get_losses({**b, "durations": None})), list(mc.get_losses({**b, "durations": None}))
    phai(ten0 == ["dur_loss", "prior_loss", "diff_loss"] and ten_c == ["dur_flow_loss", "prior_loss", "diff_loss"],
         f"tên loss: tất định {ten0}, flow {ten_c}")

    # e) sinh
    mc.eval()
    b2 = batch_gia(BATCH_LAI[:2], SPKS_LAI[:2])
    am = torch.randn(1, model.n_feats, c.so_khung, generator=g)

    def sinh_c(m, rounded, spks, a, hat, **kw):
        torch.manual_seed(hat)
        if rounded:
            return synthesise_rounded(m, b2["x"], b2["x_lengths"], N_BUOC_CFG, TEMP_CFG, spks, 1.0, audio_mau=a, **kw)
        return m.synthesise(b2["x"], b2["x_lengths"], n_timesteps=N_BUOC_CFG, temperature=TEMP_CFG, spks=spks,
                            audio_mau=a, **kw)

    khac_do_dai = 0
    for che_do, spks, a in (("id_audio", b2["spks"], am), ("id", b2["spks"], None), ("audio", None, am)):
        for rounded in (False, True):
            ham = "synthesise_rounded" if rounded else "synthesise"
            t0a, t0b = (sinh_c(mc, rounded, spks, a, hat, dur_temperature=0.0) for hat in (101, 102))
            t1a, t1b = (sinh_c(mc, rounded, spks, a, hat, dur_temperature=1.0) for hat in (101, 102))
            mac_dinh = sinh_c(mc, rounded, spks, a, 101)
            k1 = sinh_c(mc, rounded, spks, a, 101, cfg_w=1.0, cfg_kieu="giong")
            k2 = sinh_c(mc, rounded, spks, a, 101, cfg_w=2.0, cfg_kieu="giong")
            phai(torch.equal(t0a["mel_lengths"], t0b["mel_lengths"]) and torch.isfinite(t1a["mel"]).all(),
                 f"[{che_do}, {ham}] temperature độ dài 0 phải tất định")
            phai(torch.equal(mac_dinh["mel"], t1a["mel"]), f"[{che_do}, {ham}] None phải dùng temperature của model.do_dai")
            phai(torch.equal(k1["mel"], mac_dinh["mel"]) and torch.equal(k2["mel_lengths"], mac_dinh["mel_lengths"]) and
                 torch.isfinite(k2["mel"]).all(), f"[{che_do}, {ham}] CFG: w = 1 phải y hệt, w = 2 phải giữ độ dài")
            khac_do_dai += int(not torch.equal(t1a["mel_lengths"], t1b["mel_lengths"]))
    phai(khac_do_dai >= 4, f"temperature độ dài 1, hai seed: độ dài chỉ khác nhau ở {khac_do_dai}/6 lần sinh")
    mac, _ = dung_mo_hinh([*OVR_A, "model.do_dai.kieu=flow", *args.override])
    mac.eval()
    o_ac = sinh_c(mac, False, b2["spks"], am, 101)
    mac.train()
    torch.manual_seed(SEED_TRAIN)
    with torch.no_grad():
        l_ac = _forward(mac, b)[:3]
    phai(mac.giong_cfg.bat and mac.do_dai_cfg.flow and torch.isfinite(o_ac["mel"]).all() and
         all(bool(torch.isfinite(t)) for t in l_ac), "bật cả A và C: sinh hoặc loss không hữu hạn")
    del mac

    # f) init_weights, nạp checkpoint
    tr = type("TrainerGia", (), {"ckpt_path": None})()

    def nap(state, m):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "nen.ckpt"
            torch.save({"epoch": 0, "global_step": 0, "state_dict": state}, p)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                InitWeights(str(p)).on_fit_start(tr, m)
        return out.getvalue()

    me = copy.deepcopy(mc)
    with torch.no_grad():
        for k, p_ in me.named_parameters():
            if not k.startswith(TIEN_TO_C):
                p_.add_(0.01)                                           # khác mô hình nền trước khi nạp
    w_c = {k: v.detach().clone() for k, v in me.state_dict().items() if k.startswith(TIEN_TO_C)}
    bao = nap(sd0, me)
    sde = me.state_dict()
    phai(all(torch.equal(sd0[k], sde[k]) for k in chung), "init_weights không chép đúng tensor của mô hình nền")
    phai(all(torch.equal(w_c[k], sde[k]) for k in w_c) and "sửa đổi C" in bao,
         "init_weights: bộ flow phải giữ khởi tạo và có báo")
    for ten, state, m_ in (("thừa khóa khác", {**sd0, "la.weight": torch.zeros(1)}, me),
                           ("thiếu khóa gốc", {k: v for k, v in sd0.items() if k != "decoder.estimator.final_proj.weight"},
                            me),
                           ("thiếu một phần bộ flow", {**{k: sd0[k] for k in chung},
                                                       **{k: sd[k] for k in k_moi if ".conv_1." in k}}, me),
                           ("nạp mô hình có C vào mô hình tất định", sd, copy.deepcopy(model))):
        try:
            nap(state, m_)
        except RuntimeError:
            continue
        phai(False, f"init_weights: {ten} mà không dừng")
    mf2 = copy.deepcopy(mc)
    with torch.no_grad():
        for k, p_ in mf2.named_parameters():
            if k.startswith(TIEN_TO_C):
                p_.add_(0.01)                                           # bộ flow "đã train"
    md = copy.deepcopy(mc)
    nap(mf2.state_dict(), md)
    phai(all(torch.equal(v_, md.state_dict()[k]) for k, v_ in mf2.state_dict().items()),
         "init_weights: checkpoint đã có C phải nạp đủ")
    with tempfile.TemporaryDirectory() as tmp:
        for ten, m_, co_c in (("co_c", mf2, True), ("nen", model, False)):
            hp = dict(m_.hparams)
            if not co_c:
                hp.pop("do_dai", None)                                  # như checkpoint pho_nen: chưa có các khóa này
                hp.pop("giong_moi_khoi", None)
            p = Path(tmp) / f"{ten}.ckpt"
            torch.save({"epoch": 0, "global_step": 0, "pytorch-lightning_version": lightning.__version__,
                        "state_dict": m_.state_dict(), "hyper_parameters": hp}, p)
            lai = MatchaTTS.load_from_checkpoint(p, map_location="cpu")
            phai(lai.do_dai_cfg.flow == co_c and set(lai.state_dict()) == set(m_.state_dict()) and
                 all(torch.equal(v_, lai.state_dict()[k]) for k, v_ in m_.state_dict().items()),
                 f"load_from_checkpoint ({ten}): bộ flow {lai.do_dai_cfg.flow}, cần {co_c}, hoặc trọng số khác")
    del me, mf2, md
    return (f"bật C thay {len(k_cu)} tensor bộ tất định bằng {len(k_moi)} tensor bộ flow ({n_ts_c / 1e6:.2f} triệu tham "
            f"số), tensor khác giữ nguyên; cấu hình sai báo lỗi; loss và mẫu không phụ thuộc phần đệm, temperature 0 tất "
            f"định; dữ liệu tổng hợp σ = {sigma}: bộ flow cho độ dài trung bình tỉ lệ {ti_le:.3f} (bộ tất định tốt nhất "
            f"{ti_le_td:.3f}), độ lệch chuẩn log {do_lech:.3f}; loss độ dài = loss flow × trong_so, gradient chỉ tới bộ flow; "
            f"chi_train chỉ train bộ flow, không chạy decoder; sinh 3 chế độ × 2 hàm, CFG, A + C chạy được; độ dài đổi theo "
            f"seed {khac_do_dai}/6; init_weights và nạp checkpoint đúng")


KIEM_THU = {1: kt_1_hoi_quy, 2: kt_2_mask_loss, 3: kt_3_ma_hoa, 4: kt_4_ti_le_bo, 5: kt_5_sinh, 6: kt_6_train,
            7: kt_7_cfg, 8: kt_8_giong_moi_khoi, 9: kt_9_do_dai}


def lenh_kiem(args):
    import time

    va_mas()
    model, _ = dung_mo_hinh([*OVR_BAT, *args.override])
    phai(model.audio_mau_cfg.bat, "cờ audio mẫu chưa bật")
    loi = 0
    for k in sorted(set(args.chi or KIEM_THU)):
        t0 = time.perf_counter()
        try:
            print(f"[OK] {k}. {KIEM_THU[k](model, args)}  ({time.perf_counter() - t0:.0f} s)", flush=True)
        except Hong as e:
            loi += 1
            print(f"[HỎNG] {k}. {e}", flush=True)
    if loi:
        sys.exit(f"[HỎNG] {loi} kiểm thử")
    print(f"[XONG] {len(set(args.chi or KIEM_THU))} kiểm thử đạt")


def lenh_cau_hinh(args):
    """Bước 7: Hydra dựng mô hình, datamodule, callback và Trainer (CPU) từ experiment=pho_nen, pho_nen_thu, pho_nen_c,
    ct_doi_chung, ct_a, ct_abc, không cần rootutils. --goc-du-lieu: thư mục chứa data/pho_nen và data/ct (đã dựng) để chạy
    thêm datamodule.setup(), đọc một mẫu và kiểm thành phần data/ct (5 giọng dự án x 2 + PhoAudiobook)."""
    import os
    import tempfile

    import hydra.utils

    from matcha.utils import instantiate_callbacks

    tmp = tempfile.mkdtemp(prefix="kiem_cau_hinh_")
    goc = Path(args.goc_du_lieu).resolve() if args.goc_du_lieu else None
    nen = Path.home() / "nen" / "pho_nen_step=199999.ckpt"
    moc_c = Path("logs/pho_nen_c/checkpoints/pho_nen_c_step=049999.ckpt")  # tính từ thư mục chạy (~/Matcha-TTS)
    P, CT, CL = "data/pho_nen/filelists/", "data/ct/filelists/", "data/clean12/filelists/"
    moc_c_moi = Path("logs/pho_nen_c_moi/checkpoints/last.ckpt")          # pho_nen_c_moi mốc 25 000
    moc_400k = Path("logs/pho_nen_tiep/checkpoints/pho_nen_step=399999.ckpt")  # nền 400k (đối chứng Clean12)
    # exp: (max_steps, filelist train, filelist val, A, C flow, chỉ train C, checkpoint InitWeights hoặc None)
    bang = {"pho_nen": (200000, P + "train.txt", P + "val.txt", False, False, False, None),
            "pho_nen_thu": (20000, P + "train_thu.txt", P + "val.txt", False, False, False, None),
            "pho_nen_c": (50000, P + "train.txt", P + "val.txt", False, True, True, nen),
            "ct_doi_chung": (20000, CT + "train.txt", CT + "val.txt", False, False, False, nen),
            "ct_a": (20000, CT + "train.txt", CT + "val.txt", True, False, False, nen),
            "ct_abc": (20000, CT + "train.txt", CT + "val.txt", True, True, False, moc_c),
            # ct_moi: 12 giọng Clean12 (ID 50–61) x 1 + train_thu; số bước do dung_clean12.py xuat tính (bội 5 000)
            "ct_moi": (None, CL + "train.txt", CL + "val.txt", True, True, False, moc_c_moi),
            # đối chứng của ct_moi (câu hỏi nghiên cứu 1): cùng dữ liệu, 30 000 bước, từ nền 400k; không A không C / chỉ A
            "ct_moi_doi_chung": (30000, CL + "train.txt", CL + "val.txt", False, False, False, moc_400k),
            "ct_moi_a": (30000, CL + "train.txt", CL + "val.txt", True, False, False, moc_400k)}
    chon = args.chi or list(bang)
    if set(chon) - set(bang):
        sys.exit(f"[LỖI] --chi: không biết {sorted(set(chon) - set(bang))}; chọn trong {list(bang)}")
    for exp, (buoc, tep, tep_val, co_a, co_c, chi_c, iw_dich) in ((k, bang[k]) for k in chon):
        model, cfg = dung_mo_hinh([f"paths.root_dir={tmp}", f"paths.output_dir={tmp}", "trainer.accelerator=cpu",
                                   "trainer.devices=1", "trainer.precision=32", *args.override], experiment=exp)
        # pho_nen_c (sửa đổi C trên mô hình nền đóng băng): chỉ bộ flow cần gradient; mọi config khác học hết
        dd = model.do_dai_cfg
        phai(dd.flow == co_c and dd.chi_train == chi_c and model.giong_cfg.bat == co_a, f"[{exp}] do_dai {dd}, A "
             f"{model.giong_cfg.bat}")
        phai(all(p.requires_grad == (not chi_c or k.startswith("encoder.proj_w_flow.")) for k, p in
                 model.named_parameters()), f"[{exp}] tensor cần gradient sai")
        c = model.audio_mau_cfg
        phai(c.bat and model.n_spks == 1024 and c.id_rong == 1023 and model.n_vocab == 256, f"[{exp}] mô hình {c}")
        phai(abs(float(model.mel_mean) + 5.662742) < 1e-6 and abs(float(model.mel_std) - 2.477376) < 1e-6,
             f"[{exp}] mel stats {float(model.mel_mean)} / {float(model.mel_std)}")
        phai(model.encoder.encoder.hidden_channels == 256 and model.spk_emb.weight.shape == (1024, 64), f"[{exp}] kích thước")
        dung_buoc = (cfg.trainer.max_steps == buoc) if buoc else (cfg.trainer.max_steps >= 5000 and
                                                                  cfg.trainer.max_steps % 5000 == 0)
        phai(dung_buoc and cfg.trainer.max_epochs == -1, f"[{exp}] trainer {cfg.trainer}")
        phai(cfg.data.train_filelist_path == tep and cfg.data.valid_filelist_path == tep_val and cfg.data.n_spks == 1024,
             f"[{exp}] data {cfg.data.train_filelist_path} / {cfg.data.valid_filelist_path}")
        phai(cfg.seed == 1234, f"[{exp}] seed {cfg.seed}")
        dm = hydra.utils.instantiate(cfg.data)
        cbs = instantiate_callbacks(cfg.callbacks)
        iw = [cb for cb in cbs if type(cb).__name__ == "InitWeights"]
        phai(len(iw) == (1 if iw_dich else 0) and all(Path(cb.ckpt_path).expanduser() == iw_dich for cb in iw),
             f"[{exp}] InitWeights {[cb.ckpt_path for cb in iw]} (phải nạp {iw_dich})")
        trainer = hydra.utils.instantiate(cfg.trainer, callbacks=cbs, logger=False)
        ck = next(cb for cb in cbs if type(cb).__name__ == "ModelCheckpoint")
        lich = (f"val mỗi {trainer.val_check_interval} bước" if trainer.check_val_every_n_epoch is None else
                f"val mỗi {trainer.check_val_every_n_epoch} epoch")
        lich += (f", checkpoint mỗi {ck._every_n_train_steps} bước" if ck._every_n_train_steps else
                 f", checkpoint mỗi {ck._every_n_epochs} epoch") + f", save_top_k {ck.save_top_k}, tên {ck.filename}"
        doc = ""
        if goc:
            cwd = os.getcwd()
            os.chdir(goc)
            try:
                dm.setup()
                dong = next(l for l in dm.trainset.filepaths_and_text if "/pho_nen/" in l[0])
                d = dm.trainset.get_datapoint(dong)
                phai(d["y"].shape[0] == 80 and int(d["spk"]) >= 100 and d["x"].dtype == torch.int32,
                     f"[{exp}] mẫu đọc được {d['y'].shape} spk {d['spk']}")
                doc = (f"; datamodule {len(dm.trainset)} train / {len(dm.validset)} val, một mẫu PhoAudiobook "
                       f"spk {d['spk']} mel {tuple(d['y'].shape)}")
                if exp.startswith("ct_moi"):
                    # 12 giọng Clean12 (ID 50–61) x 1 + train_thu; val chỉ 12 giọng, mỗi giọng >= 20 câu
                    spk_tr = Counter(int(l[1]) for l in dm.trainset.filepaths_and_text)
                    spk_va = Counter(int(l[1]) for l in dm.validset.filepaths_and_text)
                    du_an = {s: n for s, n in spk_tr.items() if s < 100}
                    pho = sum(n for s, n in spk_tr.items() if s >= 100)
                    phai(set(du_an) == set(range(50, 62)) and set(spk_va) == set(range(50, 62)) and
                         min(spk_va.values()) >= 20 and pho == 27190 and
                         all(100 <= s < 1023 for s in spk_tr if s >= 100),
                         f"[{exp}] data/clean12: train dự án {sorted(du_an.items())}, val {sorted(spk_va.items())}, "
                         f"PhoAudiobook {pho}")
                    d = dm.trainset.get_datapoint(next(l for l in dm.trainset.filepaths_and_text if int(l[1]) < 100))
                    phai(d["y"].shape[0] == 80 and 50 <= int(d["spk"]) < 62, f"[{exp}] mẫu dự án {d['y'].shape}")
                    doc += (f"; dự án {sum(du_an.values())} dòng (12 giọng, x 1), PhoAudiobook {pho} dòng, val "
                            f"{len(dm.validset)} câu (ít nhất {min(spk_va.values())} mỗi giọng)")
                elif exp.startswith("ct_"):
                    # 5 giọng dự án (0-4; thuyminh 6 tạm bỏ 11/11, news_03 5 đã bỏ) x 2 + train_thu; val chỉ dự án
                    spk_tr = Counter(int(l[1]) for l in dm.trainset.filepaths_and_text)
                    spk_va = Counter(int(l[1]) for l in dm.validset.filepaths_and_text)
                    du_an = {s: n for s, n in spk_tr.items() if s < 100}
                    phai(set(du_an) == set(range(5)) and all(n % 2 == 0 for n in du_an.values()) and
                         set(spk_va) == set(range(5)) and len(dm.validset) == 200 and
                         all(100 <= s < 1023 for s in spk_tr if s >= 100),
                         f"[{exp}] data/ct: train dự án {sorted(du_an.items())}, val {sorted(spk_va.items())}")
                    d = dm.trainset.get_datapoint(next(l for l in dm.trainset.filepaths_and_text if int(l[1]) < 100))
                    phai(d["y"].shape[0] == 80 and int(d["spk"]) < 100, f"[{exp}] mẫu dự án {d['y'].shape}")
                    doc += (f"; dự án {sum(du_an.values())} dòng ({sum(du_an.values()) // 2} câu x 2, 5 giọng), "
                            f"PhoAudiobook {sum(n for s, n in spk_tr.items() if s >= 100)} dòng")
            finally:
                os.chdir(cwd)
        if chi_c:
            so = sum(p.numel() for p in model.parameters() if p.requires_grad)
            doc += f"; chỉ train bộ độ dài flow ({so} tham số)"
        if iw_dich:
            co = (goc / iw_dich if goc and not iw_dich.is_absolute() else iw_dich).is_file()
            doc += f", InitWeights {iw[0].ckpt_path}{'' if co else ' (CHƯA CÓ FILE)'}"
        sua = "+".join(t for t, co in (("A", co_a), ("C", co_c)) if co) or "không sửa đổi"
        print(f"[OK] {exp} ({sua}): MatchaTTS bật audio mẫu, n_spks 1024, ID rỗng 1023, mel stats cố định; trainer "
              f"max_steps {cfg.trainer.max_steps}, {lich}{doc}")


def lenh_dau_cuoi(args):
    """Bước 10: từ thư mục gốc có data/pho_nen (build_pho_nen.py) và data/da_giong_v2b, chạy như matcha/train.py với
    experiment=<exp> debug=fdr nhưng không cần rootutils và MAS đã biên dịch: Hydra -> datamodule thật -> MatchaTTS ->
    Trainer CPU fast_dev_run (1 batch train + 1 batch val, on_validation_end sinh ảnh id_audio) -> lưu checkpoint."""
    import os
    import tempfile

    import hydra.utils
    import lightning as L
    from lightning.pytorch.loggers import CSVLogger

    from matcha.utils import instantiate_callbacks

    goc = Path(args.goc).resolve()
    tmp = tempfile.mkdtemp(prefix="dau_cuoi_")
    os.chdir(goc)
    va_mas()
    _, cfg = dung_mo_hinh([f"paths.root_dir={goc}", f"paths.output_dir={tmp}", "debug=fdr", "trainer.precision=32",
                           f"data.batch_size={args.batch_size}", *args.override], experiment=args.experiment)
    L.seed_everything(cfg.seed, workers=True)
    dm = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)
    dm.setup()
    b = next(iter(dm.train_dataloader()))
    spk = b["spks"].tolist()
    print(f"[DỮ LIỆU] {cfg.data.train_filelist_path}: {len(dm.trainset)} train / {len(dm.validset)} val; batch x "
          f"{tuple(b['x'].shape)} y {tuple(b['y'].shape)} ID {spk} (dự án {sum(s < 100 for s in spk)}, PhoAudiobook "
          f"{sum(100 <= s < 1023 for s in spk)})")
    trainer = hydra.utils.instantiate(cfg.trainer, callbacks=instantiate_callbacks(cfg.callbacks),
                                      logger=CSVLogger(tmp, name="csv"))
    trainer.fit(model=model, datamodule=dm)
    tt = model.audio_mau_lan_cuoi
    phai(trainer.global_step == 1 and all(torch.isfinite(p).all() for p in model.parameters()),
         f"sau fast_dev_run: global_step {trainer.global_step}")
    out = Path(args.ckpt_out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    trainer.save_checkpoint(out)
    from matcha.models.matcha_tts import MatchaTTS

    lai = MatchaTTS.load_from_checkpoint(out, map_location="cpu")
    phai(lai.audio_mau_cfg.bat and lai.n_spks == 1024, "checkpoint nạp lại sai cấu hình")
    print(f"[TRAIN] 1 bước train + 1 batch val qua Lightning (CPU, MAS numpy): global_step {trainer.global_step}; batch "
          f"val cuối: dùng audio mẫu {tt['dung_audio_mau'].tolist()}, bỏ ID {tt['bo_id'].tolist()} (eval: không bỏ); "
          f"checkpoint {out}")


def lenh_ckpt(args):
    """Checkpoint khởi tạo ngẫu nhiên (mặc định cờ bật, n_spks 1024) để chạy thử công cụ sinh và đánh giá trên CPU.
    Cùng khóa với checkpoint Lightning mà MatchaTTS.load_from_checkpoint cần."""
    import lightning

    model, _ = dung_mo_hinh([*([] if args.tat else OVR_BAT), *args.override])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": 0, "global_step": 0, "pytorch-lightning_version": lightning.__version__,
                "state_dict": model.state_dict(), "hyper_parameters": dict(model.hparams)}, out)
    from matcha.models.matcha_tts import MatchaTTS

    lai = MatchaTTS.load_from_checkpoint(out, map_location="cpu")
    phai(all(torch.equal(v, lai.state_dict()[k]) for k, v in model.state_dict().items()), "nạp lại khác trọng số")
    cfg = getattr(lai, "audio_mau_cfg", None)       # None: cây --goc (mã gốc, như checkpoint cũ v1/v2/v2b)
    print(f"[CKPT] {out}: khởi tạo ngẫu nhiên (seed {SEED_INIT}), "
          f"audio_mau.bat={cfg.bat if cfg else 'không có (mã gốc)'}, n_spks={lai.n_spks}; load_from_checkpoint nạp lại y hệt")


def lenh_moc(args):
    va_mas()
    model, _ = dung_mo_hinh(args.override)
    r = chay_moc(model, batch_gia(BATCH_MOC, SPKS_MOC))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(r, out / "moc.pt")
    print(f"[MỐC] {out / 'moc.pt'}: {len(r) - 1} mục\n  {tom_tat(r)}")


def lenh_so(args):
    va_mas()
    moc = torch.load(args.moc, weights_only=False)
    model, _ = dung_mo_hinh(args.override)
    moi = chay_moc(model, batch_gia(BATCH_MOC, SPKS_MOC))
    print(f"  mốc: {tom_tat(moc)}\n  mới: {tom_tat(moi)}")
    lech = so_sanh(moc, moi)
    if lech:
        for k, s in lech[:30]:
            print(f"  [LỆCH] {k}: {s}")
        sys.exit(f"[HỎNG] {len(lech)} mục khác mốc {args.moc}")
    print(f"[OK] y hệt mốc từng bit: {len(moc) - 1} mục (trọng số khởi tạo, loss, gradient, alignment, mel)")


def main():
    for s in (sys.stdout, sys.stderr):      # Windows: console/ống dẫn mặc định cp1252, không in được tiếng Việt
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="lenh", required=True)
    p = sub.add_parser("moc", help="Ghi mốc hồi quy")
    p.add_argument("--out", required=True)
    p.add_argument("--override", nargs="*", default=[], help="Ghi đè Hydra thêm, ví dụ model.audio_mau.bat=false")
    p.set_defaults(f=lenh_moc)
    p = sub.add_parser("so", help="So với mốc, bit-exact")
    p.add_argument("--moc", required=True)
    p.add_argument("--override", nargs="*", default=[])
    p.set_defaults(f=lenh_so)
    p = sub.add_parser("kiem", help="Kiểm thử bắt buộc trên mô hình bật cờ (mục 6)")
    p.add_argument("--moc", default=None, help="moc.pt của bước 1, cho kiểm thử 1")
    p.add_argument("--chi", type=int, nargs="*", default=None, help="Chỉ chạy các kiểm thử này")
    p.add_argument("--override", nargs="*", default=[])
    p.set_defaults(f=lenh_kiem)
    p = sub.add_parser("cau_hinh", help="Bước 7: Hydra dựng mô hình + datamodule + Trainer từ pho_nen, pho_nen_thu, pho_nen_c, ct_*")
    p.add_argument("--goc-du-lieu", default=None, help="Thư mục có data/pho_nen và data/ct đã dựng (thêm setup(), đọc một mẫu)")
    p.add_argument("--chi", nargs="+", default=None, metavar="EXP",
                   help="Chỉ kiểm các experiment này (mặc định tất cả), ví dụ --chi ct_moi")
    p.add_argument("--override", nargs="*", default=[])
    p.set_defaults(f=lenh_cau_hinh)
    p = sub.add_parser("dau_cuoi", help="Bước 10: datamodule thật + 1 bước train Lightning (CPU) + lưu checkpoint")
    p.add_argument("--goc", required=True, help="Thư mục gốc có data/pho_nen và data/da_giong_v2b")
    p.add_argument("--experiment", default="pho_nen")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--ckpt-out", required=True)
    p.add_argument("--override", nargs="*", default=[])
    p.set_defaults(f=lenh_dau_cuoi)
    p = sub.add_parser("ckpt", help="Ghi checkpoint khởi tạo ngẫu nhiên (cờ bật) để chạy thử công cụ trên CPU")
    p.add_argument("--out", required=True)
    p.add_argument("--tat", action="store_true", help="Cờ audio mẫu tắt (mô hình như Matcha gốc, 16 ID)")
    p.add_argument("--override", nargs="*", default=[])
    p.set_defaults(f=lenh_ckpt)
    args = ap.parse_args()
    if torch.cuda.is_available():
        sys.exit("[DỪNG] thấy GPU: kiểm thử chỉ chạy trên CPU, đặt CUDA_VISIBLE_DEVICES=-1")
    kiem_mas()
    args.f(args)


if __name__ == "__main__":
    main()
