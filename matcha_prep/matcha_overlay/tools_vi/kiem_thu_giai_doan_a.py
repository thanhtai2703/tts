#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kiểm thử CPU cho mã giai đoạn A (docs/KE_HOACH_KHOA_LUAN.md mục 3.7): cách lấy độ dài K0/K1/K2, seed theo câu, thẻ 2a, đệm
câu ngắn trong tools_vi/synth_checkpoints.py. Nạp checkpoint thật trên CPU, sinh vài câu ngắn (vài phút). Chạy từ thư mục
gốc Matcha-TTS (_demo_moi), conda env matcha_demo:

  python tools_vi/kiem_thu_giai_doan_a.py --ckpt E:/Research/Final/runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt \
      --frontend-dir E:/Research/Final/matcha_prep

Các mục (dừng ở mục hỏng đầu tiên):
  1. Mặc định = đường cũ: synthesise_rounded và sinh_ipa không dùng tùy chọn mới cho mel Y HỆT bản trước (hàm cũ chép
     nguyên văn ở dưới), cùng seed toàn cục, cả chế độ chỉ ID lẫn ID + audio mẫu.
  2. Seed theo câu: cùng seed thì y hệt, không phụ thuộc trạng thái ngẫu nhiên trước đó; khác seed thì khác.
  3. K1: tổng độ dài gần trung bình của K0 (giữ độ dài kỳ vọng) và dao động giữa các seed nhỏ hơn hẳn K0.
  4. K2: mọi nhóm ngừng nằm trong ngưỡng (sai số làm tròn 1 khung).
  5. Thẻ 2a: không thẻ = y hệt; [ngắt] chèn dấu phẩy và ngừng đúng số giây; [nhấn], [chậm], [nhanh] nhân đúng hệ số (cùng
     mẫu độ dài nhờ seed); dB cộng đúng vào mel.
  6. Đệm câu ngắn: IPA_DEM khớp vi_frontend; mel bị cắt đúng ở giữa nhóm ngừng sau từ cuối của đoạn.
"""
import argparse
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from matcha.models.matcha_tts import MatchaTTS  # noqa: E402
from matcha.text import text_to_sequence  # noqa: E402
from matcha.text.symbols import symbols  # noqa: E402
from matcha.utils.model import denormalize, fix_len_compatibility, generate_path, sequence_mask  # noqa: E402
from matcha.utils.utils import intersperse  # noqa: E402
from tools_vi import synth_checkpoints as sc  # noqa: E402
from tools_vi.audio_mau import doc_audio_mau_cho  # noqa: E402

# Hai câu val có dấu phẩy (anh_khoi_v2_000022, cắt ngắn) và một câu ngắn
IPA_DAI = ("zˈaː bˈaː4w tˈɛw t͡ʃˈaː vˈe2 ɲˈaː2, t͡ʃˈen ɗˈy͡ə2ŋ vˈe2, hˈaːj bˈen kˈe-ɜɲ ɗˈo2ŋ lˈu͡əɜ vˈy͡ə2 mˈəːɜj ɣˈaː6t̪ "
           "sˈɔŋ.")
IPA_NGAN = "mˈɛ6 ˈəːj, kˈɔn vˈe2 zˈo2j ɗˈəj."          # "mẹ ơi, con về rồi đây."


@torch.inference_mode()
def synthesise_rounded_cu(model, x, x_lengths, n_timesteps, temperature, spks, length_scale, audio_mau=None, cfg_w=1.0,
                          cfg_kieu="giong", dur_so_buoc=None, dur_temperature=None):
    """Bản synthesise_rounded TRƯỚC giai đoạn A (chép nguyên văn, chỉ bỏ docstring): mốc cho mục 1."""
    cfg = getattr(model, "audio_mau_cfg", None)
    if cfg is not None and (cfg.bat or audio_mau is not None):
        spks, audio_mau = model.chuan_bi_sinh(x, spks, audio_mau)
    if model.n_spks > 1:
        spks = model.spk_emb(spks.long())
    ra = model.encoder(x, x_lengths, spks) if cfg is None else model.encoder(x, x_lengths, spks, audio_mau)
    mu_x, logw, x_mask = ra[:3]
    if hasattr(model, "du_doan_logw"):
        logw = model.du_doan_logw(logw, x_mask, dur_so_buoc, dur_temperature)
    giong = model.vector_giong(spks, ra[3]) if hasattr(model, "vector_giong") else None
    kw_a = {} if giong is None else {"giong": giong}
    w = torch.exp(logw) * x_mask * length_scale
    cum = torch.round(torch.cumsum(w, dim=-1))
    w_int = torch.diff(cum, dim=-1, prepend=torch.zeros_like(cum[..., :1]))
    y_lengths = torch.clamp_min(torch.sum(w_int, [1, 2]), 1).long()
    y_max_length = y_lengths.max()
    y_max_length_ = fix_len_compatibility(y_max_length)
    y_mask = sequence_mask(y_lengths, y_max_length_).unsqueeze(1).to(x_mask.dtype)
    attn_mask = x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)
    attn = generate_path(w_int.squeeze(1), attn_mask.squeeze(1)).unsqueeze(1)
    mu_y = torch.matmul(attn.squeeze(1).transpose(1, 2), mu_x.transpose(1, 2)).transpose(1, 2)
    if cfg_w == 1.0:
        decoder_outputs = model.decoder(mu_y, y_mask, n_timesteps, temperature, spks, **kw_a)
    else:
        mu_khong, spks_khong, giong_khong = model.nhanh_khong_dieu_kien(cfg_kieu, x, x_lengths, attn, y_mask, mu_y,
                                                                        spks, giong)
        decoder_outputs = model.decoder(mu_y, y_mask, n_timesteps, temperature, spks, cfg_w=cfg_w, mu_khong=mu_khong,
                                        spks_khong=spks_khong, giong=giong, giong_khong=giong_khong)
    decoder_outputs = decoder_outputs[:, :, :y_max_length]
    return {"mel": denormalize(decoder_outputs, model.mel_mean, model.mel_std), "mel_lengths": y_lengths}


def x_cua(ipa):
    seq = intersperse(text_to_sequence(ipa, ["ipa_passthrough"])[0], 0)
    x = torch.tensor(seq, dtype=torch.long)[None]
    return x, torch.tensor([x.shape[-1]], dtype=torch.long)


def dat(dieu_kien, ten):
    if not dieu_kien:
        sys.exit(f"[HỎNG] {ten}")
    print(f"  [ĐẠT] {ten}")


def tong_nhom(do_dai, i0, i1):
    return int(do_dai[i0:i1 + 1].sum())


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--audio-mau", default="E:/Research/Matcha-TTS/data/da_giong_v2b/wavs/Audiobook/anh_khoi/"
                                           "anh_khoi_v2_000005.wav")
    ap.add_argument("--frontend-dir", default="E:/Research/Final/matcha_prep")
    ap.add_argument("--steps", type=int, default=4, help="Số bước ODE (4 cho nhanh; không ảnh hưởng điều được kiểm)")
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    model = MatchaTTS.load_from_checkpoint(a.ckpt, map_location="cpu").eval()
    am = doc_audio_mau_cho(model, a.audio_mau)[0][None]
    T, ls = 0.3, 1.0
    print(f"[NẠP] {a.ckpt} (CPU), bộ độ dài flow: {model.do_dai_cfg.flow}")

    print("1. Mặc định = đường cũ")
    x, xl = x_cua(IPA_DAI)
    for ten, spk, aud in (("chỉ ID", 0, None), ("ID + audio mẫu", 0, am)):
        torch.manual_seed(123)
        cu = synthesise_rounded_cu(model, x, xl, a.steps, T, torch.tensor([spk]), ls, audio_mau=aud)
        torch.manual_seed(123)
        moi = sc.synthesise_rounded(model, x, xl, a.steps, T, torch.tensor([spk]), ls, audio_mau=aud)
        torch.manual_seed(123)
        qua_ipa = sc.sinh_ipa(model, IPA_DAI, spk, a.steps, T, ls, audio_mau=aud)
        torch.manual_seed(123)
        the_rong = sc.sinh_ipa(model, IPA_DAI, spk, a.steps, T, ls, audio_mau=aud, the=[])
        dat(torch.equal(cu["mel"], moi["mel"]) and torch.equal(cu["mel"], qua_ipa["mel"])
            and torch.equal(cu["mel"], the_rong["mel"]), f"{ten}: synthesise_rounded, sinh_ipa, thẻ rỗng y hệt bản cũ "
                                                         f"({cu['mel'].shape[-1]} khung)")

    print("2. Seed theo câu")
    s1 = sc.seed_cua("anh_khoi_v2_000022")
    dat(s1 == sc.seed_cua("anh_khoi_v2_000022") and s1 != sc.seed_cua("anh_khoi_v2_000038"), "seed_cua ổn định, khác câu khác")
    r1 = sc.sinh_ipa(model, IPA_DAI, 0, a.steps, T, ls, audio_mau=am, seed=s1)
    torch.manual_seed(999)                              # trạng thái toàn cục khác: kết quả vẫn y hệt
    r2 = sc.sinh_ipa(model, IPA_DAI, 0, a.steps, T, ls, audio_mau=am, seed=s1)
    r3 = sc.sinh_ipa(model, IPA_DAI, 0, a.steps, T, ls, audio_mau=am, seed=s1 + 1)
    dat(torch.equal(r1["mel"], r2["mel"]), "cùng seed: y hệt, không phụ thuộc trạng thái ngẫu nhiên trước đó")
    dat(not torch.equal(r1["do_dai"], r3["do_dai"]), "khác seed: độ dài khác")

    print("3. K1: trung bình theo giây")
    tong_k0 = [int(sc.sinh_ipa(model, IPA_DAI, 0, 1, T, ls, audio_mau=am, seed=s)["do_dai"].sum()) for s in range(24)]
    tong_k1 = [int(sc.sinh_ipa(model, IPA_DAI, 0, 1, T, ls, audio_mau=am, seed=s, cach_do_dai="tb")["do_dai"].sum())
               for s in range(8)]
    tb0, tb1 = sum(tong_k0) / len(tong_k0), sum(tong_k1) / len(tong_k1)
    lech0 = math.sqrt(sum((v - tb0) ** 2 for v in tong_k0) / (len(tong_k0) - 1))
    lech1 = math.sqrt(sum((v - tb1) ** 2 for v in tong_k1) / (len(tong_k1) - 1))
    print(f"     tổng khung K0 TB {tb0:.1f} (độ lệch {lech0:.1f}); K1 TB {tb1:.1f} (độ lệch {lech1:.1f})")
    dat(abs(tb1 / tb0 - 1) < 0.05, "K1 giữ tổng độ dài kỳ vọng (lệch < 5 % so với TB của 24 mẫu K0)")
    dat(lech1 < 0.5 * lech0, "K1 dao động giữa các seed nhỏ hơn một nửa K0")

    print("4. K2: chặn nhóm ngừng")
    ky = [symbols[i] for i in x[0].tolist()]
    nhom = [g for g in sc.nhom_ngung(ky) if g[2] in sc.CHAN_K2]
    dat(sum(1 for g in nhom if g[2] == "phay") == 2 and sum(1 for g in nhom if g[2] == "ket") == 1,
        f"nhận đúng 2 nhóm dấu phẩy, 1 nhóm kết câu ({len(nhom)} nhóm có ngưỡng)")
    xau = []
    for s in range(12):
        d = sc.sinh_ipa(model, IPA_DAI, 0, 1, T, ls, audio_mau=am, seed=s, cach_do_dai="chan")["do_dai"][0]
        for i0, i1, loai in nhom:
            lo, hi = (v / sc.KHUNG_GIAY for v in sc.CHAN_K2[loai])
            g = tong_nhom(d, i0, i1)
            if not (lo - 1 <= g <= hi + 1):
                xau.append((s, loai, g, round(lo, 1), round(hi, 1)))
    dat(not xau, f"12 seed, mọi nhóm ngừng trong ngưỡng (±1 khung làm tròn){'' if not xau else ': ' + str(xau[:3])}")

    print("5. Thẻ 2a")
    sp = sc.tu_ipa(IPA_DAI)
    the = [{"loai": "ngat", "sau": 2, "giay": 0.6}]
    ipa2, dk = sc.ap_the(IPA_DAI, the)
    tu0, tu2 = IPA_DAI.split(" "), ipa2.split(" ")
    dat(tu2[2] == tu0[2] + "," and tu2[:2] + tu2[3:] == tu0[:2] + tu0[3:], "[ngắt] sau từ chưa có dấu câu: chèn dấu phẩy")
    r = sc.sinh_ipa(model, IPA_DAI, 0, 1, T, ls, audio_mau=am, seed=5, the=the)
    g = tong_nhom(r["do_dai"][0], dk[0]["tu"], dk[0]["den"])
    dat(abs(g - 0.6 / sc.KHUNG_GIAY) <= 1, f"[ngắt 0,6]: nhóm ngừng {g} khung = {g * sc.KHUNG_GIAY:.3f} s")
    ipa_c, dk_c = sc.ap_the(IPA_DAI, [{"loai": "ngat", "sau": 5}], ngat_mac_dinh=0.32)
    dat(ipa_c == IPA_DAI and abs(dk_c[0]["giay"] - 0.32) < 1e-9, "[ngắt] sau từ đã có dấu phẩy: không chèn thêm, dùng "
                                                                  "giây mặc định")
    goc = sc.sinh_ipa(model, IPA_DAI, 0, 1, T, ls, audio_mau=am, seed=7)["do_dai"][0]
    for loai, a_, b_, f in (("nhan", 9, 9, 1.2), ("cham", 7, 11, 1.25), ("nhanh", 0, 4, 0.8)):
        _, dk = sc.ap_the(IPA_DAI, [{"loai": loai, "a": a_, "b": b_}])
        t0, t1 = dk[0]["tu"], dk[0]["den"]
        moi = sc.sinh_ipa(model, IPA_DAI, 0, 1, T, ls, audio_mau=am, seed=7, the=[{"loai": loai, "a": a_, "b": b_}])
        g0, g1 = tong_nhom(goc, t0, t1), tong_nhom(moi["do_dai"][0], t0, t1)
        ngoai = int(goc.sum()) - g0, int(moi["do_dai"][0].sum()) - g1
        dat(abs(g1 - f * g0) <= 2 and abs(ngoai[0] - ngoai[1]) <= 2,
            f"[{loai}] từ {a_}..{b_}: {g0} -> {g1} khung (x{f}); phần còn lại {ngoai[0]} -> {ngoai[1]}")
    mel = torch.zeros(1, 80, 50)
    w_int = torch.tensor([[[10., 20., 20.]]])
    sc.ap_nang_luong(mel, w_int, [{"loai": "db", "tu": 1, "den": 1, "db": 3.0}])
    dat(abs(float(mel[0, 0, 20]) - 3 / 20 * math.log(10)) < 1e-6 and float(mel[0, 0, 9]) == 0.0
        and float(mel[0, 0, 30]) == 0.0 and 0 < float(mel[0, 0, 10]) < float(mel[0, 0, 20]),
        "[nhấn] +3 dB đúng khung của từ, có dốc ở hai đầu, ngoài từ không đổi")

    print("6. Đệm câu ngắn")
    sys.path.insert(0, str(Path(a.frontend_dir).resolve()))
    import vi_frontend
    dat(vi_frontend.text_to_ipa(sc.CAU_DEM)[1] == sc.IPA_DEM, "IPA_DEM = vi_frontend.text_to_ipa(CAU_DEM)")
    r = sc.sinh_ipa(model, IPA_NGAN, 0, a.steps, T, ls, audio_mau=am, seed=11, dem=True)
    full = r["do_dai"][0]
    sp = sc.tu_ipa(f"{IPA_NGAN} {sc.IPA_DEM}")
    n_tu = len(IPA_NGAN.split(" "))
    i0, i1 = 2 * sp[n_tu - 1][3], 2 * sp[n_tu][2]
    cum = torch.cumsum(full, 0)
    a0, b0 = int(cum[i0 - 1]), int(cum[i1])
    dat(a0 <= r["khung_cat"] <= b0 and r["mel"].shape[-1] == r["khung_cat"] < int(full.sum()),
        f"cắt ở khung {r['khung_cat']} trong nhóm ngừng [{a0}, {b0}] (cả câu đệm {int(full.sum())} khung)")
    khong = sc.sinh_ipa(model, IPA_NGAN, 0, a.steps, T, ls, audio_mau=am, seed=11)
    print(f"     câu ngắn không đệm: {khong['mel'].shape[-1]} khung = {khong['mel'].shape[-1] * sc.KHUNG_GIAY:.2f} s; "
          f"có đệm: {r['khung_cat']} khung = {r['khung_cat'] * sc.KHUNG_GIAY:.2f} s")
    print("\n[XONG] mọi mục đạt")


if __name__ == "__main__":
    main()
