#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cổng sớm của G1 lần 2, "H1 buộc" (docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4): decoder có LẤY GIỌNG từ mel cho sẵn không. Chạy trên
CPU ở máy nhà, vài phút một checkpoint, không sinh audio.

Cách đo: mô hình đoán lại câu thật như lúc train (loss flow matching, chỉ tính trên câu đích), với cùng câu đích, cùng nhiễu
trên câu đích, cùng 5 mức t (0,1 0,3 0,5 0,7 0,9), chỉ khác câu đặt trước làm mel cho sẵn:
  đúng  câu nguồn audio mẫu của ĐÚNG người (đúng cặp của lần đo G1, do_zs_h1/val_zs/cap.tsv), kèm lời của nó;
  sai   một câu của NGƯỜI KHÁC cùng giới (lấy trong val_zs), kèm lời của nó.
Mỗi điều kiện: ký hiệu [lời câu đặt trước ; lời câu đích], MAS trên [mel câu đặt trước ; mel câu đích]; decoder nhận mel câu
đặt trước làm cond, x_t vùng đó là nội suy về mel thật (đúng dạng lúc train, cũng là dạng khi sinh có thay_dau). Encoder: mô
hình buộc (model.tien_to.bo_giong_khi_co) không nhận audio mẫu, ID rỗng, như lúc train mẫu có mel cho sẵn; --encoder đổi được.
Chỉ số của cổng: Δ = (loss đúng - loss sai) / loss sai, tính theo cặp, trung bình trên các cặp CÙNG GIỚI (người duy nhất không
có người cùng giới trong val_zs, Mai_Phương, chỉ báo riêng). Âm = mel cho sẵn đúng người giúp đoán câu đích tốt hơn, tức decoder
lấy được giọng từ đó. Mốc tham chiếu (07/12/2026, --encoder khong, trọng số thô): mô hình H1 của G1 (cờ tắt) -0,36 % ở 25k,
-1,12 % [-1,44; -0,81] ở 100k; đường audio mẫu 3 s của encoder (đo thêm bên dưới) -5,1 % và -5,9 %.
Đo thêm, không xét luật: đường audio mẫu của encoder khi KHÔNG có mel cho sẵn (chế độ zero-shot không cần lời): câu đích một
mình, audio mẫu 3 s của câu nguồn đúng người so với của người khác.

Luật cổng sớm (ghi 07/12/2026 trước khi train; trọng số THÔ của checkpoint đầy đủ, vì EMA 0,9999 ở mốc 20k vẫn còn khoảng
13,5 % trọng số khởi tạo):
  mốc 20k: Δ <= -3,0 % và cận trên khoảng tin cậy 95 % < 0 -> ĐẠT, train tiếp tới 100k
           -3,0 % < Δ <= -1,0 %                      -> CHỜ, xem lại một lần ở mốc 30k với cùng ngưỡng -3,0 %
           Δ > -1,0 %                                 -> DỪNG train, trả máy
  mốc 30k (chỉ khi CHỜ): cận trên < 0 và (Δ <= -3,0 %, hoặc Δ <= -2,0 % và |Δ| ít nhất 1,3 lần |Δ ở 20k|) -> ĐẠT,
           ngược lại DỪNG. Δ ở 20k đọc từ <tên 20k>_cong_som.json cạnh checkpoint (hoặc --json-20k).
  mốc khác (10k): chỉ để xem.

  conda activate matcha_demo
  python matcha_prep/kiem_dung_tien_to.py "E:/Research/Final/runs/matcha_pho_nen_h1_buoc/checkpoints/pho_nen_h1_buoc_step=019999.ckpt"
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
T_LUOI = (0.1, 0.3, 0.5, 0.7, 0.9)
NGUONG_DAT, NGUONG_DUNG = -3.0, -1.0       # % loss, luật cổng sớm (KE_HOACH mục 3.8.4)
NGUONG_XU_HUONG, HE_SO_XU_HUONG = -2.0, 1.3  # mốc 30k: đủ lớn và đang tăng rõ
MOC_CONG, MOC_CHO = 20000, 30000
T95 = {39: 2.023, 40: 2.021}               # t(0,975; bậc tự do); số khác dùng 1,96 + hiệu chỉnh nhỏ


def t95(n):
    return T95.get(n - 1, 1.96 + 2.4 / max(n - 1, 1))


def tom(ds):
    n = len(ds)
    m = sum(ds) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in ds) / (n - 1)) if n > 1 else float("nan")
    h = t95(n) * sd / math.sqrt(n)
    return m, m - h, m + h, n


def phan_quyet(buoc, m, hi, tho, m20=None):
    if not tho:
        return "CHỈ THAM KHẢO: đây là bản EMA, luật dùng trọng số thô của checkpoint đầy đủ"
    if buoc == MOC_CONG:
        if m <= NGUONG_DAT and hi < 0:
            return "ĐẠT: train tiếp tới 100k"
        if m <= NGUONG_DUNG:
            return "CHỜ: xem lại một lần ở mốc 30k (pho_nen_h1_buoc_step=029999.ckpt)"
        return "DỪNG: dừng train, trả máy"
    if buoc == MOC_CHO:
        if m20 is None:
            return "THIẾU: cần Δ của mốc 20k (<tên 20k>_cong_som.json cạnh checkpoint, hoặc --json-20k) để xét mốc 30k"
        xu_huong = m <= NGUONG_XU_HUONG and abs(m) >= HE_SO_XU_HUONG * abs(m20)
        if hi < 0 and (m <= NGUONG_DAT or xu_huong):
            return f"ĐẠT: train tiếp tới 100k (Δ 20k {m20:+.2f} % -> 30k {m:+.2f} %)"
        return f"DỪNG: dừng train, trả máy (Δ 20k {m20:+.2f} % -> 30k {m:+.2f} %)"
    return f"CHỈ ĐỂ XEM: luật xét ở mốc {MOC_CONG // 1000}k (và {MOC_CHO // 1000}k nếu CHỜ)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", nargs="+", help="Checkpoint (đầy đủ, trọng số thô) cần đo")
    ap.add_argument("--goc", default=str(ROOT / "_demo_moi"), help="Cây Matcha của máy nhà")
    ap.add_argument("--cap", default=str(ROOT / "do_zs_h1/val_zs/cap.tsv"), help="Cặp câu đích - câu nguồn của lần đo G1")
    ap.add_argument("--tsv", default=str(ROOT / "do_zs_h1/val_zs_nha.tsv"), help="val_zs (đường dẫn wav, lời IPA)")
    ap.add_argument("--gioi", default=str(ROOT / "do_zs_h1/tom_tat.json"), help="Giới của 5 người val_zs (tom_tat.json G1)")
    ap.add_argument("--n-moi-nguoi", type=int, default=10, help="Số cặp mỗi người (mặc định 10: 50 cặp, 40 cặp cùng giới)")
    ap.add_argument("--encoder", choices=["theo_mo_hinh", "khong", "co"], default="theo_mo_hinh",
                    help="Encoder khi có mel cho sẵn: theo cờ của mô hình (buộc: không audio mẫu), luôn không, luôn có")
    ap.add_argument("--out", default=None, help="File JSON kết quả (mặc định cạnh checkpoint: <tên>_cong_som.json)")
    ap.add_argument("--json-20k", default=None, help="Kết quả mốc 20k, cho phán quyết mốc 30k (mặc định tìm cạnh checkpoint)")
    ap.add_argument("--luong", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.goc).resolve()))
    import torch

    from matcha.models.matcha_tts import MatchaTTS
    from matcha.text import text_to_sequence
    from matcha.utils.model import fix_len_compatibility, generate_path, sequence_mask
    from matcha.utils.utils import intersperse
    from tools_vi.audio_mau import doc_audio_mau, doc_mel_day_du
    from tools_vi.synth_checkpoints import ghep_tien_to, mas_tien_to

    torch.set_num_threads(a.luong)
    nha = {r["id"]: r for r in csv.DictReader(open(a.tsv, encoding="utf-8"), delimiter="\t")}
    cap = [r for r in csv.DictReader(open(a.cap, encoding="utf-8"), delimiter="\t")
           if r["dieu_kien"].startswith("pho_nen_step399999") and r["loai"] == "cung_nguoi"]
    gioi = json.load(open(a.gioi, encoding="utf-8"))["gioi"]
    theo = {}
    for r in sorted(cap, key=lambda r: r["id"]):
        theo.setdefault(r["speaker"], []).append(r)
    if set(theo) - set(gioi):
        sys.exit(f"[LỖI] thiếu giới của {sorted(set(theo) - set(gioi))} trong {a.gioi}")
    cap_chon = []
    for sp in sorted(theo):
        cung = [s for s in sorted(theo) if s != sp and gioi[s] == gioi[sp]]
        for j, r in enumerate(theo[sp][: a.n_moi_nguoi]):
            khac_sp = cung[j % len(cung)] if cung else [s for s in sorted(theo) if s != sp][j % (len(theo) - 1)]
            ds_k = theo[khac_sp]
            cap_chon.append({"id": r["id"], "speaker": sp, "nguon": r["audio_mau_id"], "cung_gioi": bool(cung),
                             "khac": ds_k[j % len(ds_k)]["audio_mau_id"], "nguoi_khac": khac_sp})
    thieu = sorted({c[k] for c in cap_chon for k in ("id", "nguon", "khac")} - set(nha))
    if thieu:
        sys.exit(f"[LỖI] {a.tsv} thiếu {thieu[:5]}")
    print(f"[CẶP] {len(cap_chon)} cặp ({sum(c['cung_gioi'] for c in cap_chon)} cùng giới) từ {a.cap}; {a.luong} luồng CPU")

    def ky_hieu(ipa):
        return torch.tensor(intersperse(text_to_sequence(ipa, ["ipa_passthrough"])[0], 0), dtype=torch.long)[None]

    @torch.inference_mode()
    def loss_dich(model, x, y, ts, am, seed):
        """x [1, T_x]; y [80, T] (ts khung đầu là mel cho sẵn, 0 = không có); am: audio mẫu encoder [80, P] | None.
        Trả loss trên câu đích ở từng t của T_LUOI."""
        xl = torch.tensor([x.shape[-1]])
        sp, am_b = model.chuan_bi_sinh(x, None, None if am is None else am[None])
        e = model.spk_emb(sp.long())
        ra = model.encoder(x, xl, e, am_b)
        mu_x, x_mask = ra[0], ra[2]
        T = y.shape[-1]
        Tp = fix_len_compatibility(T)
        y_mask = sequence_mask(torch.tensor([T]), Tp).unsqueeze(1).to(mu_x.dtype)
        d = mas_tien_to(model, mu_x, y[None])
        attn = generate_path(d.float(), (x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)).squeeze(1))
        mu_y = torch.matmul(attn.transpose(1, 2), mu_x.transpose(1, 2)).transpose(1, 2)
        b = len(T_LUOI)
        x1 = torch.zeros(b, y.shape[0], Tp)
        x1[:, :, :T] = y
        z = torch.zeros(b, y.shape[0], Tp)
        z[:, :, ts:T] = torch.randn(b, y.shape[0], T - ts, generator=torch.Generator().manual_seed(seed))
        if ts:
            z[:, :, :ts] = torch.randn(b, y.shape[0], ts, generator=torch.Generator().manual_seed(seed + 7919))
        cond = None
        if ts:
            cond = torch.zeros(b, y.shape[0], Tp)
            cond[:, :, :ts] = y[:, :ts]
        t = torch.tensor(T_LUOI).view(b, 1, 1)
        sm = model.decoder.sigma_min
        yt = (1 - (1 - sm) * t) * z + t * x1
        u = x1 - (1 - sm) * z
        giong = model.vector_giong(e, ra[3]) if hasattr(model, "vector_giong") else None
        kw = {} if giong is None else {"giong": giong.expand(b, -1)}
        pred = model.decoder.estimator(yt, y_mask.expand(b, -1, -1), mu_y.expand(b, -1, -1), t.view(b), e.expand(b, -1),
                                       cond, **kw)
        lm = torch.zeros(1, 1, Tp)
        lm[:, :, ts:T] = 1
        return ((((pred - u) ** 2) * lm).sum((1, 2)) / (lm.sum() * y.shape[0])).tolist()

    for duong in a.ckpt:
        duong = Path(duong)
        if not duong.is_file():
            sys.exit(f"[LỖI] không thấy {duong}")
        t0 = time.time()
        ck = torch.load(duong, map_location="cpu", weights_only=False)
        buoc, tho = int(ck.get("global_step", -1)), "ema" not in ck
        del ck
        model = MatchaTTS.load_from_checkpoint(str(duong), map_location="cpu").eval()
        if not getattr(model.tien_to_cfg, "bat", False):
            sys.exit(f"[LỖI] {duong.name} không có H1 (model.tien_to.bat): không có mel cho sẵn để đo")
        buoc_mh = bool(model.tien_to_cfg.bo_giong_khi_co)
        enc_co = {"theo_mo_hinh": not buoc_mh, "khong": False, "co": True}[a.encoder]
        so = model.audio_mau_cfg.so_khung
        print(f"\n=== {duong.name}: bước {buoc}, {'trọng số thô' if tho else 'bản EMA'}, H1 buộc {buoc_mh}; encoder khi có "
              f"mel cho sẵn: {'có audio mẫu 3 s' if enc_co else 'không audio mẫu, ID rỗng'}")
        mel_cache = {}

        def mel(i):
            if i not in mel_cache:
                mel_cache[i] = doc_mel_day_du(nha[i]["wav"], model.mel_mean, model.mel_std)[0]
            return mel_cache[i]

        def am3(i):
            return doc_audio_mau(nha[i]["wav"], model.mel_mean, model.mel_std, so)[0]

        ket = []
        for k, c in enumerate(cap_chon, 1):
            m_d = mel(c["id"])
            hang = {}
            for ten, nguon in (("dung", c["nguon"]), ("sai", c["khac"])):
                m_n = mel(nguon)
                x, _ = ghep_tien_to(nha[nguon]["ipa"], nha[c["id"]]["ipa"])
                hang[ten] = loss_dich(model, x, torch.cat([m_n, m_d], -1), m_n.shape[-1], am3(nguon) if enc_co else None,
                                      seed=1000 + k)
            x_d = ky_hieu(nha[c["id"]]["ipa"])
            hang["am_dung"] = loss_dich(model, x_d, m_d, 0, am3(c["nguon"]), seed=1000 + k)
            hang["am_sai"] = loss_dich(model, x_d, m_d, 0, am3(c["khac"]), seed=1000 + k)
            tb = {kk: sum(v) / len(v) for kk, v in hang.items()}
            ket.append({**c, "loss": hang, "delta_tien_to": 100 * (tb["dung"] - tb["sai"]) / tb["sai"],
                        "delta_encoder": 100 * (tb["am_dung"] - tb["am_sai"]) / tb["am_sai"]})
            if k % 10 == 0 or k == len(cap_chon):
                print(f"  {k}/{len(cap_chon)} cặp, {time.time() - t0:.0f} s", flush=True)
        cung = [r for r in ket if r["cung_gioi"]]
        m, lo, hi, n = tom([r["delta_tien_to"] for r in cung])
        me, loe, hie, ne = tom([r["delta_encoder"] for r in cung])
        m20 = None
        if buoc == MOC_CHO:
            j20 = Path(a.json_20k) if a.json_20k else duong.with_name(
                duong.stem.replace(f"{MOC_CHO - 1:06d}", f"{MOC_CONG - 1:06d}") + "_cong_som.json")
            if j20.is_file():
                m20 = json.loads(j20.read_text(encoding="utf-8"))["delta_tien_to"][0]
        quyet = phan_quyet(buoc, m, hi, tho, m20)
        print(f"\n  Δ mel cho sẵn đúng người so với người khác (chỉ số cổng, {n} cặp cùng giới): {m:+.2f} % "
              f"[{lo:+.2f}; {hi:+.2f}]")
        for sp in sorted({r["speaker"] for r in ket}):
            ds = [r for r in ket if r["speaker"] == sp]
            v = [r["delta_tien_to"] for r in ds]
            ghi = "" if ds[0]["cung_gioi"] else ", người khác giới, không tính vào chỉ số"
            print(f"    {sp:28s} {sum(v) / len(v):+.2f} % ({len(v)} cặp{ghi})")
        print(f"  Đo thêm: audio mẫu encoder đúng người so với người khác, không mel cho sẵn: {me:+.2f} % [{loe:+.2f}; {hie:+.2f}]")
        print(f"  [{quyet.split(':')[0]}] {quyet}")
        ra = Path(a.out) if a.out and len(a.ckpt) == 1 else duong.with_name(duong.stem + "_cong_som.json")
        ra.write_text(json.dumps({"ckpt": str(duong), "buoc": buoc, "tho": tho, "h1_buoc": buoc_mh, "encoder_co": enc_co,
                                  "t": T_LUOI, "delta_tien_to": [m, lo, hi, n], "delta_encoder": [me, loe, hie, ne],
                                  "phan_quyet": quyet, "cap": ket}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  [XONG] {ra} ({time.time() - t0:.0f} s)")
        del model


if __name__ == "__main__":
    main()
