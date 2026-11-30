#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Căn chỉnh MAS cho giai đoạn B (docs/KE_HOACH_KHOA_LUAN.md mục 3.7): số khung mel của từng ký hiệu trên clip THẬT, tính bằng
mô hình đã train (v1 = ct_abc_step=019999). Dùng để cắt đoạn ngắn 1–5 s (P3) và lấy ranh giới âm tiết cho nhãn 2b. Chạy từ
thư mục gốc Matcha-TTS có overlay (máy nhà: E:/Research/Final/_demo_moi, env matcha_demo); chỉ cần CPU.

  python tools_vi/can_chinh_mas.py --ckpt "E:/Research/Final/runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt" \
      --filelist E:/Research/Matcha-TTS/data/da_giong_v2b/filelists/train.txt \
                 E:/Research/Matcha-TTS/data/da_giong_v2b/filelists/val.txt \
      --goc E:/Research/Matcha-TTS --out E:/Research/Final/data/matcha/giai_doan_b/mas --cpu \
      --kiem-mms E:/Research/Final/do_de_cuong/val_ct/de_cuong/dac_trung.jsonl

Điều kiện giống lúc train (MatchaTTS.forward): ID của giọng và audio mẫu so_khung khung cắt trong CHÍNH clip đó. Lúc train
cắt ngẫu nhiên; ở đây lấy cửa sổ nhiều tiếng nói nhất (tools_vi/audio_mau.chon_cua_so) để chạy lại ra y hệt. Clip ngắn hơn
so_khung + khung_ngoai_toi_thieu không có audio mẫu, như lúc train. MAS y hệt forward, trên mel thật đã chuẩn hóa
(tools_vi/gta_mel.maximum_path: bản Cython nếu đã build, không thì bản numpy, đã kiểm bằng vét cạn: gta_mel.py --tu-kiem).

Kết quả trong --out, mỗi filelist một <tên filelist>.tsv, cột:
  id, spk
  so_khung   số khung mel (256 mẫu, 22 050 Hz) của clip
  audio_mau  khung bắt đầu của audio mẫu; -1 = clip quá ngắn, không có audio mẫu
  ll         log-likelihood trung bình mỗi giá trị mel trên đường MAS; thấp bất thường = nghi căn sai (bảng cuối)
  am_tiet    "đầu-cuối" (khung, nửa mở) phần âm của từng từ IPA = một âm tiết, dấu câu dính kèm không tính; đã bỏ khung
             lặng ở hai đầu (cat_lang: MAS dồn một phần khoảng ngừng vào âm tiết đứng trước dấu câu). Bản thô tính lại
             được từ do_dai (khung_am_tiet)
  do_dai     số khung của từng ký hiệu đã intersperse (ký tự IPA thứ k là ký hiệu 2k+1), tổng = so_khung
  ipa        IPA của filelist
cau_hinh.json: checkpoint, md5 từng filelist, điều kiện. Chạy lại = bỏ qua câu đã có trong tsv, nên dừng giữa chừng (Ctrl+C)
không mất gì. --kiem-mms: so ranh giới âm tiết MAS với căn chỉnh MMS của audio thật (chỉ val 200 có).
"""
import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # như gta_mel.py: import matcha, tools_vi từ cây đang chạy

from tools_vi.gta_mel import HOP, SR, maximum_path, mel_that, tim_duong_dan  # noqa: E402

COT = ["id", "spk", "so_khung", "audio_mau", "ll", "am_tiet", "do_dai", "ipa"]
DIEU_KIEN = "ID + audio mẫu là cửa sổ nhiều tiếng nói nhất trong chính clip (như lúc train); clip ngắn: không audio mẫu"
DAU = ",;:.!?…"
LANG_DB = 25.0      # khung lặng: năng lượng thấp hơn p99 của clip LANG_DB dB, như do_de_cuong.py (mat_lang)


def md5_file(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for khoi in iter(lambda: fh.read(1 << 20), b""):
            h.update(khoi)
    return h.hexdigest()


def khung_am_tiet(ipa: str, do_dai) -> list[tuple[int, int]]:
    """[(khung đầu, khung cuối)) phần âm của từng từ IPA (một âm tiết; dấu câu dính kèm không tính), theo số khung của từng
    ký hiệu đã intersperse: ký tự IPA thứ k là ký hiệu 2k+1 (synth_checkpoints.tu_ipa)."""
    from tools_vi.synth_checkpoints import tu_ipa

    cum = np.concatenate([[0], np.cumsum(np.asarray(do_dai, dtype=np.int64))])
    out = []
    for _a, _b, p0, p1 in tu_ipa(ipa):
        if p1 <= p0:
            raise ValueError(f"từ IPA không có âm trong {ipa!r}")
        out.append((int(cum[2 * p0 + 1]), int(cum[2 * (p1 - 1) + 2])))
    return out


def khung_lang(mel) -> np.ndarray:
    """bool [T]: khung lặng của mel log chưa chuẩn hóa [80, T] (năng lượng 0–8 kHz thấp hơn p99 của clip LANG_DB dB)."""
    db = 10.0 * torch.logsumexp(2.0 * mel.double(), dim=0).cpu().numpy() / math.log(10.0)
    return db < np.percentile(db, 99) - LANG_DB


def cat_lang(spans, lang) -> list[tuple[int, int]]:
    """Bỏ khung lặng ở hai đầu mỗi âm tiết, giữ ít nhất 1 khung. MAS buộc mỗi ký hiệu ít nhất 1 khung và hay dồn một phần
    khoảng ngừng vào ký hiệu cuối của âm tiết đứng trước dấu câu (thử 24 câu val: cuối âm tiết trước dấu câu trễ hơn MMS
    khoảng 250 ms), nên ranh giới âm tiết dùng cho cắt đoạn và nhãn 2b phải bỏ phần lặng này."""
    out = []
    for a, b in spans:
        while a < b - 1 and lang[a]:
            a += 1
        while b - 1 > a and lang[b - 1]:
            b -= 1
        out.append((a, b))
    return out


@torch.inference_mode()
def can_chinh_lo(model, lo, device) -> list[dict]:
    """lo: [(uid, wav, spk, ipa)] -> [{so_khung, audio_mau, ll, do_dai, am_tiet}] đúng thứ tự của lo; am_tiet đã bỏ khung
    lặng ở hai đầu (cat_lang)."""
    from matcha.text import text_to_sequence
    from matcha.utils.model import normalize, sequence_mask
    from matcha.utils.utils import intersperse
    from tools_vi.audio_mau import chon_cua_so, khung_tieng_noi

    c = model.audio_mau_cfg
    seqs = []
    for uid, _w, _s, ipa in lo:
        seq = text_to_sequence(ipa, ["ipa_passthrough"])[0]
        if len(seq) != len(ipa):
            raise ValueError(f"{uid}: {len(ipa)} ký tự IPA nhưng {len(seq)} ký hiệu (ký tự ngoài bảng ký hiệu?)")
        seqs.append(intersperse(seq, 0))
    b = len(lo)
    x = torch.zeros(b, max(map(len, seqs)), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s, device=device)
    x_lengths = torch.tensor([len(s) for s in seqs], device=device)

    mels = []
    for _u, wav, _s, _i in lo:
        m, n = mel_that(wav, device)
        if m.shape[-1] != n // HOP:
            raise AssertionError(f"{wav}: {m.shape[-1]} khung, cần {n // HOP}")
        mels.append(m)
    y_lengths = torch.tensor([m.shape[-1] for m in mels], device=device)
    t_max = int(y_lengths.max())
    y = torch.zeros(b, model.n_feats, t_max, device=device)
    for i, m in enumerate(mels):
        y[i, :, :m.shape[-1]] = normalize(m, model.mel_mean, model.mel_std)

    spks = torch.tensor([s for _, _, s, _ in lo], device=device)
    spk_emb = model.spk_emb(spks.long()) if model.n_spks > 1 else None
    bat_dau = [-1] * b
    if c.bat:
        # như MatchaTTS._cat_audio_mau: so_khung khung trong chính clip (mel đã chuẩn hóa), che khi clip quá ngắn
        am = torch.zeros(b, model.n_feats, c.so_khung, device=device)
        am_mask = torch.zeros(b, 1, c.so_khung, device=device)
        for i, m in enumerate(mels):
            if m.shape[-1] >= c.so_khung + c.khung_ngoai_toi_thieu:
                s, _n = chon_cua_so(khung_tieng_noi(m), c.so_khung)
                am[i] = y[i, :, s:s + c.so_khung]
                am_mask[i] = 1.0
                bat_dau[i] = int(s)
        mu_x, _logw, x_mask, _ra = model.encoder(x, x_lengths, spk_emb, am, am_mask)
    else:
        mu_x, _logw, x_mask = model.encoder(x, x_lengths, spk_emb)[:3]

    # MAS y hệt MatchaTTS.forward
    y_mask = sequence_mask(y_lengths, t_max).unsqueeze(1).to(x_mask.dtype)
    attn_mask = x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)
    const = -0.5 * math.log(2 * math.pi) * model.n_feats
    factor = -0.5 * torch.ones(mu_x.shape, dtype=mu_x.dtype, device=mu_x.device)
    y_square = torch.matmul(factor.transpose(1, 2), y ** 2)
    y_mu_double = torch.matmul(2.0 * (factor * mu_x).transpose(1, 2), y)
    mu_square = torch.sum(factor * (mu_x ** 2), 1).unsqueeze(-1)
    log_prior = y_square - y_mu_double + mu_square + const
    attn = maximum_path(log_prior, attn_mask.squeeze(1))                 # [B, T_x, T_y]
    dur = attn.sum(-1)
    ll = (log_prior * attn).sum((1, 2)) / (y_lengths * model.n_feats)

    out = []
    for i in range(b):
        d = dur[i, :len(seqs[i])].round().long().cpu().numpy()
        if int(d.sum()) != int(y_lengths[i]) or int(d.min()) < 1:
            raise AssertionError(f"{lo[i][0]}: tổng độ dài {int(d.sum())} khác {int(y_lengths[i])} khung, hoặc có ký "
                                 f"hiệu 0 khung")
        at = cat_lang(khung_am_tiet(lo[i][3], d), khung_lang(mels[i]))
        out.append({"so_khung": int(y_lengths[i]), "audio_mau": bat_dau[i], "ll": round(float(ll[i]), 4), "do_dai": d,
                    "am_tiet": at})
    return out


def doc_tsv(p: Path) -> dict:
    if not p.is_file():
        return {}
    with p.open(encoding="utf-8", newline="") as fh:
        return {r["id"]: r for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)}


def kiem_cau_hinh(out: Path, cfg: dict, fl_md5: dict) -> None:
    """cau_hinh.json: cùng checkpoint và điều kiện mới được ghi tiếp vào thư mục cũ; filelist trùng tên phải trùng md5."""
    p = out / "cau_hinh.json"
    cu = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    khac = {k: (cu[k], v) for k, v in cfg.items() if k in cu and cu[k] != v}
    for ten, h in fl_md5.items():
        if ten in cu.get("filelist", {}) and cu["filelist"][ten] != h:
            khac[f"filelist {ten}"] = (cu["filelist"][ten], h)
    if khac:
        sys.exit(f"[LỖI] {out} đã có kết quả với cấu hình khác {khac}: chọn --out khác hoặc xóa thư mục đó")
    p.write_text(json.dumps({**cfg, "filelist": {**cu.get("filelist", {}), **fl_md5}}, ensure_ascii=False, indent=1),
                 encoding="utf-8")


def tom_tat(ten: str, kq: dict) -> None:
    rows = list(kq.values())
    so_khung = np.array([int(r["so_khung"]) for r in rows])
    ll = np.array([float(r["ll"]) for r in rows])
    co_am = sum(int(r["audio_mau"]) >= 0 for r in rows)
    am_tiet = np.array([int(b) - int(a) for r in rows for a, b in (s.split("-") for s in r["am_tiet"].split())])
    print(f"\n[{ten}] {len(rows)} câu, {so_khung.sum() * HOP / SR / 3600:.2f} giờ | có audio mẫu {co_am} | ll trung vị "
          f"{np.median(ll):.3f}, p1 {np.percentile(ll, 1):.3f}")
    ms = HOP / SR * 1000
    print(f"  âm tiết: {am_tiet.size} | độ dài (ms) p1 {np.percentile(am_tiet, 1) * ms:.0f}, trung vị "
          f"{np.median(am_tiet) * ms:.0f}, p99 {np.percentile(am_tiet, 99) * ms:.0f}, dài nhất {am_tiet.max() * ms:.0f}")
    for r in sorted(rows, key=lambda r: float(r["ll"]))[:5]:
        print(f"    ll thấp nhất: {r['id']} {r['ll']}")


def kiem_mms(kq: dict, wav_cua: dict, cache: Path) -> None:
    """So ranh giới âm tiết MAS với MMS (do_de_cuong/val_ct/de_cuong/dac_trung.jsonl, khóa _goc/<id>.wav như
    dung_val_ngan.py). Lệch = MAS − MMS (giây)."""
    mms = {}
    with cache.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            ten_file, kich_thuoc, _ = r["k"].split("|")
            if ten_file.startswith("_goc/") and "can" in r:
                mms[Path(ten_file).stem] = (int(kich_thuoc), r["can"])
    giay = HOP / SR
    lech = {}                                   # (bản, ranh giới) -> [MAS − MMS, giây]
    so, bo = 0, Counter()
    for uid, r in kq.items():
        if uid not in mms:
            bo["chưa có MMS"] += 1
            continue
        kt, spans = mms[uid]
        if Path(wav_cua[uid]).stat().st_size != kt:
            bo["wav khác file đã căn MMS"] += 1
            continue
        ban = {"MAS thô": khung_am_tiet(r["ipa"], [int(v) for v in r["do_dai"].split()]),
               "MAS bỏ lặng (cột am_tiet)": [tuple(int(v) for v in s.split("-")) for s in r["am_tiet"].split()]}
        if any(len(v) != len(spans) for v in ban.values()):
            bo["số âm tiết khác"] += 1
            continue
        tu = r["ipa"].split(" ")
        for ten, mas in ban.items():
            for j, ((a, b), (s0, s1)) in enumerate(zip(mas, spans)):
                lech.setdefault((ten, "đầu âm tiết"), []).append(a * giay - s0)
                lech.setdefault((ten, "cuối âm tiết"), []).append(b * giay - s1)
                if j < len(tu) - 1 and tu[j][-1] in DAU:
                    lech.setdefault((ten, "cuối âm tiết trước dấu câu"), []).append(b * giay - s1)
        so += 1
    if not so:
        print(f"\n[KIỂM MMS] không câu nào so được ({dict(bo)})")
        return
    print(f"\n[KIỂM MMS] {so} câu so được" + (f", bỏ {dict(bo)}" if bo else "") + "; lệch = MAS − MMS")
    print("  | bản | ranh giới | số | |lệch| trung vị | |lệch| p90 | <= 50 ms | lệch TB (thiên lệch) |")
    for (ten, bien), v in lech.items():
        a = np.abs(np.array(v)) * 1000
        print(f"  | {ten} | {bien} | {a.size} | {np.median(a):.0f} ms | {np.percentile(a, 90):.0f} ms | "
              f"{np.mean(a <= 50) * 100:.1f} % | {float(np.mean(v)) * 1000:+.0f} ms |")


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--filelist", nargs="+", required=True, help="wav|spk|ipa (data/da_giong_v2b/filelists/*.txt)")
    ap.add_argument("--goc", default=".", help="Gốc của đường dẫn tương đối trong filelist (thư mục Matcha-TTS)")
    ap.add_argument("--ids", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="Chỉ các giọng này (mặc định 5 giọng web)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--gioi-han", type=int, default=0, help="Chỉ N câu đầu mỗi filelist (chạy thử)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--kiem-mms", default=None, metavar="JSONL", help="dac_trung.jsonl có căn chỉnh MMS của val")
    args = ap.parse_args()

    from matcha.models.matcha_tts import MatchaTTS

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = MatchaTTS.load_from_checkpoint(args.ckpt, map_location=device).eval()
    c = model.audio_mau_cfg
    cfg = {"ckpt": Path(args.ckpt).name, "ckpt_bytes": Path(args.ckpt).stat().st_size, "dieu_kien": DIEU_KIEN,
           "so_khung_audio_mau": int(c.so_khung) if c.bat else None, "ids": args.ids}
    kiem_cau_hinh(out, cfg, {Path(fl).name: md5_file(fl) for fl in args.filelist})
    print(f"[MÔ HÌNH] {args.ckpt} | {device} | {DIEU_KIEN}")

    for fl in args.filelist:
        rows = []
        for line in Path(fl).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            wav, spk, ipa = line.split("|", 2)
            if int(spk) in args.ids:
                rows.append((Path(wav).stem, str(tim_duong_dan(wav, args.goc)), int(spk), ipa))
        if args.gioi_han:
            rows = rows[:args.gioi_han]
        p_tsv = out / f"{Path(fl).stem}.tsv"
        kq = doc_tsv(p_tsv)
        can = [r for r in rows if r[0] not in kq]
        dai = {r[0]: sf.info(r[1]).frames // HOP for r in can}
        can.sort(key=lambda r: dai[r[0]])                       # lô gồm câu dài gần nhau: ít đệm
        tong = sum(dai.values())
        print(f"\n[{Path(fl).name}] {len(rows)} câu, đã có {len(rows) - len(can)}, cần căn {len(can)} "
              f"({tong * HOP / SR / 3600:.2f} giờ)", flush=True)
        t0, xong, xong_khung = time.time(), 0, 0
        moi = not p_tsv.is_file()
        with p_tsv.open("a", encoding="utf-8", newline="\n") as fh:
            if moi:
                fh.write("\t".join(COT) + "\n")
            for b in range(0, len(can), args.batch):
                lo = can[b:b + args.batch]
                for (uid, _w, spk, ipa), r in zip(lo, can_chinh_lo(model, lo, device)):
                    at = " ".join(f"{a}-{e}" for a, e in r["am_tiet"])
                    dong = {"id": uid, "spk": str(spk), "so_khung": str(r["so_khung"]), "audio_mau": str(r["audio_mau"]),
                            "ll": str(r["ll"]), "am_tiet": at, "do_dai": " ".join(map(str, r["do_dai"])), "ipa": ipa}
                    fh.write("\t".join(dong[k] for k in COT) + "\n")
                    kq[uid] = dong
                fh.flush()
                xong += len(lo)
                xong_khung += sum(dai[u] for u, *_ in lo)
                tg = time.time() - t0
                print(f"  {xong}/{len(can)} câu | {tg:.0f} s | còn khoảng {tg / xong_khung * (tong - xong_khung) / 60:.1f} "
                      f"phút", flush=True)
        kq = {r[0]: kq[r[0]] for r in rows}
        tom_tat(Path(fl).stem, kq)
        if args.kiem_mms:
            kiem_mms(kq, {r[0]: r[1] for r in rows}, Path(args.kiem_mms))
    print(f"\n[XONG] {out}")


if __name__ == "__main__":
    main()
