#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Giai đoạn C (docs/KE_HOACH_KHOA_LUAN.md mục 3.7): phần số đo của các luật P3 và 2b, trên kết quả của matcha_prep/do_p3.sh.
Phần nghe (P3 luật 2–3, 2b luật 3–4, A/B zero-shot) làm ở giai đoạn D.

  python matcha_prep/giai_doan_c.py tao-the-2b          # một lần, máy nhà: data/matcha/giai_doan_b/the_2b.tsv
  python matcha_prep/giai_doan_c.py phan-tich --do ~/Matcha-TTS/do_p3     # do_p3.sh quyet gọi lệnh này

Đầu vào của phan-tich (--do, cây của do_p3.sh):
  val200/_bao_cao/chi_tiet.tsv (+ de_cuong/dac_trung.jsonl, wav)   do_de_cuong.py trên mọi cấu hình của val 200
  val_ngan/_bao_cao/chi_tiet.tsv                                 như trên, val ngắn
  val_zs/danh_gia_audio_mau/chi_tiet.tsv                         danh_gia.py --audio-mau (CER, SECS ECAPA)
  val200/<mốc 2b>_..._the_2b_.../hai_luot.tsv                     số đo hai lượt của tools_vi/synth_checkpoints.py
Tên thư mục cấu hình: <bản>_step<6 số>_round_t0.3_k1_sc<hậu tố>, bản = ct_abc_moi hoặc ct_abc (v1, mốc 019999), p3_v2,
p3_2b. v1 là bản v2 khởi tạo từ: ct_abc_moi (công thức ct_abc trên mô hình nền train tiếp, Z1-3b) khi đã đo, không thì
ct_abc.

Luật (viết trước khi có số; KE_HOACH mục 3.7). So theo cặp câu, khoảng tin cậy 95 %; bỏ câu có từ nước ngoài
(cau_tieng_anh.tsv) ở val 200 và val ngắn; val_zs không bỏ câu (so theo cặp với v1 trên cùng câu).
  P3-6 rào zero-shot, mỗi mốc so với v1: CER trung bình không tăng quá 0,5 điểm và SECS ECAPA (câu sinh, audio mẫu) không giảm
       quá 0,01.
  P3-1 chọn mốc v2: trong các mốc qua P3-6 (không mốc nào qua thì xét mọi mốc, v2 chỉ cho chế độ chọn giọng), các mốc có độ dài
       TB 0,95–1,05 và SECS khác câu không thấp hơn v1 quá 0,01; lấy lỗi mới thấp nhất, các mốc chênh dưới 0,3 điểm thì lấy
       mốc sớm nhất.
  P3-2 phần số đo, mốc đã chọn so với v1: val 200 cận trên hiệu lỗi mới <= +1,0 điểm và SECS khác câu không giảm quá 0,01;
       val ngắn lỗi mới giảm (cận trên < 0).
  P3-4 đệm câu ngắn trên mốc đã chọn (luật 4 của P1): val ngắn, lỗi mới có đệm − không đệm có cận trên < 0, hoặc
       |độ dài sinh/thật − 1| giảm ít nhất 0,1.
  P3-5 vocoder trên mel của mốc đã chọn: CER của HiFi-GAN ft g_00050000 <= CER của universal + 0,00025 cộng 0,5 điểm.
  2b-1 mỗi mốc 2b: lượt 1 qua rào so với mốc v2 đã chọn (cận trên hiệu lỗi mới <= +1,0 điểm, độ dài 0,95–1,05, SECS khác câu
       không giảm quá 0,01) và khớp điều khiển (Δ mức đo được / Δ yêu cầu trong 0,7–1,3) ở ít nhất 80 % số từ; lấy mốc khớp
       cao nhất, chênh dưới 5 điểm thì mốc sớm hơn. Chỉ xét mốc qua P3-6; không mốc nào thì chọn như trên và 2b chỉ dùng
       cho chế độ chọn giọng. Không mốc nào đạt: 2b không đạt. _Chi tiết thêm 26/11/2026, trước khi đo:_ mẫu số của khớp
       điều khiển là các từ được nhấn có nhãn ở lượt 1 (Δ đã được yêu cầu); từ không đo được ở lượt 2 tính là không khớp.
       Không có mốc v2 đã chọn thì so lượt 1 với v1.
  2b-2 mốc 2b đã chọn, ở từ được nhấn: tỉ lệ lỗi mới và tỉ lệ lỗi riêng thanh của lượt 2 không cao hơn lượt 1 quá 1 điểm.
"""
import argparse
import csv
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

BO_CAU = ROOT / "data/matcha/giai_doan_a/cau_tieng_anh.tsv"
THE_2B = ROOT / "data/matcha/giai_doan_b/the_2b.tsv"
MAU_TEN = re.compile(r"^(?P<ban>ct_abc_moi|ct_abc|p3_v2|p3_2b)_step(?P<buoc>\d{6})_round_t0\.3_k1_sc(?P<hau>.*)$")
HAU = {"web": "_hifigan_ft_idaudio", "universal": "_idaudio", "dem": "_dem_hifigan_ft_idaudio",
       "the_2b": "_the_2b_hifigan_ft_idaudio", "zs": "_kr0.02"}
NG = {"loi_tang": 1.0, "dai": (0.95, 1.05), "secs_giam": 0.01, "chenh_loi": 0.3, "toc_giam": 0.1, "zs_cer": 0.005,
      "zs_secs": 0.01, "voc_cer": 0.5, "khop": (0.7, 1.3), "khop_ty_le": 0.80, "chenh_khop": 5.0, "loi_2b": 1.0}


def doc_tsv(p) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def so(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


# ------------------------------------------------------------------ tao-the-2b

def cmd_tao_the_2b(a):
    from do_de_cuong import am_tiet
    from giai_doan_a import NGAT, chon_the, doc_bo, van_co_the

    data = Path(a.data)
    meta = {r["id"]: r for r in doc_tsv(data / "metadata.tsv")}
    pc = {int(r["id"]): r["phong_cach"] for r in doc_tsv(a.speakers)}
    bo = doc_bo(a.bo_cau)
    rng = random.Random(a.seed)
    hang, bo_qua = [], Counter()
    for ln in open(data / "filelists" / "val.txt", encoding="utf-8"):
        if not ln.strip():
            continue
        p, spk, ipa = ln.rstrip("\n").split("|")[:3]
        uid, s = Path(p).stem, int(spk)
        if s not in a.ids:
            continue
        if uid in bo:
            bo_qua["từ nước ngoài"] += 1
            continue
        ipa_tu = ipa.split(" ")
        van_tu = meta[uid]["text_norm"].replace("-", " ").split()
        # chỉ số từ phải trùng cả với âm tiết của bộ đếm lỗi ASR (do_de_cuong.am_tiet) để luật 2b-2 đọc đúng âm tiết
        if not len(ipa_tu) == len(van_tu) == len(am_tiet(meta[uid]["text_norm"])):
            bo_qua["số từ IPA khác văn bản"] += 1
            continue
        t = chon_the("nhan", ipa_tu, van_tu, rng, NGAT.get(pc[s], 0.5))
        if t is None:
            bo_qua["không có từ hợp lệ"] += 1
            continue
        van, hl, mo_ta = van_co_the(van_tu, t)
        hang.append({"id": uid, "spk": s, "ten": meta[uid]["ten"], "loai": "nhan", "the": json.dumps([t], ensure_ascii=False),
                     "mo_ta": mo_ta, "text_the": van, "html": hl})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cot = list(hang[0])
    with out.open("w", encoding="utf-8", newline="\n") as fh:     # ghi tay: JSON có nháy kép, đọc lại bằng QUOTE_NONE
        fh.write("\t".join(cot) + "\n")
        for h in hang:
            fh.write("\t".join(str(h[c]).replace("\t", " ") for c in cot) + "\n")
    print(f"[XONG] {out}: {len(hang)} câu ({dict(Counter(h['ten'] for h in hang))}); bỏ {dict(bo_qua)}")
    for h in hang[:3]:
        print(f"  {h['id']}: {h['mo_ta']} | {h['text_the']}")


# ------------------------------------------------------------------ phan-tich

def tach_ten(c: str):
    m = MAU_TEN.match(c)
    if not m:
        return None
    hau = next((k for k, v in HAU.items() if m["hau"] == v), None)
    return (m["ban"], int(m["buoc"]), hau) if hau else None


def ten(ban: str, buoc: int, hau: str) -> str:
    return f"{ban}_step{buoc:06d}_round_t0.3_k1_sc{HAU[hau]}"


def f_h(h: dict, nd=2) -> str:
    if not h or not h.get("n"):
        return "—"
    if not math.isfinite(h.get("lo", math.nan)):
        return f"{h['tb']:+.{nd}f} (n {h['n']})"
    return f"{h['tb']:+.{nd}f} [{h['lo']:+.{nd}f}; {h['hi']:+.{nd}f}] (n {h['n']})"


def hieu_cap(a: dict, b: dict) -> dict:
    """Hiệu ghép cặp theo khóa a − b (bỏ NaN), khoảng tin cậy 95 %."""
    d = np.array([a[k] - b[k] for k in a if k in b], dtype=float)
    d = d[np.isfinite(d)]
    if not d.size:
        return {"tb": math.nan, "lo": math.nan, "hi": math.nan, "n": 0}
    ci = 1.96 * d.std(ddof=1) / math.sqrt(d.size) if d.size > 1 else math.nan
    return {"tb": float(d.mean()), "lo": float(d.mean() - ci), "hi": float(d.mean() + ci), "n": int(d.size)}


def doc_zs(p: Path) -> dict:
    """danh_gia.py --audio-mau chi_tiet.tsv -> {điều kiện: {id: (cer, secs_ecapa)}}."""
    out = defaultdict(dict)
    if p.is_file():
        for r in doc_tsv(p):
            out[r["cond"]][r["id"]] = (so(r["cer"]), so(r.get("secs_ecapa")))
    return out


def rao_zs(zs: dict, c: str, c_v1: str) -> dict:
    if c not in zs or c_v1 not in zs:
        return {"co": False, "ly_do": "chưa đo zero-shot"}
    a, b = zs[c], zs[c_v1]
    h_cer = hieu_cap({k: v[0] for k, v in a.items()}, {k: v[0] for k, v in b.items()})
    h_secs = hieu_cap({k: v[1] for k, v in a.items()}, {k: v[1] for k, v in b.items()})
    dat = h_cer["n"] > 0 and h_cer["tb"] <= NG["zs_cer"] and h_secs["n"] > 0 and h_secs["tb"] >= -NG["zs_secs"]
    return {"co": True, "dat": bool(dat), "cer": h_cer, "secs": h_secs}


def khop_dieu_khien(p: Path) -> dict:
    """hai_luot.tsv -> tỉ lệ từ khớp (Δ mức đo được / yêu cầu trong NG['khop']) trên các từ có nhãn ở lượt 1."""
    if not p.is_file():
        return {"n": 0}
    rows = [r for r in doc_tsv(p) if r["loai"] == "nhan" and r["co_l1"] == "1" and abs(so(r["yc_muc"])) > 1e-6]
    ti_le = []
    for r in rows:
        if r["co_l2"] != "1":
            ti_le.append(math.nan)
            continue
        ti_le.append((so(r["l2_muc"]) - so(r["l1_muc"])) / so(r["yc_muc"]))
    v = np.array(ti_le, dtype=float)
    khop = np.isfinite(v) & (v >= NG["khop"][0]) & (v <= NG["khop"][1])
    theo_thanh = {}
    for th in sorted({r["thanh"] for r in rows}):
        m = np.array([r["thanh"] == th for r in rows])
        theo_thanh[th] = {"n": int(m.sum()), "khop": float(khop[m].mean() * 100) if m.any() else math.nan}
    tat = [r for r in doc_tsv(p) if r["loai"] == "nhan"]
    return {"n": len(rows), "n_the": len(tat), "khop": float(khop.mean() * 100) if rows else math.nan,
            "ti_le_trung_vi": float(np.nanmedian(v)) if np.isfinite(v).any() else math.nan,
            "khong_do_l2": int((~np.isfinite(v)).sum()), "theo_thanh": theo_thanh}


def loi_tu_nhan(D, c: str, the: dict, ids: list[str]) -> dict:
    """Tỉ lệ (%) lỗi mới và lỗi riêng thanh ở từ được nhấn của cấu hình c (trạng thái âm tiết theo ASR, phan_tich_sau)."""
    moi = thanh = n = 0
    for i in ids:
        if (c, i) not in D.TT or ("_goc", i) not in D.TT or i not in the:
            continue
        st, st0 = D.TT[(c, i)][0], D.TT[("_goc", i)][0]
        for k in the[i]:
            if k < len(st) and len(st) == len(st0):
                n += 1
                moi += st[k] != "ok" and st0[k] == "ok"
                thanh += st[k] == "thanh"
    return {"n": n, "loi_moi": 100 * moi / n if n else math.nan, "loi_thanh": 100 * thanh / n if n else math.nan}


def cmd_phan_tich(a):
    from chot_phuong_an import DuLieu
    from giai_doan_a import doc_bo

    goc = Path(a.do)
    out = Path(a.out) if a.out else goc / "_giai_doan_c"
    out.mkdir(parents=True, exist_ok=True)
    bo = doc_bo(a.bo_cau)
    D = DuLieu(goc / "val200", goc / "val200" / "_bao_cao", 25.0, 0.2)
    ids = [i for i in D.ids if i not in bo]
    Dn = None
    if (goc / "val_ngan" / "_bao_cao" / "chi_tiet.tsv").is_file():
        Dn = DuLieu(goc / "val_ngan", goc / "val_ngan" / "_bao_cao", 25.0, 0.2)
    ids_n = [i for i in Dn.ids if i not in bo] if Dn else []
    zs = doc_zs(goc / "val_zs" / "danh_gia_audio_mau" / "chi_tiet.tsv")
    cau_the = {}
    if Path(a.the_2b).is_file():
        cau_the = {r["id"]: [int(t["a"]) for t in json.loads(r["the"])] for r in doc_tsv(a.the_2b)}

    moc = defaultdict(set)                                 # bản -> các bước có cấu hình web ở val 200
    for c in D.conds:
        t = tach_ten(c)
        if t and t[2] == "web":
            moc[t[0]].add(t[1])
    ban_v1 = "ct_abc_moi" if 19999 in moc.get("ct_abc_moi", set()) else "ct_abc"
    if 19999 not in moc.get(ban_v1, set()):
        sys.exit(f"[LỖI] {goc}/val200 chưa có v1 ({ten('ct_abc_moi', 19999, 'web')} hoặc {ten('ct_abc', 19999, 'web')}): "
                 "chạy do_p3.sh moc với checkpoint v1")
    v1 = ten(ban_v1, 19999, "web")
    zs_v1 = ten(ban_v1, 19999, "zs")
    L = [f"# Giai đoạn C: số đo các luật P3 và 2b — `{goc}`", "",
         f"- val 200: {len(ids)} câu (bỏ {len(D.ids) - len(ids)} câu có từ nước ngoài); val ngắn: {len(ids_n)} đoạn; "
         f"val_zs: {len(zs.get(zs_v1, {}))} câu so theo cặp.",
         "- Hiệu = mốc − đối chứng, theo cặp câu, [khoảng tin cậy 95 %]. Lỗi mới, CER: điểm phần trăm.", ""]
    tom = {"v1": v1, "ngay_luat": "2026-11-26"}

    # ---- P3 ----
    hang, ung = [], []
    for b in sorted(moc.get("p3_v2", [])):
        c = ten("p3_v2", b, "web")
        h_loi, h_secs = D.hieu(c, v1, "loi_moi", ids), D.hieu(c, v1, "secs_kc", ids)
        dai = D.tb(c, "dai", ids)[0]
        z = rao_zs(zs, ten("p3_v2", b, "zs"), zs_v1)
        du_dk = NG["dai"][0] <= dai <= NG["dai"][1] and h_secs["n"] > 0 and h_secs["tb"] >= -NG["secs_giam"]
        hang.append({"buoc": b, "c": c, "loi": D.tb(c, "loi_moi", ids)[0], "h_loi": h_loi, "dai": dai, "h_secs": h_secs,
                     "zs": z, "du_dk": du_dk})
    qua6 = [h for h in hang if h["zs"].get("dat")]
    xet = qua6 or hang
    ung = [h for h in xet if h["du_dk"]]
    chon = None
    if ung:
        tot = min(h["loi"] for h in ung)
        chon = min((h for h in ung if h["loi"] - tot < NG["chenh_loi"]), key=lambda h: h["buoc"])
    L += ["## P3, v2", "", f"Mức v1: lỗi mới {D.tb(v1, 'loi_moi', ids)[0]:.2f} điểm, độ dài {D.tb(v1, 'dai', ids)[0]:.3f}, "
          f"SECS khác câu {D.tb(v1, 'secs_kc', ids)[0]:.3f}.", "",
          "| Mốc | lỗi mới | hiệu lỗi mới so v1 | độ dài TB | hiệu SECS khác câu | zero-shot: hiệu CER | hiệu SECS ECAPA | "
          "P3-6 | đủ điều kiện chọn |", "|---|---|---|---|---|---|---|---|---|"]
    for h in hang:
        z = h["zs"]
        L.append(f"| {h['buoc']} | {h['loi']:.2f} | {f_h(h['h_loi'])} | {h['dai']:.3f} | {f_h(h['h_secs'], 3)} | "
                 f"{f_h({k: v * 100 if k != 'n' else v for k, v in z['cer'].items()}) if z.get('co') else '—'} | "
                 f"{f_h(z['secs'], 3) if z.get('co') else '—'} | {'đạt' if z.get('dat') else 'không'} | "
                 f"{'có' if h['du_dk'] else 'không'} |")
    p3 = {"moc": [{"buoc": h["buoc"], "loi_moi": h["loi"], "dai": h["dai"], "rao_zs": bool(h["zs"].get("dat")),
                   "du_dieu_kien": bool(h["du_dk"])} for h in hang]}
    if chon is None:
        L += ["", "**P3-1: không mốc nào đủ điều kiện chọn (độ dài, SECS khác câu). P3 không đạt.**", ""]
        p3["chon"] = None
    else:
        c = chon["c"]
        h_ngan = Dn.hieu(ten("p3_v2", chon["buoc"], "web"), v1, "loi_moi", ids_n) if Dn else {}
        r2_200 = chon["h_loi"]["n"] > 1 and chon["h_loi"]["hi"] <= NG["loi_tang"] and chon["h_secs"]["tb"] >= -NG["secs_giam"]
        r2_ngan = bool(h_ngan) and h_ngan.get("n", 0) > 1 and h_ngan["hi"] < 0
        p3.update({"chon": chon["buoc"], "chi_chon_giong": not qua6, "luat2_val200": bool(r2_200),
                   "luat2_val_ngan": bool(r2_ngan)})
        L += ["", f"**P3-1: chọn mốc {chon['buoc']}**" + (" (không mốc nào qua P3-6: v2 chỉ dùng cho chế độ chọn giọng)"
                                                         if not qua6 else "") + ".", "",
              f"- P3-2 val 200: hiệu lỗi mới {f_h(chon['h_loi'])} (cận trên <= +{NG['loi_tang']:g}), hiệu SECS khác câu "
              f"{f_h(chon['h_secs'], 3)}: **{'đạt' if r2_200 else 'không đạt'}**.",
              f"- P3-2 val ngắn: hiệu lỗi mới {f_h(h_ngan)} (cần cận trên < 0): **{'đạt' if r2_ngan else 'không đạt'}**."]
        # P3-4
        if Dn:
            c_kd, c_cd = ten("p3_v2", chon["buoc"], "web"), ten("p3_v2", chon["buoc"], "dem")
            if c_cd in Dn.conds:
                h_dem = Dn.hieu(c_cd, c_kd, "loi_moi", ids_n)
                d = []                            # như giai_doan_a.py: |tốc độ sinh/thật − 1|, có đệm − không đệm
                for i in ids_n:
                    try:
                        g, x, y = (float(Dn.R[(cc, i)]["toc_do"]) for cc in ("_goc", c_cd, c_kd))
                    except (KeyError, ValueError):
                        continue
                    if all(math.isfinite(v) and v > 0 for v in (g, x, y)):
                        d.append(abs(x / g - 1) - abs(y / g - 1))
                tb_d = float(np.mean(d)) if d else math.nan
                r4 = (h_dem.get("n", 0) > 1 and h_dem["hi"] < 0) or (math.isfinite(tb_d) and tb_d <= -NG["toc_giam"])
                p3["luat4_dem"] = bool(r4)
                L.append(f"- P3-4 đệm câu ngắn: hiệu lỗi mới có đệm − không đệm {f_h(h_dem)}, |tốc độ/thật − 1| có − không "
                         f"đệm {tb_d:+.3f} (n {len(d)}): **{'số đo đạt' if r4 else 'không bật đệm'}**"
                         + (" (còn A/B 10 câu ngắn ở giai đoạn D)." if r4 else "."))
        # P3-5
        c_uni = ten("p3_v2", chon["buoc"], "universal")
        if c_uni in D.conds:
            cer_ft, cer_uni = D.tb(c, "cer", ids)[0], D.tb(c_uni, "cer", ids)[0]
            r5 = cer_ft <= cer_uni + NG["voc_cer"]
            p3["luat5_vocoder"] = bool(r5)
            L.append(f"- P3-5 vocoder trên mel v2: CER HiFi-GAN ft {cer_ft:.2f} %, universal + 0,00025 {cer_uni:.2f} %: "
                     f"**{'giữ g_00050000' if r5 else 'không đạt: tinh chỉnh tiếp HiFi-GAN trên mel GTA của v2'}**.")
        L.append("- Còn lại ở giai đoạn D: A/B 20 cặp (P3-2), chọn ID 1/7 và 2/8 (P3-3), A/B zero-shot 10 cặp (P3-6).")
    tom["p3"] = p3

    # ---- 2b ----
    doi_chung = ten("p3_v2", chon["buoc"], "web") if chon else v1
    hang_2b = []
    for b in sorted(moc.get("p3_2b", [])):
        c = ten("p3_2b", b, "web")
        h_loi, h_secs = D.hieu(c, doi_chung, "loi_moi", ids), D.hieu(c, doi_chung, "secs_kc", ids)
        dai = D.tb(c, "dai", ids)[0]
        rao = (h_loi["n"] > 1 and h_loi["hi"] <= NG["loi_tang"] and NG["dai"][0] <= dai <= NG["dai"][1]
               and h_secs["n"] > 0 and h_secs["tb"] >= -NG["secs_giam"])
        k = khop_dieu_khien(goc / "val200" / ten("p3_2b", b, "the_2b") / "hai_luot.tsv")
        z = rao_zs(zs, ten("p3_2b", b, "zs"), zs_v1)
        dat = rao and k.get("n", 0) > 0 and k["khop"] >= NG["khop_ty_le"] * 100
        hang_2b.append({"buoc": b, "c": c, "h_loi": h_loi, "dai": dai, "h_secs": h_secs, "rao": rao, "khop": k, "zs": z,
                        "dat": dat})
    L += ["", "## 2b", "", f"Lượt 1 so với `{doi_chung}`" + (" (chưa có mốc v2 đã chọn: so với v1)" if not chon else "") + ".",
          "", "| Mốc | hiệu lỗi mới | độ dài TB | hiệu SECS khác câu | rào | khớp điều khiển % (từ) | tỉ lệ trung vị | "
          "zero-shot P3-6 | đạt 2b-1 |", "|---|---|---|---|---|---|---|---|---|"]
    for h in hang_2b:
        k = h["khop"]
        L.append(f"| {h['buoc']} | {f_h(h['h_loi'])} | {h['dai']:.3f} | {f_h(h['h_secs'], 3)} | {'qua' if h['rao'] else 'không'}"
                 f" | {k.get('khop', math.nan):.1f} ({k.get('n', 0)}) | {k.get('ti_le_trung_vi', math.nan):.2f} | "
                 f"{'đạt' if h['zs'].get('dat') else 'không'} | {'có' if h['dat'] else 'không'} |")
    dat_2b = [h for h in hang_2b if h["dat"]]
    dat_zs = [h for h in dat_2b if h["zs"].get("dat")]
    xet2 = dat_zs or dat_2b
    chon2 = None
    if xet2:
        tot = max(h["khop"]["khop"] for h in xet2)
        chon2 = min((h for h in xet2 if tot - h["khop"]["khop"] < NG["chenh_khop"]), key=lambda h: h["buoc"])
    b2 = {"doi_chung": doi_chung, "moc": [{"buoc": h["buoc"], "rao": bool(h["rao"]), "khop": h["khop"].get("khop"),
                                         "rao_zs": bool(h["zs"].get("dat")), "dat": bool(h["dat"])} for h in hang_2b]}
    if chon2 is None:
        L += ["", "**2b-1: không mốc nào đạt. 2b không đạt (báo cáo kết quả âm tính).**"]
        b2["chon"] = None
    else:
        b2.update({"chon": chon2["buoc"], "chi_chon_giong": not dat_zs})
        k = chon2["khop"]
        L += ["", f"**2b-1: chọn mốc {chon2['buoc']}**" + (" (không mốc đạt nào qua P3-6: 2b chỉ cho chế độ chọn giọng)"
                                                          if not dat_zs else "") + ".",
              "- Khớp theo thanh: " + "; ".join(f"{th} {v['khop']:.0f} % ({v['n']})" for th, v in k["theo_thanh"].items())
              + f"; {k['khong_do_l2']} từ không đo được ở lượt 2."]
        ids_the = [i for i in ids if i in cau_the]
        l1 = loi_tu_nhan(D, chon2["c"], cau_the, ids_the)
        l2 = loi_tu_nhan(D, ten("p3_2b", chon2["buoc"], "the_2b"), cau_the, ids_the)
        r2 = (l1["n"] > 0 and l2["n"] > 0 and l2["loi_moi"] - l1["loi_moi"] <= NG["loi_2b"]
              and l2["loi_thanh"] - l1["loi_thanh"] <= NG["loi_2b"])
        b2["luat2"] = bool(r2)
        L.append(f"- 2b-2 ở {l2['n']} từ được nhấn: lỗi mới {l1['loi_moi']:.1f} → {l2['loi_moi']:.1f} %, lỗi riêng thanh "
                 f"{l1['loi_thanh']:.1f} → {l2['loi_thanh']:.1f} % (mỗi loại tăng không quá {NG['loi_2b']:g} điểm): "
                 f"**{'đạt' if r2 else 'không đạt'}**.")
        L.append("- Còn lại ở giai đoạn D: A/B 15 cặp không thẻ (2b-3), bài đoán từ nhấn 30 câu (2b-4).")
    tom["2b"] = b2
    (out / "bao_cao_giai_doan_c.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "tom_tat.json").write_text(json.dumps(tom, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))
    print(f"\n[XONG] {out / 'bao_cao_giai_doan_c.md'}, tom_tat.json")


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="lenh", required=True)
    t = sub.add_parser("tao-the-2b", help="Mỗi câu val 200 (bỏ câu có từ nước ngoài) một từ [nhấn] chọn ngẫu nhiên")
    t.add_argument("--data", default="E:/Research/Matcha-TTS/data/da_giong_v2b")
    t.add_argument("--speakers", default=str(HERE / "speakers.tsv"))
    t.add_argument("--bo-cau", default=str(BO_CAU))
    t.add_argument("--ids", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    t.add_argument("--seed", type=int, default=20261126)
    t.add_argument("--out", default=str(THE_2B))
    p = sub.add_parser("phan-tich")
    p.add_argument("--do", required=True, help="Thư mục kết quả của do_p3.sh (val200/, val_ngan/, val_zs/)")
    p.add_argument("--bo-cau", default=str(BO_CAU))
    p.add_argument("--the-2b", default=str(THE_2B))
    p.add_argument("--out", default=None)
    a = ap.parse_args()
    {"tao-the-2b": cmd_tao_the_2b, "phan-tich": cmd_phan_tich}[a.lenh](a)


if __name__ == "__main__":
    main()
