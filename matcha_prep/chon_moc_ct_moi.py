#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chọn mốc `ct_moi` và rào zero-shot theo luật viết trước khi đo (docs/KE_HOACH_KHOA_LUAN.md mục 4, phần ghi 19/12/2026,
"Chọn mốc ct_moi"). Đọc bảng của danh_gia.py; matcha_prep/do_ct_moi.sh gọi script này, không cần GPU.

  python matcha_prep/chon_moc_ct_moi.py chon --out do_ct_moi       # luật 1: ghi <out>/moc_chon.txt, <out>/chon_moc.md
  python matcha_prep/chon_moc_ct_moi.py bao_cao --out do_ct_moi    # luật 2 + bảng gộp: <out>/bao_cao_ct_moi.md
  python matcha_prep/chon_moc_ct_moi.py tu_kiem                    # kiểm các hàm luật trên số giả

Luật 1, chọn mốc. Chế độ chọn giọng như web: ID + audio mẫu cố định (cột audio_mau của speakers.tsv), T 0,3, K1, không
CFG, HiFi-GAN universal cho mọi mốc; val Clean12 (399 câu, 12 giọng). Mốc hợp lệ khi tỉ lệ độ dài sinh/thật trung bình
trong 0,95–1,05 và SECS cặp (ECAPA, câu sinh với câu thật cùng câu) không thấp hơn SECS cặp cao nhất trong các mốc quá
0,01. Trong các mốc hợp lệ lấy CER thấp nhất; các mốc có CER kém mốc thấp nhất dưới 0,3 điểm thì lấy mốc sớm nhất trong
số đó. Không mốc nào có độ dài trong khoảng thì bỏ điều kiện độ dài (tốc độ chỉnh được bằng length_scale của speakers.tsv)
và ghi rõ trong báo cáo.

Luật 2, rào zero-shot (luật 6 của P3). val_zs (141 câu, 5 người chưa gặp), cách sinh zero-shot của web: ID rỗng, audio
mẫu 3 s từ một câu khác của cùng người, T 1,0, CFG w 2 nhánh mu_tb, K1, seed theo câu, 10 bước, HiFi-GAN universal + khử
rè 0,02. So mốc đã chọn với ct_abc_step=019999 theo cặp câu: CER trung bình không tăng quá 0,5 điểm và SECS ECAPA giữa câu
sinh và audio mẫu không giảm quá 0,01. Đạt thì nghe mù A/B 10 cặp zero-shot (2 cặp mỗi người); không thua nhiều hơn thắng
thì một mô hình phục vụ cả hai chế độ. Không đạt thì app nạp hai checkpoint: ct_moi cho chọn giọng, ct_abc cho zero-shot.
"""
import argparse
import csv
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
DAI_TU, DAI_DEN = 0.95, 1.05     # tỉ lệ độ dài sinh/thật hợp lệ
SECS_LUI = 0.01                  # SECS cặp không thấp hơn mốc cao nhất quá
CER_GAN = 0.003                  # 0,3 điểm: chênh nhỏ hơn thì lấy mốc sớm hơn
ZS_DCER = 0.005                  # rào zero-shot: CER không tăng quá 0,5 điểm
ZS_DSECS = -0.01                 # rào zero-shot: SECS không giảm quá 0,01
SO_BOOT = 2000
MOC_ZS = "ct_abc_step019999"     # mô hình zero-shot của web hiện tại


N_TAM = 30                       # câu train mỗi giọng dựng tâm giọng (nhận dạng, SECS tâm)
N_PC = 60                        # câu train mỗi giọng học bộ phân loại phong cách (do_de_cuong.py --pc-hoc)


def cau_pc(dong: list[str], n: int = N_PC, seed: int = 1) -> list[str]:
    """Câu train cố định mỗi giọng để học bộ phân loại phong cách trên audio thật (do_de_cuong.py --pc-hoc; ghi 21/12/2026
    trong docs/KE_HOACH_KHOA_LUAN.md mục 4). Dùng chung cho do_day_du.sh và gói Colab."""
    return cau_tam(dong, n, seed)


def cau_tam(dong: list[str], n: int = N_TAM, seed: int = 0) -> list[str]:
    """Chọn cố định n câu train mỗi giọng từ du_an.txt (wav|spk|ipa) để dựng tâm giọng. Dùng chung cho do_ct_moi.sh và gói
    Colab (dong_goi_colab_ct_moi.py chỉ gói wav của các câu này)."""
    theo = {}
    for d in dong:
        if d.strip():
            theo.setdefault(d.split("|", 2)[1], []).append(d.rstrip("\n"))
    ra = []
    for s in sorted(theo, key=int):
        ds = sorted(theo[s])
        ra += sorted(random.Random(seed).sample(ds, min(n, len(ds))))
    return ra


def doc_tsv(p: Path) -> list[dict]:
    if not p.is_file():
        raise SystemExit(f"[LỖI] không thấy {p}")
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def so(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def f(v, nd=3, nhan=1.0, ci=None) -> str:
    x = so(v)
    if math.isnan(x):
        return "—"
    s = f"{x * nhan:.{nd}f}".replace(".", ",")
    c = so(ci)
    if ci is not None and not math.isnan(c):
        s += f" ± {c * nhan:.{nd}f}".replace(".", ",")
    return s


def buoc(tag: str) -> int:
    m = re.search(r"ct_moi_step(\d+)", tag)
    return int(m.group(1)) + 1 if m else -1


def ten_moc(tag: str) -> str:
    b = buoc(tag)
    return f"{b // 1000}k" if b > 0 else tag


# ---------------------------------------------------------------- luật 1
def chon_moc(moc: list[dict]) -> tuple[dict, list[dict], str]:
    """moc: mỗi phần tử có tag, buoc, cer, secs_cap, ty_le_dai. Trả (mốc chọn, danh sách đã gắn cờ, ghi chú)."""
    if not moc:
        raise SystemExit("[LỖI] không có mốc nào để chọn")
    secs_max = max(m["secs_cap"] for m in moc)
    for m in moc:
        m["dai_ok"] = DAI_TU <= m["ty_le_dai"] <= DAI_DEN
        m["secs_ok"] = m["secs_cap"] >= secs_max - SECS_LUI - 1e-12
    hop = [m for m in moc if m["dai_ok"] and m["secs_ok"]]
    ghi = ""
    if not hop:
        hop = [m for m in moc if m["secs_ok"]]
        ghi = (f"Không mốc nào có tỉ lệ độ dài trong {f(DAI_TU, 2)}–{f(DAI_DEN, 2)}: bỏ điều kiện độ dài (chỉnh tốc độ bằng "
               "length_scale của speakers.tsv).")
    cer_min = min(m["cer"] for m in hop)
    gan = [m for m in hop if m["cer"] < cer_min + CER_GAN - 1e-12]
    chon = min(gan, key=lambda m: m["buoc"])
    for m in moc:
        m["hop_le"] = m in hop
        m["chon"] = m is chon
    return chon, moc, ghi


def doc_moc(out: Path) -> tuple[list[dict], dict]:
    """Các mốc ct_moi chế độ ID + audio mẫu từ listen_val/danh_gia/tong_hop.tsv; kèm dòng _goc."""
    rows = doc_tsv(out / "listen_val" / "danh_gia" / "tong_hop.tsv")
    goc = next((r for r in rows if r["dieu_kien"] == "_goc"), {})
    moc = []
    for r in rows:
        t = r["dieu_kien"]
        if buoc(t) < 0 or "_idaudio" not in t or "[chéo]" in t:
            continue
        moc.append({"tag": t, "buoc": buoc(t), "n": int(r["n"]), "cer": so(r["cer"]), "cer_ci": so(r["cer_ci"]),
                    "secs_cap": so(r["secs_cap"]), "secs_cap_ci": so(r["secs_cap_ci"]), "secs_tam": so(r["secs_tam"]),
                    "nhan_dang": so(r["nhan_dang"]), "ty_le_dai": so(r["ty_le_dai"]),
                    "ty_le_dai_ci": so(r["ty_le_dai_ci"]), "ngung": so(r["ngung_sinh_that"]), "utmos": so(r["utmos"])})
    moc.sort(key=lambda m: m["buoc"])
    if len({m["n"] for m in moc}) > 1:
        raise SystemExit(f"[LỖI] các mốc có số câu khác nhau: {[(ten_moc(m['tag']), m['n']) for m in moc]}")
    return moc, goc


def bang_moc(moc: list[dict], goc: dict) -> list[str]:
    md = ["| Mốc | Câu | CER (%) | SECS cặp | SECS tâm | Nhận dạng (%) | Độ dài sinh/thật | Ngừng sinh/thật | UTMOS | "
          "Độ dài đạt | SECS đạt | Chọn |", "|" + "---|" * 12]
    if goc:
        md.append(f"| Audio thật | {goc.get('n', '—')} | {f(goc.get('cer'), 2, 100)} | — | {f(goc.get('secs_tam'))} | "
                  f"{f(goc.get('nhan_dang'), 1, 100)} | — | — | {f(goc.get('utmos'), 2)} | | | |")
    for m in moc:
        md.append(f"| {ten_moc(m['tag'])} | {m['n']} | {f(m['cer'], 2, 100, m['cer_ci'])} | "
                  f"{f(m['secs_cap'], 3, 1, m['secs_cap_ci'])} | {f(m['secs_tam'])} | {f(m['nhan_dang'], 1, 100)} | "
                  f"{f(m['ty_le_dai'], 3, 1, m['ty_le_dai_ci'])} | {f(m['ngung'], 2)} | {f(m['utmos'], 2)} | "
                  f"{'có' if m['dai_ok'] else 'không'} | {'có' if m['secs_ok'] else 'không'} | "
                  f"{'**chọn**' if m['chon'] else ''} |")
    return md


def lenh_chon(a) -> None:
    out = Path(a.out)
    moc, goc = doc_moc(out)
    chon, moc, ghi = chon_moc(moc)
    (out / "moc_chon.txt").write_text(chon["tag"].split("_round")[0] + "\n", encoding="utf-8")
    md = [f"# Chọn mốc ct_moi (luật 1)", "", f"_{time.strftime('%d/%m/%Y %H:%M')}_", ""] + bang_moc(moc, goc)
    md += ["", f"**Mốc chọn: {ten_moc(chon['tag'])}** (`{chon['tag']}`)." + (f" {ghi}" if ghi else "")]
    (out / "chon_moc.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


# ---------------------------------------------------------------- luật 2
def hieu_cap(a: dict, b: dict, seed: int = 0) -> tuple[float, float, float, int]:
    """a, b: id -> giá trị. Trung bình hiệu a - b trên các id chung, khoảng tin cậy 95 % bootstrap, số cặp."""
    ids = sorted(set(a) & set(b))
    d = [a[i] - b[i] for i in ids if not (math.isnan(a[i]) or math.isnan(b[i]))]
    if not d:
        return math.nan, math.nan, math.nan, 0
    tb = sum(d) / len(d)
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(SO_BOOT))
    return tb, bs[int(0.025 * SO_BOOT)], bs[int(0.975 * SO_BOOT) - 1], len(d)


def rao_zero_shot(d_cer: float, d_secs: float) -> bool:
    return d_cer <= ZS_DCER + 1e-12 and d_secs >= ZS_DSECS - 1e-12


def lenh_bao_cao(a) -> None:
    out = Path(a.out)
    moc, goc = doc_moc(out)
    chon, moc, ghi = chon_moc(moc)
    tag_chon = chon["tag"]
    ghi_file = (out / "moc_chon.txt").read_text(encoding="utf-8").strip() if (out / "moc_chon.txt").is_file() else ""
    if ghi_file and not tag_chon.startswith(ghi_file):
        raise SystemExit(f"[LỖI] moc_chon.txt ({ghi_file}) khác mốc tính lại ({tag_chon}): chạy lại bước chon")
    sp = {r["id"]: r for r in doc_tsv(HERE / "speakers.tsv")}

    def ten(s) -> str:
        return sp.get(str(s), {}).get("ten", str(s))

    md = ["# Đo `ct_moi` ở máy nhà: chọn mốc và rào zero-shot", "",
          f"_{time.strftime('%d/%m/%Y %H:%M')} · luật: docs/KE_HOACH_KHOA_LUAN.md mục 4, phần ghi 19/12/2026_", "",
          "## 1. Chọn mốc (chế độ chọn giọng, val Clean12)", "",
          "ID + audio mẫu cố định (cột `audio_mau` của `speakers.tsv`), T 0,3, K1, không CFG, HiFi-GAN universal. CER: "
          "PhoWhisper-large. SECS cặp: ECAPA giữa câu sinh và câu thật cùng câu. Nhận dạng: tâm gần nhất trong 12 tâm giọng "
          "(30 câu train mỗi giọng). Lời của val Clean12 là transcript của PhoWhisper-large, nên CER của audio thật bị kéo "
          "thấp: chỉ dùng để so các mốc với nhau.", ""]
    md += bang_moc(moc, goc)
    md += ["", f"**Mốc chọn: {ten_moc(tag_chon)}** (`{tag_chon}`)." + (f" {ghi}" if ghi else "")]

    # theo giọng trên mốc chọn
    tg = [r for r in doc_tsv(out / "listen_val" / "danh_gia" / "theo_giong.tsv") if r["dieu_kien"] in (tag_chon, "_goc")]
    ct = [r for r in doc_tsv(out / "listen_val" / "danh_gia" / "chi_tiet.tsv") if r["dieu_kien"] == tag_chon]
    nham = Counter((r["spk"], r["du_doan"]) for r in ct if r["spk"] != r["du_doan"])
    md += ["", f"### Theo giọng, mốc {ten_moc(tag_chon)}", "",
           "| ID | Giọng | Phong cách | Câu | CER (%) | CER thật (%) | SECS cặp | Nhận dạng (%) | Độ dài sinh/thật | "
           "Nhầm nhiều nhất sang |", "|" + "---|" * 10]
    goc_g = {r["spk"]: r for r in tg if r["dieu_kien"] == "_goc"}
    for r in sorted((r for r in tg if r["dieu_kien"] == tag_chon), key=lambda r: int(r["spk"])):
        s = r["spk"]
        nh = sorted(((k[1], v) for k, v in nham.items() if k[0] == s), key=lambda x: -x[1])
        nh_txt = f"{ten(nh[0][0])} ({nh[0][1]} câu)" if nh else "—"
        md.append(f"| {s} | {ten(s)} | {sp.get(s, {}).get('phong_cach', '?')} | {r['n']} | {f(r['cer'], 2, 100)} | "
                  f"{f(goc_g.get(s, {}).get('cer'), 2, 100)} | {f(r['secs_cap'])} | {f(r['nhan_dang'], 1, 100)} | "
                  f"{f(r['ty_le_dai'])} | {nh_txt} |")

    # rào zero-shot
    md += ["", "## 2. Rào zero-shot (val_zs, cách sinh zero-shot của web)", ""]
    p_zs = out / "listen_zs" / "danh_gia_audio_mau" / "chi_tiet.tsv"
    if not p_zs.is_file():
        md.append(f"Chưa có `{p_zs}`: chưa chạy phần zero-shot.")
    else:
        zs = doc_tsv(p_zs)
        conds = sorted({r["cond"] for r in zs})
        c_moi = next((c for c in conds if c.startswith(tag_chon.split("_round")[0] + "_")), None)
        c_cu = next((c for c in conds if c.startswith(MOC_ZS + "_")), None)
        if not c_moi or not c_cu:
            raise SystemExit(f"[LỖI] {p_zs}: thiếu điều kiện của mốc chọn hoặc {MOC_ZS}; có {conds}")
        lay = lambda c, k: {r["id"]: so(r[k]) for r in zs if r["cond"] == c}  # noqa: E731
        tb = lambda c, k: sum(v for v in lay(c, k).values() if not math.isnan(v)) / max(1, len(lay(c, k)))  # noqa: E731
        dc = hieu_cap(lay(c_moi, "cer"), lay(c_cu, "cer"))
        ds = hieu_cap(lay(c_moi, "secs_ecapa"), lay(c_cu, "secs_ecapa"))
        dat = rao_zero_shot(dc[0], ds[0])
        md += ["| Mô hình | Câu | CER (%) | SECS ECAPA với audio mẫu |", "|---|---|---|---|",
               f"| ct_abc 20k (web hiện tại) | {len(lay(c_cu, 'cer'))} | {f(tb(c_cu, 'cer'), 2, 100)} | "
               f"{f(tb(c_cu, 'secs_ecapa'))} |",
               f"| ct_moi {ten_moc(tag_chon)} | {len(lay(c_moi, 'cer'))} | {f(tb(c_moi, 'cer'), 2, 100)} | "
               f"{f(tb(c_moi, 'secs_ecapa'))} |", "",
               "| Hiệu theo cặp câu (ct_moi − ct_abc) | Trung bình | Khoảng tin cậy 95 % | Ngưỡng | Đạt |", "|---|---|---|---|---|",
               f"| CER (điểm %) | {f(dc[0], 2, 100)} | {f(dc[1], 2, 100)} … {f(dc[2], 2, 100)} | ≤ +0,50 | "
               f"{'có' if dc[0] <= ZS_DCER + 1e-12 else 'không'} |",
               f"| SECS ECAPA | {f(ds[0])} | {f(ds[1])} … {f(ds[2])} | ≥ −0,010 | "
               f"{'có' if ds[0] >= ZS_DSECS - 1e-12 else 'không'} |", "",
               f"Cặp câu: {dc[3]}. Thư mục: `{c_cu}`, `{c_moi}`.", ""]
        if dat:
            md.append("**Rào zero-shot: ĐẠT theo số đo.** Bước tiếp: nghe mù A/B 10 cặp zero-shot (2 cặp mỗi người). Không "
                      "thua nhiều hơn thắng thì `ct_moi` phục vụ cả hai chế độ.")
        else:
            md.append("**Rào zero-shot: KHÔNG ĐẠT.** App nạp hai checkpoint: `ct_moi` cho chọn giọng, `ct_abc` 20k cho "
                      "zero-shot.")
    md += ["", "## 3. Sau bảng này", "",
           f"- Nghe 12 giọng trên mốc {ten_moc(tag_chon)}, chọn audio mẫu chính thức cho từng giọng.",
           f"- Phần 2 (vocoder): mel GTA sinh từ `{tag_chon.split('_round')[0].replace('step', 'step=')}.ckpt`."]
    p = out / "bao_cao_ct_moi.md"
    p.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\n[XONG] {p}")


# ---------------------------------------------------------------- tự kiểm
def tu_kiem() -> None:
    def m(b, cer, secs, dai):
        return {"tag": f"ct_moi_step{b - 1:06d}_round_t0.3_k1_idaudio", "buoc": b, "cer": cer, "secs_cap": secs,
                "ty_le_dai": dai}

    ok = 0
    # 1. lấy CER thấp nhất khi mọi mốc hợp lệ, không mốc nào gần
    c, _, g = chon_moc([m(5000, 0.050, 0.80, 1.0), m(10000, 0.040, 0.80, 1.0), m(15000, 0.030, 0.80, 1.0)])
    assert c["buoc"] == 15000 and not g; ok += 1
    # 2. chênh dưới 0,3 điểm thì lấy mốc sớm hơn; đúng 0,3 điểm thì không
    c, _, _ = chon_moc([m(5000, 0.0329, 0.80, 1.0), m(10000, 0.031, 0.80, 1.0), m(15000, 0.030, 0.80, 1.0)])
    assert c["buoc"] == 5000; ok += 1
    c, _, _ = chon_moc([m(5000, 0.033, 0.80, 1.0), m(15000, 0.030, 0.80, 1.0)])
    assert c["buoc"] == 15000; ok += 1
    # 3. SECS thấp hơn mốc cao nhất quá 0,01 thì loại, kể cả khi CER thấp nhất; đúng 0,01 thì giữ
    c, ds, _ = chon_moc([m(5000, 0.020, 0.785, 1.0), m(10000, 0.040, 0.80, 1.0)])
    assert c["buoc"] == 10000 and not ds[0]["secs_ok"]; ok += 1
    c, _, _ = chon_moc([m(5000, 0.020, 0.79, 1.0), m(10000, 0.040, 0.80, 1.0)])
    assert c["buoc"] == 5000; ok += 1
    # 4. độ dài ngoài 0,95–1,05 thì loại
    c, _, _ = chon_moc([m(5000, 0.020, 0.80, 0.93), m(10000, 0.040, 0.80, 0.96)])
    assert c["buoc"] == 10000; ok += 1
    # 5. không mốc nào có độ dài đạt: bỏ điều kiện độ dài, có ghi chú
    c, _, g = chon_moc([m(5000, 0.020, 0.80, 0.90), m(10000, 0.040, 0.80, 0.91)])
    assert c["buoc"] == 5000 and g; ok += 1
    # 6. hiệu theo cặp chỉ trên id chung, bỏ NaN; khoảng tin cậy bao trung bình
    tb, lo, hi, n = hieu_cap({"a": 0.5, "b": 0.7, "c": math.nan, "d": 0.1}, {"a": 0.4, "b": 0.6, "c": 0.3})
    assert n == 2 and abs(tb - 0.1) < 1e-9 and lo <= tb <= hi; ok += 1
    # 7. rào zero-shot: biên
    assert rao_zero_shot(0.005, -0.01) and not rao_zero_shot(0.0051, 0.0) and not rao_zero_shot(0.0, -0.0101); ok += 1
    # 8. tên mốc, số bước
    assert buoc("ct_moi_step034999_round_t0.3_k1_idaudio") == 35000 and ten_moc("ct_moi_step004999_x") == "5k"
    assert buoc("ct_abc_step019999_round") == -1 and buoc("_goc") == -1; ok += 1
    # 9. câu dựng tâm: tối đa n mỗi giọng, cố định theo seed, không phụ thuộc thứ tự dòng
    dong = [f"data/clean12/wavs/x/{s}_{i}.wav|{s}|ipa" for s in (50, 51) for i in range(40)] + ["data/a.wav|52|ipa"]
    a1, a2 = cau_tam(dong, 30), cau_tam(list(reversed(dong)), 30)
    assert a1 == a2 and len(a1) == 61 and sum(d.split("|")[1] == "50" for d in a1) == 30; ok += 1
    print(f"[TỰ KIỂM] đạt {ok}/{ok}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="lenh", required=True)
    for ten_lenh in ("chon", "bao_cao"):
        p = sub.add_parser(ten_lenh)
        p.add_argument("--out", required=True)
    sub.add_parser("tu_kiem")
    a = ap.parse_args()
    {"chon": lenh_chon, "bao_cao": lenh_bao_cao, "tu_kiem": lambda _: tu_kiem()}[a.lenh](a)


if __name__ == "__main__":
    main()
