#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bảng đối chứng Clean12 cho câu hỏi nghiên cứu 1, chế độ chọn giọng (docs/KE_HOACH_KHOA_LUAN.md mục 4, "Đối chứng Clean12").
Đọc bảng của danh_gia.py; matcha_prep/do_doi_chung.sh gọi script này, không cần GPU.

  python matcha_prep/so_doi_chung.py bao_cao --out do_doi_chung     # -> <out>/bao_cao_doi_chung.md
  python matcha_prep/so_doi_chung.py bang_de_cuong --out do_doi_chung [--rtf-cpu do_rtf_cpu/rtf_cpu.tsv]
        # -> <out>/bao_cao_de_cuong.md: bảng chỉ số đề cương của audio thật, mốc vocoder, ba bản và bản demo
  python matcha_prep/so_doi_chung.py tu_kiem                        # kiểm các hàm trên số giả

Ba bản ở mốc 29 999, cùng dữ liệu, seed, batch, lr: `ct_moi_doi_chung` (Matcha gốc: không A, không C), `ct_moi_a` (chỉ A),
`ct_moi` (A + C). Sinh: ID + audio mẫu chính thức (cột audio_mau của speakers.tsv), T 0,3, K1, không CFG, 10 bước,
HiFi-GAN universal khử rè 0,00025, 399 câu val Clean12.

So theo cặp câu (cùng id): A = ct_moi_a − ct_moi_doi_chung; C = ct_moi − ct_moi_a; A + C = ct_moi − ct_moi_doi_chung.
Mỗi chỉ số: hiệu trung bình, khoảng tin cậy 95 % bootstrap (2 000 lần), Wilcoxon hạng có dấu hai phía; hiệu chỉnh Holm trên
toàn bộ các phép kiểm của bảng (3 so sánh × 6 chỉ số).

Luật (mục 3.4 và mục 4, viết trước khi đo; cách tính ghi 20/12/2026 trước khi đo):
  A đạt:     SECS tâm tăng ít nhất 0,02 (hiệu trung bình ≥ 0,02, Wilcoxon sau Holm p < 0,05) và CER tăng không quá 0,3 điểm
             (hiệu trung bình ≤ +0,3 điểm).
  C đạt:     tỉ lệ độ dài sinh/thật của ct_moi trong 0,95–1,05 (length_scale 1), số khoảng ngừng sinh/thật của ct_moi ít nhất
             0,90 và CER tăng không quá 0,3 điểm so với ct_moi_a.
  A + C:     báo theo cả hai tiêu chí (ct_moi so ct_moi_doi_chung).
Một sửa đổi đạt khi đạt ở ít nhất một chế độ và không xấu đi ở chế độ còn lại: bảng này chỉ có chế độ chọn giọng, nên kết
luận là tạm cho tới khi đo chế độ audio mẫu (val_zs).
"""
import argparse
import csv
import math
import re
import sys
import tempfile
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from chon_moc_ct_moi import doc_tsv, f, hieu_cap, so  # noqa: E402

EPS = 1e-12
A_SECS = 0.02          # A: SECS tâm tăng ít nhất
CER_LUI = 0.003        # CER không tăng quá 0,3 điểm
DAI_TU, DAI_DEN = 0.95, 1.05
NGUNG_MIN = 0.90
ALPHA = 0.05

# khóa, tiền tố thư mục của sinh_audio_mau.py (tên checkpoint bỏ "="), tên trong bảng. Ba bản dùng HiFi-GAN universal;
# bản demo (DEMO) là ct_moi + HiFi-GAN tinh chỉnh ft020k, thư mục có thêm "_hifigan_ft" (synth_checkpoints.py)
MO_HINH = [("doi_chung", "ct_moi_doi_chung_step029999_", "Matcha gốc (`ct_moi_doi_chung`)"),
           ("a", "ct_moi_a_step029999_", "+ A (`ct_moi_a`)"),
           ("moi", "ct_moi_step029999_", "+ A + C (`ct_moi`)")]
VOC_FT = "_hifigan_ft"
DEMO = ("demo", "ct_moi_step029999_", "Demo: + A + C, HiFi-GAN ft020k (cấu hình web)")
LOI_TXT = {"whisper": "**Lời tham chiếu là transcript PhoWhisper-large hiện có, chưa kiểm tay** (nhóm chọn đo trước, "
                      "20/12/2026): CER của audio thật bị kéo thấp và các số là số tạm.",
           "kiem": "Lời tham chiếu là lời đã kiểm tay (`text_kiem`, matcha_prep/kiem_loi_val.py); câu bị loại không đo; "
                   "mọi bản sinh từ chính lời đã kiểm."}
SO_SANH = [("A", "a", "doi_chung"), ("C", "moi", "a"), ("A + C", "moi", "doi_chung")]
# cột chi_tiet.tsv, tên, hệ số hiển thị, số lẻ
CHI_SO = [("cer", "CER (điểm %)", 100, 2), ("ser", "WER = SER (điểm %)", 100, 2), ("secs_cap", "SECS cặp", 1, 3),
          ("secs_tam", "SECS tâm", 1, 3), ("ty_le_dai", "Độ dài sinh/thật", 1, 3), ("ngung_so", "Số khoảng ngừng / câu", 1, 2)]
PHONG_CACH = {"podcast": "Podcast", "xianxia": "Tiên hiệp", "horror": "Kinh dị", "social_fiction": "Truyện xã hội",
              "meditation": "Thiền", "cooking": "Nấu ăn"}


# ---------------------------------------------------------------- thống kê
def wilcoxon_p(d: list[float]) -> float:
    """Wilcoxon hạng có dấu, hai phía, bỏ hiệu bằng 0 (cách mặc định của scipy). Mọi hiệu bằng 0 thì p = 1."""
    d = [x for x in d if not math.isnan(x)]
    if not any(abs(x) > EPS for x in d):
        return 1.0
    from scipy.stats import wilcoxon
    return float(wilcoxon(d).pvalue)


def holm(ps: list[float]) -> list[float]:
    """p đã hiệu chỉnh Holm–Bonferroni, giữ thứ tự đầu vào."""
    m = len(ps)
    thu_tu = sorted(range(m), key=lambda i: ps[i])
    ra, max_truoc = [0.0] * m, 0.0
    for hang, i in enumerate(thu_tu):
        max_truoc = max(max_truoc, min(1.0, (m - hang) * ps[i]))
        ra[i] = max_truoc
    return ra


def xet_a(d_secs_tam: float, p_holm_secs_tam: float, d_cer: float) -> bool:
    return d_secs_tam >= A_SECS - EPS and p_holm_secs_tam < ALPHA and d_cer <= CER_LUI + EPS


def xet_c(dai: float, ngung: float, d_cer: float) -> bool:
    return DAI_TU - EPS <= dai <= DAI_DEN + EPS and ngung >= NGUNG_MIN - EPS and d_cer <= CER_LUI + EPS


# ---------------------------------------------------------------- đọc bảng
def tim_tag(dieu_kien: list[str], tien_to: str, voc_ft: bool = False) -> str:
    """Thư mục của một bản: bắt đầu bằng tien_to, chế độ ID + audio mẫu; voc_ft = True chỉ lấy thư mục dùng HiFi-GAN tinh
    chỉnh (bản demo), False chỉ lấy thư mục dùng HiFi-GAN universal (ba bản đối chứng)."""
    ung = sorted({t for t in dieu_kien if t.startswith(tien_to) and "_idaudio" in t and "[chéo]" not in t
                  and (VOC_FT in t) == voc_ft})
    if len(ung) != 1:
        raise SystemExit(f"[LỖI] cần đúng một điều kiện bắt đầu bằng {tien_to} (chế độ ID + audio mẫu, "
                         f"{'HiFi-GAN tinh chỉnh' if voc_ft else 'HiFi-GAN universal'}), có {ung}")
    return ung[0]


def ten_day(sp_row: dict) -> str:
    """Tên đầy đủ của giọng: phần trong ngoặc ở cột nguon của speakers.tsv ("Clean12 ID 7 (Chi Nguyễn), ...")."""
    m = re.search(r"\(([^)]+)\)", sp_row.get("nguon", "") or "")
    return m.group(1) if m else sp_row.get("ten", "?")


def lenh_bao_cao(a) -> None:
    out = Path(a.out)
    dg = out / "listen_val" / "danh_gia"
    tong = doc_tsv(dg / "tong_hop.tsv")
    chi = doc_tsv(dg / "chi_tiet.tsv")
    tg = doc_tsv(dg / "theo_giong.tsv")
    sp = {r["id"]: r for r in doc_tsv(Path(a.speakers))}
    tags = {k: tim_tag([r["dieu_kien"] for r in tong], tt) for k, tt, _ in MO_HINH}
    ten_mh = {k: t for k, _, t in MO_HINH}
    th = {r["dieu_kien"]: r for r in tong}
    goc = th.get("_goc", {})

    so_cau = {k: int(th[tags[k]]["n"]) for k in tags}
    ids_chung = set.intersection(*({r["id"] for r in chi if r["dieu_kien"] == tags[k]} for k in tags))

    def lay(k: str, cot: str) -> dict:
        return {r["id"]: so(r[cot]) for r in chi if r["dieu_kien"] == tags[k] and r["id"] in ids_chung}

    # ---- so theo cặp
    hang = []          # (so sánh, cột, tb, lo, hi, n, p)
    for ss, x, y in SO_SANH:
        for cot, *_ in CHI_SO:
            ax, ay = lay(x, cot), lay(y, cot)
            tb, lo, hi, n = hieu_cap(ax, ay)
            d = [ax[i] - ay[i] for i in sorted(set(ax) & set(ay)) if not (math.isnan(ax[i]) or math.isnan(ay[i]))]
            hang.append([ss, cot, tb, lo, hi, n, wilcoxon_p(d)])
    ph = holm([h[6] for h in hang])
    for h, p in zip(hang, ph):
        h.append(p)
    tra = {(h[0], h[1]): h for h in hang}

    # ---- luật
    def dong_th(k, cot):
        return so(th[tags[k]][cot])

    a_dat = xet_a(tra[("A", "secs_tam")][2], tra[("A", "secs_tam")][7], tra[("A", "cer")][2])
    c_dat = xet_c(dong_th("moi", "ty_le_dai"), dong_th("moi", "ngung_sinh_that"), tra[("C", "cer")][2])
    ac_secs = xet_a(tra[("A + C", "secs_tam")][2], tra[("A + C", "secs_tam")][7], tra[("A + C", "cer")][2])
    ac_nhip = xet_c(dong_th("moi", "ty_le_dai"), dong_th("moi", "ngung_sinh_that"), tra[("A + C", "cer")][2])

    md = ["# Đối chứng Clean12: chế độ chọn giọng (câu hỏi nghiên cứu 1)", "",
          f"_{time.strftime('%d/%m/%Y %H:%M')} · luật: docs/KE_HOACH_KHOA_LUAN.md mục 3.4 và mục 4 (\"Đối chứng Clean12\")_", "",
          "Ba bản ở mốc 29 999, cùng dữ liệu Clean12, seed, batch, lr, khởi tạo từ nền 400k. Sinh: ID + audio mẫu chính thức, "
          "T 0,3, K1 (bản không có C dùng bộ độ dài tất định nên K1 không đổi gì), không CFG, 10 bước, HiFi-GAN universal khử "
          "rè 0,00025. CER, WER: PhoWhisper-large; tiếng Việt mỗi từ một âm tiết nên WER = SER. SECS: ECAPA; SECS cặp so câu "
          "sinh với câu thật cùng câu, SECS tâm so với tâm giọng (30 câu train mỗi giọng); nhận dạng = tâm gần nhất trong 12 "
          "tâm.", "",
          f"{LOI_TXT[a.loi]} Câu dùng: {len(ids_chung)} câu có ở cả ba bản.", "",
          "## 1. Bảng chính", "",
          "| Mô hình | Câu | CER (%) | WER = SER (%) | SECS cặp | SECS tâm | Nhận dạng (%) | Độ dài sinh/thật | "
          "Ngừng sinh/thật |", "|" + "---|" * 9]
    if goc:
        md.append(f"| Audio thật | {goc.get('n', '—')} | {f(goc.get('cer'), 2, 100)} | {f(goc.get('ser'), 2, 100)} | — | "
                  f"{f(goc.get('secs_tam'))} | {f(goc.get('nhan_dang'), 1, 100)} | — | — |")
    for k, _, _ in MO_HINH:
        r = th[tags[k]]
        md.append(f"| {ten_mh[k]} | {so_cau[k]} | {f(r['cer'], 2, 100, r['cer_ci'])} | {f(r['ser'], 2, 100, r['ser_ci'])} | "
                  f"{f(r['secs_cap'], 3, 1, r['secs_cap_ci'])} | {f(r['secs_tam'], 3, 1, r['secs_tam_ci'])} | "
                  f"{f(r['nhan_dang'], 1, 100)} | {f(r['ty_le_dai'], 3, 1, r['ty_le_dai_ci'])} | "
                  f"{f(r['ngung_sinh_that'], 2)} |")
    md += ["", "± là nửa khoảng tin cậy 95 % theo câu (của danh_gia.py).", "",
           "## 2. So theo cặp câu", "",
           "| So sánh | Chỉ số | Hiệu trung bình | Khoảng tin cậy 95 % | Wilcoxon p | p sau Holm |", "|---|---|---|---|---|---|"]
    for ss, x, y in SO_SANH:
        for cot, ten_cs, nhan, nd in CHI_SO:
            h = tra[(ss, cot)]
            md.append(f"| {ss} ({ten_mh[x].split(' (')[0]} − {ten_mh[y].split(' (')[0]}) | {ten_cs} | {f(h[2], nd, nhan)} | "
                      f"{f(h[3], nd, nhan)} … {f(h[4], nd, nhan)} | {p_txt(h[6])} | {p_txt(h[7])} |")
    md += ["", f"Cặp câu mỗi so sánh: {hang[0][5]}. Holm trên {len(hang)} phép kiểm của bảng.", "",
           "## 3. Theo luật (" + ("tạm: lời chưa kiểm tay, " if a.loi == "whisper" else "")
           + "mới có chế độ chọn giọng)", "",
           "| Sửa đổi | Điều kiện | Số đo | Đạt |", "|---|---|---|---|"]
    hA, hAc = tra[("A", "secs_tam")], tra[("A", "cer")]
    hC = tra[("C", "cer")]
    hX, hXc = tra[("A + C", "secs_tam")], tra[("A + C", "cer")]
    md += [f"| A | SECS tâm tăng ≥ 0,02, p sau Holm < 0,05 | {f(hA[2])} (p {p_txt(hA[7])}) | "
           f"{co(hA[2] >= A_SECS - EPS and hA[7] < ALPHA)} |",
           f"| A | CER tăng ≤ 0,3 điểm | {f(hAc[2], 2, 100)} điểm | {co(hAc[2] <= CER_LUI + EPS)} |",
           f"| **A** | | | **{'ĐẠT' if a_dat else 'KHÔNG ĐẠT'}** |",
           f"| C | Độ dài sinh/thật của `ct_moi` trong 0,95–1,05 | {f(dong_th('moi', 'ty_le_dai'))} | "
           f"{co(DAI_TU - EPS <= dong_th('moi', 'ty_le_dai') <= DAI_DEN + EPS)} |",
           f"| C | Ngừng sinh/thật của `ct_moi` ≥ 0,90 | {f(dong_th('moi', 'ngung_sinh_that'), 2)} | "
           f"{co(dong_th('moi', 'ngung_sinh_that') >= NGUNG_MIN - EPS)} |",
           f"| C | CER tăng ≤ 0,3 điểm (so `ct_moi_a`) | {f(hC[2], 2, 100)} điểm | {co(hC[2] <= CER_LUI + EPS)} |",
           f"| **C** | | | **{'ĐẠT' if c_dat else 'KHÔNG ĐẠT'}** |",
           f"| A + C | Tiêu chí A (SECS tâm, CER so Matcha gốc) | {f(hX[2])} (p {p_txt(hX[7])}); CER {f(hXc[2], 2, 100)} điểm | "
           f"{co(ac_secs)} |",
           f"| A + C | Tiêu chí C (độ dài, ngừng, CER so Matcha gốc) | {f(dong_th('moi', 'ty_le_dai'))}; "
           f"{f(dong_th('moi', 'ngung_sinh_that'), 2)}; CER {f(hXc[2], 2, 100)} điểm | {co(ac_nhip)} |",
           "", "Tham chiếu: độ dài sinh/thật của Matcha gốc "
           f"{f(dong_th('doi_chung', 'ty_le_dai'))}, ngừng sinh/thật {f(dong_th('doi_chung', 'ngung_sinh_that'), 2)}; "
           f"của `ct_moi_a` {f(dong_th('a', 'ty_le_dai'))} và {f(dong_th('a', 'ngung_sinh_that'), 2)}.", ""]

    # ---- theo giọng
    tgi = {(r["dieu_kien"], r["spk"]): r for r in tg}
    md += ["## 4. Theo giọng", "",
           "| ID | Giọng | Phong cách | Câu | CER thật (%) | CER (%) gốc / A / A+C | SECS tâm gốc / A / A+C | "
           "Độ dài gốc / A / A+C |", "|" + "---|" * 8]
    spks = sorted({r["spk"] for r in tg if r["dieu_kien"] == tags["moi"]}, key=int)
    for s in spks:
        rr = [tgi.get((tags[k], s), {}) for k, _, _ in MO_HINH]
        g = tgi.get(("_goc", s), {})
        md.append(f"| {s} | {ten_day(sp.get(s, {}))} | {PHONG_CACH.get(sp.get(s, {}).get('phong_cach', ''), '?')} | "
                  f"{rr[2].get('n', '—')} | {f(g.get('cer'), 2, 100)} | "
                  + " / ".join(f(r.get("cer"), 2, 100) for r in rr) + " | "
                  + " / ".join(f(r.get("secs_tam")) for r in rr) + " | "
                  + " / ".join(f(r.get("ty_le_dai")) for r in rr) + " |")
    md += ["", "Thư mục: " + ", ".join(f"`{tags[k]}`" for k, _, _ in MO_HINH) + "."]
    p = out / "bao_cao_doi_chung.md"
    p.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\n[XONG] {p}")


def tb_ci(xs) -> tuple[float, float]:
    """Trung bình và nửa khoảng tin cậy 95 % theo câu (1,96 · độ lệch chuẩn / căn n), bỏ NaN."""
    v = [x for x in xs if not math.isnan(x)]
    if not v:
        return math.nan, math.nan
    m = sum(v) / len(v)
    if len(v) < 2:
        return m, math.nan
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
    return m, 1.96 * sd / math.sqrt(len(v))


def lenh_bang_de_cuong(a) -> None:
    """Bảng chỉ số đề cương: CER, WER, SECS, nhận dạng, độ dài, khoảng ngừng, RTF GPU từ danh_gia.py; F0-RMSE, UTMOS, phân
    loại phong cách, tốc độ đọc từ do_de_cuong.py; RTF CPU từ do_rtf_cpu.py (nếu có)."""
    out = Path(a.out)
    dg = out / "listen_val" / "danh_gia"
    th = {r["dieu_kien"]: r for r in doc_tsv(dg / "tong_hop.tsv")}
    dg_ct = doc_tsv(dg / "chi_tiet.tsv")
    p_dc = out / "listen_val" / "de_cuong" / "chi_tiet.tsv"
    dc = doc_tsv(p_dc) if p_dc.is_file() else []
    if not dc:
        print(f"[CHÚ Ý] chưa có {p_dc}: bỏ các cột của do_de_cuong.py")
    rtf_cpu = {r["tag"]: r for r in doc_tsv(Path(a.rtf_cpu))} if a.rtf_cpu and Path(a.rtf_cpu).is_file() else {}
    conds = list(th)
    hang = [("_goc", "Audio thật (mốc)"), ("_vocoder", "Mel thật → HiFi-GAN universal (mốc vocoder)"),
            (f"_vocoder{VOC_FT}", "Mel thật → HiFi-GAN ft020k (mốc vocoder)")]
    hang = [(t, n) for t, n in hang if t in th]
    hang += [(tim_tag(conds, tt), ten) for _, tt, ten in MO_HINH]
    co_demo = any(t.startswith(DEMO[1]) and VOC_FT in t and "_idaudio" in t for t in conds)
    if co_demo:
        hang.append((tim_tag(conds, DEMO[1], voc_ft=True), DEMO[2]))

    def dc_cot(tag, cot):
        return [so(r[cot]) for r in dc if r["cond"] == tag]

    md = ["# Chỉ số đánh giá theo đề cương: chế độ chọn giọng, val Clean12", "",
          f"_{time.strftime('%d/%m/%Y %H:%M')}_", "",
          f"{LOI_TXT[a.loi]} Sinh: ID + audio mẫu chính thức, T 0,3, K1, không CFG, 10 bước, mốc 29 999. Ba bản đối chứng "
          "dùng HiFi-GAN universal khử rè 0,00025; bản demo dùng HiFi-GAN tinh chỉnh ft020k, không khử rè, như web.", "",
          "| Hệ thống | Câu | CER (%) | WER (%) | F0-RMSE (nửa cung) | SECS cặp | SECS tâm | Nhận dạng (%) | UTMOS | "
          "Phân loại phong cách (%) | Tốc độ đọc (âm tiết/s) | Tỉ lệ độ dài | Ngừng / câu | Độ dài ngừng TB (s) | "
          "Ngừng sinh/thật | RTF GPU | RTF CPU |", "|" + "---|" * 17]
    for tag, ten in hang:
        r = th[tag]
        goc = tag == "_goc"
        f0 = tb_ci(dc_cot(tag, "f0_rmse"))
        ut = tb_ci(dc_cot(tag, "utmos"))
        td = tb_ci(dc_cot(tag, "toc_do"))
        pc = [x for x in dc if x["cond"] == tag and x.get("pc_doan")]
        ct = [x for x in dg_ct if x["dieu_kien"] == tag]
        so_ng, giay_ng = sum(so(x["ngung_so"]) for x in ct), sum(so(x["ngung_giay"]) for x in ct)
        rc = rtf_cpu.get(tag, {})
        md.append(
            f"| {ten} | {r['n']} | {f(r['cer'], 2, 100, r.get('cer_ci'))} | {f(r['ser'], 2, 100, r.get('ser_ci'))} | "
            f"{'0 (mốc)' if goc else f(f0[0], 2, 1, f0[1])} | {'—' if goc else f(r.get('secs_cap'), 3, 1, r.get('secs_cap_ci'))} | "
            f"{f(r.get('secs_tam'), 3, 1, r.get('secs_tam_ci'))} | {f(r.get('nhan_dang'), 1, 100)} | {f(ut[0], 2, 1, ut[1])} | "
            f"{f(sum(x['pc_doan'] == x['pc'] for x in pc) / len(pc), 1, 100) if pc else '—'} | {f(td[0], 2, 1, td[1])} | "
            f"{'1 (mốc)' if goc else f(r.get('ty_le_dai'), 3, 1, r.get('ty_le_dai_ci'))} | "
            f"{f(r.get('ngung_so'), 2, 1, r.get('ngung_so_ci'))} | {f(giay_ng / so_ng, 2) if so_ng else '—'} | "
            f"{'1 (mốc)' if goc else f(r.get('ngung_sinh_that'), 2)} | {'—' if tag.startswith('_') else f(r.get('rtf_trung_vi'), 3)} | "
            f"{f(rc.get('rtf_trung_vi'), 3) if rc else '—'} |")
    md += ["", "Nguồn từng cột:",
           "- CER, WER (= SER: tiếng Việt mỗi từ một âm tiết), SECS cặp (ECAPA, câu sinh với câu thật cùng câu), SECS tâm "
           "(với tâm 30 câu train mỗi giọng), nhận dạng (tâm gần nhất trong 12 tâm), tỉ lệ độ dài, số và độ dài khoảng "
           "ngừng (lặng ≥ 0,2 s bên trong câu), RTF GPU (trung vị, gồm vocoder, trên GPU Colab): `danh_gia.py`.",
           "- F0-RMSE theo âm tiết (nửa cung, đã bỏ lệch âm vực chung của giọng), UTMOS (utmos22_strong, học trên tiếng "
           "Anh: chỉ so giữa các hàng), tốc độ đọc (âm tiết/giây theo căn chỉnh MMS), phân loại phong cách (hồi quy "
           "logistic trên 11 đặc trưng nhịp và cao độ, học trên audio thật của câu train, mức ngẫu nhiên 16,7 %): "
           "`do_de_cuong.py`, chi tiết theo phong cách, giọng và thanh ở `listen_val/de_cuong/bao_cao.md`.",
           "- RTF CPU: `do_rtf_cpu.py` ở máy nhà (trung vị, gồm vocoder, bỏ câu khởi động; thông tin máy trong "
           "`rtf_cpu.md`)." + ("" if rtf_cpu else " Chưa có số."),
           "- ± là nửa khoảng tin cậy 95 % theo câu."]
    p = out / "bao_cao_de_cuong.md"
    p.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\n[XONG] {p}")


def p_txt(p: float) -> str:
    if math.isnan(p):
        return "—"
    return "< 0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")


def co(b: bool) -> str:
    return "có" if b else "không"


# ---------------------------------------------------------------- tự kiểm
def tu_kiem() -> None:
    import random
    ok = 0
    # 1. Holm: ví dụ tính tay
    r = holm([0.01, 0.04, 0.03])
    assert all(abs(x - y) < 1e-12 for x, y in zip(r, [0.03, 0.06, 0.06])), r; ok += 1
    assert holm([0.5, 0.9]) == [1.0, 1.0] and holm([0.2]) == [0.2]; ok += 1
    # 2. Wilcoxon: mọi hiệu bằng 0 thì p = 1; hiệu dương rõ thì p nhỏ
    assert wilcoxon_p([0.0, 0.0, math.nan]) == 1.0; ok += 1
    assert wilcoxon_p([0.05 + 0.001 * i for i in range(30)]) < 0.001; ok += 1
    # 3. luật A: biên SECS tâm, p, CER
    assert xet_a(0.02, 0.01, 0.003) and not xet_a(0.0199, 0.01, 0.0) and not xet_a(0.05, 0.05, 0.0)
    assert not xet_a(0.05, 0.001, 0.0031); ok += 1
    # 4. luật C: biên độ dài, ngừng, CER
    assert xet_c(0.95, 0.90, 0.003) and xet_c(1.05, 1.2, -0.01) and not xet_c(0.949, 0.95, 0.0)
    assert not xet_c(1.0, 0.899, 0.0) and not xet_c(1.0, 0.95, 0.0031); ok += 1
    # 5. tên đầy đủ từ cột nguon
    assert ten_day({"ten": "chi_nguyen", "nguon": "Clean12 ID 7 (Chi Nguyễn), YouTube/podcast"}) == "Chi Nguyễn"
    assert ten_day({"ten": "x", "nguon": ""}) == "x"; ok += 1
    # 6. tìm thư mục: ct_moi_step không lẫn với ct_moi_a_step; thiếu thì dừng
    ds = ["_goc", "ct_moi_a_step029999_round_t0.3_k1_idaudio", "ct_moi_step029999_round_t0.3_k1_idaudio",
          "ct_moi_doi_chung_step029999_round_t0.3_k1_idaudio"]
    assert tim_tag(ds, "ct_moi_step029999_") == "ct_moi_step029999_round_t0.3_k1_idaudio"; ok += 1
    try:
        tim_tag(ds[:2], "ct_moi_step029999_")
        raise AssertionError("phải dừng khi thiếu mô hình")
    except SystemExit:
        ok += 1
    # bản demo (HiFi-GAN tinh chỉnh) không lẫn với ct_moi universal, và ngược lại
    ds2 = ds + ["ct_moi_step029999_round_t0.3_k1_hifigan_ft_idaudio"]
    assert tim_tag(ds2, "ct_moi_step029999_") == "ct_moi_step029999_round_t0.3_k1_idaudio"
    assert tim_tag(ds2, "ct_moi_step029999_", voc_ft=True) == "ct_moi_step029999_round_t0.3_k1_hifigan_ft_idaudio"
    ok += 1
    m, ci = tb_ci([1.0, 2.0, 3.0, math.nan])
    assert abs(m - 2.0) < 1e-12 and abs(ci - 1.96 / math.sqrt(3)) < 1e-12 and math.isnan(tb_ci([math.nan])[0]); ok += 1

    # 7. chạy trọn bao_cao trên bảng giả: A tăng SECS tâm 0,05 rõ, C đưa độ dài về 1,0
    rng = random.Random(0)
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        dg = out / "listen_val" / "danh_gia"
        dg.mkdir(parents=True)
        cot_ct = ["dieu_kien", "file", "id", "spk", "du_doan", "cer", "ser", "secs_cap", "secs_tam", "dur", "ty_le_dai",
                  "rtf", "utmos", "ngung_so", "ngung_giay", "ngung_so_that", "ref", "hyp"]
        gia = {"doi_chung": (0.70, 0.85), "a": (0.75, 0.86), "moi": (0.75, 1.00)}
        dong, tong, theo = [], [], []
        for k, tt, _ in MO_HINH:
            tag = tt + "round_t0.3_k1_idaudio"
            st, dai = gia[k]
            for i in range(40):
                s = str(50 + i % 2)
                dong.append({"dieu_kien": tag, "file": "", "id": f"c{i}", "spk": s, "du_doan": s, "cer": "0.01",
                             "ser": "0.02", "secs_cap": f"{st - 0.05 + rng.uniform(-0.01, 0.01):.4f}",
                             "secs_tam": f"{st + rng.uniform(-0.01, 0.01):.4f}", "dur": "3", "ty_le_dai": f"{dai:.3f}",
                             "rtf": "", "utmos": "", "ngung_so": "2", "ngung_giay": "0.5", "ngung_so_that": "2",
                             "ref": "", "hyp": ""})
            tong.append({"dieu_kien": tag, "n": "40", "cer": "0.01", "cer_ci": "0.001", "ser": "0.02", "ser_ci": "0.002",
                         "secs_cap": f"{st - 0.05}", "secs_cap_ci": "0.005", "secs_tam": f"{st}", "secs_tam_ci": "0.005",
                         "nhan_dang": "1", "ty_le_dai": f"{dai}", "ty_le_dai_ci": "0.01", "ngung_sinh_that": "0.95"})
            for s in ("50", "51"):
                theo.append({"dieu_kien": tag, "spk": s, "n": "20", "cer": "0.01", "secs_tam": f"{st}", "ty_le_dai": f"{dai}"})
        tong.append({"dieu_kien": "_goc", "n": "40", "cer": "0.001", "ser": "0.002", "secs_tam": "0.83", "nhan_dang": "1"})
        demo = "ct_moi_step029999_round_t0.3_k1_hifigan_ft_idaudio"     # bản demo: không được lẫn vào bảng đối chứng
        tong.append({"dieu_kien": demo, "n": "40", "cer": "0.012", "ser": "0.025", "secs_cap": "0.78", "secs_tam": "0.80",
                     "nhan_dang": "1", "ty_le_dai": "0.96", "ngung_so": "1.8", "ngung_sinh_that": "0.94",
                     "rtf_trung_vi": "0.05"})
        for i in range(40):
            dong.append({"dieu_kien": demo, "file": "", "id": f"c{i}", "spk": str(50 + i % 2), "du_doan": "50",
                         "cer": "0.5", "ser": "0.5", "secs_cap": "0.1", "secs_tam": "0.1", "dur": "3", "ty_le_dai": "0.5",
                         "rtf": "", "utmos": "", "ngung_so": "1", "ngung_giay": "0.6", "ngung_so_that": "2", "ref": "",
                         "hyp": ""})

        def ghi(p, rows):
            cols = list(dict.fromkeys(c for r in rows for c in r))
            with p.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, cols, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\", restval="",
                                   lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
        ghi(dg / "chi_tiet.tsv", dong)
        ghi(dg / "tong_hop.tsv", tong)
        ghi(dg / "theo_giong.tsv", theo)
        sp = out / "speakers.tsv"
        ghi(sp, [{"id": "50", "ten": "chi_nguyen", "phong_cach": "podcast", "nguon": "Clean12 ID 7 (Chi Nguyễn), x"},
                 {"id": "51", "ten": "hieu_nguyen", "phong_cach": "podcast", "nguon": "Clean12 ID 8 (Hieu Nguyen), x"}])
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            lenh_bao_cao(argparse.Namespace(out=str(out), speakers=str(sp), loi="whisper"))
        bc = (out / "bao_cao_doi_chung.md").read_text(encoding="utf-8")
        assert "| **A** | | | **ĐẠT** |" in bc and "| **C** | | | **ĐẠT** |" in bc, bc
        assert "Chi Nguyễn" in bc and "Podcast" in bc and "chưa kiểm tay" in bc and "Câu dùng: 40" in bc
        assert "hifigan_ft" not in bc.split("Thư mục:")[0]
        ok += 1
        with contextlib.redirect_stdout(io.StringIO()):
            lenh_bao_cao(argparse.Namespace(out=str(out), speakers=str(sp), loi="kiem"))
        bc = (out / "bao_cao_doi_chung.md").read_text(encoding="utf-8")
        assert "đã kiểm tay (`text_kiem`" in bc and "chưa kiểm tay" not in bc; ok += 1

        # 8. bảng đề cương: cột của do_de_cuong.py, RTF CPU, hàng demo
        dc = out / "listen_val" / "de_cuong"
        dc.mkdir(parents=True)
        dc_rows = []
        for tag in ["_goc", "ct_moi_step029999_round_t0.3_k1_idaudio", demo]:
            for i in range(4):
                dc_rows.append({"cond": tag, "id": f"c{i}", "spk": "50", "pc": "podcast", "f0_rmse": "" if tag == "_goc"
                                else "2.0", "utmos": "2.5", "pc_doan": "podcast" if i < 3 else "horror", "toc_do": "4.0"})
        ghi(dc / "chi_tiet.tsv", dc_rows)
        rc = out / "rtf_cpu.tsv"
        ghi(rc, [{"tag": demo, "he_thong": "demo", "n": "48", "rtf_trung_vi": "0.42"}])
        with contextlib.redirect_stdout(io.StringIO()):
            lenh_bang_de_cuong(argparse.Namespace(out=str(out), loi="whisper", rtf_cpu=str(rc)))
        bd = (out / "bao_cao_de_cuong.md").read_text(encoding="utf-8")
        dong_demo = next(l for l in bd.splitlines() if l.startswith("| Demo"))
        assert "| 75,0 |" in dong_demo and "| 0,420 |" in dong_demo and "| 0,050 |" in dong_demo, dong_demo
        assert "| 2,00 ± 0,00 |" in dong_demo and "| 0,60 |" in dong_demo, dong_demo   # F0-RMSE; độ dài ngừng TB 0,6 s
        dong_goc = next(l for l in bd.splitlines() if l.startswith("| Audio thật"))
        assert "0 (mốc)" in dong_goc and "| 75,0 |" in dong_goc
        assert sum(l.startswith("| ") and "`ct_moi" in l for l in bd.splitlines()) == 3   # ba bản đối chứng
        ok += 1
    print(f"[TỰ KIỂM] đạt {ok}/{ok}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="lenh", required=True)
    p = sub.add_parser("bao_cao")
    p.add_argument("--out", required=True)
    p.add_argument("--speakers", default=str(HERE / "speakers.tsv"))
    p.add_argument("--loi", choices=sorted(LOI_TXT), default="whisper", help="Lời tham chiếu: whisper (chưa kiểm) hoặc kiem")
    p = sub.add_parser("bang_de_cuong")
    p.add_argument("--out", required=True)
    p.add_argument("--loi", choices=sorted(LOI_TXT), default="whisper")
    p.add_argument("--rtf-cpu", default=None, help="rtf_cpu.tsv của do_rtf_cpu.py (cột tag, rtf_trung_vi)")
    sub.add_parser("tu_kiem")
    a = ap.parse_args()
    {"bao_cao": lenh_bao_cao, "bang_de_cuong": lenh_bang_de_cuong, "tu_kiem": lambda _: tu_kiem()}[a.lenh](a)


if __name__ == "__main__":
    main()
