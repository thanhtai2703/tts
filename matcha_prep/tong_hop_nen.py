#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gộp kết quả của do_nen.sh (danh_gia.py trên ba tập test PhoAudiobook) thành một bảng: <out>/bao_cao_nen.md.

  python matcha_prep/tong_hop_nen.py --out do_nen
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

TEN_CKPT = [("pho_nen_c_moi_step024999", "Nền 400k + C (25k)"), ("pho_nen_step399999", "Nền 400k"),
            ("pho_nen_step199999", "Nền 200k")]


def doc(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def so(v) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return math.nan
    return x


def f(v, nd=3, nhan=1.0, ci=None) -> str:
    x = so(v)
    if math.isnan(x):
        return "—"
    s = f"{x * nhan:.{nd}f}".replace(".", ",")
    c = so(ci)
    if ci is not None and not math.isnan(c):
        s += f" ± {c * nhan:.{nd}f}".replace(".", ",")
    return s


def nhan(tag: str) -> tuple[str, str]:
    """(mô hình, chế độ) từ tên thư mục cấu hình."""
    if tag == "_goc":
        return "Audio thật", "—"
    if tag.startswith("_vocoder"):
        return "Mel thật qua HiFi-GAN", "—"
    mh = next((t for k, t in TEN_CKPT if tag.startswith(k)), tag.split("_t")[0])
    return mh, ("ID + audio mẫu" if "_idaudio" in tag else "chỉ ID")


def tran_zero_shot(folder: Path) -> str:
    """SECS ECAPA giữa audio thật và chính audio mẫu đúng người: mức trần của zero-shot trên tập này."""
    seen, out = set(), []
    for r in doc(folder / "chi_tiet.tsv"):          # mỗi câu một lần (mọi cấu hình cùng audio thật, cùng audio mẫu)
        if r["id"] not in seen and not math.isnan(so(r.get("secs_ecapa_goc_am"))):
            seen.add(r["id"])
            out.append(so(r["secs_ecapa_goc_am"]))
    return f(sum(out) / len(out)) if out else "—"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    o = a.out
    L = [f"# Mô hình nền: chỉ số cơ bản trên test PhoAudiobook ({time.strftime('%Y-%m-%d %H:%M')})", "",
         "Giao thức như `do_moc.sh test` (Phụ lục C.5 của KE_HOACH, mốc 200k): temperature 0,3, không CFG, độ dài K1 "
         "(trung bình 16 mẫu khi có C), HiFi-GAN universal, CER bằng PhoWhisper-large. Số sau ± là khoảng tin cậy 95 %.",
         "Khác C.5: tâm giọng (SECS tâm, nhận dạng) dựng từ 10 câu train_thu mỗi người; zero-shot dùng SECS ECAPA "
         "(C.5 dùng WavLM-base-sv).", ""]
    for ten, sub in (("PAB-U, zero-shot, 20 người chưa gặp", "listen_test_pabu"),
                     ("PAB-S, zero-shot, 20 người đã gặp", "listen_test_pabs_zs")):
        d = o / sub / "danh_gia_audio_mau"
        rows = doc(d / "tong_hop.tsv")
        L += [f"## {ten}", ""]
        if not rows:
            L += [f"Chưa có `{d / 'tong_hop.tsv'}`.", ""]
            continue
        L += [f"Trần (audio thật so với audio mẫu, ECAPA): {tran_zero_shot(d)}.", "",
              "| Mô hình | Câu | SECS ECAPA | CER % | CER audio thật % |", "|---|---|---|---|---|"]
        for r in rows:
            mh, _ = nhan(r["dieu_kien"])
            L.append(f"| {mh} | {r['n']} | {f(r.get('secs_ecapa'), ci=r.get('secs_ecapa_ci'))} | "
                     f"{f(r.get('cer'), 1, 100, r.get('cer_ci'))} | {f(r.get('cer_goc'), 1, 100)} |")
        L.append("")
    d = o / "listen_test_pabs" / "danh_gia"
    rows = doc(d / "tong_hop.tsv")
    L += ["## PAB-S, chọn giọng (262 câu, 20 người đã gặp)", ""]
    if not rows:
        L += [f"Chưa có `{d / 'tong_hop.tsv'}`."]
    else:
        co_utmos = any(not math.isnan(so(r.get("utmos"))) and so(r.get("utmos")) != 0 for r in rows)
        L += ["| Mô hình | Chế độ | CER % | SECS cặp | SECS tâm | Nhận dạng % | Độ dài sinh/thật | Ngừng sinh/thật | RTF |"
              + (" UTMOS |" if co_utmos else ""),
              "|---|---|---|---|---|---|---|---|---|" + ("---|" if co_utmos else "")]
        for r in sorted(rows, key=lambda r: (r["dieu_kien"] != "_goc", r["dieu_kien"])):
            mh, cd = nhan(r["dieu_kien"])
            nd = (f"{f(r.get('nhan_dang'), 1, 100)} [{f(r.get('nhan_dang_lo'), 1, 100)}–{f(r.get('nhan_dang_hi'), 1, 100)}]"
                  if not math.isnan(so(r.get("nhan_dang"))) else "—")
            L.append(f"| {mh} | {cd} | {f(r.get('cer'), 1, 100, r.get('cer_ci'))} | {f(r.get('secs_cap'))} | "
                     f"{f(r.get('secs_tam'))} | {nd} | {f(r.get('ty_le_dai'), 2)} | {f(r.get('ngung_sinh_that'), 2)} | "
                     f"{f(r.get('rtf_trung_vi'), 3)} |" + (f" {f(r.get('utmos'), 2)} |" if co_utmos else ""))
    L += ["", "Chi tiết theo câu và theo người: `listen_*/danh_gia*/bao_cao.md`, `chi_tiet.tsv`, `theo_giong.tsv`."]
    (o / "bao_cao_nen.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
