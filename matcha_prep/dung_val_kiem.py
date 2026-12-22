#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filelist val sinh từ LỜI ĐÃ KIỂM TAY (sau matcha_prep/kiem_loi_val.py ap_dung), để mọi bản được sinh lại từ đúng lời dùng
làm tham chiếu khi chấm CER (docs/KE_HOACH_KHOA_LUAN.md mục 4, "Tập báo cáo Clean12"). Chạy ở máy nhà bằng env matcha_demo
(cần espeak-ng đúng bản lúc train, vi_frontend.py kiểm phiên bản):

  python matcha_prep/dung_val_kiem.py                    # -> data/matcha/clean12_kiem/filelists/val_kiem.txt
  python matcha_prep/dung_val_kiem.py --tu-kiem          # kiểm các hàm, không đụng dữ liệu thật

Luật:
  - Giữ câu val có kiem = dung hoặc sua và text_kiem không trống; bỏ câu loai. Còn câu chua (chưa làm) hoặc xung_dot
    (chưa chốt) thì dừng, trừ khi --cho-phep-thieu (khi đó các câu này cũng bị bỏ và được đếm trong bản tóm tắt).
  - Lời không đổi (text_kiem trùng text_dau sau khi gộp khoảng trắng, NFC): dùng nguyên dòng của filelists/val.txt.
  - Lời đã sửa: IPA = vi_frontend.to_ipa(vi_frontend.normalize(text_kiem)), như dung_clean12.py lúc dựng dữ liệu. Nếu chuẩn
    hóa làm đổi chữ (thường do chữ số, ký hiệu: phải viết bằng chữ trên trang kiểm lời) hoặc IPA có ký hiệu lạ thì dừng
    và liệt kê câu, trừ khi --bo-cau-loi (bỏ các câu đó).
  - Kiểm frontend: tính lại IPA của tối đa 20 câu không đổi, phải trùng val.txt; lệch thì dừng (espeak khác bản train).
"""
import argparse
import csv
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KIEM = ROOT / "data" / "matcha" / "clean12_kiem"
C12 = ROOT / "data" / "matcha" / "clean12"


def sach(t: str) -> str:                     # như kiem_loi_val.sach
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", t or "")).strip()


def am_tiet(t: str) -> list[str]:            # như do_de_cuong.am_tiet
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", (t or "").lower()))


def dung(rows: list[dict], val_dong: dict, fe, cho_phep_thieu: bool, bo_cau_loi: bool) -> tuple[list[str], Counter, list]:
    """rows: metadata của clean12_kiem; val_dong: id -> dòng val.txt; fe: (normalize, to_ipa, unknown_symbols).
    Trả (các dòng filelist theo thứ tự val.txt, đếm, các câu lỗi [(id, lý do)])."""
    normalize, to_ipa, la = fe
    dem, loi, giu = Counter(), [], {}
    val = [r for r in rows if r.get("split") == "val"]
    thieu_dong = [r["id"] for r in val if r["id"] not in val_dong]
    if thieu_dong:
        raise SystemExit(f"[LỖI] {len(thieu_dong)} câu val không có trong val.txt, ví dụ {thieu_dong[:3]}")
    chua = [r["id"] for r in val if r.get("kiem") in ("chua", "xung_dot", "")]
    if chua and not cho_phep_thieu:
        raise SystemExit(f"[LỖI] còn {len(chua)} câu chưa kiểm hoặc chưa chốt xung đột, ví dụ {chua[:3]}. Làm xong trang "
                         "kiểm lời / chốt xung_dot.tsv rồi chạy lại kiem_loi_val.py ap_dung (hoặc --cho-phep-thieu)")
    for r in val:
        k = r.get("kiem") or "chua"
        tk = sach(r.get("text_kiem"))
        if k not in ("dung", "sua") or not tk:
            dem[f"bỏ ({k})"] += 1
            continue
        if tk == sach(r.get("text_dau")):
            giu[r["id"]] = val_dong[r["id"]]
            dem["giữ nguyên lời"] += 1
            continue
        norm = normalize(tk)
        if am_tiet(norm) != am_tiet(tk):
            loi.append((r["id"], f"chuẩn hóa đổi chữ (viết số, ký hiệu bằng chữ): {tk!r} -> {norm!r}"))
            continue
        ipa = to_ipa(norm)
        if not ipa or la(ipa):
            loi.append((r["id"], f"IPA rỗng hoặc có ký hiệu lạ {dict(la(ipa)) if ipa else ''}: {tk!r}"))
            continue
        wav, spk = val_dong[r["id"]].split("|", 2)[:2]
        giu[r["id"]] = f"{wav}|{spk}|{ipa}"
        dem["lời đã sửa, IPA mới"] += 1
    if loi and not bo_cau_loi:
        raise SystemExit("[LỖI] " + f"{len(loi)} câu không tạo được IPA:\n" + "\n".join(f"  {i}: {ly}" for i, ly in loi)
                         + "\nSửa lời trên trang kiểm lời rồi chạy lại ap_dung, hoặc dùng --bo-cau-loi")
    dem["bỏ (lỗi IPA)"] += len(loi)
    thu_tu = [i for i in val_dong if i in giu]
    return [giu[i] for i in thu_tu], dem, loi


def main(a) -> None:
    sys.path.insert(0, str(HERE))
    import vi_frontend
    print(f"espeak-ng {vi_frontend.espeak_version()}")
    with Path(a.kiem).open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))
    if rows and "text_kiem" not in rows[0]:
        sys.exit(f"[LỖI] {a.kiem} không có cột text_kiem: chạy kiem_loi_val.py ap_dung trước")
    val_dong = {Path(d.split("|", 1)[0]).stem: d for d in Path(a.val).read_text(encoding="utf-8").splitlines() if d.strip()}
    # kiểm frontend trên câu không đổi
    khong_doi = [r for r in rows if r.get("split") == "val" and r.get("kiem") in ("dung", "sua")
                 and sach(r.get("text_kiem")) and sach(r.get("text_kiem")) == sach(r.get("text_dau"))][:20]
    lech = [r["id"] for r in khong_doi
            if vi_frontend.to_ipa(vi_frontend.normalize(sach(r["text_dau"]))) != val_dong[r["id"]].split("|", 2)[2]]
    if lech:
        sys.exit(f"[LỖI] frontend cho IPA khác val.txt ở {len(lech)}/{len(khong_doi)} câu không đổi (ví dụ {lech[:3]}): "
                 "kiểm bản espeak-ng / vi_frontend trước khi dựng")
    print(f"[FRONTEND] {len(khong_doi)} câu không đổi: IPA trùng val.txt")
    dong, dem, loi = dung(rows, val_dong, (vi_frontend.normalize, vi_frontend.to_ipa, vi_frontend.unknown_symbols),
                          a.cho_phep_thieu, a.bo_cau_loi)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(dong) + "\n", encoding="utf-8")
    for i, ly in loi:
        print(f"  [BỎ] {i}: {ly}")
    print(f"[XONG] {out}: {len(dong)} câu ({', '.join(f'{k} {v}' for k, v in sorted(dem.items()) if v)}), "
          f"{len({d.split('|')[1] for d in dong})} giọng")


def tu_kiem() -> None:
    def normalize(t):
        return t.replace("2", "hai")

    def to_ipa(t):
        return "?" if "@" in t else t.lower().replace(" ", "_")

    def la(ipa):
        return Counter({"?": 1}) if "?" in ipa else Counter()

    fe = (normalize, to_ipa, la)
    vd = {f"c{i}": f"data/clean12/wavs/x/c{i}.wav|{50 + i % 2}|ipa_cu_{i}" for i in range(6)}
    rows = [{"id": "c0", "split": "val", "kiem": "dung", "text_dau": "Một  câu", "text_kiem": "Một câu"},
            {"id": "c1", "split": "val", "kiem": "sua", "text_dau": "Hai câu", "text_kiem": "Ba câu"},
            {"id": "c2", "split": "val", "kiem": "loai", "text_dau": "x", "text_kiem": ""},
            {"id": "c3", "split": "val", "kiem": "sua", "text_dau": "a", "text_kiem": "có 2 người"},
            {"id": "c4", "split": "val", "kiem": "sua", "text_dau": "b", "text_kiem": "mail @ x"},
            {"id": "c5", "split": "val", "kiem": "dung", "text_dau": "Năm", "text_kiem": "Năm"},
            {"id": "t9", "split": "train", "kiem": "", "text_dau": "z", "text_kiem": ""}]
    # 1. câu lỗi IPA (chữ số, ký hiệu lạ) thì dừng; --bo-cau-loi thì bỏ
    try:
        dung(rows, vd, fe, False, False)
        raise AssertionError("phải dừng khi có câu lỗi")
    except SystemExit:
        pass
    dong, dem, loi = dung(rows, vd, fe, False, True)
    assert [d.split("|")[0][-6:] for d in dong] == ["c0.wav", "c1.wav", "c5.wav"], dong
    assert dong[0] == vd["c0"] and dong[1] == "data/clean12/wavs/x/c1.wav|51|ba_câu", dong   # giữ dòng cũ / IPA mới
    assert {i for i, _ in loi} == {"c3", "c4"} and dem["bỏ (loai)"] == 1 and dem["lời đã sửa, IPA mới"] == 1
    # 2. còn câu chưa kiểm / xung đột thì dừng, --cho-phep-thieu thì bỏ
    rows2 = [r for r in rows if r["id"] not in ("c3", "c4")] + [{"id": "c3", "split": "val", "kiem": "xung_dot",
                                                                  "text_dau": "a", "text_kiem": ""}]
    try:
        dung(rows2, vd, fe, False, False)
        raise AssertionError("phải dừng khi còn xung đột")
    except SystemExit:
        pass
    dong, dem, _ = dung(rows2, vd, fe, True, False)
    assert len(dong) == 3 and dem["bỏ (xung_dot)"] == 1
    print("[TỰ KIỂM] đạt: giữ dòng cũ khi lời không đổi, IPA mới khi sửa, bỏ câu loại, dừng khi lỗi IPA hoặc chưa kiểm xong")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kiem", default=str(KIEM / "metadata.tsv"))
    ap.add_argument("--val", default=str(C12 / "filelists" / "val.txt"))
    ap.add_argument("--out", default=str(KIEM / "filelists" / "val_kiem.txt"))
    ap.add_argument("--cho-phep-thieu", action="store_true", help="Bỏ các câu chưa kiểm hoặc chưa chốt thay vì dừng")
    ap.add_argument("--bo-cau-loi", action="store_true", help="Bỏ các câu không tạo được IPA thay vì dừng")
    ap.add_argument("--tu-kiem", action="store_true")
    a = ap.parse_args()
    tu_kiem() if a.tu_kiem else main(a)
