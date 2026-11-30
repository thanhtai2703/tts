#!/usr/bin/env python3
"""
So hai bản transcript của CÙNG một tập đoạn (ví dụ PhoWhisper-medium và PhoWhisper-large).

Mục đích: biết đổi mô hình có đáng không, bằng số chứ không bằng cảm giác.
Hai bản khác nhau nhiều KHÔNG có nghĩa bản mới đúng hơn — nên script còn xuất ra
danh sách các đoạn khác nhau nhiều nhất để nghe đối chiếu.

  python3 matcha_prep/so_sanh_asr.py --a data/meta/p3_asr_medium.jsonl --b data/meta/p3_asr.jsonl
  python3 matcha_prep/so_sanh_asr.py --a ... --b ... --nghe 20 --out data/_so_sanh
"""
import argparse
import html
import json
import re
import shutil
import sys
import unicodedata
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")


def chuan(s: str) -> str:
    """Giống norm_for_cer của p4_filter.py: bỏ dấu câu, hạ chữ thường, giữ dấu thanh."""
    s = unicodedata.normalize("NFC", (s or "").lower())
    s = re.sub(r"[^\w\sàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]",
               " ", s)
    return re.sub(r"\s+", " ", s).strip()


def cer(ref: str, hyp: str) -> float:
    ref, hyp = chuan(ref), chuan(hyp)
    if not ref:
        return 1.0
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i]
        for j, hc in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1] / len(ref)


def bo_dau(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def doc(p: Path) -> dict:
    return {r["id"]: r for r in
            (json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())}


TRANG = """<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>So sánh ASR</title>
<style>
 :root {{ --nen:#fff; --chu:#1a1a1a; --vien:#ddd; --nhat:#666; }}
 @media (prefers-color-scheme: dark) {{ :root {{ --nen:#16181c; --chu:#e8e8e8; --vien:#333; --nhat:#999; }} }}
 body {{ font-family: system-ui, sans-serif; margin:0; padding:24px 16px; background:var(--nen); color:var(--chu); }}
 .bao {{ max-width:900px; margin:0 auto; }} h1 {{ font-size:20px; margin:0 0 4px; }}
 p.phu {{ color:var(--nhat); margin:0 0 20px; }}
 .doan {{ border:1px solid var(--vien); border-radius:8px; padding:12px 14px; margin-bottom:12px; }}
 .nhan {{ font-size:12px; color:var(--nhat); text-transform:uppercase; letter-spacing:.04em; }}
 .t {{ font-size:16px; margin:2px 0 10px; line-height:1.5; }}
 audio {{ width:100%; margin:6px 0; }}
 .chon label {{ margin-right:16px; font-size:14px; cursor:pointer; }}
</style></head><body><div class="bao">
<h1>So sánh hai bản ASR</h1>
<p class="phu">{n} đoạn khác nhau nhiều nhất. A = {ta} · B = {tb}. Nghe rồi chọn bản nào đúng hơn.</p>
{than}</div></body></html>"""

KHOI = """<div class="doan">
  <div class="nhan">#{i} · {wav} · khác nhau {d:.0%}</div>
  <audio controls preload="none" src="{ten}"></audio>
  <div class="nhan">A</div><div class="t">{a}</div>
  <div class="nhan">B</div><div class="t">{b}</div>
  <div class="chon"><label><input type="radio" name="q{i}" value="a"> A đúng hơn</label>
  <label><input type="radio" name="q{i}" value="b"> B đúng hơn</label>
  <label><input type="radio" name="q{i}" value="deu_sai"> cả hai đều sai</label>
  <label><input type="radio" name="q{i}" value="nhu_nhau"> như nhau</label></div>
</div>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="Bản transcript A (jsonl có id, text_raw, wav)")
    ap.add_argument("--b", required=True, help="Bản transcript B")
    ap.add_argument("--nghe", type=int, default=20, help="Số đoạn khác nhau nhất để đóng gói nghe")
    ap.add_argument("--out", default="data/_so_sanh")
    args = ap.parse_args()

    A, B = doc(Path(args.a)), doc(Path(args.b))
    chung = sorted(set(A) & set(B))
    if not chung:
        sys.exit("[LỖI] hai file không có id nào trùng nhau")
    print(f"A: {len(A)} đoạn · B: {len(B)} đoạn · chung {len(chung)} đoạn")

    rows, giong, khac_dau_thoi = [], 0, 0
    for i in chung:
        ta, tb = A[i].get("text_raw", ""), B[i].get("text_raw", "")
        d = cer(ta, tb)
        if chuan(ta) == chuan(tb):
            giong += 1
        elif bo_dau(chuan(ta)) == bo_dau(chuan(tb)):
            khac_dau_thoi += 1           # chỉ khác DẤU THANH — với tiếng Việt là khác nghĩa
        rows.append((d, i, ta, tb))
    rows.sort(reverse=True)

    ds = [r[0] for r in rows]
    ds_sorted = sorted(ds)
    print(f"\n  giống hệt nhau      : {giong}/{len(chung)} ({giong / len(chung) * 100:.0f}%)")
    print(f"  chỉ khác dấu thanh  : {khac_dau_thoi} ({khac_dau_thoi / len(chung) * 100:.0f}%)")
    print(f"  khác nhau           : {len(chung) - giong} ({(len(chung) - giong) / len(chung) * 100:.0f}%)")
    print(f"  mức khác nhau (CER giữa A và B): trung vị {ds_sorted[len(ds) // 2]:.3f} · "
          f"p90 {ds_sorted[int(len(ds) * 0.9)]:.3f} · tối đa {ds_sorted[-1]:.3f}")
    print("\n  LƯU Ý: khác nhau nhiều không có nghĩa B đúng hơn. Phải nghe mới biết.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "so_sanh.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("khac_nhau\tid\ttext_A\ttext_B\n")
        for d, i, ta, tb in rows:
            fh.write(f"{d:.4f}\t{i}\t{ta}\t{tb}\n")

    than = []
    for k, (d, i, ta, tb) in enumerate(rows[:args.nghe], 1):
        if d <= 0:
            break
        src = Path(str(B[i].get("wav", "")).replace("\\", "/"))
        ten = f"{k:02d}_{src.stem}.wav"
        if src.is_file():
            shutil.copy2(src, out / ten)
        than.append(KHOI.format(i=k, wav=src.name, d=d, ten=ten,
                                a=html.escape(ta), b=html.escape(tb)))
    (out / "index.html").write_text(
        TRANG.format(n=len(than), ta=html.escape(args.a), tb=html.escape(args.b),
                     than="\n".join(than)), encoding="utf-8")
    print(f"\n[XONG] {out}/so_sanh.tsv · {out}/index.html ({len(than)} đoạn để nghe)")


if __name__ == "__main__":
    main()
