#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tập test cố định 120 câu (test_sach, chon_test_sach.py) theo PhoAudiobook: văn bản lấy từ Whisper-large-v3 như văn bản
train v2 (có dấu câu), rồi nghe kiểm tra tay từng câu. Chạy trên máy bạn, chỉ dùng CPU. THUE_MAY.md mục 4.

  # 1. điền văn bản Whisper-v3 (asr_processed.py --model openai/whisper-large-v3 trên pho/test_asr, kéo về) vào bảng nghe
  python matcha_prep/test_sach_v3.py dien
  # 2. nghe từng câu, sửa cột van_ban_dung, điền ket_qua = ok / sua / bo (Excel, lưu "CSV UTF-8")
  # 3. áp bản sửa -> filelists/test_sach_v3.txt (IPA đủ dấu câu) + test_sach_v3.tsv (văn bản tham chiếu)
  python matcha_prep/test_sach_v3.py ap

Vì sao 120 câu cũ chứ không lấy tập test mới từ dữ liệu v2: các câu này nằm trong val/test của v1, nên v1, nhánh A và
nhánh B đều chưa train trên chúng; đo cả ba trên cùng bộ câu là công bằng. Dữ liệu v2 cắt lại từ cùng audio gốc nên mẫu
v2 nào cũng có thể trùng audio v1 đã học.

dien: thêm cột whisper_v3 (văn bản Whisper-v3 nguyên văn) và cer_2asr (độ lệch với PhoWhisper-large ở cột asr, sau chuẩn
  hóa; > 0 thì nghe kỹ chỗ khác nhau). Dòng chưa ai sửa (ket_qua trống, van_ban_dung = asr hoặc = whisper_v3 cũ) thì
  van_ban_dung = whisper_v3; dòng đã sửa giữ nguyên. Chạy lại được.
ap: kiểm tra bảng (đủ mọi câu của test_sach.txt, ket_qua hợp lệ, không còn từ ngoài cấu trúc âm tiết tiếng Việt, IPA
  trong bảng ký hiệu), bỏ dòng bo, ghi vào <data>/filelists/:
    test_sach_v3.txt  cùng định dạng test_sach.txt (đường dẫn wav, giọng giữ nguyên), IPA đủ dấu câu. Mô hình train trên
                      transcript không dấu phẩy (v1, nhánh A) sinh với synth_checkpoints.py --chi-dau-cham.
    test_sach_v3.tsv  id, ten, spk, ket_qua, text_raw, text_norm — tham chiếu cho danh_gia.py --tham-chieu.
  Văn bản đi qua đúng frontend lúc train (vi_frontend.text_to_ipa): chữ thường, số đọc thành chữ, dấu câu ngoài
  , . ? ! ; : bị bỏ. Câu còn chữ số được liệt kê kèm cách đọc tự động để đối chiếu với lời đọc.
"""
import argparse
import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vi_frontend  # noqa: E402  (thêm cả thư mục gốc project vào sys.path)
from build_da_giong import tu_la  # noqa: E402
from pipeline.p4_filter import cer  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

COT = ["stt", "file_wav", "id", "giong", "giay", "asr", "whisper_v3", "cer_2asr", "van_ban_dung", "ket_qua", "ghi_chu"]


def nfc(s: str | None) -> str:
    return unicodedata.normalize("NFC", s or "").strip()


def doc_bang(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def ghi_bang(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COT, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    try:
        tmp.replace(path)
    except PermissionError:
        sys.exit(f"[LỖI] không ghi được {path} — đóng file trong Excel rồi chạy lại")


def dien(args) -> None:
    bang = Path(args.bang)
    v3 = {}
    for line in Path(args.asr).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            v3[Path(r["key"]).stem] = nfc(r["text_raw"])
    rows = doc_bang(bang)
    thieu = [r["id"] for r in rows if r["id"] not in v3]
    if thieu:
        sys.exit(f"[LỖI] {len(thieu)} câu chưa có văn bản Whisper-v3 trong {args.asr}: {thieu[:5]}")
    n_dien, giu = 0, []
    for r in rows:
        cu = nfc(r.get("whisper_v3"))
        r["whisper_v3"] = v3[r["id"]]
        r["cer_2asr"] = f"{cer(vi_frontend.normalize(r['whisper_v3']), vi_frontend.normalize(r['asr'])):.3f}"
        vb = nfc(r.get("van_ban_dung"))
        if not nfc(r.get("ket_qua")) and vb in ("", nfc(r["asr"]), cu):
            r["van_ban_dung"] = r["whisper_v3"]
            n_dien += 1
        else:
            giu.append(r["stt"])
    ghi_bang(bang, rows)
    c = [float(r["cer_2asr"]) for r in rows]
    print(f"[ĐIỀN] {len(rows)} câu: van_ban_dung = Whisper-v3 ở {n_dien} câu"
          + (f"; giữ bản đã sửa ở {len(giu)} câu (stt {', '.join(giu[:10])}{'…' if len(giu) > 10 else ''})" if giu else ""))
    print(f"  lệch Whisper-v3 / PhoWhisper-large (CER sau chuẩn hóa): bằng 0 ở {sum(x == 0 for x in c)} câu, "
          f"0–5 % ở {sum(0 < x <= 0.05 for x in c)}, trên 5 % ở {sum(x > 0.05 for x in c)} — nghe kỹ các câu cer_2asr > 0")
    print(f"\n[XONG] {bang}")


def ap(args) -> None:
    data = Path(args.data)
    fl = {}
    for line in (data / "filelists" / "test_sach.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            fl[Path(line.split("|", 1)[0]).stem] = line.split("|", 2)
    rows = doc_bang(Path(args.bang))
    loi, so, giu = [], [], []
    ids = [r["id"] for r in rows]
    if sorted(ids) != sorted(fl):
        loi.append(f"id trong bảng khác test_sach.txt: thiếu {sorted(set(fl) - set(ids))[:5]}, "
                   f"thừa {sorted(set(ids) - set(fl))[:5]}, trùng {[k for k, n in Counter(ids).items() if n > 1][:5]}")
    for r in rows:
        dong = f"stt {r['stt']} ({r['id']})"
        kq, vb = nfc(r.get("ket_qua")).lower(), nfc(r.get("van_ban_dung"))
        if kq not in ("ok", "sua", "bo"):
            loi.append(f"{dong}: ket_qua '{r.get('ket_qua', '')}' — phải là ok / sua / bo")
            continue
        r["ket_qua"] = kq
        if kq == "bo":
            continue
        if not vb:
            loi.append(f"{dong}: van_ban_dung trống (bỏ câu thì ghi ket_qua = bo)")
            continue
        normalized, ipa = vi_frontend.text_to_ipa(vb)
        la = tu_la(re.sub(r"[^\w\s]", " ", normalized))
        if la:
            loi.append(f"{dong}: từ không phải âm tiết tiếng Việt {la} — viết theo cách người đọc phát âm hoặc ghi bo")
        unk = vi_frontend.unknown_symbols(ipa)
        if unk:
            loi.append(f"{dong}: IPA có ký hiệu ngoài bảng {dict(unk)}")
        if re.search(r"\d", vb):
            so.append(f"  {dong}: {vb}\n      đọc thành: {normalized}")
        giu.append({**r, "text_raw": vb, "text_norm": normalized, "ipa": ipa})
    if loi:
        print(f"[LỖI] {len(loi)} dòng cần sửa trong {args.bang}:")
        print("\n".join(f"  {x}" for x in loi))
        sys.exit(1)

    giu.sort(key=lambda r: r["id"])
    out_txt = data / "filelists" / f"{args.ten}.txt"
    out_tsv = data / "filelists" / f"{args.ten}.tsv"
    out_txt.write_text("".join(f"{fl[r['id']][0]}|{fl[r['id']][1]}|{r['ipa']}\n" for r in giu),
                       encoding="utf-8", newline="\n")
    with out_tsv.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("id\tten\tspk\tket_qua\ttext_raw\ttext_norm\n")
        for r in giu:
            fh.write(f"{r['id']}\t{r['giong']}\t{fl[r['id']][1]}\t{r['ket_qua']}\t{r['text_raw']}\t{r['text_norm']}\n")

    dem = defaultdict(Counter)
    for r in rows:
        dem[r["giong"]][r["ket_qua"]] += 1
    print(f"{'giọng':11s} {'ok':>4s} {'sua':>4s} {'bo':>4s} {'giữ':>5s}")
    for g in sorted(dem):
        d = dem[g]
        print(f"{g:11s} {d['ok']:4d} {d['sua']:4d} {d['bo']:4d} {d['ok'] + d['sua']:5d}")
    sai_v1 = [cer(r["text_norm"], vi_frontend.normalize(r["asr"])) for r in giu]
    sai_v3 = [cer(r["text_norm"], vi_frontend.normalize(r["whisper_v3"])) for r in giu if nfc(r.get("whisper_v3"))]
    print(f"\nso với văn bản sau kiểm tra tay: PhoWhisper-large (transcript v1) sai {sum(x > 0 for x in sai_v1)}/{len(giu)} câu, "
          f"CER trung bình {sum(sai_v1) / len(giu) * 100:.2f} %"
          + (f" | Whisper-large-v3 sai {sum(x > 0 for x in sai_v3)}/{len(sai_v3)} câu, "
             f"CER trung bình {sum(sai_v3) / len(sai_v3) * 100:.2f} %" if sai_v3 else ""))
    print(f"dấu câu trong IPA: {dict(Counter(ch for r in giu for ch in r['ipa'] if ch in ',;:.!?'))}")
    if so:
        print(f"\n[KIỂM TRA] {len(so)} câu còn chữ số — đối chiếu cách đọc tự động với lời đọc; khác thì viết số thành chữ "
              f"trong van_ban_dung rồi chạy lại:")
        print("\n".join(so))
    print(f"\n[XONG] {out_txt}: {len(giu)} câu | md5 {hashlib.md5(out_txt.read_bytes()).hexdigest()}\n       {out_tsv}")


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--bang", default="data/_nghe/test_sach/kiem_tra_test_sach.csv", help="Bảng nghe kiểm tra tay")
    sub = ap_.add_subparsers(dest="lenh", required=True)
    p = sub.add_parser("dien", help="Điền văn bản Whisper-large-v3 vào bảng nghe")
    p.add_argument("--asr", default="data/pho/test_asr/_asr/whisper-large-v3.jsonl")
    p = sub.add_parser("ap", help="Áp bản sửa tay -> filelist + văn bản tham chiếu")
    p.add_argument("--data", default="data/matcha/da_giong", help="Bộ v1 có filelists/test_sach.txt")
    p.add_argument("--ten", default="test_sach_v3", help="Tên file ra trong <data>/filelists/")
    args = ap_.parse_args()
    dien(args) if args.lenh == "dien" else ap(args)


if __name__ == "__main__":
    main()
