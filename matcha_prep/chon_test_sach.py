#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chọn lại tập test cho bước đo (THUE_MAY.md bước 7) — không cần train lại.  Chỉ dùng thư viện chuẩn.

  python3 matcha_prep/chon_test_sach.py --data ~/Matcha-TTS/data/da_giong

Vì sao: build_da_giong.py lấy val/test là các clip CUỐI mỗi tập, nên trúng lời chào kết thúc chương trình (thường có
nhạc hiệu): lần dựng 2026-10-15 có 33 % câu test là câu mở/kết chương trình (train 1,9 %), test của news_02 là một câu
"xin kính chào tạm biệt..." lặp 20 lần. Đo trên tập đó thì số liệu không đại diện cho giọng đọc.

Cách chọn: ứng viên = clip val + test (mô hình chưa học các clip này: val chỉ dùng tính loss, không cập nhật trọng
số), bỏ câu mở/kết chương trình và câu trùng nội dung, rồi lấy --n câu mỗi giọng rải đều các tập (mỗi vòng mỗi tập một
câu). Cố định seed nên chạy lại ra đúng cùng một file.

Kết quả: <data>/filelists/test_sach.txt (cùng định dạng test.txt) + test_sach.tsv (id, giọng, nguồn val/test, văn bản).
"""
import argparse
import csv
import hashlib
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

# Câu MC nói lúc mở/kết chương trình hoặc giới thiệu truyện, không phải nội dung đọc
MO_KET = re.compile(r"kính chào|xin chào|tạm biệt|hẹn gặp lại|cảm ơn|theo dõi|quý vị|quý thính giả|thân mến|bản tin"
                    r"|chương trình|kênh|đăng ký|tập sau|kỳ sau|hết phần|hết tập|vừa gửi đến|tựa đề|tác giả|lắng nghe")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Thư mục dựng bởi build_da_giong.py (metadata.tsv, filelists/)")
    ap.add_argument("--n", type=int, default=20, help="Số câu mỗi giọng")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = Path(args.data)
    with (data / "metadata.tsv").open(encoding="utf-8", newline="") as fh:
        meta = {r["id"]: r for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)}
    dong = {}                                   # id -> dòng filelist nguyên văn (giữ đúng đường dẫn, spk, IPA)
    for split in ("val", "test"):
        for line in (data / "filelists" / f"{split}.txt").read_text(encoding="utf-8").splitlines():
            if line.strip():
                dong[Path(line.split("|", 1)[0]).stem] = (line, split)

    theo_giong = defaultdict(list)
    bo_mo_ket, bo_trung = defaultdict(int), defaultdict(int)
    da_thay = defaultdict(set)
    for uid in sorted(dong):
        r = meta[uid]
        if MO_KET.search(r["text_raw"].lower()):
            bo_mo_ket[r["ten"]] += 1
            continue
        khoa = r["text_norm"][:40]
        if khoa in da_thay[r["ten"]]:
            bo_trung[r["ten"]] += 1
            continue
        da_thay[r["ten"]].add(khoa)
        theo_giong[r["ten"]].append(r)

    rng = random.Random(args.seed)
    chon, thieu = [], []
    for ten in sorted(theo_giong):
        theo_tap = defaultdict(list)
        for r in theo_giong[ten]:
            theo_tap[r["episode"]].append(r)
        hang = [sorted(v, key=lambda r: r["id"]) for _, v in sorted(theo_tap.items())]
        for v in hang:
            rng.shuffle(v)
        lay = []
        while len(lay) < args.n and any(hang):
            for v in hang:
                if v and len(lay) < args.n:
                    lay.append(v.pop())
        if len(lay) < args.n:
            thieu.append(f"{ten} ({len(lay)}/{args.n})")
        chon += lay

    chon.sort(key=lambda r: r["id"])
    out = data / "filelists" / "test_sach.txt"
    out.write_text("".join(dong[r["id"]][0] + "\n" for r in chon), encoding="utf-8", newline="\n")
    with (data / "filelists" / "test_sach.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("id\tten\ttu_tap\tepisode\tduration_s\ttext_raw\n")
        for r in chon:
            fh.write(f"{r['id']}\t{r['ten']}\t{dong[r['id']][1]}\t{r['episode']}\t{r['duration_s']}\t{r['text_raw']}\n")

    print(f"{'giọng':11s} {'ứng viên':>8s} {'bỏ mở/kết':>9s} {'bỏ trùng':>8s} {'chọn':>5s} {'từ val/test':>11s} {'số tập':>6s}")
    for ten in sorted(theo_giong):
        rs = [r for r in chon if r["ten"] == ten]
        nguon = f"{sum(dong[r['id']][1] == 'val' for r in rs)}/{sum(dong[r['id']][1] == 'test' for r in rs)}"
        print(f"{ten:11s} {len(theo_giong[ten]) + bo_mo_ket[ten] + bo_trung[ten]:8d} {bo_mo_ket[ten]:9d} {bo_trung[ten]:8d}"
              f" {len(rs):5d} {nguon:>11s} {len({r['episode'] for r in rs}):6d}")
    print(f"\n[XONG] {out}: {len(chon)} câu | md5 {hashlib.md5(out.read_bytes()).hexdigest()}")
    if thieu:
        print(f"[CHÚ Ý] không đủ {args.n} câu sạch: {', '.join(thieu)}")


if __name__ == "__main__":
    main()
