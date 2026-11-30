#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Trang nghe mù A/B giữa HAI thư mục audio cùng tên file (cùng câu), dùng lại giao diện của chot_phuong_an.py: mỗi cặp là một
câu, thứ tự A/B ngẫu nhiên, chọn bản tốt hơn và đánh dấu bản nghe rè; hết bài trang tính kết quả (kiểm định dấu) và cho tải
CSV. Không cần GPU.

  python3 matcha_prep/nghe_ab.py --listen ~/so_vocoder --moi ft050k_idaudio --hien-tai univ_kr0.02_idaudio \
      --data data/da_giong_v2b --nhan-moi "HiFi-GAN mới"
Kết quả: <listen>/nghe_<moi>/index.html, wav/NNa.wav, wav/NNb.wav, dap_an.json. Tải cả thư mục về máy, mở index.html.
Giọng lấy từ tên file (<giọng>_v2_<số>); văn bản từ metadata.tsv của --data (cột text_norm).
"""
import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listen", required=True)
    ap.add_argument("--moi", required=True, help="Thư mục cấu hình mới (trong --listen)")
    ap.add_argument("--hien-tai", required=True, help="Thư mục cấu hình đang dùng (trong --listen)")
    ap.add_argument("--data", required=True, help="Bộ dữ liệu có metadata.tsv (id, text_norm)")
    ap.add_argument("--cau-moi-giong", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nhan-moi", default="mới", help="Tên hiển thị của cấu hình mới trên trang kết quả")
    ap.add_argument("--out", default=None, help="Mặc định <listen>/nghe_<moi>")
    a = ap.parse_args()
    from chot_phuong_an import TRANG_NGHE

    L = Path(a.listen)
    moi, cu = L / a.moi, L / a.hien_tai
    chung = sorted({p.name for p in moi.glob("*.wav")} & {p.name for p in cu.glob("*.wav")})
    if not chung:
        sys.exit(f"[LỖI] {moi} và {cu} không có file wav nào cùng tên")
    with open(Path(a.data) / "metadata.tsv", encoding="utf-8", newline="") as fh:
        van = {r["id"]: r["text_norm"] for r in csv.DictReader(fh, delimiter="\t")}
    theo = {}
    for f in chung:
        theo.setdefault(Path(f).stem.rsplit("_v2_", 1)[0], []).append(Path(f).stem)
    rng = random.Random(a.seed)
    thu = [(g, i) for g in sorted(theo) for i in rng.sample(theo[g], min(a.cau_moi_giong, len(theo[g])))]
    rng.shuffle(thu)
    out = Path(a.out) if a.out else L / f"nghe_{a.moi}"
    if out.exists():
        shutil.rmtree(out)
    (out / "wav").mkdir(parents=True)
    data = []
    for n, (g, i) in enumerate(thu, 1):
        a_la_moi = rng.random() < 0.5
        for ab, d in (("a", moi if a_la_moi else cu), ("b", cu if a_la_moi else moi)):
            shutil.copy2(d / f"{i}.wav", out / "wav" / f"{n:02d}{ab}.wav")
        data.append({"n": n, "giong": g, "cau": i, "text": van.get(i, ""), "a": "chot" if a_la_moi else "hien_tai"})
    (out / "dap_an.json").write_text(json.dumps({"moi": a.moi, "hien_tai": a.hien_tai, "cap": data}, ensure_ascii=False,
                                                indent=1), encoding="utf-8")
    nhan = a.nhan_moi
    trang = (TRANG_NGHE.replace("<th>chốt</th>", f"<th>{nhan}</th>")
             .replace("<th>chốt thắng</th>", f"<th>{nhan} thắng</th>")
             .replace("ÁP DỤNG cấu hình chốt cho web", f"ÁP DỤNG {nhan} cho web")
             .replace("áp dụng khi chốt thắng", f"áp dụng khi {nhan} thắng")
             .replace('"nghe_ab_"', f'"nghe_ab_{a.moi}_"')
             .replace("__DATA__", json.dumps(data, ensure_ascii=False)))
    (out / "index.html").write_text(trang, encoding="utf-8")
    print(f"[XONG] {out / 'index.html'}: {len(data)} cặp ({a.moi} so với {a.hien_tai}). Tải cả thư mục {out.name}/ về máy, "
          f"mở index.html bằng trình duyệt")


if __name__ == "__main__":
    main()
