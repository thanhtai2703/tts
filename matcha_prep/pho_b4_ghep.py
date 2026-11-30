#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PhoAudiobook bước 4 (cắt và ghép) + bước 7 (cắt lặng đầu/cuối): nối các đoạn Whisper liền nhau CÙNG một giọng thành mẫu
--min-giay..--max-giay (mặc định 5–15 s), cắt lại từ audio gốc chất lượng đầy đủ. Chỉ dùng CPU.

  python3 matcha_prep/pho_b4_ghep.py --raw ~/Raw --pho ~/pho --out ~/Processed_v2

Đầu vào: pho/manifest.tsv, pho/gan_giong/<file_id>.jsonl (pho_b6_gan_giong.py). Khác PhoAudiobook (10–20 s): Matcha tốn
bộ nhớ với mẫu dài, nên mặc định 5–15 s.

Quy tắc ghép (giữ khoảng ngừng thật bên trong mẫu):
  - chỉ nối đoạn liền kề trong file, cùng giọng, khoảng hở giữa hai đoạn ≤ --max-ho; gặp đoạn không gán / giọng khác / hở
    quá dài thì dừng chuỗi — vùng hở luôn nằm giữa hai đoạn cùng một người nên là lặng hoặc hơi thở của người đó;
  - một mẫu không vượt --max-giay; chuỗi ngắn hơn --min-giay bị bỏ; một đoạn đơn dài hơn --max-giay bị bỏ;
  - biên cắt nới thêm --dem giây nhưng không lấn sang đoạn kề bên, rồi cắt lặng hai đầu theo năng lượng (khung 10 ms dưới
    mức p95 − 35 dB của mẫu), chừa lại --dem-giu giây.
Văn bản mẫu = văn bản các đoạn Whisper-large-v3 nối lại, giữ dấu câu; đoạn nào không kết thúc bằng dấu câu thì thêm dấu
phẩy ở chỗ nối: ranh giới đoạn Whisper là chỗ ngừng tự nhiên, còn với sách nói Whisper ghi kiểu phụ đề (mỗi cụm một dòng,
chỉ 4–13 % đoạn có dấu câu; tin tức 66 %) nên không thêm thì văn bản gần như không có dấu câu ở chỗ người đọc ngừng.

Kết quả: <out>/<phong_cach>/<giọng>/{clips.csv, wavs/<giọng>_v2_NNNNNN.wav}, cùng định dạng data/Processed nên
asr_processed.py (PhoWhisper, bước 5) và build_da_giong.py chạy thẳng trên đó. clips.csv thêm cột text_v3, so_doan, ho_max.
Thư mục của từng giọng bị xóa và ghi lại ở mỗi lần chạy (kết quả luôn khớp tham số của lần chạy cuối).
"""
import argparse
import csv
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")


def cat_lang(x: np.ndarray, sr: int, giu: float) -> tuple[int, int]:
    """Chỉ số [đầu, cuối) sau khi bỏ lặng hai đầu: khung 10 ms có mức < p95 − 35 dB coi là lặng; chừa `giu` giây."""
    hop = int(0.01 * sr)
    n = len(x) // hop
    if n < 3:
        return 0, len(x)
    db = 20 * np.log10(np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
    tren = np.flatnonzero(db >= np.percentile(db, 95) - 35)
    if not len(tren):
        return 0, len(x)
    return max(0, tren[0] * hop - int(giu * sr)), min(len(x), (tren[-1] + 1) * hop + int(giu * sr))


def noi_van_ban(nhom: list[dict]) -> str:
    """Nối văn bản các đoạn liền nhau; thêm dấu phẩy sau đoạn chưa có dấu câu ở cuối (trừ đoạn cuối mẫu)."""
    out = []
    for k, d in enumerate(nhom):
        t = d["text"].strip()
        if k < len(nhom) - 1 and t and t[-1] not in ".,!?;:…":
            t += ","
        out.append(t)
    return " ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/Raw")
    ap.add_argument("--pho", default="data/pho")
    ap.add_argument("--speakers", default=str(Path(__file__).resolve().parent / "speakers.tsv"))
    ap.add_argument("--out", default="data/Processed_v2")
    ap.add_argument("--min-giay", type=float, default=5.0)
    ap.add_argument("--max-giay", type=float, default=15.0)
    ap.add_argument("--max-ho", type=float, default=3.0, help="Khoảng hở tối đa giữa hai đoạn được nối (giây)")
    ap.add_argument("--dem", type=float, default=0.3, help="Nới biên cắt (giây), không lấn sang đoạn kề bên")
    ap.add_argument("--dem-giu", type=float, default=0.1, help="Chừa lặng ở hai đầu sau khi cắt lặng (giây)")
    args = ap.parse_args()

    raw, pho, out = Path(args.raw), Path(args.pho), Path(args.out)
    with open(args.speakers, encoding="utf-8", newline="") as fh:
        giong = {r["ten"]: r for r in csv.DictReader(fh, delimiter="\t")}
    dung = {g for g, r in giong.items() if r["trang_thai"].strip() != "bo"}
    with (pho / "manifest.tsv").open(encoding="utf-8", newline="") as fh:
        files = [r for r in csv.DictReader(fh, delimiter="\t")]

    # ---- lập danh sách mẫu ----
    mau = defaultdict(list)                     # giọng -> [(file_id, đầu cắt, cuối cắt, [đoạn])]
    tk = defaultdict(lambda: defaultdict(float))
    for r in files:
        p = pho / "gan_giong" / f"{r['file_id']}.jsonl"
        if not p.exists():
            continue
        doan = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        doan.sort(key=lambda d: d["start"])
        n, i = len(doan), 0
        while i < n:
            g = doan[i]["giong"]
            if g not in dung:
                i += 1
                continue
            j = i + 1
            while (j < n and doan[j]["giong"] == g and doan[j]["start"] - doan[j - 1]["end"] <= args.max_ho
                   and doan[j]["end"] - doan[i]["start"] <= args.max_giay):
                j += 1
            nhom = doan[i:j]
            dai = nhom[-1]["end"] - nhom[0]["start"]
            tk[g]["gio_gan"] += sum(d["end"] - d["start"] for d in nhom) / 3600
            if dai > args.max_giay:
                tk[g]["bo_doan_qua_dai"] += 1
            elif dai < args.min_giay:
                tk[g]["bo_qua_ngan"] += 1
            else:
                truoc = doan[i - 1]["end"] if i > 0 else 0.0
                sau = doan[j]["start"] if j < n else float(r["giay"])
                a = max(nhom[0]["start"] - args.dem, truoc, 0.0)
                b = min(nhom[-1]["end"] + args.dem, sau, float(r["giay"]))
                mau[g].append((r["file_id"], a, b, nhom))
            i = j

    # ---- cắt từ audio gốc, ghi theo định dạng data/Processed ----
    t0 = time.time()
    tong = 0
    for g in sorted(mau):
        thu_muc = out / giong[g]["phong_cach"] / g
        if thu_muc.exists():
            shutil.rmtree(thu_muc)
        (thu_muc / "wavs").mkdir(parents=True)
        dong = []
        mo = {}
        for k, (fid, a, b, nhom) in enumerate(sorted(mau[g], key=lambda m: (m[0], m[1])), 1):
            if fid not in mo:
                mo.clear()
                mo[fid] = sf.SoundFile(str(next(raw.glob(f"{fid}.*"))))
            f = mo[fid]
            sr = f.samplerate
            f.seek(int(a * sr))
            x = f.read(int((b - a) * sr), dtype="float32", always_2d=True).mean(axis=1)
            d0, d1 = cat_lang(x, sr, args.dem_giu)
            x = x[d0:d1]
            ten = f"{g}_v2_{k:06d}.wav"
            sf.write(thu_muc / "wavs" / ten, x, sr, subtype="PCM_16")
            ho = [nhom[q + 1]["start"] - nhom[q]["end"] for q in range(len(nhom) - 1)]
            dong.append({"file": ten, "status": "active", "source_clip": fid, "episode": Path(fid).name,
                         "start": f"{a + d0 / sr:.3f}", "end": f"{a + d1 / sr:.3f}", "duration": f"{len(x) / sr:.3f}",
                         "similarity": f"{np.mean([d['sim'][g] for d in nhom]):.3f}",
                         "text_v3": noi_van_ban(nhom), "so_doan": len(nhom),
                         "ho_max": f"{max(ho, default=0.0):.3f}"})
            tk[g]["mau"] += 1
            tk[g]["gio"] += len(x) / sr / 3600
            tk[g]["co_ngung"] += max(ho, default=0.0) >= 0.3
        with (thu_muc / "clips.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(dong[0]))
            w.writeheader()
            w.writerows(dong)
        tong += len(dong)
        print(f"  {g:11s}: {len(dong)} mẫu ({time.time() - t0:.0f}s)", flush=True)

    dong = [f"{'giọng':11s} {'giờ đã gán':>10s} {'mẫu':>6s} {'giờ mẫu':>8s} {'có ngừng ≥0,3s':>15s} "
            f"{'bỏ: ngắn':>9s} {'bỏ: đoạn >max':>14s}"]
    for g in sorted(tk):
        t = tk[g]
        dong.append(f"{g:11s} {t['gio_gan']:10.2f} {int(t['mau']):6d} {t['gio']:8.2f} "
                    f"{t['co_ngung'] / max(t['mau'], 1) * 100:14.0f}% {int(t['bo_qua_ngan']):9d} {int(t['bo_doan_qua_dai']):14d}")
    (out / "_bao_cao_ghep.txt").write_text("\n".join(dong) + "\n", encoding="utf-8")
    print("\n" + "\n".join(dong) + f"\n\n[XONG] {tong} mẫu -> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
