#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dựng bộ "val ngắn" cho giai đoạn A (docs/KE_HOACH_KHOA_LUAN.md mục 3.7): khoảng 100 đoạn 1–5 s (20 mỗi giọng) cắt từ audio
THẬT của val 200 câu, tại chỗ ngừng có dấu câu, để câu ngắn có số đo (lỗi mới so với đoạn thật, tỉ lệ tốc độ) thay vì chỉ
dựa vào tai. Chỉ cần CPU, vài chục giây.

  python matcha_prep/dung_val_ngan.py

Đầu vào: căn chỉnh MMS của audio thật đã lưu trong do_de_cuong/val_ct/de_cuong/dac_trung.jsonl (khóa _goc/<id>.wav; đối
chiếu kích thước file với wav gốc), metadata.tsv và filelists/val.txt của data/da_giong_v2b.
Cách cắt: chỗ ngừng ứng viên = sau âm tiết có dấu câu (, hoặc dấu kết câu), trong khoảng từ cuối âm tiết đó - 50 ms tới đầu âm
tiết kế + 50 ms có đoạn lặng liên tục >= 0,15 s (khung 10 ms, lặng = thấp hơn p99 năng lượng của câu 25 dB, như
do_de_cuong.py); điểm cắt ở giữa đoạn lặng. Một đoạn = từ một điểm cắt (hoặc đầu clip) tới một điểm cắt sau (hoặc cuối clip),
phần có tiếng nói (đầu âm tiết đầu tới cuối âm tiết cuối) dài 1–5 s. Mỗi giọng chọn ngẫu nhiên (seed 0) 7 đoạn 1–2 s, 7 đoạn
2–3,5 s, 6 đoạn 3,5–5 s, mỗi clip gốc tối đa một đoạn. Văn bản và IPA của đoạn lấy đúng các từ của câu gốc (cùng phiên âm),
dấu câu cuối đổi thành dấu chấm (mô hình chỉ học câu kết thúc bằng . ! ?).
Kết quả trong --out (mặc định data/matcha/val_ngan): wavs/<giọng>/<id gốc>_d<k>.wav, metadata.tsv (id, ten, spk, split,
duration_s, giay_noi, so_am_tiet, ket_thuc_dau, goc, bat_dau, ket_thuc, text_norm, text_raw, ipa), filelists/val.txt
(đường dẫn wav tính từ thư mục gốc dự án), thong_tin.json.
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from do_de_cuong import am_tiet, bo_dau, doc_mono, mat_lang, muc_db  # noqa: E402
from phan_tich_sau import dau_sau_am_tiet  # noqa: E402

HOP = 0.01
LANG_MIN = 0.15
LE = 0.05
TANG = [(1.0, 2.0, 7), (2.0, 3.5, 7), (3.5, 5.0, 6)]     # (từ giây, tới giây, số đoạn mỗi giọng)
DAU_CUOI_IPA = ",;:.!?…"


def diem_cat(spans, lang, dau) -> dict:
    """{j: thời điểm cắt (giây)} cho các chỗ ngừng sau âm tiết j có dấu câu và đoạn lặng liên tục >= LANG_MIN."""
    out = {}
    for j in range(len(spans) - 1):
        if not dau[j]:
            continue
        a = int(max(0.0, spans[j][1] - LE) / HOP)
        b = min(int((spans[j + 1][0] + LE) / HOP) + 1, len(lang))
        tot, cur, bd = (0, 0), 0, a
        for k in range(a, b):
            if lang[k]:
                if cur == 0:
                    bd = k
                cur += 1
                if cur > tot[0]:
                    tot = (cur, bd)
            else:
                cur = 0
        if tot[0] * HOP >= LANG_MIN:
            out[j] = (tot[1] + tot[0] / 2) * HOP
    return out


def ipa_doan(tu_ipa: list[str]) -> str:
    """Các từ IPA của đoạn; dấu câu cuối (nếu có) đổi thành dấu chấm, không có thì thêm."""
    tu = list(tu_ipa)
    loi = tu[-1].rstrip(DAU_CUOI_IPA)
    tu[-1] = loi + "."
    return " ".join(tu)


def van_doan(tu_van: list[str]) -> str:
    tu = list(tu_van)
    tu[-1] = tu[-1].rstrip(DAU_CUOI_IPA) + "."
    return " ".join(tu)


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="E:/Research/Matcha-TTS/data/da_giong_v2b")
    ap.add_argument("--cache", default=str(ROOT / "do_de_cuong/val_ct/de_cuong/dac_trung.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/matcha/val_ngan"))
    ap.add_argument("--ids", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ngung-db", type=float, default=25.0)
    a = ap.parse_args()

    data, out = Path(a.data), Path(a.out)
    with (data / "metadata.tsv").open(encoding="utf-8", newline="") as fh:
        meta = {r["id"]: r for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)}
    with open(Path(a.data) / "filelists" / "val.txt", encoding="utf-8") as fh:
        fl = {Path(p).stem: (p, int(spk), ipa) for p, spk, ipa in (ln.rstrip("\n").split("|", 2) for ln in fh if ln.strip())}
    can = {}
    with open(a.cache, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            ten_file, kich_thuoc, _ = r["k"].split("|")
            if ten_file.startswith("_goc/") and "can" in r:
                can[Path(ten_file).stem] = (int(kich_thuoc), r["can"])

    rng = random.Random(a.seed)
    ung = defaultdict(list)                       # giọng -> [đoạn ứng viên]
    bo = Counter()
    for i, (p, spk, ipa) in sorted(fl.items()):
        if spk not in a.ids:
            continue
        m = meta[i]
        wav = data.parent.parent / p if not Path(p).is_absolute() else Path(p)
        if i not in can:
            bo["chưa có căn chỉnh"] += 1
            continue
        kt, spans = can[i]
        if wav.stat().st_size != kt:
            bo["wav khác file đã căn chỉnh"] += 1
            continue
        at = am_tiet(m["text_norm"])
        tu_ipa = ipa.split(" ")
        tu_van = m["text_norm"].replace("-", " ").split()
        if not (len(at) == len(tu_ipa) == len(tu_van) == len(spans)) or any(not bo_dau(s) for s in at):
            bo["số âm tiết, từ IPA, căn chỉnh không khớp"] += 1
            continue
        x, sr = doc_mono(wav)
        lang = mat_lang(muc_db(x, sr), a.ngung_db)
        dau = dau_sau_am_tiet(m["text_norm"])
        cat = diem_cat(spans, lang, dau)
        bien = [(-1, 0.0)] + sorted(cat.items()) + [(len(spans) - 1, len(x) / sr)]   # (âm tiết cuối trước biên, giây)
        for u in range(len(bien) - 1):
            for v in range(u + 1, len(bien)):
                j0, j1 = bien[u][0] + 1, bien[v][0]
                noi = spans[j1][1] - spans[j0][0]
                if noi > 5.0:
                    break
                if noi < 1.0:
                    continue
                ung[m["ten"]].append({"goc": i, "spk": spk, "ten": m["ten"], "j0": j0, "j1": j1, "giay_noi": noi,
                                      "bat_dau": bien[u][1], "ket_thuc": bien[v][1], "sr": sr, "wav": wav,
                                      "ket_thuc_dau": dau[j1] or "hết câu",
                                      "text": van_doan(tu_van[j0:j1 + 1]), "ipa": ipa_doan(tu_ipa[j0:j1 + 1])})
    chon = []
    for ten in sorted(ung, key=lambda t: min(c["spk"] for c in ung[t])):
        ds = ung[ten][:]
        rng.shuffle(ds)
        da_dung, cua_giong = set(), []
        for lo, hi, k in TANG:
            for c in ds:
                if sum(1 for d in cua_giong if lo <= d["giay_noi"] < hi) >= k:
                    break
                if lo <= c["giay_noi"] < hi and c["goc"] not in da_dung:
                    cua_giong.append(c)
                    da_dung.add(c["goc"])
        for c in ds:                              # thiếu ở tầng nào thì bù bằng đoạn bất kỳ
            if len(cua_giong) >= sum(k for _, _, k in TANG):
                break
            if c["goc"] not in da_dung:
                cua_giong.append(c)
                da_dung.add(c["goc"])
        chon += cua_giong

    (out / "filelists").mkdir(parents=True, exist_ok=True)
    dem_goc = Counter()
    hang, dong_fl = [], []
    for c in chon:
        dem_goc[c["goc"]] += 1
        uid = f"{c['goc']}_d{dem_goc[c['goc']]}"
        x, sr = doc_mono(c["wav"])
        a0, b0 = int(round(c["bat_dau"] * sr)), int(round(c["ket_thuc"] * sr))
        y = x[a0:b0].astype(np.float32).copy()
        f = min(int(0.01 * sr), len(y) // 4)
        if f:
            y[:f] *= np.linspace(0, 1, f, dtype=np.float32)
            y[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
        dich = out / "wavs" / c["ten"] / f"{uid}.wav"
        dich.parent.mkdir(parents=True, exist_ok=True)
        sf.write(dich, y, sr, subtype="PCM_16")
        hang.append({"id": uid, "ten": c["ten"], "spk": c["spk"], "split": "val", "duration_s": f"{len(y) / sr:.3f}",
                     "giay_noi": f"{c['giay_noi']:.3f}", "so_am_tiet": c["j1"] - c["j0"] + 1,
                     "ket_thuc_dau": c["ket_thuc_dau"], "goc": c["goc"], "bat_dau": f"{c['bat_dau']:.3f}",
                     "ket_thuc": f"{c['ket_thuc']:.3f}", "text_norm": c["text"], "text_raw": c["text"], "ipa": c["ipa"]})
        dong_fl.append(f"{dich.relative_to(ROOT).as_posix()}|{c['spk']}|{c['ipa']}")
    with (out / "metadata.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hang[0]), delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE,
                           escapechar="\\")
        w.writeheader()
        w.writerows(hang)
    (out / "filelists" / "val.txt").write_text("\n".join(dong_fl) + "\n", encoding="utf-8")
    tk = {"so_doan": len(hang), "theo_giong": dict(Counter(h["ten"] for h in hang)),
          "theo_tang_giay_noi": {f"{lo}-{hi}": sum(1 for h in hang if lo <= float(h["giay_noi"]) < hi) for lo, hi, _ in TANG},
          "ket_thuc_dau": dict(Counter(h["ket_thuc_dau"] for h in hang)), "bo_clip": dict(bo),
          "ung_vien_theo_giong": {t: len(v) for t, v in ung.items()}, "seed": a.seed, "lang_min_giay": LANG_MIN,
          "ngung_db": a.ngung_db}
    (out / "thong_tin.json").write_text(json.dumps(tk, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(tk, ensure_ascii=False, indent=1))
    print(f"[XONG] {out}: {len(hang)} đoạn; ví dụ: {hang[0]['id']} \"{hang[0]['text_norm']}\" ({hang[0]['giay_noi']} s)")


if __name__ == "__main__":
    main()
