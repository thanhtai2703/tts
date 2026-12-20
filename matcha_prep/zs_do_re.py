#!/usr/bin/env python3
"""Đo khách quan độ rè của các cách sinh trong vòng chẩn đoán (docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4). Chỉ để đọc kết quả,
không vào luật. Chạy CPU tại nhà (env matcha_demo, cần parselmouth), khoảng 25 phút với 10 tiến trình:

  python matcha_prep/zs_do_re.py                 # đo (nếu chưa có do_re.json) rồi in bảng
  python matcha_prep/zs_do_re.py --chi-in        # chỉ in lại từ do_re.json

Mỗi file wav ba số:
- HNR (Praat harmonicity cc, dB, trung bình khung hữu thanh): thấp = nhiều nhiễu không tuần hoàn (khàn, rè).
- CPPS (Praat, dB): đỉnh cepstrum làm mịn; thấp = kém tuần hoàn.
- Độ phẳng phổ 4–8 kHz (0..1) trên khung có tiếng nói rõ (năng lượng ≥ phân vị 95 − 15 dB): cao = phần cao tần giống nhiễu.
In: trung bình từng cách, hiệu so với web theo cặp câu (± 95 %), số người có HNR thấp hơn web, câu thấp hơn câu thật > 4 dB,
và từng cặp A/B của nghe_ab (nếu có).
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

TAG = {
    "that": "_goc",
    "chep": "chep_lai",
    "chep_kr002": "chep_lai_kr0.02",
    "web": "ct_abc_step019999_round_t0.3_k1_sc_kr0.02",
    "kr": "ct_abc_step019999_round_t0.3_k1_sc",
    "mutb": "ct_abc_step019999_round_t0.3_cfg2-mu_tb_k1_sc_kr0.02",
    "mutb_t067": "ct_abc_step019999_round_t0.667_cfg2-mu_tb_k1_sc_kr0.02",
    "mutb_t1": "ct_abc_step019999_round_t1_cfg2-mu_tb_k1_sc_kr0.02",
    "nen400": "pho_nen_step399999_round_t0.3_k1_sc_kr0.02",
}


def do_file(p):
    import parselmouth
    import soundfile as sf
    from parselmouth.praat import call

    y, sr = sf.read(str(p), dtype="float64", always_2d=True)
    y = y.mean(axis=1)
    snd = parselmouth.Sound(y, sampling_frequency=sr)
    hv = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=75, silence_threshold=0.1, periods_per_window=1.0).values[0]
    hv = hv[hv > -199]
    hnr = float(np.mean(hv)) if hv.size else float("nan")
    try:
        pc = call(snd, "To PowerCepstrogram", 60, 0.002, 5000, 50)
        cpps = float(call(pc, "Get CPPS", "yes", 0.02, 0.0005, 60, 330, 0.05, "parabolic", 0.001, 0.05,
                          "Exponential decay", "Robust"))
    except Exception:
        cpps = float("nan")
    n_fft, hop = 1024, 256
    if y.size < n_fft:
        return hnr, cpps, float("nan")
    nfr = 1 + (y.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(nfr)[:, None]
    S = np.abs(np.fft.rfft(y[idx] * np.hanning(n_fft), axis=1)) ** 2 + 1e-12
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    e = 10 * np.log10(S.sum(axis=1))
    band = S[e >= np.percentile(e, 95) - 15][:, (f >= 4000) & (f < 8000)]
    return hnr, cpps, float(np.mean(np.exp(np.mean(np.log(band), axis=1)) / np.mean(band, axis=1)))


def viec(goc: Path):
    rows = list(csv.DictReader(open(goc / "val_zs" / "cap.tsv", encoding="utf-8"), delimiter="\t"))
    ids = sorted({r["id"] for r in rows})
    jobs = [(k, i, goc / "val_zs" / t / f"{i}.wav") for k, t in TAG.items() for i in ids
            if (goc / "val_zs" / t / f"{i}.wav").exists()]
    dap_an = goc / "nghe_ab" / "dap_an.json"
    if dap_an.is_file():
        for c in json.load(open(dap_an, encoding="utf-8"))["cap"]:
            for s in ("a", "b", "_mau"):
                jobs.append((f"ab{c['n']:02d}{s}", c["cau"], goc / "nghe_ab" / "wav" / f"{c['n']:02d}{s}.wav"))
    return jobs


def in_bang(goc: Path, out: dict):
    nguoi = {r["id"]: r["speaker"] for r in csv.DictReader(open(goc / "val_zs" / "cap.tsv", encoding="utf-8"),
                                                              delimiter="\t")}
    ids = sorted(out["web"])
    W = out["web"]
    print(f"{'cách':<11} {'n':>4} {'HNR dB':>7} {'CPPS':>6} {'phẳng':>7} | hiệu so với web theo cặp câu (± 95 %)")
    for k in TAG:
        if k not in out:
            continue
        a = np.array([out[k][i] for i in ids if i in out[k]], float)
        d = np.array([np.array(out[k][i], float) - np.array(W[i], float) for i in ids if i in out[k]])
        m, dm = np.nanmean(a, 0), np.nanmean(d, 0)
        ds = 1.96 * np.nanstd(d, 0, ddof=1) / np.sqrt(len(d))
        print(f"{k:<11} {len(a):>4} {m[0]:7.2f} {m[1]:6.2f} {m[2]:7.4f} | HNR {dm[0]:+.2f} ± {ds[0]:.2f}  "
              f"CPPS {dm[1]:+.2f} ± {ds[1]:.2f}  phẳng {dm[2]:+.4f} ± {ds[2]:.4f}")
    for k in ("kr", "mutb", "mutb_t067", "mutb_t1"):
        if k not in out:
            continue
        dn = defaultdict(list)
        for i in ids:
            dn[nguoi[i]].append(out[k][i][0] - W[i][0])
        tb = np.array([np.mean(v) for v in dn.values()])
        thap = sum(out[k][i][0] - out["that"][i][0] < -4 for i in ids)
        print(f"{k}: HNR thấp hơn web ở {int((tb < 0).sum())}/{len(tb)} người; {thap} câu thấp hơn câu thật > 4 dB")
    print(f"web: {sum(W[i][0] - out['that'][i][0] < -4 for i in ids)} câu thấp hơn câu thật > 4 dB")
    dap_an = goc / "nghe_ab" / "dap_an.json"
    csvs = sorted((goc / "nghe_ab").glob("ket_qua_nghe_ab_*.csv")) if dap_an.is_file() else []
    if dap_an.is_file():
        ab = json.load(open(dap_an, encoding="utf-8"))
        kq = {r["cap"]: r["ket_qua"] for r in csv.DictReader(open(csvs[-1], encoding="utf-8"))} if csvs else {}
        print(f"Cặp A/B (mới = {ab['moi']}, cũ = {ab['cu']}): HNR mới / cũ | CPPS mới / cũ | phẳng mới / cũ | chọn")
        for c in ab["cap"]:
            n, moi = c["n"], c["moi"]
            cu = "a" if moi == "b" else "b"
            M, C = out[f"ab{n:02d}{moi}"][c["cau"]], out[f"ab{n:02d}{cu}"][c["cau"]]
            print(f"  {n:2d} | {M[0]:6.2f} / {C[0]:6.2f} | {M[1]:5.2f} / {C[1]:5.2f} | {M[2]:.4f} / {C[2]:.4f} | "
                  f"{kq.get(str(n), '—')}")


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="E:/Research/Final/do_zs_chan_doan", help="Thư mục kết quả của zs_chan_doan.py")
    ap.add_argument("--tien-trinh", type=int, default=10)
    ap.add_argument("--chi-in", action="store_true", help="Không đo, chỉ in lại từ do_re.json")
    a = ap.parse_args()
    goc = Path(a.out)
    path = goc / "do_re.json"
    if not a.chi_in and not path.is_file():
        jobs = viec(goc)
        print(f"[INFO] đo {len(jobs)} file bằng {a.tien_trinh} tiến trình ...", flush=True)
        with Pool(a.tien_trinh) as pool:
            res = pool.map(do_file, [j[2] for j in jobs], chunksize=8)
        out = {}
        for (k, i, _), r in zip(jobs, res):
            out.setdefault(k, {})[i] = r
        tmp = path.with_name(path.name + ".tmp")
        json.dump(out, open(tmp, "w", encoding="utf-8"))
        tmp.replace(path)
    if not path.is_file():
        sys.exit(f"[LỖI] chưa có {path}: chạy không kèm --chi-in để đo")
    in_bang(goc, json.load(open(path, encoding="utf-8")))


if __name__ == "__main__":
    main()
