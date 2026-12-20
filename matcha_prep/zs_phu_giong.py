#!/usr/bin/env python3
"""Độ phủ giọng: zero-shot của một người lạ phụ thuộc thế nào vào giọng train gần nhất; vì sao bước 3 (V, PhoAudiobook +
viVoice) không tăng; ước mức tăng của H2 lớn (docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4, phần sau vòng chẩn đoán).

Chỉ dùng vector ECAPA đã đo, CPU vài giây (env matcha_demo hoặc danh_gia). Cần cache của vòng chẩn đoán ở
<out>/do/dac_trung.jsonl (số đo Colab đã đổi khóa bằng doi_khoa_cache_colab.py):

  python matcha_prep/zs_phu_giong.py
  python matcha_prep/zs_phu_giong.py --file E:/Research/Final/zeroshot_nu.wav   # thêm file thử (cần speechbrain: env danh_gia)

Định nghĩa:
- Giọng train: tâm giọng (6 câu train_thu) của 200 người PhoAudiobook đã gặp trong vòng chẩn đoán (lấy theo val.txt, một
  phần ngẫu nhiên của 710 người train).
- Phủ1 của một người lạ: cos giữa tâm giọng thật của người đó (mọi câu đo) và tâm của giọng train gần nhất.
- Đường phủ: lấy mẫu con N người trong 200 người train, TB phủ1 của 25 người lạ; khớp theo log2(N) trong 25–200 rồi ngoại
  suy. Hệ số SECS theo phủ1 lấy qua 25 người (tương quan chéo, nên là cận trên lạc quan: giọng phổ biến vừa phủ tốt vừa dễ
  vẽ).
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zs_tang1 as zs  # noqa: E402

CACH = {"nen400": ("Mô hình nền 400k", "pho_nen_step399999_round_t0.3_k1_sc_kr0.02"),
        "web": ("Web cũ (T 0,3)", "ct_abc_step019999_round_t0.3_k1_sc_kr0.02"),
        "mutb_t1": ("Web mới (T 1,0, CFG mu_tb)", "ct_abc_step019999_round_t1_cfg2-mu_tb_k1_sc_kr0.02")}


def hang(x):
    """Hạng trung bình (cho tương quan Spearman, xử lý trùng hạng)."""
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(x, y, so_hoan_vi=20000, seed=0):
    """(rho, p hai phía theo hoán vị)."""
    rx, ry = hang(x), hang(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    hv = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(so_hoan_vi)])
    return rho, float((np.sum(np.abs(hv) >= abs(rho)) + 1) / (so_hoan_vi + 1))


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="E:/Research/Final/do_zs_chan_doan")
    ap.add_argument("--bao-cao-h2", default="E:/Research/Final/do_zs_h2/bao_cao_h2.md")
    ap.add_argument("--vivoice", default="E:/Research/Final/runs/h2_may_thue/vivoice", help="kenh.tsv, kenh_trung.tsv")
    ap.add_argument("--file", nargs="*", default=[], help="File audio mẫu thử: in phủ1 và vị trí so với audio mẫu đo")
    a = ap.parse_args()
    out = Path(a.out)
    cache = zs.doc_cache(out / "do" / "dac_trung.jsonl")
    if not cache:
        sys.exit(f"[LỖI] chưa có {out}/do/dac_trung.jsonl (chạy doi_khoa_cache_colab.py)")

    def V(p: Path):
        c = cache.get(zs.khoa(p))
        if c is None or "ecapa" not in c:
            sys.exit(f"[LỖI] chưa đo {p}")
        x = np.asarray(c["ecapa"], float)
        return x / np.linalg.norm(x)

    def tam(vs):
        m = np.mean(vs, 0)
        return m / np.linalg.norm(m)

    cap = list(csv.DictReader(open(out / "val_zs" / "cap.tsv", encoding="utf-8"), delimiter="\t"))
    nguoi = {r["id"]: r["speaker"] for r in cap}
    theo = defaultdict(list)
    for i in sorted(nguoi):
        theo[nguoi[i]].append(i)
    ds = sorted(theo)
    R = {i: V(out / "val_zs" / "_goc" / f"{i}.wav") for i in nguoi}
    G = {k: {i: V(out / "val_zs" / t / f"{i}.wav") for i in nguoi} for k, (_, t) in CACH.items()}
    tam_train = defaultdict(list)
    for r in csv.DictReader(open(out / "da_gap" / "tam.tsv", encoding="utf-8"), delimiter="\t"):
        tam_train[r["speaker"]].append(V(out / "da_gap" / "_tam" / f"{r['id']}.wav"))
    P = np.stack([tam(v) for v in tam_train.values()])
    C = np.stack([tam([R[i] for i in theo[s]]) for s in ds])
    S = C @ P.T
    phu1 = S.max(1)
    secs = {k: np.array([np.mean([G[k][i] @ R[i] for i in theo[s]]) for s in ds]) for k in CACH}

    print(f"# Độ phủ giọng: {len(ds)} người lạ, {len(P)} giọng train (tâm 6 câu train_thu)\n")
    print("## 1. Zero-shot theo giọng train gần nhất (mỗi người một phiếu)\n")
    for k, (ten, _) in CACH.items():
        rho, p = spearman(phu1, secs[k])
        print(f"- {ten}: Spearman phủ1 ~ SECS cặp = {rho:+.2f} (p hoán vị {p:.4f})")
    q = np.argsort(phu1)
    tu = len(ds) // 4
    for k in ("mutb_t1",):
        print(f"- {CACH[k][0]}: SECS TB của {tu} người phủ thấp nhất {secs[k][q[:tu]].mean():.3f} | {tu} người phủ cao nhất "
              f"{secs[k][q[-tu:]].mean():.3f}")
    rows_t1 = [r for r in cap if r["dieu_kien"] == CACH["mutb_t1"][1]]
    phu_am = np.array([float((P @ V(out / "val_zs" / r["audio_mau_wav"])).max()) for r in rows_t1])
    secs_cau = np.array([float(V(out / "val_zs" / r["file"]) @ R[r["id"]]) for r in rows_t1])
    rho, p = spearman(phu_am, secs_cau, 5000)
    print(f"- Theo câu (phủ1 của chính audio mẫu 3 s, {len(rows_t1)} câu, web mới): Spearman {rho:+.2f}; phủ1 audio mẫu "
          f"p25 {np.percentile(phu_am, 25):.3f} | trung vị {np.median(phu_am):.3f} | p75 {np.percentile(phu_am, 75):.3f}")
    print("- So sánh: mỗi người train với người train gần nhất khác: trung vị "
          f"{np.median(np.where(np.eye(len(P), dtype=bool), -1, P @ P.T).max(1)):.3f}; người lạ: trung vị phủ1 "
          f"{np.median(phu1):.3f}")

    print("\n## 2. Bước 3 (V) theo người: Δ SECS V50 − nền (báo cáo bước 3) và kênh viVoice gần nhất\n")
    dv = {}
    for line in open(a.bao_cao_h2, encoding="utf-8"):
        m = re.match(r"\| (.+?) \| (val_zs|PAB-U) \| (\d+) \| ([+-]\d,\d+) ±", line)
        if m:
            dv[m.group(1)] = float(m.group(4).replace(",", "."))
    vv = Path(a.vivoice)
    kt = [r for r in csv.DictReader(open(vv / "kenh_trung.tsv", encoding="utf-8"), delimiter="\t")
          if r["bo_ca_kenh"] == "0"]
    gan = defaultdict(list)
    for r in kt:
        gan[r["nguoi_do_gan_tam"]].append((float(r["do_giong_tam_chi_xem"]), r["kenh"]))
    print("| Người | phủ1 (PhoAudiobook) | SECS nền | Δ V − nền | số kênh viVoice gần nhất | tâm kênh gần nhất |")
    print("|---|---|---|---|---|---|")
    for j in np.argsort([-dv.get(s, 0) for s in ds]):
        s = ds[j]
        g = sorted(gan.get(s, []), reverse=True)
        print(f"| {s} | {phu1[j]:.3f} | {secs['nen400'][j]:.3f} | {dv.get(s, float('nan')):+.3f} | {len(g)} | "
              f"{f'{g[0][0]:.3f} {g[0][1]}' if g else '—'} |")
    d = np.array([dv.get(s, np.nan) for s in ds])
    ok = ~np.isnan(d)
    rho, p = spearman(phu1[ok], d[ok])
    print(f"\n- Spearman phủ1 ~ Δ V − nền: {rho:+.2f} (p {p:.3f}); người tăng nhiều nhất là người phủ thấp, nhưng phần lớn họ không "
          "có kênh viVoice nào gần (tăng có thể do hồi quy về trung bình).")
    h = {r["id"]: float(r["gio"]) for r in csv.DictReader(open(vv / "kenh.tsv", encoding="utf-8"), delimiter="\t")}
    gio = sorted((h[r["id"]] for r in kt), reverse=True)
    print(f"- viVoice giữ {len(kt)} kênh, {sum(gio):.0f} giờ: 2 kênh đầu {sum(gio[:2]) / sum(gio) * 100:.0f} % số giờ, "
          f"{sum(x < 1 for x in gio)} kênh dưới 1 giờ; tâm kênh với người đo gần nhất trung vị "
          f"{np.median([float(r['do_giong_tam_chi_xem']) for r in kt]):.3f}.")

    print("\n## 3. Đường phủ theo số giọng train và ước H2 lớn\n")
    rng = np.random.default_rng(0)
    diem = []
    for N in (6, 12, 25, 50, 100, 200):
        if N < len(P):
            v = float(np.mean([S[:, rng.choice(len(P), N, replace=False)].max(1).mean() for _ in range(200)]))
        else:
            v = float(phu1.mean())
        diem.append((N, v))
    print("| N giọng train | TB phủ1 |\n|---|---|")
    for N, v in diem:
        print(f"| {N} | {v:.3f} |")
    x = np.log2([n for n, _ in diem if n >= 25])
    y = np.array([v for n, v in diem if n >= 25])
    a1, a0 = np.polyfit(x, y, 1)
    b1, _ = np.polyfit(phu1, secs["mutb_t1"], 1)
    print(f"\n- Phủ1 tăng {a1:+.3f} mỗi lần gấp đôi số giọng (khớp 25–200). SECS theo phủ1 qua 25 người: hệ số {b1:+.2f}.")
    print("| Số giọng train | phủ1 ước | Δ SECS ước so với 710 giọng (cận trên lạc quan) |\n|---|---|---|")
    for N, ghi in ((710, "hiện tại (PhoAudiobook)"), (890, "như V: + 176 kênh viVoice"), (3000, "đích G2"),
                   (5600, "+ VieSpeaker 4 715 người")):
        print(f"| {N} ({ghi}) | {a0 + a1 * np.log2(N):.3f} | {b1 * a1 * np.log2(N / 710):+.3f} |")

    if a.file:
        import os
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
        import danh_gia as dg
        E = dg.ecapa_embed([Path(f) for f in a.file], "cpu", 4)
        print("\n## 4. File thử\n")
        for f, e in E.items():
            v = float((P @ e).max())
            print(f"- {Path(f).name}: phủ1 {v:.3f}, cao hơn {np.mean(phu_am < v) * 100:.0f} % audio mẫu của bộ đo")


if __name__ == "__main__":
    main()
