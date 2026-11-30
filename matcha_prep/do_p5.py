#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P5 (docs/KE_HOACH_KHOA_LUAN.md mục 3.7): thanh điệu của v1 trên val 200, đo, chưa sửa. Chạy trên CPU khoảng 1–2 phút, không
cần GPU vì ranh giới âm tiết MMS đã có trong bộ nhớ đệm của do_de_cuong.py. Cần numpy, soundfile, praat-parselmouth 0.4.5,
matplotlib (máy nhà: env matcha_demo). Chạy từ E:/Research/Final:

  python matcha_prep/do_p5.py                 # mặc định: đợt đo giai đoạn A, v1 cấu hình web (K1)
  python matcha_prep/do_p5.py --tu-kiem       # kiểm thử phép tách mức / dáng, không đọc dữ liệu

Đầu vào (--listen, mặc định do_de_cuong/giai_doan_a/colab/val200):
  _goc/                   audio thật
  _vocoder_hifigan_ft/    mel thật -> HiFi-GAN ft050k, khử rè 0,00025: cùng vocoder với web
  <--v1>/                 v1 `ct_abc_step=019999`, mặc định cấu hình web từ 25/11/2026 (ID + audio mẫu, T 0,3, K1, seed
                          theo câu, HiFi-GAN ft)
  de_cuong/dac_trung.jsonl  spans MMS_FA của do_de_cuong.py, khớp theo tên file, kích thước và văn bản
  _bao_cao/am_tiet.tsv    F0-RMSE từng âm tiết của do_de_cuong.py, để kiểm khớp
--data: metadata.tsv (id, spk, ten, text_norm).

Phép đo y hệt F0-RMSE của do_de_cuong.py, dùng lại hàm của nó: F0 Praat hai lượt, sàn/trần theo giọng từ audio thật; âm tiết
= khoang_am_tiet trên spans MMS; 10 điểm cách đều; nửa cung trừ F0 trung bình của giọng trong từng nguồn; so với audio thật
cùng câu tại các điểm cả hai bản đều hữu thanh (>= 3 điểm). Với d = hiệu tại các điểm đó:
  mức  = trung bình d: lệch cao độ trung bình của âm tiết (phần ngữ điệu);
  dáng = căn bậc hai của trung bình (d − mức)²: lệch dáng đường cao độ sau khi trừ trung bình của chính âm tiết.
F0-RMSE² = mức² + dáng², nên F0-RMSE tính lại phải khớp am_tiet.tsv (script kiểm, lệch là dừng).
Mỗi thanh (đọc từ dấu chữ, như do_de_cuong.py): trung bình theo âm tiết, trên cùng tập âm tiết đo được ở cả v1 và vocoder;
khoảng tin cậy 95 % bootstrap theo câu (2 000 lần, seed 0). Bỏ câu có từ nước ngoài (--bo-cau), như giai đoạn A.

Luật (viết trước, mục P5): ở mọi thanh, dáng của v1 không cao hơn của vocoder quá 0,3 nửa cung: không sửa, ghi vào RQ2 là
khác biệt ngữ điệu. Thanh nào vượt: ghi vào phần hạn chế, đề xuất embedding thanh, không làm đợt này.

Hình: đường cao độ trung bình theo thanh (mỗi âm tiết trừ trung bình của chính nó), trên các âm tiết của bảng mà cả ba nguồn
hữu thanh ở ít nhất 7/10 điểm.

Kết quả (--out, mặc định data/matcha/giai_doan_b/p5/): bang_p5.tsv, am_tiet_p5.tsv, duong_thanh.tsv, duong_thanh.png,
thong_tin.json.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import do_de_cuong as dd  # noqa: E402  (hàm đo của F0-RMSE: am_tiet, bo_dau, f0_praat, khoang_am_tiet, diem_f0, ...)

GOC = "_goc"
V1_MAC_DINH = "ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio"
VOC_MAC_DINH = "_vocoder_hifigan_ft"
NGUONG = 0.3          # nửa cung: luật P5
NGUNG_DB = 25.0       # = mặc định --ngung-db của do_de_cuong.py (mặt nạ lặng cho khoang_am_tiet)
TOI_THIEU = 3         # điểm hữu thanh chung tối thiểu mỗi âm tiết (= rmse_am_tiet của do_de_cuong.py)
DIEM_HINH = 7         # điểm hữu thanh tối thiểu (trên 10) của mỗi nguồn để âm tiết vào hình
N_BOOT = 2000
THANH = dd.THU_TU_THANH
MAU = {"that": "#2a78d6", "voc": "#eb6834", "v1": "#1baf7a"}     # 3 ô đầu của bảng màu phân loại (dataviz), sáng
NET = {"that": "-", "voc": "--", "v1": "-."}
DAU = {"that": "o", "voc": "s", "v1": "^"}


def tach(ps: np.ndarray, pg: np.ndarray, toi_thieu: int = TOI_THIEU) -> tuple[float, float, float, int]:
    """(mức, dáng, F0-RMSE, số điểm chung) của một âm tiết; NaN khi dưới toi_thieu điểm cả hai bản đều hữu thanh."""
    d = ps - pg
    d = d[~np.isnan(d)]
    if d.size < toi_thieu:
        return math.nan, math.nan, math.nan, int(d.size)
    muc = float(d.mean())
    return muc, float(np.sqrt(np.mean((d - muc) ** 2))), float(np.sqrt(np.mean(d ** 2))), int(d.size)


def ci_theo_cau(cau: list, x: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    """Khoảng tin cậy 95 % của trung bình theo âm tiết, lấy mẫu lại theo câu (mỗi câu là một cụm)."""
    _, inv = np.unique(np.asarray(cau), return_inverse=True)
    tong = np.bincount(inv, weights=x)
    dem = np.bincount(inv).astype(float)
    k = np.random.default_rng(seed).integers(0, tong.size, size=(n_boot, tong.size))
    m = tong[k].sum(1) / dem[k].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def doc_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def ve_hinh(duong: dict, n_th: dict, ten: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = (np.arange(dd.SO_DIEM) + 0.5) / dd.SO_DIEM
    tat_ca = np.concatenate([v for v in duong.values()])
    lo, hi = np.floor(np.nanmin(tat_ca) - 0.5), np.ceil(np.nanmax(tat_ca) + 0.5)
    fig, axs = plt.subplots(2, 3, figsize=(9.6, 5.6), sharex=True, sharey=True, facecolor="white")
    for ax, th in zip(axs.flat, THANH):
        ax.axhline(0, color="#d0cfca", lw=0.8, zorder=1)
        for ng in ("that", "voc", "v1"):
            ax.plot(x, duong[(th, ng)], NET[ng], color=MAU[ng], lw=1.6, marker=DAU[ng], ms=4, zorder=3, label=ten[ng])
        ax.set_title(f"{th} (n = {n_th[th]:,})".replace(",", " "), fontsize=10, color="#0b0b0b")
        ax.set_ylim(lo, hi)
        ax.grid(True, color="#ebeae5", lw=0.6, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#8a8984")
        ax.tick_params(colors="#52514e", labelsize=8)
    for ax in axs[:, 0]:
        ax.set_ylabel("nửa cung, so với trung bình âm tiết", fontsize=8.5, color="#52514e")
    for ax in axs[1, :]:
        ax.set_xlabel("thời gian chuẩn hóa trong âm tiết", fontsize=8.5, color="#52514e")
    h, lb = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main(a) -> None:
    try:
        import parselmouth
    except ImportError:
        sys.exit("[LỖI] thiếu parselmouth (F0 bằng Praat). Cài: python -m pip install praat-parselmouth==0.4.5")
    t_bd = time.time()
    listen, out = Path(a.listen), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    voc, v1 = a.vocoder, a.v1
    conds = [GOC, voc, v1]

    meta = {r["id"]: r for r in doc_tsv(Path(a.data) / "metadata.tsv") if (r.get("spk") or "").strip()}
    ids = sorted(p.stem for p in (listen / GOC).glob("*.wav") if p.stem in meta)
    for c in conds[1:]:
        thieu = [i for i in ids if not (listen / c / f"{i}.wav").is_file()]
        if thieu:
            sys.exit(f"[LỖI] {listen / c} thiếu {len(thieu)} wav, ví dụ {thieu[:3]}")
    bo = {r["id"] for r in doc_tsv(Path(a.bo_cau))} & set(ids) if a.bo_cau else set()
    spk = {i: int(meta[i]["spk"]) for i in ids}
    ten_giong = {i: meta[i].get("ten") or str(spk[i]) for i in ids}
    print(f"[P5] {len(ids)} câu, bỏ {len(bo)} câu có từ nước ngoài; nguồn: {conds}")

    # ---- spans MMS từ bộ nhớ đệm của do_de_cuong.py (khóa: <cond>/<tên>|kích thước|mtime; mtime đổi khi chép máy) ----
    cache_path = listen / "de_cuong" / "dac_trung.jsonl"
    cache = {}
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            ten, size, _ = r["k"].rsplit("|", 2)
            cache[(ten, int(size))] = r
    at = {i: dd.am_tiet(meta[i]["text_norm"]) for i in ids}
    giu = {i: [j for j, s in enumerate(at[i]) if dd.bo_dau(s)] for i in ids}       # như do_de_cuong.main bước 4
    dau_van = {i: hashlib.md5(" ".join(dd.bo_dau(at[i][j]) for j in giu[i]).encode("utf-8")).hexdigest()[:12] for i in ids}
    spans = {}
    for c in conds:
        for i in ids:
            p = listen / c / f"{i}.wav"
            r = cache.get((f"{c}/{p.name}", p.stat().st_size))
            if r is None or "can" not in r or r.get("can_van") != dau_van[i]:
                sys.exit(f"[LỖI] {cache_path} không có căn chỉnh MMS của {c}/{p.name} cho đúng văn bản: chạy lại "
                         f"do_de_cuong.py trên {listen} (cần GPU) hoặc chọn thư mục đã đo")
            spans[(c, i)] = r["can"]

    # ---- F0: sàn/trần theo giọng từ audio thật, lượt 1 60–700 Hz (như do_de_cuong.main bước 5) ----
    lan1 = defaultdict(list)
    for i in ids:
        x, sr = dd.doc_mono(listen / GOC / f"{i}.wav")
        _, st = dd.f0_praat(x, sr, 60.0, 700.0)
        lan1[spk[i]].append(st[~np.isnan(st)])
    san_tran = {}
    for s, vs in sorted(lan1.items()):
        hz = 100 * 2 ** (np.concatenate(vs) / 12)
        q25, q75 = np.percentile(hz, [25, 75])
        san_tran[s] = (max(40.0, 0.75 * q25), min(900.0, 1.5 * q75))
    print(f"[1/3] sàn/trần F0 theo giọng (Hz): {({s: tuple(round(v) for v in st) for s, st in san_tran.items()})} "
          f"({time.time() - t_bd:.0f}s)")

    tt = {}
    for n, (c, i) in enumerate(((c, i) for c in conds for i in ids), 1):
        x, sr = dd.doc_mono(listen / c / f"{i}.wav")
        t, st = dd.f0_praat(x, sr, *san_tran[spk[i]])
        sp = spans[(c, i)]
        kh = dd.khoang_am_tiet(sp, dd.mat_lang(dd.muc_db(x, sr), NGUNG_DB)) if sp and len(sp) == len(giu[i]) else None
        tt[(c, i)] = (t, st, kh)
        if n % 200 == 0:
            print(f"[2/3] F0 {n}/{len(conds) * len(ids)} ({time.time() - t_bd:.0f}s)")
    gop = defaultdict(list)
    for (c, i), (_, st, _) in tt.items():
        gop[(c, spk[i])].append(st[~np.isnan(st)])
    tb = {k: float(np.concatenate(v).mean()) for k, v in gop.items()}    # F0 trung bình của giọng trong từng nguồn

    # ---- từng âm tiết ----
    rows, diem = [], {}
    for i in ids:
        g = tt[(GOC, i)]
        if not g[2]:
            continue
        for j, (ag, bg) in enumerate(g[2]):
            diem[(GOC, i, j)] = dd.diem_f0(g[0], g[1], ag, bg)
        for c, ng in ((voc, "voc"), (v1, "v1")):
            d = tt[(c, i)]
            if not d[2]:
                continue
            for j, (a0, b0) in enumerate(d[2]):
                diem[(c, i, j)] = p = dd.diem_f0(d[0], d[1], a0, b0)
                muc, dang, rmse, n = tach(p - tb[(c, spk[i])], diem[(GOC, i, j)] - tb[(GOC, spk[i])])
                rows.append({"cond": c, "ng": ng, "id": i, "j": j, "i": giu[i][j], "am_tiet": at[i][giu[i][j]],
                             "thanh": dd.thanh_cua(at[i][giu[i][j]]), "muc": muc, "dang": dang, "rmse": rmse, "n": n})

    # ---- kiểm khớp F0-RMSE với do_de_cuong.py (cùng hàm, cùng dữ liệu: phải trùng tới làm tròn 3 chữ số) ----
    kiem = {"so": 0, "lech": 0, "lech_max": 0.0}
    am_tiet_dd = Path(a.am_tiet) if a.am_tiet else listen / "_bao_cao" / "am_tiet.tsv"
    if am_tiet_dd.is_file():
        ref = {(r["cond"], r["id"], int(r["i"])): float(r["f0_rmse"]) if r["f0_rmse"] else math.nan   # NaN ghi ô rỗng
               for r in doc_tsv(am_tiet_dd) if r["cond"] in (voc, v1)}
        for r in rows:
            v = ref.get((r["cond"], r["id"], r["i"]))
            if v is None:
                continue
            kiem["so"] += 1
            if math.isnan(v) != math.isnan(r["rmse"]) or (not math.isnan(v) and abs(v - r["rmse"]) > 6e-4):
                kiem["lech"] += 1
            elif not math.isnan(v):
                kiem["lech_max"] = max(kiem["lech_max"], abs(v - r["rmse"]))
        if kiem["lech"] or kiem["so"] < len(rows):
            sys.exit(f"[LỖI] F0-RMSE tính lại không khớp {am_tiet_dd}: {kiem}, {len(rows)} âm tiết")
        print(f"[KIỂM] F0-RMSE tính lại khớp do_de_cuong.py ở {kiem['so']}/{len(rows)} âm tiết "
              f"(lệch lớn nhất {kiem['lech_max']:.4f})")
    else:
        print(f"[CHÚ Ý] không thấy {am_tiet_dd}: bỏ bước kiểm khớp")

    # ---- gộp: cùng tập âm tiết đo được ở cả vocoder và v1, bỏ câu có từ nước ngoài ----
    theo = defaultdict(dict)
    for r in rows:
        theo[(r["id"], r["j"])][r["ng"]] = r
    cap = [(k, v) for k, v in theo.items() if k[0] not in bo and len(v) == 2
           and not math.isnan(v["voc"]["dang"]) and not math.isnan(v["v1"]["dang"])]

    def tom(ds: list, nhan: str) -> dict:
        cau = [k[0] for k, _ in ds]
        x = {f"{q}_{ng}": np.array([v[ng][q] for _, v in ds]) for q in ("dang", "muc", "rmse") for ng in ("voc", "v1")}
        hieu = x["dang_v1"] - x["dang_voc"]
        lo, hi = ci_theo_cau(cau, hieu)
        return {"nhom": nhan, "n": len(ds), "n_cau": len(set(cau)),
                "dang_voc": float(x["dang_voc"].mean()), "dang_v1": float(x["dang_v1"].mean()),
                "hieu": float(hieu.mean()), "ci_lo": lo, "ci_hi": hi, "dat": bool(hieu.mean() <= NGUONG),
                "muc_voc": float(np.abs(x["muc_voc"]).mean()), "muc_v1": float(np.abs(x["muc_v1"]).mean()),
                "rmse_voc": float(x["rmse_voc"].mean()), "rmse_v1": float(x["rmse_v1"].mean())}

    bang = [tom([(k, v) for k, v in cap if v["v1"]["thanh"] == th], th) for th in THANH]
    bang.append(tom(cap, "(tất cả)"))
    giong = [tom([(k, v) for k, v in cap if ten_giong[k[0]] == g], g) for g in sorted(set(ten_giong.values()))]
    dat = all(b["dat"] for b in bang[:-1])

    # ---- hình: đường cao độ trung bình theo thanh ----
    duong, n_th = {}, {}
    for th in THANH:
        cv = {"that": [], "voc": [], "v1": []}
        for k, v in cap:
            if v["v1"]["thanh"] != th:
                continue
            ps = {"that": diem[(GOC,) + k], "voc": diem[(voc,) + k], "v1": diem[(v1,) + k]}
            if all(np.sum(~np.isnan(p)) >= DIEM_HINH for p in ps.values()):
                for ng, p in ps.items():
                    cv[ng].append(p - np.nanmean(p))
        n_th[th] = len(cv["that"])
        for ng, ds in cv.items():
            duong[(th, ng)] = np.nanmean(np.array(ds), axis=0) if ds else np.full(dd.SO_DIEM, np.nan)
    ten_ng = {"that": "audio thật", "voc": "mel thật → HiFi-GAN ft", "v1": "v1 (cấu hình web)"}
    ve_hinh(duong, n_th, ten_ng, out / "duong_thanh.png")

    # ---- ghi ----
    cot = ["nhom", "n", "n_cau", "dang_voc", "dang_v1", "hieu", "ci_lo", "ci_hi", "dat", "muc_voc", "muc_v1", "rmse_voc",
           "rmse_v1"]
    with open(out / "bang_p5.tsv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["bang"] + cot)
        for ten, ds in (("thanh", bang), ("giong", giong)):
            for b in ds:
                w.writerow([ten] + [f"{b[c]:.4f}" if isinstance(b[c], float) else b[c] for c in cot])
    with open(out / "am_tiet_p5.tsv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["id", "ten", "i", "am_tiet", "thanh", "bo", "vao_bang"]
                   + [f"{q}_{ng}" for ng in ("voc", "v1") for q in ("muc", "dang", "f0_rmse", "so_diem")])
        vao = {k for k, _ in cap}
        for k in sorted(theo):
            v = theo[k]
            r0 = next(iter(v.values()))
            o = [k[0], ten_giong[k[0]], r0["i"], r0["am_tiet"], r0["thanh"], int(k[0] in bo), int(k in vao)]
            for ng in ("voc", "v1"):
                r = v.get(ng)
                o += [f"{r[q]:.4f}" for q in ("muc", "dang", "rmse")] + [r["n"]] if r else ["nan"] * 3 + [0]
            w.writerow(o)
    with open(out / "duong_thanh.tsv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["thanh", "nguon", "n"] + [f"d{k}" for k in range(dd.SO_DIEM)])
        for th in THANH:
            for ng in ("that", "voc", "v1"):
                w.writerow([th, ten_ng[ng], n_th[th]] + [f"{v:.3f}" for v in duong[(th, ng)]])

    def md5(p: Path) -> str:
        return hashlib.md5(p.read_bytes()).hexdigest()

    info = {"tao_boi": "matcha_prep/do_p5.py", "listen": str(listen), "v1": v1, "vocoder": voc, "n_cau": len(ids),
            "bo_cau": sorted(bo), "parselmouth": parselmouth.__version__,
            "san_tran_hz": {str(s): [round(v, 1) for v in st] for s, st in san_tran.items()},
            "kiem_khop_do_de_cuong": kiem, "nguong": NGUONG, "dat": dat, "theo_thanh": bang, "theo_giong": giong,
            "n_hinh": n_th, "md5": {p.name: md5(p) for p in (cache_path, out / "bang_p5.tsv", out / "am_tiet_p5.tsv")},
            "giay": round(time.time() - t_bd, 1)}
    (out / "thong_tin.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- in ----
    print(f"[3/3] dáng = lệch dáng trong âm tiết, mức = |lệch trung bình âm tiết|, nửa cung; {bang[-1]['n']} âm tiết, "
          f"{bang[-1]['n_cau']} câu")
    print(f"{'thanh':>9} {'n':>6}  {'dáng voc':>8} {'dáng v1':>8} {'v1 − voc [KTC 95 %]':>22}  {'luật':>4}  "
          f"{'mức voc':>7} {'mức v1':>7}  {'RMSE voc':>8} {'RMSE v1':>8}")
    for b in bang:
        luat = "" if b["nhom"] == "(tất cả)" else ("đạt" if b["dat"] else "VƯỢT")
        print(f"{b['nhom']:>9} {b['n']:>6}  {b['dang_voc']:>8.2f} {b['dang_v1']:>8.2f} "
              f"{b['hieu']:>+7.2f} [{b['ci_lo']:+.2f}; {b['ci_hi']:+.2f}]  {luat:>4}  {b['muc_voc']:>7.2f} "
              f"{b['muc_v1']:>7.2f}  {b['rmse_voc']:>8.2f} {b['rmse_v1']:>8.2f}")
    print("theo giọng (mọi thanh): " + "; ".join(f"{b['nhom']} {b['dang_voc']:.2f} → {b['dang_v1']:.2f} ({b['hieu']:+.2f})"
                                                 for b in giong))
    print(f"luật P5 (mọi thanh: dáng v1 − dáng vocoder ≤ {NGUONG}): {'ĐẠT' if dat else 'KHÔNG ĐẠT'}")
    print(f"-> {out} (hình: duong_thanh.png); xong sau {time.time() - t_bd:.0f} s")


def tu_kiem() -> None:
    rng = np.random.default_rng(1)
    pg = rng.normal(0, 2, 10)
    m, d, r, n = tach(pg + 2.0, pg)
    assert abs(m - 2) < 1e-12 and d < 1e-12 and abs(r - 2) < 1e-12 and n == 10, "lệch đều phải là mức, không phải dáng"
    s = np.linspace(-1, 1, 10)
    m, d, r, n = tach(pg + s, pg)
    assert abs(m) < 1e-12 and abs(d - np.sqrt(np.mean(s ** 2))) < 1e-12, "dáng có trung bình 0 không được tính vào mức"
    for _ in range(100):
        ps = pg + rng.normal(rng.normal(), 1, 10)
        ps[rng.random(10) < 0.3] = np.nan
        m, d, r, n = tach(ps, pg)
        if not math.isnan(r):
            assert abs(r ** 2 - (m ** 2 + d ** 2)) < 1e-9, "F0-RMSE² phải bằng mức² + dáng²"
            assert abs(r - dd.rmse_am_tiet(ps, pg)) < 1e-12, "F0-RMSE phải trùng do_de_cuong.rmse_am_tiet"
    ps = pg.copy()
    ps[2:] = np.nan
    assert all(math.isnan(v) for v in tach(ps, pg)[:3]), "dưới 3 điểm chung phải là NaN"
    lo, hi = ci_theo_cau(["a", "a", "b", "c"], np.full(4, 0.7))
    assert abs(lo - 0.7) < 1e-12 and abs(hi - 0.7) < 1e-12
    lo, hi = ci_theo_cau([str(k // 5) for k in range(500)], rng.normal(0.5, 1, 500))
    assert lo < 0.5 < hi
    print("[OK] tách mức/dáng, khớp rmse_am_tiet, ngưỡng điểm, khoảng tin cậy theo câu")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listen", default=str(ROOT / "do_de_cuong/giai_doan_a/colab/val200"))
    ap.add_argument("--data", default="E:/Research/Matcha-TTS/data/da_giong_v2b", help="Thư mục có metadata.tsv")
    ap.add_argument("--v1", default=V1_MAC_DINH, help="Thư mục cấu hình v1 trong --listen")
    ap.add_argument("--vocoder", default=VOC_MAC_DINH, help="Thư mục copy-synth trong --listen (cùng vocoder với --v1)")
    ap.add_argument("--bo-cau", default=str(ROOT / "data/matcha/giai_doan_a/cau_tieng_anh.tsv"),
                    help="tsv có cột id: câu bỏ khỏi bảng (rỗng = không bỏ)")
    ap.add_argument("--am-tiet", default=None, help="am_tiet.tsv của do_de_cuong.py để kiểm khớp (mặc định "
                                                    "<listen>/_bao_cao/am_tiet.tsv)")
    ap.add_argument("--out", default=str(ROOT / "data/matcha/giai_doan_b/p5"))
    ap.add_argument("--tu-kiem", action="store_true")
    args = ap.parse_args()
    tu_kiem() if args.tu_kiem else main(args)
