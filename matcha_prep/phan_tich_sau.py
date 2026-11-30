#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phân tích sâu kết quả do_de_cuong.py trên CPU, từ dữ liệu đã đo (không sinh lại, không nạp mô hình nào):
  1. Giống giọng: SECS sinh–thật cùng câu đặt cạnh trần tự nhiên (thật–thật KHÁC câu, cùng giọng) và sàn (giọng khác);
     SECS theo bộ thu (matcha_prep/bo_thu.tsv): kiểm tra audio mẫu lấy ở bộ thu khác với câu đo.
  2. Lỗi ASR theo âm tiết: căn ref–hyp; lỗi MỚI = âm tiết mà audio thật cùng câu nhận đúng nhưng audio sinh nhận sai
     (loại phần do văn bản tham chiếu sai hoặc ASR yếu sẵn), tách sai thanh / sai âm / mất âm tiết; sai thanh theo thanh.
  3. Chỗ ngừng: ranh giới giữa hai âm tiết (căn chỉnh MMS) có lặng >= --ngung-min, theo có / không dấu câu trong văn bản;
     ngừng của audio thật bị mất và ngừng thêm, so cùng câu.

  /c/Users/taith/anaconda3/envs/matcha_demo/python.exe matcha_prep/phan_tich_sau.py --listen do_de_cuong/val_ct

Đầu vào: thư mục --listen của do_de_cuong.py (wav theo cấu hình + de_cuong/dac_trung.jsonl, de_cuong/chi_tiet.tsv),
metadata.tsv của tập dữ liệu (--data), bo_thu.tsv. Kết quả: <listen>/de_cuong/phan_tich_sau.md và loi_am_tiet.tsv.
"""
import argparse
import csv
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from do_de_cuong import (THANH, THU_TU_THANH, am_tiet, bo_dau, doc_mono, f_ci, mat_lang, muc_db,  # noqa: E402
                         nhan_cau_hinh, tb_ci, thanh_cua, thu_tu)

DAU_CAU = re.compile(r"[,.;:!?…–—-]")
DAU_KET = re.compile(r"[.;:!?…]")


# ------------------------------------------------------------------ văn bản

def bo_thanh(s: str) -> str:
    """Âm tiết bỏ dấu thanh, giữ dấu mũ/trăng/móc: 'mới' -> 'mơi'."""
    return unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", s) if c not in THANH))


def can_chuoi(ref: list[str], hyp: list[str]) -> list[tuple]:
    """Levenshtein theo âm tiết, truy vết: [(loại, i_ref, j_hyp)], loại = ok / sub / del / ins."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1, j] + 1, d[i, j - 1] + 1)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1
    return ops[::-1]


def trang_thai(ref: list[str], hyp: list[str]) -> tuple[list[str], list, int]:
    """Mỗi âm tiết ref: ok / thanh (chỉ sai thanh) / am (sai âm) / mat (mất); kèm âm tiết hyp tương ứng; số âm tiết chèn."""
    st, nghe, chen = ["ok"] * len(ref), [None] * len(ref), 0
    for loai, i, j in can_chuoi(ref, hyp):
        if loai == "ins":
            chen += 1
        elif loai == "del":
            st[i] = "mat"
        else:
            nghe[i] = hyp[j]
            if loai == "sub":
                st[i] = "thanh" if bo_thanh(ref[i]) == bo_thanh(hyp[j]) else "am"
    return st, nghe, chen


# ------------------------------------------------------------------ ngừng

def ngung_ranh_gioi(spans: list, lang: np.ndarray, hop: float, toi_thieu: float, le: float = 0.05) -> list[float]:
    """Độ dài lặng liên tục dài nhất (giây) giữa âm tiết k và k+1 (từ cuối CTC k - le đến đầu CTC k+1 + le); 0 nếu
    ngắn hơn toi_thieu."""
    out = []
    for (a0, e0), (a1, _) in zip(spans[:-1], spans[1:]):
        j0, j1 = max(0, int((e0 - le) / hop)), min(len(lang), int(math.ceil((a1 + le) / hop)))
        best = run = 0
        for j in range(j0, j1):
            run = run + 1 if lang[j] else 0
            best = max(best, run)
        g = best * hop
        out.append(g if g >= toi_thieu else 0.0)
    return out


def dau_sau_am_tiet(text: str) -> list[str]:
    """Dấu câu đứng ngay sau từng âm tiết của am_tiet(text): '' / ',' / '.' (mọi dấu kết câu gộp thành '.')."""
    t = unicodedata.normalize("NFC", text.lower())
    ms = list(re.finditer(r"[^\W_]+", t))
    out = []
    for k, m in enumerate(ms):
        giua = t[m.end(): ms[k + 1].start() if k + 1 < len(ms) else len(t)]
        out.append("." if DAU_KET.search(giua) else "," if DAU_CAU.search(giua) else "")
    return out


# ------------------------------------------------------------------ bảng

def pct(a, b, nd=1) -> str:
    return "—" if not b else f"{100 * a / b:.{nd}f}"


def bang(dau: list[str], dong: list[list]) -> list[str]:
    return ["| " + " | ".join(dau) + " |", "|" + "---|" * len(dau)] + ["| " + " | ".join(map(str, r)) + " |" for r in dong]


def main(args):
    listen = Path(args.listen)
    dc = listen / "de_cuong"
    with (dc / "chi_tiet.tsv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    cache = {}
    with (dc / "dac_trung.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                c, f = r["k"].split("|")[0].split("/")
                cache[(c, Path(f).stem)] = r
    with (Path(args.data) / "metadata.tsv").open(encoding="utf-8", newline="") as fh:
        meta = {r["id"]: r for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)}
    bo_thu = []
    with open(args.bo_thu, encoding="utf-8") as fh:
        dong = [ln for ln in fh if ln.strip() and not ln.startswith("#")]
    for r in csv.DictReader(dong, delimiter="\t"):
        bo_thu.append((r["ten"], r["bo_thu"], re.compile(r["mau_file"])))

    def bo_thu_cua(i: str) -> str:
        m = meta[i]
        for ten, bt, mau in bo_thu:
            if ten == m["ten"] and mau.search(unicodedata.normalize("NFC", m["episode"])):
                return bt
        return "—"

    conds = sorted({r["cond"] for r in rows}, key=thu_tu)
    sinh = [c for c in conds if c != "_goc"]
    R = {(r["cond"], r["id"]): r for r in rows}
    ids = sorted({r["id"] for r in rows if r["cond"] == "_goc"})
    ten_of = {i: R[("_goc", i)]["ten"] for i in ids}
    pc_of = {i: R[("_goc", i)]["pc"] for i in ids}
    giongs = sorted(set(ten_of.values()), key=lambda t: min(int(R[("_goc", i)]["spk"]) for i in ids if ten_of[i] == t))
    bt_of = {i: bo_thu_cua(i) for i in ids}
    L = []
    L.append(f"# Phân tích sâu — `{listen.as_posix()}`\n")
    L.append(f"- {len(ids)} câu, {len(giongs)} giọng, {len(sinh)} nguồn so với audio thật. Không sinh lại: dùng embedding ECAPA, "
             f"văn bản ASR và căn chỉnh MMS đã lưu trong `de_cuong/dac_trung.jsonl`.\n")

    # ============================================================ 1. giống giọng
    E = {k: np.asarray(v["emb"], dtype=float) for k, v in cache.items() if "emb" in v}
    for k in E:
        E[k] = E[k] / np.linalg.norm(E[k])
    theo_giong = defaultdict(list)
    for i in ids:
        theo_giong[ten_of[i]].append(i)

    def secs_khac_cau(c: str, i: str) -> float:
        """TB cos(nguồn c câu i, audio thật các câu KHÁC của cùng giọng)."""
        js = [j for j in theo_giong[ten_of[i]] if j != i]
        return float(np.mean([E[(c, i)] @ E[("_goc", j)] for j in js]))

    def secs_giong_khac(c: str, i: str) -> float:
        js = [j for j in ids if ten_of[j] != ten_of[i]]
        return float(np.mean([E[(c, i)] @ E[("_goc", j)] for j in js]))

    L.append("## 1. Giống giọng\n")
    L.append("SECS (ECAPA, cosine). **Cùng câu** = chỉ số trong bao_cao.md. **Khác câu** = so với audio thật của các câu KHÁC "
             "cùng giọng: so được trực tiếp với hàng audio thật (hai bản ghi khác câu của chính người đó) — đây là trần tự nhiên. "
             "**Giọng khác** = sàn (TB với audio thật của 4 giọng còn lại). **Vị trí** = (khác câu − giọng khác) của nguồn chia "
             "cho cùng hiệu đó của audio thật: 100 % = giống người thật như chính người đó ở câu khác.\n")
    tran = {}
    dong = []
    for c in conds:
        kc = [secs_khac_cau(c, i) for i in ids]
        gk = [secs_giong_khac(c, i) for i in ids]
        cc = [] if c == "_goc" else [E[(c, i)] @ E[("_goc", i)] for i in ids]
        hieu = np.mean(kc) - np.mean(gk)
        if c == "_goc":
            tran["hieu"] = hieu
        dong.append([nhan_cau_hinh(c), f_ci(cc, 3) if cc else "1 (mốc)", f_ci(kc, 3), f_ci(gk, 3),
                     f"{100 * hieu / tran['hieu']:.0f} %"])
    L += bang(["Nguồn", "SECS cùng câu", "SECS khác câu (cùng giọng)", "SECS giọng khác (sàn)", "Vị trí"], dong)
    L.append("")

    L.append("### Theo giọng: SECS khác câu (cùng giọng), sàn trong ngoặc\n")
    dong = []
    for c in conds:
        o = [nhan_cau_hinh(c)]
        for g in giongs:
            iz = theo_giong[g]
            o.append(f"{np.mean([secs_khac_cau(c, i) for i in iz]):.3f} ({np.mean([secs_giong_khac(c, i) for i in iz]):.3f})")
        dong.append(o)
    L += bang(["Nguồn"] + giongs, dong)
    L.append("")

    # theo bộ thu
    nhieu_bt = [g for g in giongs if len({bt_of[i] for i in theo_giong[g]}) > 1]
    if nhieu_bt:
        L.append("### Theo bộ thu (giọng có hơn một bộ thu trong val)\n")
        L.append("Cột *cùng câu* = SECS sinh–thật cùng câu, tách theo bộ thu của câu đo. Cột *gần tâm* = cos TB của audio nguồn "
                 "(mọi câu val của giọng) với tâm audio thật từng bộ thu (hàng audio thật: bỏ chính câu đó khỏi tâm) — cho "
                 "biết giọng sinh ra nghiêng về bộ thu nào.\n")
        am_mau = {}
        for c in sinh:
            p = listen / c / "audio_mau.tsv"
            if p.is_file():
                with p.open(encoding="utf-8", newline="") as fh:
                    for r in csv.DictReader(fh, delimiter="\t"):
                        am_mau[int(r["spk"])] = Path(r["audio_mau"]).stem
        for g in nhieu_bt:
            iz = theo_giong[g]
            bts = sorted({bt_of[i] for i in iz})
            n_bt = Counter(bt_of[i] for i in iz)
            spk = int(R[("_goc", iz[0])]["spk"])
            am = am_mau.get(spk)
            ghi = f" Audio mẫu `{am}` thuộc bộ thu **{bo_thu_cua(am) if am in meta else '?'}**." if am else ""
            L.append(f"**{g}**: val " + ", ".join(f"{b} {n_bt[b]} câu" for b in bts) + "." + ghi + "\n")
            tam = {b: sum(E[("_goc", i)] for i in iz if bt_of[i] == b) for b in bts}
            dong = []
            for c in conds:
                o = [nhan_cau_hinh(c)]
                for b in bts:
                    o.append("—" if c == "_goc" else
                             f_ci([E[(c, i)] @ E[("_goc", i)] for i in iz if bt_of[i] == b], 3))
                for b in bts:
                    v = []
                    for i in iz:
                        t = tam[b] - (E[("_goc", i)] if c == "_goc" and bt_of[i] == b else 0)
                        v.append(E[(c, i)] @ (t / np.linalg.norm(t)))
                    o.append(f"{np.mean(v):.3f}")
                dong.append(o)
            L += bang(["Nguồn"] + [f"cùng câu: {b}" for b in bts] + [f"gần tâm {b}" for b in bts], dong)
            L.append("")

    # ============================================================ 2. lỗi ASR
    L.append("## 2. Lỗi nhận dạng theo âm tiết\n")
    L.append("Căn văn bản tham chiếu với kết quả PhoWhisper theo âm tiết. **Lỗi mới** = âm tiết audio thật CÙNG câu nhận đúng mà "
             "nguồn này nhận sai: bỏ phần do văn bản tham chiếu sai sẵn hoặc ASR yếu với câu đó. Sai thanh = chỉ khác dấu thanh "
             "(vd. *mới* → *mơi*, *gặt* → *gạt*); sai âm = khác phụ âm / vần; mất = âm tiết không được nhận ra. Tỉ lệ tính trên số "
             "âm tiết tham chiếu.\n")
    TT = {}
    for c in conds:
        for i in ids:
            r = R[(c, i)]
            TT[(c, i)] = trang_thai(am_tiet(r["ref"]), am_tiet(r["hyp"]))
    loi_ghi = []
    dong, nham = [], {}
    for c in conds:
        n = cu = moi_th = moi_am = moi_mat = chen = chung = 0
        nham[c] = Counter()
        for i in ids:
            ref = am_tiet(R[(c, i)]["ref"])
            st, nghe, ch = TT[(c, i)]
            st0 = TT[("_goc", i)][0]
            n += len(ref)
            chen += ch
            cu += sum(s != "ok" for s in st)
            for k, s in enumerate(st):
                if s == "ok":
                    continue
                if st0[k] != "ok":
                    chung += 1
                    continue
                if c != "_goc":
                    loi_ghi.append([c, i, ten_of[i], k, ref[k], nghe[k] or "", s, thanh_cua(ref[k]),
                                    thanh_cua(nghe[k]) if nghe[k] else ""])
                if s == "thanh":
                    moi_th += 1
                    nham[c][(thanh_cua(ref[k]), thanh_cua(nghe[k]))] += 1
                elif s == "am":
                    moi_am += 1
                else:
                    moi_mat += 1
        moi = moi_th + moi_am + moi_mat
        dong.append([nhan_cau_hinh(c), n, pct(cu + chen, n, 2), "—" if c == "_goc" else pct(moi, n, 2),
                     "—" if c == "_goc" else pct(moi_th, n, 2), "—" if c == "_goc" else pct(moi_am, n, 2),
                     "—" if c == "_goc" else pct(moi_mat, n, 2), pct(chen, n, 2),
                     "—" if c == "_goc" else (pct(moi_th, moi, 0) + " %")])
    L += bang(["Nguồn", "âm tiết", "lỗi âm tiết % (≈ WER)", "lỗi mới %", "  sai thanh %", "  sai âm %", "  mất %",
               "chèn %", "phần sai thanh trong lỗi mới"], dong)
    L.append("")

    # sai thanh theo thanh
    L.append("### Lỗi mới chỉ sai thanh, theo thanh tham chiếu (% số âm tiết mang thanh đó)\n")
    dem_thanh = Counter()
    for i in ids:
        for s in am_tiet(R[("_goc", i)]["ref"]):
            dem_thanh[thanh_cua(s)] += 1
    dong = []
    for c in sinh:
        o = [nhan_cau_hinh(c)]
        for t in THU_TU_THANH:
            o.append(pct(sum(v for (a, _), v in nham[c].items() if a == t), dem_thanh[t], 2))
        o.append(", ".join(f"{a}→{b} {v}" for (a, b), v in nham[c].most_common(4)))
        dong.append(o)
    L += bang(["Nguồn"] + [f"{t} (n {dem_thanh[t]})" for t in THU_TU_THANH] + ["cặp nhầm nhiều nhất"], dong)
    L.append("")

    # theo giọng: lỗi mới
    L.append("### Lỗi mới theo giọng (% âm tiết; sai thanh / sai âm / mất)\n")
    dong = []
    for c in sinh:
        o = [nhan_cau_hinh(c)]
        for g in giongs:
            n = th = am_ = mat = 0
            for i in theo_giong[g]:
                st, _, _ = TT[(c, i)]
                st0 = TT[("_goc", i)][0]
                n += len(st)
                for k, s in enumerate(st):
                    if s != "ok" and st0[k] == "ok":
                        th += s == "thanh"
                        am_ += s == "am"
                        mat += s == "mat"
            o.append(f"{pct(th + am_ + mat, n, 1)} ({pct(th, n, 1)} / {pct(am_, n, 1)} / {pct(mat, n, 1)})")
        dong.append(o)
    L += bang(["Nguồn"] + giongs, dong)
    L.append("")
    with (dc / "loi_am_tiet.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["cond", "id", "ten", "vi_tri", "ref", "hyp", "loai", "thanh_ref", "thanh_hyp"])
        w.writerows(loi_ghi)

    # ============================================================ 3. ngừng
    L.append("## 3. Chỗ ngừng theo vị trí\n")
    L.append(f"Ngừng = lặng liên tục ≥ {args.ngung_min:g} s (dưới mức p99 − {args.ngung_db:g} dB, như do_de_cuong.py) nằm giữa "
             "hai âm tiết liền nhau theo căn chỉnh MMS (chỉ ngừng GIỮA câu, không tính đầu và cuối). Ranh giới được gắn theo dấu câu "
             "trong văn bản: **,** = phẩy / gạch, **.** = dấu kết câu (. ; : ! ? …), **không dấu**. *Mất* = audio thật ngừng ở "
             "ranh giới đó mà nguồn không ngừng; *thêm* = ngược lại.\n")
    NG = {}
    hop = 0.01
    for c in conds:
        for i in ids:
            sp = (cache.get((c, i)) or {}).get("can")
            at = am_tiet(R[(c, i)]["ref"])
            giu = [j for j, s in enumerate(at) if bo_dau(s)]
            if not sp or len(sp) != len(giu):
                continue
            x, sr = doc_mono(listen / c / f"{i}.wav")
            lang = mat_lang(muc_db(x, sr), args.ngung_db)
            NG[(c, i)] = (giu, ngung_ranh_gioi(sp, lang, hop, args.ngung_min))
    kt = [i for i in ids if ("_goc", i) in NG]
    so_goc = [sum(g > 0 for g in NG[("_goc", i)][1]) for i in kt]
    ref_so = [float(R[("_goc", i)]["ngung_so"]) for i in kt]
    L.append(f"Kiểm tra cách đếm: audio thật có {np.mean(so_goc):.2f} ngừng giữa câu / câu theo cách này, "
             f"{np.mean(ref_so):.2f} theo do_de_cuong.py (đếm cả đầu/cuối câu nếu có).\n")
    for pc in ["(tất cả)"] + sorted(set(pc_of.values())):
        L.append(f"### {pc}\n")
        dong = []
        for c in conds:
            n = Counter()
            ng = Counter()
            mat = Counter()
            them = Counter()
            dai = defaultdict(list)
            so_cau = 0
            for i in kt:
                if pc != "(tất cả)" and pc_of[i] != pc:
                    continue
                if (c, i) not in NG:
                    continue
                so_cau += 1
                giu, g = NG[(c, i)]
                g0 = NG[("_goc", i)][1]
                dau = dau_sau_am_tiet(R[(c, i)]["ref"])
                for k in range(len(g)):
                    loai = next((dau[j] for j in range(giu[k], giu[k + 1]) if dau[j]), "")
                    loai = {"": "không dấu"}.get(loai, loai)
                    n[loai] += 1
                    if g[k] > 0:
                        ng[loai] += 1
                        dai[loai].append(g[k])
                        if g0[k] == 0:
                            them[loai] += 1
                    elif g0[k] > 0:
                        mat[loai] += 1
            if not so_cau:
                continue
            o = [nhan_cau_hinh(c)]
            for lo in [",", ".", "không dấu"]:
                o.append(f"{pct(ng[lo], n[lo], 0)} % ({np.mean(dai[lo]) if dai[lo] else 0:.2f} s)")
            if c == "_goc":
                o += ["—", "—", "—", "—"]
            else:
                tong0 = {lo: 0 for lo in [",", ".", "không dấu"]}
                for i in kt:
                    if (pc == "(tất cả)" or pc_of[i] == pc) and (c, i) in NG:
                        giu, _ = NG[("_goc", i)]
                        dau = dau_sau_am_tiet(R[("_goc", i)]["ref"])
                        for k, gg in enumerate(NG[("_goc", i)][1]):
                            if gg > 0:
                                lo = next((dau[j] for j in range(giu[k], giu[k + 1]) if dau[j]), "") or "không dấu"
                                tong0[lo] += 1
                o += [f"{pct(mat[','], tong0[','], 0)} %", f"{pct(mat['.'], tong0['.'], 0)} %",
                      f"{pct(mat['không dấu'], tong0['không dấu'], 0)} %", f"{sum(them.values()) / so_cau:.2f}"]
            dong.append(o)
        tong_n = Counter()
        for i in kt:
            if pc == "(tất cả)" or pc_of[i] == pc:
                giu, _ = NG[("_goc", i)]
                dau = dau_sau_am_tiet(R[("_goc", i)]["ref"])
                for k in range(len(giu) - 1):
                    lo = next((dau[j] for j in range(giu[k], giu[k + 1]) if dau[j]), "") or "không dấu"
                    tong_n[lo] += 1
        L.append(f"Số ranh giới: phẩy {tong_n[',']}, kết câu {tong_n['.']}, không dấu {tong_n['không dấu']}.\n")
        L += bang(["Nguồn", "có ngừng ở **,** (độ dài TB)", "ở **.**", "ở không dấu", "mất ở **,**", "mất ở **.**",
                   "mất ở không dấu", "ngừng thêm / câu"], dong)
        L.append("")

    out = dc / "phan_tich_sau.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\n[XONG] {out} và {dc / 'loi_am_tiet.tsv'} ({len(loi_ghi)} lỗi mới)")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listen", required=True)
    ap.add_argument("--data", default="E:/Research/Matcha-TTS/data/da_giong_v2b")
    ap.add_argument("--bo-thu", default=str(HERE / "bo_thu.tsv"))
    ap.add_argument("--ngung-db", type=float, default=25.0)
    ap.add_argument("--ngung-min", type=float, default=0.2)
    main(ap.parse_args())
