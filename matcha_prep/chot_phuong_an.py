#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chốt phương án suy luận cho web (chất lượng nghe) của MỘT checkpoint, từ các cấu hình do matcha_prep/do_chot_phuong_an.sh
sinh trên val dự án và đo bằng do_de_cuong.py. Không nạp mô hình (CPU): dùng chi_tiet.tsv, bộ nhớ đệm dac_trung.jsonl và wav.

  ung-vien     chọn 2 bộ audio mẫu ứng viên mỗi giọng từ train (metadata: similarity, cer_2asr) -> speakers_uv1/2.tsv
  giai-doan-1  so TỪNG nút với mốc (ID + audio mẫu, cùng checkpoint) theo LUẬT dưới đây
               -> <bao-cao-dir>/giai_doan_1.md, ket_hop.env (giá trị chọn), speakers_chot.tsv (audio mẫu chọn theo giọng)
  giai-doan-2  so cấu hình kết hợp (chỉ ID và ID + audio mẫu) với mốc và với cấu hình demo hiện tại, chọn chế độ từng giọng
               -> chot_phuong_an.md, cau_hinh_web.json, speakers_web.tsv, nghe/index.html (nghe mù A/B: chốt vs hiện tại)

Chỉ số từng câu (so với audio thật CÙNG câu; sai khác giữa hai cấu hình = hiệu GHÉP CẶP theo câu, khoảng tin cậy 95 %):
  lỗi mới %    âm tiết audio thật nhận đúng mà audio sinh nhận sai (PhoWhisper; như phan_tich_sau.py) — độ rõ lời
  SECS         ECAPA cùng câu; SECS khác câu = TB với audio thật các câu khác cùng giọng (trần tự nhiên)
  phong cách   bộ phân loại của do_de_cuong.py đoán đúng phong cách của câu (1/0)
  phẩy         tỉ lệ chỗ ngừng của audio thật ở dấu phẩy mà audio sinh cũng ngừng; ngừng thêm = ngừng ở chỗ thật không ngừng
  F0 biên độ   |ln(biên độ F0 p10–p90 sinh / thật)|: 0 = cao độ dao động đúng như người đọc (nhỏ hơn = bớt đều đều)
  UTMOS, F0-RMSE, tỉ lệ độ dài, RTF (cùng GPU)

LUẬT (định trước, đổi trong NGUONG). Rào chung, so với mốc: SECS giảm không quá 0,010; phân loại phong cách giảm không quá
3 điểm; tỉ lệ độ dài TB trong [0,95; 1,05]; lỗi mới KHÔNG KÉM (cận trên khoảng tin cậy của hiệu <= +1,0 điểm); RTF <= 0,10.
  DUR_T        chọn mức qua rào và (giảm lỗi mới có ý nghĩa, hoặc tăng ngừng ở dấu phẩy có ý nghĩa); nhiều mức: lỗi mới thấp nhất
  temperature  chọn mức qua rào và giảm lệch biên độ F0 có ý nghĩa; nhiều mức: lệch nhỏ nhất
  số bước ODE  nhiều bước hơn: qua rào và (giảm lỗi mới hoặc tăng UTMOS có ý nghĩa); không thì ít bước nhất KHÔNG KÉM (UTMOS
               giảm <= 0,05, F0-RMSE tăng <= 0,05) — nhanh hơn cho web; không thì giữ 10
  CFG          qua rào, SECS tăng >= 0,010 và có ý nghĩa
  khử rè       mức cao nhất qua rào (mục đích là bớt rè — đo không được, người dùng đã chọn 0,02 bằng tai): chỉ cần không kém
  audio mẫu    theo từng giọng: ứng viên có SECS khác câu cao hơn hiện tại >= 0,010 mà lỗi mới của giọng tăng <= 1 điểm
  chế độ web   theo từng giọng: ID + audio mẫu, trừ khi lỗi mới cao hơn chỉ ID > 1,0 điểm hoặc SECS khác câu thấp hơn > 0,02
Chốt cuối cùng = nghe A/B mù (nghe/index.html): áp dụng nếu cấu hình chốt thắng nhiều hơn thua và không bị đánh dấu rè nhiều hơn.
"""
import argparse
import csv
import json
import math
import random
import re
import shutil
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from do_de_cuong import am_tiet, bo_dau, doc_mono, mat_lang, muc_db  # noqa: E402
from phan_tich_sau import dau_sau_am_tiet, ngung_ranh_gioi, trang_thai  # noqa: E402

NGUONG = {
    # loi_tang: biên "không kém" của lỗi mới. Trên 200 câu val, nửa khoảng tin cậy của hiệu ghép cặp lỗi mới là 0,7–0,9 điểm
    # (đo 2026-11-18, ct_abc 19999 vs 9999), nên biên 0,5 loại cả cấu hình không đổi gì; 1,0 điểm ~ 20 % mức lỗi mới hiện tại.
    "secs_giam": 0.010, "pc_giam": 3.0, "dai": (0.95, 1.05), "loi_tang": 1.0, "rtf_max": 0.10,
    "utmos_giam": 0.05, "f0_tang": 0.05, "secs_cfg": 0.010, "secs_am": 0.010, "loi_giong": 1.0,
    "che_do_loi": 1.0, "che_do_secs": 0.02,
}
MAC_DINH = {"s": 10, "t": 0.667, "cfg": 1.0, "dt": None, "kr": 0.00025}
KHU_RE_DEMO = 0.02
RE_TAG = re.compile(
    r"^(?P<ckpt>.+?)_round"
    r"(?:_s(?P<s>\d+))?(?:_t(?P<t>[0-9.]+))?(?:_ls(?P<ls>giong|[0-9.]+))?(?P<cham>_cham)?"
    r"(?:_cfg(?P<cfg>[0-9.]+)-(?P<kieu>giong|tat_ca|mu_tb))?(?:_ds(?P<ds>\d+))?(?:_dt(?P<dt>[0-9.]+))?"
    r"(?P<voc>_bigvgan)?(?:_kr(?P<kr>[0-9.]+))?(?P<idaudio>_idaudio)?(?:_(?P<nhan>[A-Za-z0-9.-]+))?$")
CHI_SO = [  # (khóa, tên, số lẻ, hệ số hiển thị)
    ("loi_moi", "lỗi mới %", 2, 1), ("cer", "CER %", 2, 1), ("secs", "SECS", 3, 1), ("secs_kc", "SECS khác câu", 3, 1),
    ("pc", "phong cách %", 1, 100), ("dai", "tỉ lệ độ dài", 2, 1), ("phay", "ngừng ở phẩy %", 1, 100),
    ("them", "ngừng thêm/câu", 2, 1), ("f0bd", "lệch biên độ F0", 3, 1), ("f0", "F0-RMSE", 2, 1),
    ("utmos", "UTMOS", 2, 1), ("rtf", "RTF", 3, 1)]


# ------------------------------------------------------------------ cấu hình

def nut(c: str) -> dict | None:
    """Tên thư mục của synth_checkpoints.py -> các nút suy luận; None nếu không phải thư mục sinh có _round."""
    m = RE_TAG.match(c)
    if not m:
        return None
    g = m.groupdict()
    return {"ckpt": g["ckpt"], "s": int(g["s"]) if g["s"] else 10, "t": float(g["t"]) if g["t"] else 0.667,
            "cfg": float(g["cfg"]) if g["cfg"] else 1.0, "kieu": g["kieu"] or "giong", "dt": float(g["dt"]) if g["dt"] else None,
            "ds": g["ds"], "ls": g["ls"], "cham": bool(g["cham"]), "voc": g["voc"],
            "kr": float(g["kr"]) if g["kr"] else 0.00025, "che_do": "id_audio" if g["idaudio"] else "id", "nhan": g["nhan"]}


def la_moc(k: dict, t_moc: float, kr: float = 0.00025) -> bool:
    return (k["s"] == 10 and math.isclose(k["t"], t_moc) and k["cfg"] == 1.0 and k["dt"] is None and k["ds"] is None
            and not k["ls"] and not k["cham"] and not k["voc"] and math.isclose(k["kr"], kr) and not k["nhan"])


def khac_mot_nut(k: dict, moc: dict) -> str | None:
    """Tên nút duy nhất khác mốc (s, t, cfg, dt, kr, nhan); None nếu khác 0 hoặc nhiều nút, hoặc khác chế độ."""
    if k["che_do"] != moc["che_do"] or k["ckpt"] != moc["ckpt"] or k["ds"] or k["ls"] or k["cham"] or k["voc"]:
        return None
    khac = [n for n in ("s", "t", "cfg", "dt", "kr", "nhan") if k[n] != moc[n]]
    return khac[0] if len(khac) == 1 else None


# ------------------------------------------------------------------ dữ liệu và chỉ số từng câu

def doc_tsv(p: Path) -> list[dict]:
    with p.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def so(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


class DuLieu:
    """chi_tiet.tsv + bộ nhớ đệm + wav -> chỉ số từng (cấu hình, câu)."""

    def __init__(self, listen: Path, bao_cao_dir: Path, ngung_db: float, ngung_min: float):
        self.listen = listen
        rows = doc_tsv(bao_cao_dir / "chi_tiet.tsv")
        self.R = {(r["cond"], r["id"]): r for r in rows}
        self.conds = sorted({r["cond"] for r in rows})
        self.ids = sorted({r["id"] for r in rows if r["cond"] == "_goc"})
        self.ten = {i: self.R[("_goc", i)]["ten"] for i in self.ids}
        self.spk = {i: int(self.R[("_goc", i)]["spk"]) for i in self.ids}
        self.giongs = sorted(set(self.ten.values()), key=lambda g: min(self.spk[i] for i in self.ids if self.ten[i] == g))
        cache = {}
        with (listen / "de_cuong" / "dac_trung.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    cache[r["k"]] = r
        theo_file = defaultdict(list)
        for k, r in cache.items():
            theo_file[k.split("|")[0]].append(r)

        def ban_ghi(c, i):
            p = listen / c / f"{i}.wav"
            st = p.stat()
            r = cache.get(f"{c}/{p.name}|{st.st_size}|{st.st_mtime_ns}")
            return r or (theo_file.get(f"{c}/{p.name}") or [{}])[-1]
        t0 = time.time()
        self.C = {(c, i): ban_ghi(c, i) for c in self.conds for i in self.ids if (c, i) in self.R}
        self.E = {}
        for ci, r in self.C.items():
            if "emb" in r:
                e = np.asarray(r["emb"], dtype=float)
                self.E[ci] = e / np.linalg.norm(e)
        self.TT = {ci: trang_thai(am_tiet(self.R[ci]["ref"]), am_tiet(self.R[ci]["hyp"])) for ci in self.C}
        self.NG = {}
        for (c, i), r in self.C.items():
            sp = r.get("can")
            at = am_tiet(self.R[(c, i)]["ref"])
            giu = [j for j, s in enumerate(at) if bo_dau(s)]
            if sp and len(sp) == len(giu):
                x, sr = doc_mono(listen / c / f"{i}.wav")
                self.NG[(c, i)] = (giu, ngung_ranh_gioi(sp, mat_lang(muc_db(x, sr), ngung_db), 0.01, ngung_min))
        print(f"[DỮ LIỆU] {len(self.ids)} câu × {len(self.conds)} nguồn, căn chỉnh/ngừng xong ({time.time() - t0:.0f}s)")
        self.M = {ci: self._chi_so(*ci) for ci in self.C}

    def _chi_so(self, c: str, i: str) -> dict:
        r, g = self.R[(c, i)], self.R[("_goc", i)]
        st, _, _ = self.TT[(c, i)]
        st0 = self.TT[("_goc", i)][0]
        n = max(len(st), 1)
        m = {"loi_moi": 100 * sum(1 for k, s in enumerate(st) if s != "ok" and st0[k] == "ok") / n,
             "cer": 100 * so(r["cer"]), "secs": so(r["secs"]), "utmos": so(r["utmos"]), "f0": so(r["f0_rmse"]),
             "dai": so(r["ty_le_dai"]), "rtf": so(r["rtf"]),
             "pc": (1.0 if r["pc_doan"] == r["pc"] else 0.0) if r.get("pc_doan") else math.nan,
             "secs_kc": math.nan, "phay": math.nan, "them": math.nan, "f0bd": math.nan}
        a, b = so(r["bien_do_f0"]), so(g["bien_do_f0"])
        if a > 0 and b > 0:
            m["f0bd"] = abs(math.log(a / b))
        if (c, i) in self.E:
            js = [j for j in self.ids if j != i and self.ten[j] == self.ten[i] and ("_goc", j) in self.E]
            if js:
                m["secs_kc"] = float(np.mean([self.E[(c, i)] @ self.E[("_goc", j)] for j in js]))
        if (c, i) in self.NG and ("_goc", i) in self.NG:
            giu, gs = self.NG[(c, i)]
            g0 = self.NG[("_goc", i)][1]
            dau = dau_sau_am_tiet(r["ref"])
            trung = tong = them = 0
            for k in range(len(gs)):
                loai = next((dau[j] for j in range(giu[k], giu[k + 1]) if dau[j]), "")
                if g0[k] > 0 and loai == ",":
                    tong += 1
                    trung += gs[k] > 0
                if gs[k] > 0 and g0[k] == 0:
                    them += 1
            m["phay"] = trung / tong if tong else math.nan
            m["them"] = float(them)
        return m

    # ---- thống kê
    def tb(self, c: str, k: str, ids=None) -> tuple[float, float, int]:
        v = np.array([self.M[(c, i)][k] for i in (ids or self.ids) if (c, i) in self.M], dtype=float)
        v = v[np.isfinite(v)]
        if not v.size:
            return math.nan, math.nan, 0
        return float(v.mean()), float(1.96 * v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else math.nan, int(v.size)

    def hieu(self, c: str, b: str, k: str, ids=None) -> dict:
        """Hiệu ghép cặp theo câu c − b: TB, cận dưới, cận trên (95 %), n. Cận NaN khi n < 2."""
        d = np.array([self.M[(c, i)][k] - self.M[(b, i)][k] for i in (ids or self.ids)
                      if (c, i) in self.M and (b, i) in self.M], dtype=float)
        d = d[np.isfinite(d)]
        if not d.size:
            return {"tb": math.nan, "lo": math.nan, "hi": math.nan, "n": 0}
        ci = 1.96 * d.std(ddof=1) / math.sqrt(d.size) if d.size > 1 else math.nan
        return {"tb": float(d.mean()), "lo": float(d.mean() - ci), "hi": float(d.mean() + ci), "n": int(d.size)}

    def ids_giong(self, g: str) -> list[str]:
        return [i for i in self.ids if self.ten[i] == g]


def co_y_nghia_giam(h: dict) -> bool:
    return h["n"] >= 2 and math.isfinite(h["hi"]) and h["hi"] < 0


def co_y_nghia_tang(h: dict) -> bool:
    return h["n"] >= 2 and math.isfinite(h["lo"]) and h["lo"] > 0


def tran_tren(h: dict) -> float:
    return h["hi"] if math.isfinite(h["hi"]) else h["tb"]


def kiem_rao(D: DuLieu, c: str, b: str) -> list[str]:
    """Rào chung của LUẬT: danh sách vi phạm (rỗng = qua rào)."""
    v = []
    h = D.hieu(c, b, "secs")
    if h["n"] and h["tb"] < -NGUONG["secs_giam"]:
        v.append(f"SECS {h['tb']:+.3f}")
    h = D.hieu(c, b, "pc")
    if h["n"] and 100 * h["tb"] < -NGUONG["pc_giam"]:
        v.append(f"phong cách {100 * h['tb']:+.1f} điểm")
    d = D.tb(c, "dai")[0]
    if math.isfinite(d) and not NGUONG["dai"][0] <= d <= NGUONG["dai"][1]:
        v.append(f"tỉ lệ độ dài {d:.2f}")
    h = D.hieu(c, b, "loi_moi")
    if h["n"] and tran_tren(h) > NGUONG["loi_tang"]:
        v.append(f"lỗi mới có thể tăng (cận trên {tran_tren(h):+.2f})")
    r = D.tb(c, "rtf")[0]
    if math.isfinite(r) and r > NGUONG["rtf_max"]:
        v.append(f"RTF {r:.3f}")
    return v


# ------------------------------------------------------------------ bảng

def f_h(h: dict, nd=2, nhan=1.0) -> str:
    if not h["n"]:
        return "—"
    s = f"{h['tb'] * nhan:+.{nd}f}"
    if math.isfinite(h["lo"]):
        s += f" [{h['lo'] * nhan:+.{nd}f}; {h['hi'] * nhan:+.{nd}f}]"
    return s


def f_tb(D: DuLieu, c: str, k: str, nd: int, nhan: float, ids=None) -> str:
    m, ci, n = D.tb(c, k, ids)
    if not n:
        return "—"
    return f"{m * nhan:.{nd}f}" + (f" ± {ci * nhan:.{nd}f}" if math.isfinite(ci) else "")


def bang(dau: list[str], dong: list[list]) -> list[str]:
    return ["| " + " | ".join(dau) + " |", "|" + "---|" * len(dau)] + ["| " + " | ".join(map(str, r)) + " |" for r in dong]


def mo_ta(k: dict) -> str:
    dt = "theo ckpt" if k["dt"] is None else f"{k['dt']:g}"
    p = [f"T {k['t']:g}", f"{k['s']} bước", f"DUR_T {dt}",
         f"CFG {k['cfg']:g}" + (f" ({k['kieu']})" if k["cfg"] != 1.0 else ""), f"khử rè {k['kr']:g}"]
    if k["nhan"]:
        p.append(f"audio mẫu {k['nhan']}")
    return ", ".join(p) + (" · ID + audio mẫu" if k["che_do"] == "id_audio" else " · chỉ ID")


def bang_hieu(D: DuLieu, ds: list[str], moc: str) -> list[str]:
    dong = []
    for c in [moc] + ds:
        if c == moc:
            o = [f"**mốc** `{c}`"] + [f_tb(D, c, k, nd, nh) for k, _, nd, nh in CHI_SO] + ["—"]
        else:
            o = [f"`{c}`"] + [f_h(D.hieu(c, moc, k), nd, nh) for k, _, nd, nh in CHI_SO[:-1]] + \
                [f_tb(D, c, "rtf", 3, 1), "; ".join(kiem_rao(D, c, moc)) or "qua"]
        dong.append(o)
    return bang(["Cấu hình"] + [t for _, t, _, _ in CHI_SO] + ["rào"], dong)


# ------------------------------------------------------------------ ứng viên audio mẫu

def doc_bo_thu(p: Path) -> list[tuple]:
    with p.open(encoding="utf-8") as fh:
        dong = [ln for ln in fh if ln.strip() and not ln.startswith("#")]
    return [(r["ten"], r["bo_thu"], re.compile(r["mau_file"])) for r in csv.DictReader(dong, delimiter="\t")]


def bo_thu_cua(m: dict, bo_thu: list[tuple]) -> str:
    for ten, bt, mau in bo_thu:
        if ten == m["ten"] and mau.search(unicodedata.normalize("NFC", m["episode"])):
            return bt
    return "_" + m["episode"]          # giọng một bộ thu: mỗi file gốc là một nhóm


def chon_ung_vien(meta: list[dict], bo_thu: list[tuple], speakers: list[dict], ids: list[int]) -> dict:
    """{"uv1": {spk: (id, nhóm)}, "uv2": {...}}: uv1 = clip train similarity cao nhất (cer_2asr <= 0,02; 6–15 s); uv2 = clip
    cao nhất ở bộ thu khác uv1 (giọng nhiều bộ thu) hoặc file gốc khác (một bộ thu). Không lấy audio mẫu đang dùng."""
    dang_dung = {Path(r.get("audio_mau") or "").stem for r in speakers}
    ra = {"uv1": {}, "uv2": {}}
    for s in ids:
        ung = [m for m in meta if m["split"] == "train" and m["spk"].strip() == str(s) and m["id"] not in dang_dung
               and so(m["cer_2asr"]) <= 0.02 and 6.0 <= so(m["duration_s"]) <= 15.0 and math.isfinite(so(m["similarity"]))]
        if not ung:
            continue
        ung.sort(key=lambda m: -so(m["similarity"]))
        u1 = ung[0]
        n1 = bo_thu_cua(u1, bo_thu)
        nhieu_bo = any(not bo_thu_cua(m, bo_thu).startswith("_") for m in ung)
        khac = [m for m in ung[1:] if bo_thu_cua(m, bo_thu) != n1] if nhieu_bo else \
            [m for m in ung[1:] if m["episode"] != u1["episode"]]
        u2 = (khac or ung[1:2] or [None])[0]
        ra["uv1"][s] = (u1["id"], n1)
        if u2:
            ra["uv2"][s] = (u2["id"], bo_thu_cua(u2, bo_thu))
    return ra


def duong_wav(ds_rel: str, speakers_pc: dict, ten: str, i: str) -> str:
    """Đường dẫn wav tính từ thư mục gốc Matcha-TTS, như filelist: data/<bộ>/wavs/<phong cách>/<tên>/<id>.wav"""
    return f"{ds_rel}/wavs/{speakers_pc[ten]}/{ten}/{i}.wav"


def ghi_speakers(rows: list[dict], path: Path, audio_mau: dict, them_cot: dict | None = None) -> None:
    cot = list(rows[0].keys()) + [k for k in (them_cot or {}) if k not in rows[0]]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cot, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in rows:
            r = dict(r)
            s = int(r["id"])
            if s in audio_mau:
                r["audio_mau"] = audio_mau[s]
            for k, v in (them_cot or {}).items():
                r[k] = v.get(s, "")
            w.writerow(r)


def cmd_ung_vien(args):
    ds = Path(args.data)
    meta = doc_tsv(ds / "metadata.tsv")
    sp = doc_tsv(Path(args.speakers_demo))
    pc = {r["ten"]: r["phong_cach"] for r in sp}
    uv = chon_ung_vien(meta, doc_bo_thu(Path(args.bo_thu)), sp, args.ids)
    goc = str(ds.parent.parent).replace("\\", "/")             # .../Matcha-TTS
    ds_rel = ds.relative_to(ds.parent.parent).as_posix()
    ten_of = {int(r["id"]): r["ten"] for r in sp}
    for k, ch in uv.items():
        am = {s: f"{goc}/{duong_wav(ds_rel, pc, ten_of[s], i)}" for s, (i, _) in ch.items()}
        out = Path(args.out_dir) / f"speakers_{k}.tsv"
        ghi_speakers(sp, out, am)
        print(f"[{k}] {out}: " + ", ".join(f"{ten_of[s]} {i} ({n})" for s, (i, n) in ch.items()))


# ------------------------------------------------------------------ giai đoạn 1

def cmd_giai_doan_1(args):
    bc = Path(args.bao_cao_dir)
    D = DuLieu(Path(args.listen), bc, args.ngung_db, args.ngung_min)
    K = {c: nut(c) for c in D.conds}
    K = {c: k for c, k in K.items() if k and k["ckpt"] == args.ckpt_ten}
    moc_a = next((c for c, k in K.items() if k["che_do"] == "id_audio" and la_moc(k, args.t_moc)), None)
    moc_i = next((c for c, k in K.items() if k["che_do"] == "id" and la_moc(k, args.t_moc)), None)
    if not moc_a:
        sys.exit(f"[LỖI] không thấy cấu hình mốc ID + audio mẫu của {args.ckpt_ten} (T {args.t_moc:g}) trong {bc}/chi_tiet.tsv")
    nhom = defaultdict(list)
    for c, k in K.items():
        n = khac_mot_nut(k, K[moc_a])
        if n:
            nhom[n].append(c)
    L = [f"# Chốt phương án — giai đoạn 1: từng nút một (`{args.ckpt_ten}`)\n",
         f"- Mốc: `{moc_a}` ({mo_ta(K[moc_a])}). Mỗi hàng chỉ đổi MỘT nút; cột là hiệu ghép cặp theo câu so với mốc, "
         f"[khoảng tin cậy 95 %]. {len(D.ids)} câu, {len(D.giongs)} giọng.",
         "- Luật chọn: xem đầu `matcha_prep/chot_phuong_an.py`. Chiều tốt: lỗi mới, CER, lệch biên độ F0, F0-RMSE, ngừng thêm, "
         "RTF càng thấp càng tốt; SECS, phong cách, ngừng ở phẩy, UTMOS càng cao càng tốt; tỉ lệ độ dài gần 1.\n"]
    chon = {"t": args.t_moc, "s": 10, "dt": None, "cfg": 1.0, "kieu": "giong", "kr": 0.00025}
    ly_do = {}

    def qua(c):
        return not kiem_rao(D, c, moc_a)

    # DUR_T
    if nhom["dt"]:
        ung = []
        for c in nhom["dt"]:
            hl, hp = D.hieu(c, moc_a, "loi_moi"), D.hieu(c, moc_a, "phay")
            if qua(c) and (co_y_nghia_giam(hl) or (co_y_nghia_tang(hp) and tran_tren(hl) <= NGUONG["loi_tang"])):
                ung.append((hl["tb"], c))
        if ung:
            c = min(ung)[1]
            chon["dt"] = K[c]["dt"]
            ly_do["dt"] = f"`{c}` qua rào và giảm lỗi mới / tăng ngừng ở phẩy có ý nghĩa"
        else:
            ly_do["dt"] = "không mức nào vừa qua rào vừa cải thiện có ý nghĩa: giữ theo checkpoint"
    # temperature
    if nhom["t"]:
        ung = [(D.hieu(c, moc_a, "f0bd")["tb"], c) for c in nhom["t"] if qua(c) and co_y_nghia_giam(D.hieu(c, moc_a, "f0bd"))]
        if ung:
            c = min(ung)[1]
            chon["t"] = K[c]["t"]
            ly_do["t"] = f"`{c}` qua rào và giảm lệch biên độ F0 có ý nghĩa"
        else:
            ly_do["t"] = f"không mức nào vừa qua rào vừa giảm lệch biên độ F0 có ý nghĩa: giữ {args.t_moc:g}"
    # số bước ODE
    if nhom["s"]:
        nhieu = [(D.hieu(c, moc_a, "loi_moi")["tb"], c) for c in nhom["s"] if K[c]["s"] > 10 and qua(c)
                 and (co_y_nghia_giam(D.hieu(c, moc_a, "loi_moi")) or co_y_nghia_tang(D.hieu(c, moc_a, "utmos")))]
        it = []
        for c in nhom["s"]:
            if K[c]["s"] < 10 and qua(c):
                hu, hf = D.hieu(c, moc_a, "utmos"), D.hieu(c, moc_a, "f0")
                if (not hu["n"] or hu["tb"] >= -NGUONG["utmos_giam"]) and (not hf["n"] or hf["tb"] <= NGUONG["f0_tang"]):
                    it.append((K[c]["s"], c))
        if nhieu:
            c = min(nhieu)[1]
            chon["s"] = K[c]["s"]
            ly_do["s"] = f"`{c}` qua rào và cải thiện có ý nghĩa (lỗi mới hoặc UTMOS)"
        elif it:
            c = min(it)[1]
            chon["s"] = K[c]["s"]
            ly_do["s"] = f"nhiều bước hơn không cải thiện; `{c}` không kém mốc (rào, UTMOS, F0-RMSE) mà nhanh hơn"
        else:
            ly_do["s"] = "giữ 10 bước"
    # CFG
    if nhom["cfg"]:
        ung = []
        for c in nhom["cfg"]:
            h = D.hieu(c, moc_a, "secs")
            if qua(c) and h["tb"] >= NGUONG["secs_cfg"] and co_y_nghia_tang(h):
                ung.append((-h["tb"], c))
        if ung:
            c = min(ung)[1]
            chon["cfg"], chon["kieu"] = K[c]["cfg"], K[c]["kieu"]
            ly_do["cfg"] = f"`{c}` qua rào và SECS tăng có ý nghĩa"
        else:
            ly_do["cfg"] = "không mức nào tăng SECS đủ mà vẫn qua rào: tắt CFG (w = 1)"
    # khử rè
    if nhom["kr"]:
        ung = [(-K[c]["kr"], c) for c in nhom["kr"] if qua(c)]
        if ung:
            c = min(ung)[1]
            chon["kr"] = K[c]["kr"]
            ly_do["kr"] = f"`{c}` không kém mốc (mục đích bớt rè: kiểm bằng tai ở bước nghe A/B)"
        else:
            ly_do["kr"] = "khử rè mạnh làm kém một chỉ số qua rào: giữ 0,00025"

    for n, ten in [("dt", "DUR_T (nhiệt độ lấy mẫu độ dài, sửa đổi C)"), ("t", "Temperature của decoder"),
                   ("s", "Số bước ODE"), ("cfg", "CFG (sửa đổi B)"), ("kr", "Khử rè HiFi-GAN (denoiser)")]:
        if not nhom[n]:
            continue
        L.append(f"## {ten}\n")
        L += bang_hieu(D, sorted(nhom[n], key=lambda c: (K[c][n] if K[c][n] is not None else -1)), moc_a)
        L.append(f"\n**Chọn:** {ly_do[n]}.\n")
    if "_vocoder_kr0.02" in D.conds or any(c.startswith("_vocoder_kr") for c in D.conds):
        L.append("### Khử rè trên mel thật (copy-synth, không qua mô hình âm học)\n")
        dong = []
        for c in sorted(x for x in D.conds if x.startswith("_vocoder")):
            dong.append([f"`{c}`"] + [f_tb(D, c, k, nd, nh) for k, _, nd, nh in CHI_SO if k in ("loi_moi", "cer", "secs", "utmos")])
        L += bang(["Nguồn", "lỗi mới %", "CER %", "SECS", "UTMOS"], dong)
        L.append("")

    # audio mẫu theo giọng
    am_chon, am_ghi = {}, []
    if nhom["nhan"]:
        ung_c = sorted(c for c in nhom["nhan"] if (K[c]["nhan"] or "").startswith("uv"))
        L.append("## Audio mẫu theo giọng\n")
        L.append("SECS khác câu (TB với audio thật các câu khác của giọng) và lỗi mới của giọng; ứng viên lấy trong train "
                 "(`chot_phuong_an.py ung-vien`: similarity cao nhất, cer_2asr <= 0,02; uv2 ở bộ thu / file gốc khác).\n")
        am_cua = {c: doc_audio_mau(D.listen / c) for c in [moc_a] + ung_c}
        dong = []
        for g in D.giongs:
            iz = D.ids_giong(g)
            s = D.spk[iz[0]]
            sk0 = D.tb(moc_a, "secs_kc", iz)[0]
            best, best_sk, ly = moc_a, sk0, "giữ audio mẫu hiện tại"
            o = [g]
            for c in [moc_a] + ung_c:
                sk = D.tb(c, "secs_kc", iz)[0]
                hl = D.hieu(c, moc_a, "loi_moi", iz)
                o.append(f"{Path(am_cua[c].get(s, '?')).stem}: SECS kc {sk:.3f}, lỗi mới {D.tb(c, 'loi_moi', iz)[0]:.2f}"
                         + ("" if c == moc_a else f" ({hl['tb']:+.2f})"))
                # đổi khi SECS khác câu tăng đủ so với hiện tại, lỗi mới của giọng không tăng quá; nhiều ứng viên: SECS cao nhất
                if c != moc_a and sk - sk0 >= NGUONG["secs_am"] and hl["tb"] <= NGUONG["loi_giong"] and sk > best_sk:
                    best, best_sk, ly = c, sk, f"{K[c]['nhan']}: SECS khác câu {sk - sk0:+.3f}, lỗi mới {hl['tb']:+.2f}"
            am_chon[s] = am_cua[best].get(s)
            o.append(ly)
            am_ghi.append((g, ly))
            dong.append(o)
        L += bang(["Giọng", "hiện tại"] + [K[c]["nhan"] for c in ung_c] + ["chọn"], dong)
        L.append("")
    else:
        am_chon = doc_audio_mau(D.listen / moc_a)

    # ghi
    sp_rows = doc_tsv(Path(args.speakers_sinh))
    sp_chot = bc / "speakers_chot.tsv"
    ghi_speakers(sp_rows, sp_chot, {s: p for s, p in am_chon.items() if p})
    env = {"T_CHOT": f"{chon['t']:g}", "STEPS_CHOT": str(chon["s"]), "DUR_T_CHOT": "" if chon["dt"] is None else f"{chon['dt']:g}",
           "CFG_W_CHOT": f"{chon['cfg']:g}", "CFG_KIEU_CHOT": chon["kieu"], "KHU_RE_CHOT": f"{chon['kr']:g}",
           "SPK_CHOT": str(sp_chot).replace("\\", "/")}
    # newline="\n": bash "source" file này; trên Windows write_text mặc định ghi CRLF -> giá trị dính \r
    (bc / "ket_hop.env").write_text("".join(f"{k}='{v}'\n" for k, v in env.items()), encoding="utf-8", newline="\n")
    L.append("## Cấu hình kết hợp cho giai đoạn 2\n")
    L.append(f"- temperature **{env['T_CHOT']}**, số bước **{env['STEPS_CHOT']}**, DUR_T **{env['DUR_T_CHOT'] or 'theo checkpoint'}**, "
             f"CFG **{env['CFG_W_CHOT']}**" + (f" ({env['CFG_KIEU_CHOT']})" if chon["cfg"] != 1.0 else "") +
             f", khử rè **{env['KHU_RE_CHOT']}**; audio mẫu: `speakers_chot.tsv`.")
    if moc_i:
        L.append(f"- Mốc chỉ ID của giai đoạn 2: `{moc_i}`.")
    L.append("- Giai đoạn 2 sinh cấu hình này ở cả hai chế độ (thư mục có hậu tố `_chot`) và so với mốc.\n")
    (bc / "giai_doan_1.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[XONG] {bc / 'giai_doan_1.md'}, {bc / 'ket_hop.env'}, {sp_chot}")


def doc_audio_mau(d: Path) -> dict:
    p = d / "audio_mau.tsv"
    if not p.is_file():
        return {}
    return {int(r["spk"]): r["audio_mau"] for r in doc_tsv(p)}


# ------------------------------------------------------------------ giai đoạn 2

def cmd_giai_doan_2(args):
    bc = Path(args.bao_cao_dir)
    listen = Path(args.listen)
    D = DuLieu(listen, bc, args.ngung_db, args.ngung_min)
    K = {c: nut(c) for c in D.conds}
    K = {c: k for c, k in K.items() if k and k["ckpt"] == args.ckpt_ten}
    tim = lambda f: next((c for c, k in K.items() if f(k)), None)  # noqa: E731
    moc_a = tim(lambda k: k["che_do"] == "id_audio" and la_moc(k, args.t_moc))
    moc_i = tim(lambda k: k["che_do"] == "id" and la_moc(k, args.t_moc))
    hien = tim(lambda k: k["che_do"] == "id_audio" and la_moc(k, args.t_moc, KHU_RE_DEMO)) or moc_a
    k_a = tim(lambda k: k["che_do"] == "id_audio" and k["nhan"] == "chot")
    k_i = tim(lambda k: k["che_do"] == "id" and k["nhan"] == "chot")
    if not (moc_a and k_a):
        sys.exit("[LỖI] thiếu cấu hình mốc hoặc cấu hình _chot (chạy giai đoạn 2 của do_chot_phuong_an.sh)")
    nguon = [c for c in [moc_i, k_i, moc_a, hien, k_a] if c]
    nguon = list(dict.fromkeys(nguon))
    ten_nguon = {moc_i: "mốc chỉ ID", k_i: "**chốt** chỉ ID", moc_a: "mốc ID + audio mẫu",
                 hien: "demo hiện tại (khử rè 0,02)", k_a: "**chốt** ID + audio mẫu"}
    L = [f"# Chốt phương án suy luận cho web — `{args.ckpt_ten}`\n",
         f"- Tập đo: val dự án, {len(D.ids)} câu, {len(D.giongs)} giọng. Cấu hình chốt (từ giai đoạn 1): {mo_ta(K[k_a])}.",
         "- Hiệu ghép cặp theo câu, [khoảng tin cậy 95 %]. Chi tiết từng nút: `giai_doan_1.md`; mọi chỉ số đề cương: `bao_cao.md`.\n",
         "## 1. Tổng hợp\n"]
    dong = [[ten_nguon[c], f"`{c}`"] + [f_tb(D, c, k, nd, nh) for k, _, nd, nh in CHI_SO] for c in nguon]
    dong.insert(0, ["audio thật", "`_goc`"] + ["—", f_tb(D, "_goc", "cer", 2, 1), "1", f_tb(D, "_goc", "secs_kc", 3, 1),
                                               f_tb(D, "_goc", "pc", 1, 100), "1", "100", "0", "0", "0",
                                               f_tb(D, "_goc", "utmos", 2, 1), "—"])
    L += bang(["Nguồn", "thư mục"] + [t for _, t, _, _ in CHI_SO], dong)
    L.append("")
    L.append("## 2. Cấu hình chốt so với mốc và với demo hiện tại (hiệu ghép cặp)\n")
    cap = [(k_a, moc_a), (k_a, hien)] + ([(k_i, moc_i)] if k_i and moc_i else [])
    cap = [p for p in dict.fromkeys(cap) if p[0] != p[1]]
    dong = []
    for c, b in cap:
        dong.append([f"{ten_nguon[c]} − {ten_nguon[b]}"] + [f_h(D.hieu(c, b, k), nd, nh) for k, _, nd, nh in CHI_SO[:-1]]
                    + ["; ".join(kiem_rao(D, c, b)) or "qua"])
    L += bang(["So sánh"] + [t for _, t, _, _ in CHI_SO[:-1]] + ["rào"], dong)
    L.append("")

    # chế độ theo giọng
    L.append("## 3. Chế độ cho từng giọng trên web\n")
    L.append(f"Luật: dùng ID + audio mẫu, trừ khi lỗi mới cao hơn chỉ ID quá {NGUONG['che_do_loi']:g} điểm hoặc SECS khác câu "
             f"thấp hơn quá {NGUONG['che_do_secs']:g}.\n")
    am_chot = doc_audio_mau(listen / k_a)
    chon_giong, dong = {}, []
    for g in D.giongs:
        iz = D.ids_giong(g)
        s = D.spk[iz[0]]
        la, sa = D.tb(k_a, "loi_moi", iz)[0], D.tb(k_a, "secs_kc", iz)[0]
        if k_i:
            li, si = D.tb(k_i, "loi_moi", iz)[0], D.tb(k_i, "secs_kc", iz)[0]
            dung_id = la > li + NGUONG["che_do_loi"] or sa < si - NGUONG["che_do_secs"]
        else:
            li = si = math.nan
            dung_id = False
        chon_giong[s] = {"ten": g, "che_do": "id" if dung_id else "id_audio", "cond": k_i if dung_id else k_a}
        dong.append([g, f"{li:.2f} / {si:.3f}", f"{la:.2f} / {sa:.3f}",
                     Path(am_chot.get(s, "?")).stem, "**chỉ ID**" if dung_id else "**ID + audio mẫu**"])
    L += bang(["Giọng", "chốt chỉ ID: lỗi mới / SECS kc", "chốt ID + audio mẫu: lỗi mới / SECS kc", "audio mẫu", "dùng trên web"],
              dong)
    L.append("")

    # RTF CPU
    rtf_cpu = math.nan
    p = listen / "_rtf_cpu" / "index.tsv"
    if p.is_file():
        v = [so(r["rtf"]) for r in doc_tsv(p) if r["checkpoint"].endswith("_chot")]
        if len(v) > 1:
            rtf_cpu = float(np.median(v[1:]))          # bỏ câu đầu (khởi động)
    L.append("## 4. Tốc độ\n")
    L.append(f"- RTF trên GPU của lần đo (cấu hình chốt ID + audio mẫu): {f_tb(D, k_a, 'rtf', 3, 1)}; mốc {f_tb(D, moc_a, 'rtf', 3, 1)}.")
    L.append(f"- RTF trên CPU của máy đo (trung vị, bỏ câu đầu): {rtf_cpu:.3f}." if math.isfinite(rtf_cpu) else
             "- Chưa đo RTF trên CPU (RTF_CPU=0).")
    L.append("- RTF < 1 = sinh nhanh hơn thời gian nói. Máy chủ web khác máy đo: đo lại trên máy chủ thật trước khi chạy thật.\n")

    # cấu hình web
    kk = K[k_a]
    goc = args.goc_cuc_bo.rstrip("/")
    sp_rows = doc_tsv(Path(args.speakers_sinh))
    am_web = {}
    for s, v in chon_giong.items():
        if v["che_do"] == "id_audio" and am_chot.get(s):
            a = am_chot[s].replace("\\", "/")
            am_web[s] = f"{goc}/{a[a.find('data/'):]}" if "data/" in a else a
    web = {"checkpoint": args.ckpt, "vocoder": "hifigan", "temperature": kk["t"], "steps": kk["s"],
           "dur_temperature": kk["dt"], "cfg_w": kk["cfg"], "cfg_kieu": kk["kieu"], "khu_re": kk["kr"],
           "giong": [{"id": s, "ten": v["ten"], "che_do": v["che_do"], "audio_mau": am_web.get(s)} for s, v in sorted(chon_giong.items())],
           "rtf_gpu": D.tb(k_a, "rtf")[0], "rtf_cpu": rtf_cpu if math.isfinite(rtf_cpu) else None,
           "do_tren": str(listen), "ngay": time.strftime("%Y-%m-%d %H:%M")}
    (bc / "cau_hinh_web.json").write_text(json.dumps(web, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sp_local = [dict(r) for r in sp_rows]
    for r in sp_local:
        a = (r.get("audio_mau") or "").replace("\\", "/")
        if "data/" in a:
            r["audio_mau"] = f"{goc}/{a[a.find('data/'):]}"
    ghi_speakers(sp_local, bc / "speakers_web.tsv", am_web,
                 {"che_do_web": {s: v["che_do"] for s, v in chon_giong.items()}})

    # nghe A/B
    nghe = bc / "nghe"
    so_cap = tao_nghe(D, nghe, hien, chon_giong, args.cau_moi_giong, args.seed)
    L.append("## 5. Chốt bằng tai: nghe mù A/B\n")
    L.append(f"- Tải thư mục `{nghe.name}/` về máy, mở `index.html` bằng trình duyệt: {so_cap} cặp, mỗi cặp là cùng một câu, "
             f"một bản **demo hiện tại** (`{hien}`) và một bản **chốt** (chế độ theo bảng 3), thứ tự ngẫu nhiên, không ghi nhãn.")
    L.append("- Chọn bản nghe tự nhiên, dễ nghe hơn (hoặc như nhau) và đánh dấu bản nào nghe rè. Hết bài trang hiện kết quả và "
             "nút tải CSV.\n")
    L.append("## 6. Quyết định\n")
    vi_pham = kiem_rao(D, k_a, hien)
    L.append(f"- Số đo: cấu hình chốt so với demo hiện tại {'**qua mọi rào**' if not vi_pham else 'vi phạm: ' + '; '.join(vi_pham)}.")
    L.append("- **Áp dụng cho web** khi: (1) số đo qua rào, và (2) nghe A/B: số lần *chốt* thắng > số lần *hiện tại* thắng, và "
             "số lần *chốt* bị đánh dấu rè không nhiều hơn *hiện tại*. Khi đó dùng `cau_hinh_web.json` và `speakers_web.tsv`.")
    L.append("- Nếu chốt thua khi nghe dù số đo tốt hơn: giữ cấu hình demo hiện tại; số đo không bắt được điều tai nghe thấy "
             "(rè, độ mượt) — ghi lại câu nào thua để xem nút nào gây ra (giai_doan_1.md).\n")
    (bc / "chot_phuong_an.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[XONG] {bc / 'chot_phuong_an.md'}, {bc / 'cau_hinh_web.json'}, {bc / 'speakers_web.tsv'}, {nghe / 'index.html'}")


# ------------------------------------------------------------------ trang nghe A/B

def tao_nghe(D: DuLieu, out: Path, hien: str, chon_giong: dict, k: int, seed: int) -> int:
    if out.exists():
        shutil.rmtree(out)
    (out / "wav").mkdir(parents=True)
    rng = random.Random(seed)
    thu = []
    for g in D.giongs:
        iz = D.ids_giong(g)
        s = D.spk[iz[0]]
        chot = chon_giong[s]["cond"]
        for i in rng.sample(iz, min(k, len(iz))):
            thu.append((g, i, chot))
    rng.shuffle(thu)
    data = []
    for n, (g, i, chot) in enumerate(thu, 1):
        a_la_chot = rng.random() < 0.5
        for nhan_ab, c in (("a", chot if a_la_chot else hien), ("b", hien if a_la_chot else chot)):
            shutil.copy2(D.listen / c / f"{i}.wav", out / "wav" / f"{n:02d}{nhan_ab}.wav")
        data.append({"n": n, "giong": g, "cau": i, "text": D.R[("_goc", i)]["ref"], "a": "chot" if a_la_chot else "hien_tai"})
    dap_an = {"hien_tai": hien, "chot": {v["ten"]: v["cond"] for v in chon_giong.values()}, "cap": data}
    (out / "dap_an.json").write_text(json.dumps(dap_an, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "index.html").write_text(TRANG_NGHE.replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
    return len(data)


TRANG_NGHE = r"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nghe A/B mù</title>
<style>
:root{--nen:#f7f7f5;--the:#ffffff;--chu:#1d1d1b;--phu:#5f5e5a;--vien:#dcdbd5;--nhan:#2f6fde;--tot:#1f8a4c;--xau:#c2410c}
@media (prefers-color-scheme:dark){:root{--nen:#151514;--the:#1f1f1d;--chu:#ecebe6;--phu:#a3a29c;--vien:#3a3936;--nhan:#7aa7ff;--tot:#5cc98a;--xau:#fb923c}}
*{box-sizing:border-box}body{margin:0;background:var(--nen);color:var(--chu);font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:820px;margin:0 auto;padding:24px 16px 64px}h1{font-size:1.5rem;margin:0 0 4px}p.phu{color:var(--phu);margin:0 0 20px}
.the{background:var(--the);border:1px solid var(--vien);border-radius:10px;padding:16px;margin:0 0 14px}
.dau{display:flex;justify-content:space-between;gap:8px;color:var(--phu);font-size:.875rem;margin-bottom:6px}
.cau{margin:0 0 12px}.ab{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media (max-width:560px){.ab{grid-template-columns:1fr}}
.ab>div{border:1px solid var(--vien);border-radius:8px;padding:10px}.ab b{display:block;margin-bottom:6px}audio{width:100%}
label{display:inline-flex;align-items:center;gap:6px;margin:8px 14px 0 0;cursor:pointer}
.chon{margin-top:10px;padding-top:10px;border-top:1px solid var(--vien)}
button{font:inherit;padding:10px 18px;border-radius:8px;border:1px solid var(--nhan);background:var(--nhan);color:#fff;cursor:pointer}
button.phu{background:transparent;color:var(--nhan)}#ket_qua{display:none}table{border-collapse:collapse;width:100%;margin:8px 0}
td,th{border-bottom:1px solid var(--vien);padding:6px 8px;text-align:left}.so{font-variant-numeric:tabular-nums}
.tien{position:sticky;top:0;background:var(--nen);padding:8px 0;z-index:1;color:var(--phu);font-size:.875rem}
</style></head><body><main>
<h1>Nghe A/B mù</h1>
<p class="phu">Mỗi cặp là cùng một câu, đọc bằng hai cấu hình (thứ tự ngẫu nhiên). Nghe cả hai, chọn bản <b>tự nhiên, dễ nghe hơn</b>,
và đánh dấu bản nào <b>nghe rè</b>. Nên đeo tai nghe. Câu trả lời được giữ lại nếu tải lại trang.</p>
<div class="tien" id="tien"></div><div id="ds"></div>
<p><button id="xem">Xem kết quả</button> <button class="phu" id="xoa">Làm lại từ đầu</button></p>
<section id="ket_qua" class="the"></section>
<script>
const DATA = __DATA__;
const KHOA = "nghe_ab_" + DATA.map(d => d.cau + d.a).join("").length + "_" + DATA.length;
let tl = {};
try { tl = JSON.parse(localStorage.getItem(KHOA) || "{}"); } catch (e) { tl = {}; }
function luu() { try { localStorage.setItem(KHOA, JSON.stringify(tl)); } catch (e) {} }
const ds = document.getElementById("ds");
for (const d of DATA) {
  const t = tl[d.n] || {};
  const el = document.createElement("div"); el.className = "the";
  el.innerHTML = `<div class="dau"><span>Cặp ${d.n} / ${DATA.length}</span><span>giọng ${d.giong}</span></div>
    <p class="cau"></p>
    <div class="ab"><div><b>A</b><audio controls preload="none" src="wav/${String(d.n).padStart(2,"0")}a.wav"></audio>
      <label><input type="checkbox" data-re="a"> A nghe rè</label></div>
      <div><b>B</b><audio controls preload="none" src="wav/${String(d.n).padStart(2,"0")}b.wav"></audio>
      <label><input type="checkbox" data-re="b"> B nghe rè</label></div></div>
    <div class="chon"><label><input type="radio" name="c${d.n}" value="a"> A tốt hơn</label>
      <label><input type="radio" name="c${d.n}" value="="> Như nhau</label>
      <label><input type="radio" name="c${d.n}" value="b"> B tốt hơn</label></div>`;
  el.querySelector(".cau").textContent = d.text;
  for (const r of el.querySelectorAll("input[type=radio]")) {
    if (t.chon === r.value) r.checked = true;
    r.addEventListener("change", () => { tl[d.n] = Object.assign(tl[d.n] || {}, {chon: r.value}); luu(); tien(); });
  }
  for (const c of el.querySelectorAll("input[type=checkbox]")) {
    if (t["re_" + c.dataset.re]) c.checked = true;
    c.addEventListener("change", () => { tl[d.n] = Object.assign(tl[d.n] || {}, {["re_" + c.dataset.re]: c.checked}); luu(); });
  }
  const au = el.querySelectorAll("audio");
  au.forEach(a => a.addEventListener("play", () => document.querySelectorAll("audio").forEach(x => { if (x !== a) x.pause(); })));
  ds.appendChild(el);
}
function tien() { const n = DATA.filter(d => (tl[d.n] || {}).chon).length;
  document.getElementById("tien").textContent = `Đã chọn ${n} / ${DATA.length} cặp`; }
tien();
function nhiThuc(k, n) { // p hai phía của kiểm định dấu (bỏ cặp như nhau)
  if (n === 0) return 1; let c = 1, s = 0; const p = [];
  for (let i = 0; i <= n; i++) { p.push(c); c = c * (n - i) / (i + 1); }
  const tong = Math.pow(2, n), m = Math.min(k, n - k);
  for (let i = 0; i <= m; i++) s += p[i];
  return Math.min(1, 2 * s / tong);
}
document.getElementById("xem").addEventListener("click", () => {
  const thieu = DATA.filter(d => !(tl[d.n] || {}).chon).map(d => d.n);
  if (thieu.length && !confirm(`Còn ${thieu.length} cặp chưa chọn (${thieu.join(", ")}). Vẫn xem kết quả?`)) return;
  const dem = {chot: 0, hien_tai: 0, hoa: 0}, re = {chot: 0, hien_tai: 0}, theo = {};
  const dong = [["cap", "giong", "cau", "a_la", "chon", "thang", "re_chot", "re_hien_tai"]];
  for (const d of DATA) {
    const t = tl[d.n] || {}; if (!t.chon) continue;
    const ten = {a: d.a, b: d.a === "chot" ? "hien_tai" : "chot"};
    const thang = t.chon === "=" ? "hoa" : ten[t.chon];
    dem[thang]++; const g = theo[d.giong] = theo[d.giong] || {chot: 0, hien_tai: 0, hoa: 0}; g[thang]++;
    const rc = !!t["re_" + (d.a === "chot" ? "a" : "b")], rh = !!t["re_" + (d.a === "chot" ? "b" : "a")];
    re.chot += rc; re.hien_tai += rh;
    dong.push([d.n, d.giong, d.cau, d.a, t.chon, thang, rc ? 1 : 0, rh ? 1 : 0]);
  }
  const p = nhiThuc(dem.chot, dem.chot + dem.hien_tai);
  const ap = dem.chot > dem.hien_tai && re.chot <= re.hien_tai;
  const kq = document.getElementById("ket_qua"); kq.style.display = "block";
  kq.innerHTML = `<h2>Kết quả</h2>
    <table><tr><th></th><th>chốt</th><th>hiện tại</th><th>như nhau</th></tr>
    <tr><td>số cặp thắng</td><td class="so">${dem.chot}</td><td class="so">${dem.hien_tai}</td><td class="so">${dem.hoa}</td></tr>
    <tr><td>bị đánh dấu rè</td><td class="so">${re.chot}</td><td class="so">${re.hien_tai}</td><td></td></tr></table>
    <table><tr><th>giọng</th><th>chốt thắng</th><th>hiện tại thắng</th><th>như nhau</th></tr>
    ${Object.entries(theo).map(([g, v]) => `<tr><td>${g}</td><td class="so">${v.chot}</td><td class="so">${v.hien_tai}</td><td class="so">${v.hoa}</td></tr>`).join("")}</table>
    <p>Kiểm định dấu (bỏ cặp như nhau): p = ${p.toFixed(3)}${p < 0.05 ? " — khác biệt có ý nghĩa" : " — chưa đủ chắc, nghe thêm câu nếu cần"}.</p>
    <p><b>${ap ? "Theo luật: ÁP DỤNG cấu hình chốt cho web." : "Theo luật: GIỮ cấu hình hiện tại."}</b>
    (áp dụng khi chốt thắng nhiều hơn thua và không bị đánh dấu rè nhiều hơn)</p>
    <p><button id="tai">Tải CSV</button></p>`;
  document.getElementById("tai").addEventListener("click", () => {
    const blob = new Blob(["\ufeff" + dong.map(r => r.join(",")).join("\n")], {type: "text/csv;charset=utf-8"});
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "ket_qua_nghe_ab.csv"; a.click();
  });
  kq.scrollIntoView({behavior: "smooth"});
});
document.getElementById("xoa").addEventListener("click", () => {
  if (!confirm("Xóa mọi câu trả lời?")) return; tl = {}; luu(); location.reload();
});
</script></main></body></html>
"""


# ------------------------------------------------------------------ kiểm thử (không cần dữ liệu thật)

def tu_kiem():
    k = nut("ct_abc_step019999_round_t0.3_idaudio")
    assert k and k["che_do"] == "id_audio" and k["t"] == 0.3 and k["s"] == 10 and la_moc(k, 0.3), k
    k = nut("ct_abc_step019999_round_s4_t0.3_cfg2-tat_ca_dt0.5_kr0.02_idaudio_chot")
    assert k["s"] == 4 and k["cfg"] == 2 and k["kieu"] == "tat_ca" and k["dt"] == 0.5 and k["kr"] == 0.02 and k["nhan"] == "chot", k
    k = nut("ct_abc_step019999_round_dt0_idaudio_uv1")
    assert k["t"] == 0.667 and k["dt"] == 0.0 and k["nhan"] == "uv1", k
    k = nut("ct_abc_step019999_round_t0.3")
    assert k["che_do"] == "id" and la_moc(k, 0.3) and not la_moc(k, 0.3, 0.02)
    moc = nut("ct_abc_step019999_round_t0.3_idaudio")
    assert khac_mot_nut(nut("ct_abc_step019999_round_t0.3_dt0.7_idaudio"), moc) == "dt"
    assert khac_mot_nut(nut("ct_abc_step019999_round_t0.3_kr0.02_idaudio"), moc) == "kr"
    assert khac_mot_nut(nut("ct_abc_step019999_round_idaudio"), moc) == "t"
    assert khac_mot_nut(nut("ct_abc_step019999_round_t0.3_idaudio_uv2"), moc) == "nhan"
    assert khac_mot_nut(nut("ct_abc_step019999_round_t0.3_dt0.7"), moc) is None          # khác chế độ
    assert khac_mot_nut(nut("ct_abc_step019999_round_s20_t0.5_idaudio"), moc) is None    # hai nút
    assert nut("_vocoder_kr0.02") is None and nut("_goc") is None
    assert co_y_nghia_giam({"tb": -1, "lo": -2, "hi": -0.1, "n": 5}) and not co_y_nghia_giam({"tb": -1, "lo": -2, "hi": 0.1, "n": 5})
    print("[XONG] kiểm thử đạt: đọc tên cấu hình, mốc, khác một nút, ý nghĩa thống kê")


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="lenh", required=True)
    u = sub.add_parser("ung-vien", help="Chọn audio mẫu ứng viên từ train -> speakers_uv1.tsv, speakers_uv2.tsv")
    u.add_argument("--data", default="E:/Research/Matcha-TTS/data/da_giong_v2b")
    u.add_argument("--speakers-demo", default=str(HERE.parent / "data/matcha/ct/speakers_demo_ct.tsv"))
    u.add_argument("--bo-thu", default=str(HERE / "bo_thu.tsv"))
    u.add_argument("--ids", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    u.add_argument("--out-dir", default=str(HERE.parent / "data/matcha/ct"))
    for ten in ("giai-doan-1", "giai-doan-2"):
        g = sub.add_parser(ten)
        g.add_argument("--listen", required=True)
        g.add_argument("--bao-cao-dir", required=True, help="Nơi do_de_cuong.py --bao-cao-dir ghi chi_tiet.tsv")
        g.add_argument("--ckpt-ten", required=True, help="Tên checkpoint trong tên thư mục, vd. ct_abc_step019999")
        g.add_argument("--t-moc", type=float, default=0.3, help="Temperature của cấu hình mốc")
        g.add_argument("--speakers-sinh", required=True, help="speakers.tsv dùng khi sinh ID + audio mẫu (cột audio_mau)")
        g.add_argument("--ngung-db", type=float, default=25.0)
        g.add_argument("--ngung-min", type=float, default=0.2)
        if ten == "giai-doan-2":
            g.add_argument("--ckpt", default="runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt",
                           help="Ghi vào cau_hinh_web.json")
            g.add_argument("--goc-cuc-bo", default="E:/Research/Matcha-TTS",
                           help="Thư mục gốc Matcha-TTS trên máy chạy web: đường dẫn audio mẫu trong speakers_web.tsv")
            g.add_argument("--cau-moi-giong", type=int, default=3, help="Số cặp nghe A/B mỗi giọng")
            g.add_argument("--seed", type=int, default=0)
    sub.add_parser("tu-kiem")
    a = ap.parse_args()
    {"ung-vien": cmd_ung_vien, "giai-doan-1": cmd_giai_doan_1, "giai-doan-2": cmd_giai_doan_2,
     "tu-kiem": lambda _a: tu_kiem()}[a.lenh](a)


if __name__ == "__main__":
    main()
