#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Nhãn 2b (docs/KE_HOACH_KHOA_LUAN.md mục 3.7, mục 2b; giai đoạn B, bước B6): mức cao độ, dải cao độ và năng lượng của từng
âm tiết trên audio thật của dữ liệu dự án, theo ranh giới âm tiết MAS (tools_vi/can_chinh_mas.py, cột am_tiet). Các hàm đo
(f0_praat, db_khung, do_am_tiet, nhan_cau) dùng lại lúc sinh hai lượt của 2b (đo lượt 1) và khi đo "khớp điều khiển". Chạy
từ thư mục gốc Matcha-TTS có overlay (máy nhà: E:/Research/Final/_demo_moi, env matcha_demo có praat-parselmouth 0.4.5);
chỉ cần CPU.

  python tools_vi/nhan_2b.py --mas E:/Research/Final/data/matcha/giai_doan_b/mas --p3 E:/Research/Matcha-TTS/data/p3 \
      --doan E:/Research/Matcha-TTS/data/doan_ngan --goc E:/Research/Matcha-TTS

Định nghĩa (âm tiết = một từ IPA; khoảng [a, b) khung mel, đã bỏ khung lặng hai đầu như cột am_tiet):
  F0          Praat (parselmouth), bước 5 ms, hai lượt như do_de_cuong.py: lượt 1 sàn 60, trần 700 Hz trên tối đa 150 clip
              train rải đều của mỗi ID; lượt 2 sàn max(40; 0,75·q25), trần min(900; 1,5·q75) của ID đó. Nửa cung so với
              100 Hz. ID là ID train sau khi tách (dung_filelist_p3.py: 7, 8 riêng).
  muc         trung vị nửa cung các khung F0 hữu thanh trong âm tiết, trừ "mức của giọng" = trung vị muc thô của mọi âm
              tiết có nhãn trong các clip train của ID đó
  dai         p90 − p10 nửa cung các khung F0 hữu thanh trong âm tiết
  nang_luong  trung bình dB năng lượng khung (0–8 kHz, tính từ mel log như can_chinh_mas.khung_lang) trong âm tiết, trừ
              trung bình dB của mọi khung thuộc các âm tiết không dài quá 0,6 s của câu (đoạn ngắn: của chính đoạn)
  Không nhãn (cả ba để trống, cờ "có nhãn" = 0): âm tiết dài hơn 0,6 s (MAS dồn hơi thở, tiếng ồn đầu clip vào âm tiết),
  hoặc có ít hơn 10 khung F0 hữu thanh (50 ms), hoặc dưới 30 % số khung F0 của âm tiết hữu thanh (thanh ngã, nặng bị thanh
  quản hóa, ...), hoặc dải hơn 12 nửa cung (một quãng tám: Praat bắt nhầm quãng tám; thử 280 clip: 0,2–2,3 % âm tiết, nhiều
  nhất ở ngã, hỏi).
Đoạn ngắn (matcha_prep/cat_doan_ngan.py) lấy nhãn từ clip gốc (âm tiết j0..j1); năng lượng tính lại so với trung bình đoạn.

Thẻ của 2b (thong_tin.json, theo ID và theo thanh, chỉ từ clip train). Thanh đọc từ ký hiệu thanh trong từ IPA (2 huyền,
ɜ sắc, 4 hỏi, 5 ngã, 6 nặng, không có = ngang; từ có hơn một ký hiệu = "khac", không tính). Tính trong từng thanh, vì mức,
dải và độ dài phụ thuộc thanh (sắc, ngã dải rộng sẵn): Δ của một âm tiết thanh ngang không lấy từ âm tiết thanh ngã.
  độ nổi bật  trung bình z-score bền (trung vị, 1,4826·MAD; trong ID và thanh) của ba dấu hiệu nhấn: log độ dài, muc,
              nang_luong. Dải không dùng để chọn: dải trong một âm tiết nhiễu (bắt F0, chỗ chuyển âm tiết), chọn theo nó là
              chọn trúng nhiễu (thử 280 clip: Δ dải thanh ngang tới +6 nửa cung). Bỏ âm tiết đầu câu, cuối câu, âm tiết
              mang dấu câu và âm tiết ngay sau dấu câu (kéo dài cuối cụm, mức đầu câu không phải là nhấn)
  delta_nhan  trung bình của 10 % âm tiết nổi bật nhất trừ trung bình các âm tiết có độ nổi bật ở phân vị 45–55, cho cả bốn
              đại lượng (dải: mức đi kèm; độ dài ghi thêm thành tỉ lệ)
  chan        p95 của |giá trị − trung vị| trên mọi âm tiết có nhãn của ID và thanh (độ dài: của log độ dài): mức chặn Δ

Kết quả trong --out (mặc định <p3>/nhan_2b):
  tho.tsv        số đo thô từng clip train + val, ghi dần: chạy lại bỏ qua clip đã có, nên Ctrl+C không mất gì
  nhan.tsv       cột wav (như filelist), id, spk, so_tu, muc, dai, nang_luong, khung; bốn cột cuối mỗi cột một số cho mỗi
                 từ IPA, cách nhau dấu cách ("nan" = không nhãn; khung = số khung mel của âm tiết). Gồm mọi wav của
                 du_an.txt (clip cũ và đoạn ngắn) và val.txt
  thong_tin.json ngưỡng, sàn/trần F0 và mức của giọng theo ID, tỉ lệ có nhãn, phân bố, delta_nhan, chan, md5
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # như can_chinh_mas.py: import matcha, tools_vi từ cây này

from tools_vi.gta_mel import HOP, SR  # noqa: E402

TAO_BOI = "tools_vi/nhan_2b.py"
HOP_S = HOP / SR                 # giây mỗi khung mel
F0_BUOC = 0.005                  # bước khung F0 của Praat (giây), như do_de_cuong.py
SAN_TRAN_1 = (60.0, 700.0)       # lượt 1, như do_de_cuong.py
MAU_LUOT_1 = 150                 # số clip train rải đều mỗi ID cho lượt 1
HUU_THANH_MIN = 10               # khung F0 hữu thanh tối thiểu (50 ms)
HUU_THANH_TY_LE = 0.30           # tỉ lệ khung F0 hữu thanh tối thiểu trong âm tiết
AM_TIET_MAX = 0.6                # giây; dài hơn = không nhãn, không tính vào trung bình năng lượng
DAI_MAX = 12.0                   # nửa cung; dải lớn hơn = lỗi quãng tám, không nhãn
DAU_HIEU_NHAN = ["do_dai", "muc", "nang_luong"]   # độ nổi bật (dải không dùng để chọn)
TOP_NOI_BAT = 0.10               # delta_nhan: 10 % nổi bật nhất ...
TRUNG_VI = (0.45, 0.55)          # ... so với các âm tiết ở phân vị 45–55 của độ nổi bật
P_CHAN = 95
DAU = ",;:.!?…"                  # dấu câu dính kèm từ IPA (như can_chinh_mas.DAU)
THANH_IPA = {"2": "huyền", "ɜ": "sắc", "4": "hỏi", "5": "ngã", "6": "nặng"}   # ký hiệu thanh của espeak vi trong IPA
THANH = ["ngang", "huyền", "sắc", "hỏi", "ngã", "nặng"]
COT_THO = ["id", "spk", "so_khung", "san", "tran", "muc_tho", "dai", "nl_tho", "khung", "huu_thanh", "f0_khung"]
COT_NHAN = ["wav", "id", "spk", "so_tu", "muc", "dai", "nang_luong", "khung"]
DAI_LUONG = ["do_dai", "muc", "dai", "nang_luong"]


# ------------------------------------------------------------------ đo (dùng chung với lúc sinh hai lượt)

def f0_praat(x: np.ndarray, sr: int, san: float, tran: float) -> tuple[np.ndarray, np.ndarray]:
    """(thời điểm khung F0 (giây), F0 theo nửa cung so với 100 Hz; NaN = vô thanh), như do_de_cuong.f0_praat."""
    import parselmouth
    p = parselmouth.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=sr).to_pitch(
        time_step=F0_BUOC, pitch_floor=san, pitch_ceiling=tran)
    f = p.selected_array["frequency"]
    with np.errstate(divide="ignore", invalid="ignore"):
        st = np.where(f > 0, 12 * np.log2(f / 100.0), np.nan)
    return np.asarray(p.xs()), st


def san_tran(st: np.ndarray) -> tuple[float, float]:
    """Sàn, trần F0 (Hz) của lượt 2 từ F0 lượt 1 (nửa cung, đã bỏ NaN), như do_de_cuong.py."""
    hz = 100 * 2 ** (np.asarray(st, dtype=np.float64) / 12)
    q25, q75 = np.percentile(hz, [25, 75])
    return max(40.0, 0.75 * q25), min(900.0, 1.5 * q75)


def db_khung(mel) -> np.ndarray:
    """dB năng lượng 0–8 kHz của từng khung, từ mel log CHƯA chuẩn hóa [80, T] (như can_chinh_mas.khung_lang)."""
    from scipy.special import logsumexp
    m = mel.double().cpu().numpy() if hasattr(mel, "cpu") else np.asarray(mel, dtype=np.float64)
    return 10.0 * logsumexp(2.0 * m, axis=0) / math.log(10.0)


def do_am_tiet(t: np.ndarray, st: np.ndarray, db: np.ndarray, spans) -> dict[str, np.ndarray]:
    """Số đo thô từng âm tiết [(a, b)) khung mel: muc_tho (trung vị nửa cung hữu thanh), dai (p90 − p10), nl_tho (dB trung
    bình), khung (số khung mel), huu_thanh (số khung F0 hữu thanh), f0_khung (số khung F0 trong âm tiết)."""
    n = len(spans)
    out = {k: np.full(n, np.nan) for k in ("muc_tho", "dai", "nl_tho")}
    for k in ("khung", "huu_thanh", "f0_khung"):
        out[k] = np.zeros(n, dtype=np.int64)
    for i, (a, b) in enumerate(spans):
        out["khung"][i] = b - a
        out["nl_tho"][i] = float(np.mean(db[a:b]))
        i0, i1 = np.searchsorted(t, [a * HOP_S, b * HOP_S])
        v = st[i0:i1]
        out["f0_khung"][i] = v.size
        v = v[~np.isnan(v)]
        out["huu_thanh"][i] = v.size
        if v.size:
            out["muc_tho"][i] = float(np.median(v))
            out["dai"][i] = float(np.percentile(v, 90) - np.percentile(v, 10))
    return out


def co_nhan(d: dict) -> np.ndarray:
    """bool từng âm tiết: có nhãn (luật ở đầu file)."""
    with np.errstate(invalid="ignore"):
        dai_ok = d["dai"] <= DAI_MAX                # NaN (không khung hữu thanh) -> False
    return ((d["khung"] * HOP_S <= AM_TIET_MAX) & (d["huu_thanh"] >= HUU_THANH_MIN)
            & (d["huu_thanh"] >= HUU_THANH_TY_LE * np.maximum(d["f0_khung"], 1)) & dai_ok)


def nhan_cau(d: dict, muc_giong: float, idx=None) -> dict[str, np.ndarray]:
    """Nhãn các âm tiết idx (mặc định: cả câu) của một câu/đoạn: muc, dai, nang_luong (NaN = không nhãn), khung, co."""
    if idx is not None:
        d = {k: np.asarray(v)[idx] for k, v in d.items()}
    co = co_nhan(d)
    dung = d["khung"] * HOP_S <= AM_TIET_MAX
    w = d["khung"][dung].astype(np.float64)
    tb = float(np.sum(d["nl_tho"][dung] * w) / w.sum()) if w.sum() > 0 else math.nan
    return {"muc": np.where(co, d["muc_tho"] - muc_giong, np.nan), "dai": np.where(co, d["dai"], np.nan),
            "nang_luong": np.where(co, d["nl_tho"] - tb, np.nan), "khung": d["khung"], "co": co}


# ------------------------------------------------------------------ chạy trên dữ liệu train

def md5_file(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for khoi in iter(lambda: fh.read(1 << 20), b""):
            h.update(khoi)
    return h.hexdigest()


def doc_tsv(p: Path) -> list[dict]:
    with p.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def spans_cua(r: dict) -> list[tuple[int, int]]:
    return [tuple(int(v) for v in s.split("-")) for s in r["am_tiet"].split()]


def _khoi_tao_tien_trinh():
    import torch
    torch.set_num_threads(1)


def _f0_luot_1(viec):
    """(uid, wav) -> (uid, F0 hữu thanh nửa cung) với sàn/trần lượt 1."""
    uid, wav = viec
    x, sr = sf.read(wav, dtype="float64")
    _t, st = f0_praat(x, sr, *SAN_TRAN_1)
    return uid, st[~np.isnan(st)].astype(np.float32)


def _do_clip(viec):
    """(uid, spk, wav, so_khung, spans, san, tran) -> dòng tho.tsv"""
    from tools_vi.gta_mel import mel_that
    uid, spk, wav, so_khung, spans, san, tran = viec
    mel, n = mel_that(wav, "cpu")
    if mel.shape[-1] != so_khung or spans[-1][1] > so_khung:
        raise AssertionError(f"{uid}: mel {mel.shape[-1]} khung, MAS {so_khung} khung")
    x, sr = sf.read(wav, dtype="float64")
    t, st = f0_praat(x, sr, san, tran)
    d = do_am_tiet(t, st, db_khung(mel), spans)
    return {"id": uid, "spk": spk, "so_khung": so_khung, "san": f"{san:.1f}", "tran": f"{tran:.1f}",
            "muc_tho": " ".join(f"{v:.3f}" for v in d["muc_tho"]), "dai": " ".join(f"{v:.3f}" for v in d["dai"]),
            "nl_tho": " ".join(f"{v:.3f}" for v in d["nl_tho"]),
            **{k: " ".join(str(int(v)) for v in d[k]) for k in ("khung", "huu_thanh", "f0_khung")}}


def doc_tho(r: dict) -> dict[str, np.ndarray]:
    d = {k: np.array([float(v) for v in r[k].split()]) for k in ("muc_tho", "dai", "nl_tho")}
    d.update({k: np.array([int(v) for v in r[k].split()], dtype=np.int64) for k in ("khung", "huu_thanh", "f0_khung")})
    return d


def chay_song_song(ham, viec, so_luong, nhan_ket_qua, ten):
    t0, n = time.time(), len(viec)
    if not n:
        return
    if so_luong <= 1:
        _khoi_tao_tien_trinh()
        it = map(ham, viec)
        pool = None
    else:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(so_luong, initializer=_khoi_tao_tien_trinh)
        it = pool.imap_unordered(ham, viec, chunksize=4)
    try:
        for i, kq in enumerate(it, 1):
            nhan_ket_qua(kq)
            if i % 200 == 0 or i == n:
                dt = time.time() - t0
                print(f"  {ten} {i}/{n}  {dt:.0f} s, còn khoảng {dt / i * (n - i):.0f} s", flush=True)
    finally:
        if pool is not None:
            pool.terminate()


def rai_deu(ds: list, k: int) -> list:
    return ds if len(ds) <= k else [ds[int(i * len(ds) / k)] for i in range(k)]


def phan_vi(v, q):
    v = np.asarray(v, dtype=np.float64)
    v = v[~np.isnan(v)]
    return [round(float(x), 3) for x in np.percentile(v, q)] if v.size else []


def thanh_ipa(w: str) -> str:
    """Thanh của một từ IPA theo ký hiệu thanh; hơn một ký hiệu (từ nước ngoài nhiều âm tiết) = "khac"."""
    ma = [THANH_IPA[ch] for ch in w if ch in THANH_IPA]
    return "ngang" if not ma else ma[0] if len(ma) == 1 else "khac"


def thong_ke_the(cau: list[dict]) -> dict:
    """delta_nhan, chan theo thanh của một ID, từ nhãn các clip train (đầu file)."""
    hang = []                                       # (thanh, gần biên, log độ dài, muc, dai, nang_luong)
    for c in cau:
        n = len(c["khung"])
        gan_bien = np.zeros(n, dtype=bool)
        gan_bien[0] = gan_bien[-1] = True
        for i, w in enumerate(c["tu"]):
            if any(ch in DAU for ch in w):          # âm tiết mang dấu câu và âm tiết ngay sau dấu
                gan_bien[i] = True
                if i + 1 < n:
                    gan_bien[i + 1] = True
        log_dai = np.log(np.maximum(c["khung"], 1) * HOP_S)
        for i in np.flatnonzero(c["co"]):
            hang.append((thanh_ipa(c["tu"][i]), gan_bien[i], log_dai[i], c["muc"][i], c["dai"][i], c["nang_luong"][i]))
    th = np.array([h[0] for h in hang])
    bien = np.array([h[1] for h in hang], dtype=bool)
    X_all = np.array([h[2:] for h in hang], dtype=np.float64)
    delta, chan, so = {}, {}, {}
    for t in THANH:
        m = th == t
        chan[t] = {k: round(float(np.percentile(np.abs(X_all[m, j] - np.median(X_all[m, j])), P_CHAN)), 3)
                   for j, k in enumerate(DAI_LUONG)}
        X = X_all[m & ~bien]
        so[t] = int(X.shape[0])
        cot = [DAI_LUONG.index(k) for k in DAU_HIEU_NHAN]
        med = np.median(X[:, cot], 0)
        z = (X[:, cot] - med) / (1.4826 * np.median(np.abs(X[:, cot] - med), 0))
        nb = z.mean(1)
        tren = nb >= np.quantile(nb, 1 - TOP_NOI_BAT)
        giua = (nb >= np.quantile(nb, TRUNG_VI[0])) & (nb <= np.quantile(nb, TRUNG_VI[1]))
        d = X[tren].mean(0) - X[giua].mean(0)
        delta[t] = {k: round(float(d[j]), 3) for j, k in enumerate(DAI_LUONG)}
        delta[t]["ti_le_do_dai"] = round(float(np.exp(d[0])), 3)
    return {"delta_nhan": delta, "chan": chan, "so_am_tiet_tinh": so}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mas", required=True, help="thư mục kết quả can_chinh_mas.py (train.tsv, val.tsv)")
    ap.add_argument("--p3", required=True, help="thư mục dung_filelist_p3.py (tach_id.tsv, filelists/)")
    ap.add_argument("--doan", required=True, help="thư mục cat_doan_ngan.py (metadata.tsv)")
    ap.add_argument("--goc", required=True, help="thư mục gốc Matcha-TTS: đường dẫn wav trong filelist tính từ đây")
    ap.add_argument("--out", default=None, help="mặc định <p3>/nhan_2b")
    ap.add_argument("--so-luong", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)),
                    help="số tiến trình đo song song (mặc định min(8, số lõi − 2))")
    ap.add_argument("--gioi-han", type=int, default=0, help="chỉ đo N clip train rải đều mỗi ID (thử nhanh)")
    args = ap.parse_args()

    try:
        import parselmouth  # noqa: F401
    except ImportError:
        sys.exit("[LỖI] thiếu parselmouth (F0 bằng Praat). Cài trong môi trường này: pip install praat-parselmouth==0.4.5")
    t_bat_dau = time.time()
    mas_d, p3, goc = Path(args.mas), Path(args.p3), Path(args.goc)
    out = Path(args.out) if args.out else p3 / "nhan_2b"
    out.mkdir(parents=True, exist_ok=True)
    mas = {}
    for ten in ("train", "val"):
        for r in doc_tsv(mas_d / f"{ten}.tsv"):
            mas[r["id"]] = r
    tach = doc_tsv(p3 / "tach_id.tsv")
    clip = {r["id"]: r for r in tach if r["loai"] in ("clip", "val")}
    doan = {r["id"]: r for r in tach if r["loai"] == "doan"}
    meta_doan = {r["id"]: r for r in doc_tsv(Path(args.doan) / "metadata.tsv")}
    thieu = sorted(set(clip) - set(mas))
    if thieu:
        sys.exit(f"[LỖI] {len(thieu)} clip không có trong MAS {mas_d}: {thieu[:3]}")
    theo_id = defaultdict(list)
    for uid in sorted(clip):
        if clip[uid]["loai"] == "clip":
            theo_id[int(clip[uid]["spk"])].append(uid)
    if args.gioi_han:
        chon = {u for ds in theo_id.values() for u in rai_deu(ds, args.gioi_han)}
        chon |= {u for u in clip if clip[u]["loai"] == "val"}
        chon |= {meta_doan[u]["goc"] for u in doan if meta_doan[u]["goc"] in chon}
        clip = {u: r for u, r in clip.items() if u in chon}
        doan = {u: r for u, r in doan.items() if meta_doan[u]["goc"] in chon}
        theo_id = defaultdict(list, {s: [u for u in ds if u in chon] for s, ds in theo_id.items()})

    # ---- cấu hình: chạy tiếp vào thư mục cũ chỉ khi cùng ngưỡng đo, cùng MAS và cùng tách ID
    cfg = {"tao_boi": TAO_BOI, "f0_buoc": F0_BUOC, "san_tran_luot_1": list(SAN_TRAN_1), "mau_luot_1": MAU_LUOT_1,
           "md5_mas_train": md5_file(mas_d / "train.tsv"), "md5_mas_val": md5_file(mas_d / "val.tsv"),
           "md5_tach_id": md5_file(p3 / "tach_id.tsv"), "gioi_han": args.gioi_han}
    p_cfg = out / "cau_hinh.json"
    if p_cfg.is_file():
        cu = json.loads(p_cfg.read_text(encoding="utf-8"))
        khac = {k: (cu.get(k), v) for k, v in cfg.items() if k != "san_tran" and cu.get(k) != v}
        if khac:
            sys.exit(f"[LỖI] {out} đã có kết quả với cấu hình khác {khac}: chọn --out khác hoặc xóa thư mục đó")
        cfg["san_tran"] = {int(k): tuple(v) for k, v in cu["san_tran"].items()}

    # ---- lượt 1: sàn/trần F0 theo ID
    if "san_tran" not in cfg:
        print(f"[1/3] F0 lượt 1 (sàn/trần theo ID), tối đa {MAU_LUOT_1} clip mỗi ID, {args.so_luong} tiến trình")
        viec = [(u, str(goc / clip[u]["wav"])) for ds in theo_id.values() for u in rai_deu(ds, MAU_LUOT_1)]
        f0 = {}
        chay_song_song(_f0_luot_1, viec, args.so_luong, lambda kq: f0.__setitem__(kq[0], kq[1]), "lượt 1")
        cfg["san_tran"] = {s: tuple(round(v, 1) for v in san_tran(np.concatenate([f0[u] for u in rai_deu(ds, MAU_LUOT_1)])))
                           for s, ds in sorted(theo_id.items())}
        p_cfg.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    st_ = cfg["san_tran"]
    print(f"  sàn/trần F0 (Hz) theo ID: {st_}")

    # ---- lượt 2: số đo thô từng clip train + val
    p_tho = out / "tho.tsv"
    co_san = {}
    if p_tho.is_file():
        hong = 0
        for r in doc_tsv(p_tho):
            try:                                    # dòng ghi dở khi bị Ctrl+C: bỏ, đo lại
                d = doc_tho(r)
                ok = len({len(v) for v in d.values()}) == 1 and r["id"] in clip
            except (AttributeError, KeyError, ValueError):
                ok = False
            if ok:
                co_san[r["id"]] = r
            else:
                hong += 1
        if hong or not p_tho.read_bytes().endswith(b"\n"):     # dòng cuối thiếu xuống dòng: ghi tiếp sẽ dính dòng
            print(f"  bỏ {hong} dòng hỏng hoặc thừa trong {p_tho.name}, ghi lại file")
            with p_tho.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=COT_THO, delimiter="\t", quoting=csv.QUOTE_NONE, lineterminator="\n")
                w.writeheader()
                w.writerows(co_san.values())
    con = [u for u in sorted(clip) if u not in co_san]
    print(f"[2/3] đo {len(con)} clip (đã có {len(co_san)}), {args.so_luong} tiến trình")
    moi = not p_tho.is_file()
    with p_tho.open("a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COT_THO, delimiter="\t", quoting=csv.QUOTE_NONE, lineterminator="\n")
        if moi:
            w.writeheader()

        def ghi(row):
            w.writerow(row)
            fh.flush()
            co_san[row["id"]] = row

        sp = {u: int(clip[u]["spk"]) for u in clip}
        viec = [(u, sp[u], str(goc / clip[u]["wav"]), int(mas[u]["so_khung"]), spans_cua(mas[u]), *st_[sp[u]])
                for u in con]
        chay_song_song(_do_clip, viec, args.so_luong, ghi, "lượt 2")

    # ---- nhãn
    print("[3/3] nhãn")
    tho = {u: doc_tho(co_san[u]) for u in clip}
    for u in clip:
        if len(tho[u]["khung"]) != len(mas[u]["ipa"].split(" ")):
            raise AssertionError(f"{u}: {len(tho[u]['khung'])} âm tiết đo, IPA có {len(mas[u]['ipa'].split(' '))} từ")
    muc_giong = {}
    for s, ds in sorted(theo_id.items()):
        v = np.concatenate([tho[u]["muc_tho"][co_nhan(tho[u])] for u in ds])
        muc_giong[s] = round(float(np.median(v)), 3)
    dong, cau_train = [], defaultdict(list)
    for u in sorted(clip):
        r = clip[u]
        n = nhan_cau(tho[u], muc_giong[int(r["spk"])])
        dong.append((r["wav"], u, int(r["spk"]), n))
        if r["loai"] == "clip":
            cau_train[int(r["spk"])].append({**n, "tu": mas[u]["ipa"].split(" ")})
    for u in sorted(doan):
        r, m = doan[u], meta_doan[u]
        j0, j1 = int(m["j0"]), int(m["j1"])
        if len(m["ipa"].split(" ")) != j1 - j0 + 1:
            raise AssertionError(f"{u}: IPA đoạn có {len(m['ipa'].split(' '))} từ, j0..j1 = {j1 - j0 + 1}")
        if int(clip[m["goc"]]["spk"]) != int(r["spk"]):
            raise AssertionError(f"{u}: ID {r['spk']} khác clip gốc {m['goc']}")
        dong.append((r["wav"], u, int(r["spk"]), nhan_cau(tho[m["goc"]], muc_giong[int(r["spk"])],
                                                          np.arange(j0, j1 + 1))))

    def so(v):
        return " ".join("nan" if np.isnan(x) else f"{x:.2f}" for x in v)

    p_nhan = out / "nhan.tsv"
    with p_nhan.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COT_NHAN, delimiter="\t", quoting=csv.QUOTE_NONE, lineterminator="\n")
        w.writeheader()
        for wav, u, s, n in dong:
            w.writerow({"wav": wav, "id": u, "spk": s, "so_tu": len(n["khung"]), "muc": so(n["muc"]), "dai": so(n["dai"]),
                        "nang_luong": so(n["nang_luong"]), "khung": " ".join(str(int(k)) for k in n["khung"])})

    # ---- thống kê theo ID (clip train)
    bang = {}
    for s, cs in sorted(cau_train.items()):
        co = np.concatenate([c["co"] for c in cs])
        khung = np.concatenate([c["khung"] for c in cs])
        tk = {"clip": len(cs), "am_tiet": int(co.size), "ty_le_co_nhan": round(float(co.mean()), 4),
              "ty_le_qua_dai": round(float(np.mean(khung * HOP_S > AM_TIET_MAX)), 4),
              "san_tran_hz": list(st_[s]), "muc_giong_nua_cung": muc_giong[s]}
        for k in ("muc", "dai", "nang_luong"):
            tk[f"{k}_p5_p50_p95"] = phan_vi(np.concatenate([c[k] for c in cs]), [5, 50, 95])
        tk.update(thong_ke_the(cs))
        bang[s] = tk
    tt = {**cfg, "nguong": {"huu_thanh_min": HUU_THANH_MIN, "huu_thanh_ty_le": HUU_THANH_TY_LE,
                            "am_tiet_max_s": AM_TIET_MAX, "dai_max": DAI_MAX, "dau_hieu_nhan": DAU_HIEU_NHAN,
                            "top_noi_bat": TOP_NOI_BAT, "trung_vi": TRUNG_VI, "p_chan": P_CHAN},
          "dong_nhan": len(dong), "dong_theo_loai": {"clip": sum(clip[u]["loai"] == "clip" for u in clip),
                                                      "val": sum(clip[u]["loai"] == "val" for u in clip),
                                                      "doan": len(doan)},
          "md5_nhan": md5_file(p_nhan), "theo_id": bang}
    (out / "thong_tin.json").write_text(json.dumps(tt, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"{'ID':>3} {'clip':>5} {'âm tiết':>8} {'có nhãn':>8} {'>0,6s':>6} {'sàn-trần Hz':>12} {'mức giọng':>9} "
          f"{'dải p50':>7}")
    for s, tk in bang.items():
        print(f"{s:>3} {tk['clip']:>5} {tk['am_tiet']:>8} {100 * tk['ty_le_co_nhan']:>7.1f}% "
              f"{100 * tk['ty_le_qua_dai']:>5.2f}% {tk['san_tran_hz'][0]:>5.0f}-{tk['san_tran_hz'][1]:<6.0f} "
              f"{tk['muc_giong_nua_cung']:>9.2f} {tk['dai_p5_p50_p95'][1]:>7.2f}")
    print("Δ của thẻ [nhấn] theo thanh (độ dài x, mức, dải nửa cung, năng lượng dB):")
    print(f"{'ID':>3}  " + "  ".join(f"{t:^22}" for t in THANH))
    for s, tk in bang.items():
        print(f"{s:>3}  " + "  ".join(f"x{d['ti_le_do_dai']:.2f} {d['muc']:+.1f} {d['dai']:+.1f} {d['nang_luong']:+.1f}"
                                      .center(22) for d in (tk["delta_nhan"][t] for t in THANH)))
    print(f"nhan.tsv: {len(dong)} dòng ({tt['dong_theo_loai']}), md5 {tt['md5_nhan']} -> {out}")
    print(f"xong sau {time.time() - t_bat_dau:.0f} s")


if __name__ == "__main__":
    main()
