#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bảng chỉ số đánh giá theo đề cương khóa luận (mục "c. Chỉ số đánh giá") cho mọi cấu hình trong một thư mục do
tools_vi/synth_checkpoints.py sinh ra (--filelist ... --copy-synth). Cần GPU (ASR, ECAPA, UTMOS, căn chỉnh). Chạy trong môi
trường ASR (máy này: conda env danh_gia; máy thuê: ~/asr) có thêm praat-parselmouth. Thường gọi qua do_de_cuong.sh.

  python matcha_prep/do_de_cuong.py --listen do_de_cuong/val_ct --data E:/Research/Matcha-TTS/data/da_giong_v2b
  python matcha_prep/do_de_cuong.py --tu-kiem          # kiểm thử các hàm tính toán, không nạp mô hình nào

Đầu vào: <listen>/_goc/<id>.wav (audio thật), <listen>/_vocoder/<id>.wav (mel thật -> HiFi-GAN), <listen>/<cấu hình>/<id>.wav,
<listen>/index.tsv (RTF); --data: metadata.tsv (id, spk, ten, text_norm); --speakers: phong_cach của từng ID.

Chỉ số (mọi chỉ số kèm giá trị trên audio thật `_goc`, và mel thật -> HiFi-GAN `_vocoder` làm mốc trần của vocoder):
  Độ dễ hiểu      CER, WER (%): PhoWhisper-large; văn bản gốc (text_norm) và transcript chuẩn hóa như nhau (như danh_gia.py:
                  p5_build.normalize_text rồi p4_filter). Tiếng Việt mỗi từ là một âm tiết nên WER = tỉ lệ lỗi âm tiết (cột
                  SER của danh_gia.py). Trung bình theo câu.
  Thanh điệu      F0-RMSE theo âm tiết (nửa cung). Ranh giới âm tiết: căn văn bản với audio bằng bộ căn chỉnh CTC đa ngữ MMS
                  (torchaudio.pipelines.MMS_FA, chữ bỏ dấu), cùng một công cụ cho audio thật và mọi cấu hình. CTC thường cắt
                  đuôi âm tiết sớm, nên âm tiết i kéo từ điểm bắt đầu của nó tới điểm bắt đầu âm tiết i+1, dừng ở chỗ lặng
                  >= 50 ms đầu tiên sau điểm kết thúc CTC. F0: Praat (parselmouth), hai lượt: lượt 2 dùng sàn 0,75·q25 và
                  trần 1,5·q75 F0 của giọng trên audio thật. Lấy 10 điểm cách đều trong âm tiết, đổi ra nửa cung so với F0
                  trung bình của giọng (tính riêng cho từng nguồn: audio thật, từng cấu hình, nên chỉ đo dáng đường cao độ,
                  không phạt lệch âm vực chung), so với audio thật cùng câu tại các điểm cả hai đều hữu thanh. RMSE từng âm
                  tiết (cần >= 3 điểm), trung bình theo câu; tách theo thanh và theo phong cách.
  Độ giống giọng  cosine ECAPA (speechbrain/spkrec-ecapa-voxceleb) với audio thật cùng câu. Không lẫn giọng: nhận dạng giọng
                  = tâm gần nhất trong các tâm dựng từ audio thật của tập này (tâm của giọng đích bỏ chính câu đó).
  Độ tự nhiên     UTMOS (utmos22_strong, SpeechMOS v1.2.0), học trên tiếng Anh: chỉ để so tương đối.
  Phong cách      độ chính xác phân loại phong cách: hồi quy logistic (cân bằng lớp) trên 11 đặc trưng nhịp và cao độ
                  không phụ thuộc âm vực (tốc độ, khoảng ngừng, biên độ và độ biến thiên F0 theo nửa cung, nPVI, độ dao động
                  độ dài và năng lượng âm tiết). Hai cách học:
                  --pc-hoc <filelist>: học một lần trên audio thật của các câu TRAIN trong filelist (cùng các giọng của tập
                  đo), rồi phân loại câu val thật (trần của phép đo) và câu sinh. Đo "câu sinh có giữ cách đọc của phong cách
                  như audio thật của chính các giọng đó không". Dùng khi mỗi phong cách có ít giọng (Clean12: 2 giọng mỗi
                  phong cách, loại trừ theo người nói chỉ còn 1 giọng mỗi lớp để học, audio thật chỉ đạt 18,8 %).
                  Không có --pc-hoc: kiểm định chéo loại trừ theo người nói như trước (câu của giọng s, thật hoặc sinh, được
                  phân loại bởi mô hình học trên audio thật val của các giọng khác).
  Nhịp điệu       tốc độ đọc (âm tiết / giây, từ đầu âm tiết đầu tới cuối âm tiết cuối theo căn chỉnh), tỉ lệ độ dài (cùng
                  đoạn đó, sinh / thật cùng câu), số khoảng ngừng và độ dài trung bình (lặng >= 0,2 s bên trong câu, như
                  danh_gia.py), "ngừng sinh/thật" = tổng số ngừng câu sinh / câu thật cùng câu.
  Tốc độ sinh     RTF trung vị (index.tsv, gồm vocoder), trên máy đã sinh.
Không có trong script: SMOS, MOS, MOS phong cách (khảo sát nghe).

Kết quả: <listen>/de_cuong/bao_cao.md, chi_tiet.tsv (từng câu), am_tiet.tsv (từng âm tiết); bộ nhớ đệm dac_trung.jsonl
(ASR, ECAPA, UTMOS, căn chỉnh): chạy lại chỉ tính phần mới. Đổi mô hình ASR thì xóa dac_trung.jsonl.
"""
import argparse
import csv
import fnmatch
import hashlib
import json
import math
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

THANH = {"\u0300": "huyền", "\u0301": "sắc", "\u0309": "hỏi", "\u0303": "ngã", "\u0323": "nặng"}
THU_TU_THANH = ["ngang", "huyền", "sắc", "hỏi", "ngã", "nặng"]
SO_DIEM = 10              # điểm F0 mỗi âm tiết (đề cương)
HOP_NL = 0.01             # khung năng lượng 10 ms (như danh_gia.khoang_ngung_x)
LANG_CAT = 0.05           # chỗ lặng ngắn nhất để cắt đuôi âm tiết (giây)
F0_BUOC = 0.005           # bước khung F0 của Praat (giây)
DAC_TRUNG_PC = ["toc_do", "toc_do_phat_am", "ngung_moi_am_tiet", "ngung_tb", "ty_le_lang", "bien_do_f0", "do_lech_f0",
                "van_toc_f0", "npvi", "lech_log_dai", "lech_nang_luong"]
TEN_DT = {"toc_do": "tốc độ đọc (âm tiết/s)", "toc_do_phat_am": "tốc độ phát âm, bỏ ngừng (âm tiết/s)",
          "ngung_moi_am_tiet": "số ngừng / âm tiết", "ngung_tb": "độ dài ngừng TB (s)", "ty_le_lang": "tỉ lệ thời gian ngừng",
          "bien_do_f0": "biên độ F0 p10–p90 (nửa cung)", "do_lech_f0": "độ lệch chuẩn F0 (nửa cung)",
          "van_toc_f0": "|ΔF0| TB (nửa cung/s)", "npvi": "nPVI độ dài âm tiết", "lech_log_dai": "độ lệch log độ dài âm tiết",
          "lech_nang_luong": "độ lệch năng lượng âm tiết (dB)"}


# ------------------------------------------------------------------ văn bản

def am_tiet(text: str) -> list[str]:
    """Âm tiết của văn bản đã chuẩn hóa (bỏ dấu câu)."""
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text.lower()))


def thanh_cua(s: str) -> str:
    for ch in unicodedata.normalize("NFD", s):
        if ch in THANH:
            return THANH[ch]
    return "ngang"


def bo_dau(s: str) -> str:
    """Chữ cho bộ căn chỉnh MMS (a–z và '): bỏ mọi dấu, đ -> d."""
    d = unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
    return re.sub(r"[^a-z']", "", "".join(c for c in d if unicodedata.category(c) != "Mn"))


# ------------------------------------------------------------------ âm thanh (CPU)

def muc_db(x: np.ndarray, sr: int) -> np.ndarray:
    hop = int(HOP_NL * sr)
    n = len(x) // hop
    return 20 * np.log10(np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9) if n else np.zeros(0)


def mat_lang(db: np.ndarray, nguong_db: float) -> np.ndarray:
    return db < np.percentile(db, 99) - nguong_db if db.size else np.zeros(0, bool)


def khoang_am_tiet(spans: list, lang: np.ndarray) -> list[tuple[float, float]]:
    """spans: [[bắt đầu, kết thúc]] (giây) theo CTC; lang: mặt nạ lặng khung 10 ms. Âm tiết i = [bắt đầu i, bắt đầu i+1),
    dừng ở chỗ lặng >= LANG_CAT đầu tiên sau điểm kết thúc CTC; âm tiết cuối kéo tối đa 0,3 s sau điểm kết thúc CTC."""
    k = max(1, int(round(LANG_CAT / HOP_NL)))
    out = []
    for i, (a, e) in enumerate(spans):
        e = max(e, a + HOP_NL)
        b = max(spans[i + 1][0] if i + 1 < len(spans) else e + 0.3, e)
        j0, j1 = int(e / HOP_NL), min(int(math.ceil(b / HOP_NL)), len(lang))
        run = 0
        for j in range(j0, j1):
            run = run + 1 if lang[j] else 0
            if run >= k:
                b = max(e, (j - k + 1) * HOP_NL)
                break
        out.append((float(a), float(b)))
    return out


def diem_f0(t: np.ndarray, st: np.ndarray, a: float, b: float) -> np.ndarray:
    """SO_DIEM điểm cách đều trong [a, b]: giá trị nửa cung tại khung F0 gần nhất (NaN nếu vô thanh)."""
    if len(t) < 2:
        return np.full(SO_DIEM, np.nan)
    tk = a + (np.arange(SO_DIEM) + 0.5) / SO_DIEM * (b - a)
    idx = np.clip(np.round((tk - t[0]) / (t[1] - t[0])).astype(int), 0, len(t) - 1)
    return st[idx]


def rmse_am_tiet(p_sinh: np.ndarray, p_that: np.ndarray, toi_thieu: int = 3) -> float:
    d = p_sinh - p_that
    d = d[~np.isnan(d)]
    return float(np.sqrt(np.mean(d ** 2))) if d.size >= toi_thieu else math.nan


def doc_mono(path) -> tuple[np.ndarray, int]:
    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    return x.mean(1), sr


def f0_praat(x: np.ndarray, sr: int, san: float, tran: float) -> tuple[np.ndarray, np.ndarray]:
    """(thời điểm khung, F0 theo nửa cung so với 100 Hz; NaN = vô thanh)."""
    import parselmouth
    p = parselmouth.Sound(x, sampling_frequency=sr).to_pitch(time_step=F0_BUOC, pitch_floor=san, pitch_ceiling=tran)
    f = p.selected_array["frequency"]
    with np.errstate(divide="ignore", invalid="ignore"):
        st = np.where(f > 0, 12 * np.log2(f / 100.0), np.nan)
    return np.asarray(p.xs()), st


def npvi(d: np.ndarray) -> float:
    if d.size < 2:
        return math.nan
    return float(100 * np.mean(np.abs(d[1:] - d[:-1]) / ((d[1:] + d[:-1]) / 2)))


def dac_trung_phong_cach(kh: list, t: np.ndarray, st: np.ndarray, db: np.ndarray, ngung_so: int,
                         ngung_giay: float) -> dict:
    """Đặc trưng không phụ thuộc âm vực của một câu (kh: khoảng âm tiết đã căn chỉnh)."""
    a0, b1 = kh[0][0], kh[-1][1]
    span = max(b1 - a0, 1e-3)
    n = len(kh)
    m = (t >= a0) & (t <= b1)
    v = st[m]
    v = v[~np.isnan(v)]
    dv = np.diff(st[m])
    dv = dv[~np.isnan(dv)]
    dai = np.array([max(b - a, 1e-3) for a, b in kh])
    nl = []
    for a, b in kh:
        seg = db[int(a / HOP_NL): max(int(a / HOP_NL) + 1, int(b / HOP_NL))]
        if seg.size:
            nl.append(10 * np.log10(np.mean(10 ** (seg / 10)) + 1e-12))
    return {
        "toc_do": n / span,
        "toc_do_phat_am": n / max(span - ngung_giay, 1e-3),
        "ngung_moi_am_tiet": ngung_so / n,
        "ngung_tb": ngung_giay / ngung_so if ngung_so else 0.0,
        "ty_le_lang": ngung_giay / span,
        "bien_do_f0": float(np.percentile(v, 90) - np.percentile(v, 10)) if v.size >= 20 else math.nan,
        "do_lech_f0": float(np.std(v)) if v.size >= 20 else math.nan,
        "van_toc_f0": float(np.mean(np.abs(dv)) / F0_BUOC) if dv.size >= 20 else math.nan,
        "npvi": npvi(dai),
        "lech_log_dai": float(np.std(np.log(dai))),
        "lech_nang_luong": float(np.std(nl)) if len(nl) >= 2 else math.nan,
    }


# ------------------------------------------------------------------ phân loại phong cách

def hoc_logistic(X: np.ndarray, y: np.ndarray, k: int, lam: float = 1.0):
    """Hồi quy logistic đa lớp, L2 (như sklearn C = 1), trọng số cân bằng lớp. X đã chuẩn hóa."""
    from scipy.optimize import minimize
    n, d = X.shape
    Y = np.eye(k)[y]
    dem = np.bincount(y, minlength=k).astype(float)
    w_mau = (n / (k * np.maximum(dem, 1)))[y]

    def f(w):
        W, b = w[: d * k].reshape(d, k), w[d * k:]
        Z = X @ W + b
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(1, keepdims=True)
        loss = -np.sum(w_mau * np.sum(Y * np.log(P + 1e-12), 1)) / n + 0.5 * lam * np.sum(W ** 2) / n
        G = (P - Y) * w_mau[:, None] / n
        return loss, np.concatenate([(X.T @ G + lam * W / n).ravel(), G.sum(0)])

    r = minimize(f, np.zeros(d * k + k), jac=True, method="L-BFGS-B")
    return r.x[: d * k].reshape(d, k), r.x[d * k:]


def phan_loai_loso(mau: list[dict], lop: list[str]) -> dict:
    """mau: [{"spk", "pc", "that" (bool, học được), "x" (vector)}]. Mỗi giọng s: học trên mẫu thật của các giọng khác,
    đoán mọi mẫu của s. Trả về {chỉ số mẫu: lớp đoán}; giọng mà phần còn lại thiếu lớp thì bỏ."""
    k = len(lop)
    idx_lop = {c: i for i, c in enumerate(lop)}
    doan = {}
    for s in sorted({m["spk"] for m in mau}):
        hoc = [m for m in mau if m["that"] and m["spk"] != s]
        if len({m["pc"] for m in hoc}) < k:
            continue
        X = np.array([m["x"] for m in hoc], dtype=float)
        tb = np.nanmean(X, 0)
        X = np.where(np.isnan(X), tb, X)
        lc = X.std(0)
        lc[lc == 0] = 1.0
        W, b = hoc_logistic((X - tb) / lc, np.array([idx_lop[m["pc"]] for m in hoc]), k)
        for i, m in enumerate(mau):
            if m["spk"] == s:
                x = np.asarray(m["x"], dtype=float)
                x = np.where(np.isnan(x), tb, x)
                doan[i] = lop[int(np.argmax(((x - tb) / lc) @ W + b))]
    return doan


def phan_loai_hoc_rieng(mau_hoc: list[dict], mau: list[dict], lop: list[str]) -> dict:
    """--pc-hoc: học MỘT lần trên mau_hoc (audio thật của câu train, [{"pc", "x"}]), chuẩn hóa theo thống kê của mau_hoc,
    rồi đoán mọi mẫu của mau (câu val thật và câu sinh). Trả về {chỉ số mẫu trong mau: lớp đoán}."""
    k = len(lop)
    idx_lop = {c: i for i, c in enumerate(lop)}
    hoc = [m for m in mau_hoc if m["pc"] in idx_lop]
    if len({m["pc"] for m in hoc}) < k:
        raise SystemExit(f"[LỖI] --pc-hoc thiếu lớp: có {sorted({m['pc'] for m in hoc})}, cần {lop}")
    X = np.array([m["x"] for m in hoc], dtype=float)
    tb = np.nanmean(X, 0)
    X = np.where(np.isnan(X), tb, X)
    lc = X.std(0)
    lc[lc == 0] = 1.0
    W, b = hoc_logistic((X - tb) / lc, np.array([idx_lop[m["pc"]] for m in hoc]), k)
    doan = {}
    for i, m in enumerate(mau):
        x = np.asarray(m["x"], dtype=float)
        x = np.where(np.isnan(x), tb, x)
        doan[i] = lop[int(np.argmax(((x - tb) / lc) @ W + b))]
    return doan


def doc_pc_hoc(path: Path, data: Path, meta: dict, cot_van: str) -> list[tuple[str, int, Path]]:
    """Filelist câu train cho --pc-hoc (wav|spk|ipa, đường dẫn data/<bộ>/wavs/...) -> [(id, spk, đường dẫn wav)]. Wav lấy
    từ <data>/wavs/ (cùng cách danh_gia.py dựng tâm giọng). Câu phải có lời ở cột cot_van của metadata (để căn chỉnh)."""
    ra, thieu = [], []
    for d in path.read_text(encoding="utf-8").splitlines():
        if not d.strip():
            continue
        rel, spk = d.split("|", 2)[:2]
        p = data / "wavs" / rel.split("/wavs/", 1)[1]
        i = Path(rel).stem
        if not p.is_file() or not (meta.get(i, {}).get(cot_van) or "").strip():
            thieu.append(i)
            continue
        ra.append((i, int(spk), p))
    if thieu:
        raise SystemExit(f"[LỖI] --pc-hoc: {len(thieu)} câu thiếu wav hoặc thiếu lời ở cột {cot_van}, ví dụ {thieu[:3]}")
    return ra


# ------------------------------------------------------------------ mô hình (GPU)

def can_chinh_mms(viec: list, device: str) -> dict:
    """viec: [(path, [chữ bỏ dấu])] -> {path: [[bắt đầu, kết thúc] mỗi chữ] hoặc None nếu căn hỏng}."""
    import torch
    import torchaudio
    from danh_gia import doc_16k, giai_phong_vram
    b = torchaudio.pipelines.MMS_FA
    model = b.get_model(with_star=False).to(device).eval()
    tok, aligner = b.get_tokenizer(), b.get_aligner()
    out = {}
    for i, (p, chu) in enumerate(viec):
        try:
            x = torch.from_numpy(doc_16k(str(p)))[None].to(device)
            with torch.inference_mode():
                em, _ = model(x)
                em = torch.log_softmax(em, dim=-1)
                spans = aligner(em[0], tok(chu))
            r = x.shape[1] / em.shape[1] / 16000
            out[p] = [[round(s[0].start * r, 3), round(s[-1].end * r, 3)] for s in spans]
        except Exception as e:           # audio quá ngắn so với văn bản, v.v.: bỏ câu này ở phần thanh điệu/nhịp
            print(f"  [CĂN HỎNG] {p}: {type(e).__name__}: {str(e)[:120]}")
            out[p] = None
        if (i + 1) % 200 == 0:
            print(f"  căn chỉnh {i + 1}/{len(viec)}")
    del model
    giai_phong_vram()
    return out


# ------------------------------------------------------------------ bảng

def tb_ci(xs) -> tuple[float, float, int]:
    a = np.array([x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))], dtype=float)
    if a.size == 0:
        return math.nan, math.nan, 0
    return float(a.mean()), (float(1.96 * a.std(ddof=1) / math.sqrt(a.size)) if a.size > 1 else math.nan), int(a.size)


def f_ci(xs, nd=2, nhan=1.0) -> str:
    m, ci, n = tb_ci(xs)
    if n == 0:
        return "—"
    return f"{m * nhan:.{nd}f}" + (f" ± {ci * nhan:.{nd}f}" if not math.isnan(ci) else "")


def f_so(v, nd=2) -> str:
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


def nhan_cau_hinh(c: str) -> str:
    if c == "_goc":
        return "Audio thật (mốc)"
    if c.startswith("_vocoder"):
        them = c[len("_vocoder"):].lstrip("_")            # _vocoder_kr0.02: copy-synth với khử rè khác mặc định
        return "Mel thật → HiFi-GAN (mốc vocoder" + (f", {them})" if them else ")")
    return f"{c} ({'ID + audio mẫu' if '_idaudio' in c else 'chỉ ID'})"


def thu_tu(c: str) -> tuple:
    return (0 if c == "_goc" else 1 if c.startswith("_") else 2, c)


def tong_hop(rs: list[dict]) -> dict:
    so = sum(r["ngung_so"] for r in rs)
    giay = sum(r["ngung_giay"] for r in rs)
    cap = [r for r in rs if not math.isnan(r.get("ngung_so_goc", math.nan))]
    so_goc = sum(r["ngung_so_goc"] for r in cap)
    nd = [r["nd_dung"] for r in rs if r.get("nd_dung") is not None]
    pc = [r["pc_dung"] for r in rs if r.get("pc_dung") is not None]
    rtf = [r["rtf"] for r in rs if r.get("rtf") is not None]
    return {
        "n": len(rs),
        "cer": f_ci([r["cer"] for r in rs], 1, 100), "wer": f_ci([r["wer"] for r in rs], 1, 100),
        "f0": f_ci([r["f0_rmse"] for r in rs], 2),
        "secs": f_ci([r["secs"] for r in rs], 3),
        "nd": f"{100 * np.mean(nd):.1f}" if nd else "—",
        "utmos": f_ci([r["utmos"] for r in rs], 2),
        "pc": f"{100 * np.mean(pc):.1f}" if pc else "—",
        "toc_do": f_ci([r["toc_do"] for r in rs], 2),
        "ty_le": f_ci([r["ty_le_dai"] for r in rs], 2),
        "ngung": f_ci([r["ngung_so"] for r in rs], 2),
        "ngung_tb": f"{giay / so:.2f}" if so else "—",
        "ngung_tl": f"{sum(r['ngung_so'] for r in cap) / so_goc:.2f}" if so_goc else "—",
        "rtf": f"{np.median(rtf):.3f}" if rtf else "—",
    }


def ghi_bao_cao(rows: list[dict], am: list[dict], out: Path, info: dict, mau_pc: list[dict], lop: list[str]) -> None:
    conds = sorted({r["cond"] for r in rows}, key=thu_tu)
    voices = sorted({(r["spk"], r["ten"]) for r in rows})
    pcs = sorted({r["pc"] for r in rows})
    L = [f"# Chỉ số đánh giá theo đề cương — `{info['listen']}`", "",
         f"- Ngày: {time.strftime('%Y-%m-%d %H:%M')} · thiết bị: {info['thiet_bi']}",
         f"- Tập đo: {info['n_cau']} câu thật, {len(voices)} giọng ({', '.join(f'{t} {n}' for t, n in info['cau_moi_giong'])}),"
         f" phong cách: {', '.join(pcs)}",
         f"- ASR: `{info['asr']}` · giọng: `speechbrain/spkrec-ecapa-voxceleb` · căn chỉnh: `torchaudio MMS_FA` · F0: Praat "
         f"(parselmouth {info['parselmouth']}) · UTMOS: {info['utmos']}",
         f"- Căn chỉnh được {info['can_ok']} / {info['can_tong']} file; âm tiết có F0-RMSE: {info['am_tiet_f0']} "
         f"(cần >= 3/10 điểm hữu thanh ở cả hai bản)",
         "- Khoảng ± là khoảng tin cậy 95 % theo câu. F0-RMSE, SECS, tỉ lệ độ dài, ngừng sinh/thật: so với audio thật CÙNG câu.",
         "", "## 1. Bảng chính", "",
         "| Cấu hình | n | CER % | WER % | F0-RMSE (nửa cung) | SECS | Nhận dạng giọng % | UTMOS | Phân loại phong cách % "
         "| Tốc độ đọc (âm tiết/s) | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) | Ngừng sinh/thật | RTF |",
         "|---|" + "---|" * 14]
    tong = {c: tong_hop([r for r in rows if r["cond"] == c]) for c in conds}
    for c in conds:
        t = tong[c]
        la_goc = c == "_goc"
        L.append(f"| {nhan_cau_hinh(c)} | {t['n']} | {t['cer']} | {t['wer']} | {'0 (mốc)' if la_goc else t['f0']} | "
                 f"{'1 (mốc)' if la_goc else t['secs']} | {t['nd']} | {t['utmos']} | {t['pc']} | {t['toc_do']} | "
                 f"{'1 (mốc)' if la_goc else t['ty_le']} | {t['ngung']} | {t['ngung_tb']} | "
                 f"{'1 (mốc)' if la_goc else t['ngung_tl']} | {t['rtf']} |")

    L += ["", "## 2. Theo phong cách", "",
          "| Cấu hình | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Phân loại phong cách % | Tốc độ đọc | Tỉ lệ độ dài "
          "| Ngừng/câu | Độ dài ngừng TB (s) |", "|---|---|" + "---|" * 10]
    for c in conds:
        for pc in pcs:
            rs = [r for r in rows if r["cond"] == c and r["pc"] == pc]
            if rs:
                t = tong_hop(rs)
                L.append(f"| {nhan_cau_hinh(c)} | {pc} | {t['n']} | {t['cer']} | {t['wer']} | {t['f0']} | {t['secs']} | "
                         f"{t['pc']} | {t['toc_do']} | {t['ty_le']} | {t['ngung']} | {t['ngung_tb']} |")

    L += ["", "## 3. F0-RMSE theo thanh (nửa cung; trung bình theo âm tiết, n = số âm tiết)", "",
          "| Cấu hình | Phong cách | " + " | ".join(THU_TU_THANH) + " |", "|---|---|" + "---|" * len(THU_TU_THANH)]
    for c in conds:
        if c == "_goc":
            continue
        for pc in pcs + ["(tất cả)"]:
            o = []
            for th in THU_TU_THANH:
                v = [a["f0_rmse"] for a in am if a["cond"] == c and a["thanh"] == th and (pc == "(tất cả)" or a["pc"] == pc)
                     and not math.isnan(a["f0_rmse"])]
                o.append(f"{np.mean(v):.2f} (n {len(v)})" if v else "—")
            L.append(f"| {nhan_cau_hinh(c)} | {pc} | " + " | ".join(o) + " |")

    L += ["", "## 4. Theo giọng", "",
          "| Cấu hình | Giọng | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Nhận dạng % | Phân loại PC % | Tốc độ đọc "
          "| Tỉ lệ độ dài | Ngừng/câu |", "|---|---|---|" + "---|" * 10]
    for c in conds:
        for s, ten in voices:
            rs = [r for r in rows if r["cond"] == c and r["spk"] == s]
            if rs:
                t = tong_hop(rs)
                L.append(f"| {nhan_cau_hinh(c)} | {ten} | {rs[0]['pc']} | {t['n']} | {t['cer']} | {t['wer']} | {t['f0']} | "
                         f"{t['secs']} | {t['nd']} | {t['pc']} | {t['toc_do']} | {t['ty_le']} | {t['ngung']} |")

    cach = info.get("pc_cach") or ("Kiểm định chéo loại trừ theo người nói; dòng audio thật = độ chính xác trên audio thật "
                                   "của giọng bị giữ lại (trần của phép đo).")
    L += ["", "## 5. Đặc trưng của bộ phân loại phong cách (trung bình theo câu)", "",
          f"Lớp: {', '.join(lop)}. {cach} Mức đoán ngẫu nhiên: {100 / max(len(lop), 1):.1f} %.", ""]
    goc_pc = [r for r in rows if r["cond"] == "_goc" and r.get("pc_doan")]
    if goc_pc and lop:
        L += ["Ma trận nhầm trên audio thật (hàng: phong cách thật, cột: phong cách đoán, số câu):", "",
              "| Thật \\ Đoán | " + " | ".join(lop) + " | Đúng % |", "|---|" + "---|" * (len(lop) + 1)]
        for pc in lop:
            rs = [r for r in goc_pc if r["pc"] == pc]
            dem = Counter(r["pc_doan"] for r in rs)
            L.append(f"| {pc} | " + " | ".join(str(dem.get(c, 0)) for c in lop) + " | "
                     + (f"{100 * dem.get(pc, 0) / len(rs):.1f}" if rs else "—") + " |")
        L.append("")
    L += ["| Cấu hình | Phong cách | " + " | ".join(TEN_DT[k] for k in DAC_TRUNG_PC) + " |",
          "|---|---|" + "---|" * len(DAC_TRUNG_PC)]
    for c in conds:
        for pc in pcs:
            ms = [m for m in mau_pc if m["cond"] == c and m["pc"] == pc]
            if ms:
                X = np.array([m["x"] for m in ms], dtype=float)
                L.append(f"| {nhan_cau_hinh(c)} | {pc} | " + " | ".join(f_so(float(np.nanmean(X[:, j])) if
                         np.any(~np.isnan(X[:, j])) else math.nan, 2) for j in range(len(DAC_TRUNG_PC))) + " |")

    L += ["", "Đọc kết quả:",
          "- Hàng audio thật là mốc của từng chỉ số; hàng mel thật → HiFi-GAN tách phần do vocoder: khoảng cách thật → vocoder "
          "là lỗi vocoder, vocoder → cấu hình là lỗi mô hình âm học.",
          "- F0-RMSE đo dáng đường cao độ trong từng âm tiết so với audio thật cùng câu (đã bỏ lệch âm vực chung của giọng); "
          "lớn ở một thanh nghĩa là thanh đó bị méo. Hàng vocoder cho mức sai của chính phép đo (căn chỉnh, dò F0).",
          "- Phân loại phong cách: audio sinh đạt gần hàng audio thật nghĩa là cách đọc (nhịp, ngừng, cao độ) giữ được đặc "
          "trưng của phong cách, không phải chỉ nhờ âm sắc (đặc trưng không chứa âm vực hay phổ).",
          "- Tỉ lệ độ dài < 1 và ngừng sinh/thật < 1: lời sinh ra bị rút ngắn, mất khoảng ngừng (bộ độ dài tất định).",
          "- UTMOS học trên tiếng Anh: chỉ so giữa các hàng, không so với số công bố.",
          "- RTF đo trên máy đã sinh; chỉ so các hàng sinh trên cùng máy."]
    (out / "bao_cao.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    cot = ["cond", "id", "spk", "ten", "pc", "cer", "wer", "f0_rmse", "secs", "nd_dung", "utmos", "pc_doan", "toc_do",
           "ty_le_dai", "ngung_so", "ngung_giay", "ngung_so_goc", "rtf", "ref", "hyp"] + DAC_TRUNG_PC
    with (out / "chi_tiet.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(cot)
        for r in sorted(rows, key=lambda r: (thu_tu(r["cond"]), r["id"])):
            w.writerow([("" if r.get(k) is None else f"{r[k]:.4f}" if isinstance(r.get(k), float) else r.get(k))
                        for k in cot])
    with (out / "am_tiet.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["cond", "id", "i", "am_tiet", "thanh", "pc", "bat_dau", "ket_thuc", "f0_rmse", "so_diem"])
        for a in am:
            w.writerow([a["cond"], a["id"], a["i"], a["am_tiet"], a["thanh"], a["pc"], f"{a['bat_dau']:.3f}",
                        f"{a['ket_thuc']:.3f}", "" if math.isnan(a["f0_rmse"]) else f"{a['f0_rmse']:.3f}", a["so_diem"]])


# ------------------------------------------------------------------ chính

def main(args):
    import danh_gia as dg     # đường dẫn pipeline/, ASR, chuẩn hóa văn bản, ECAPA, UTMOS, khoảng ngừng: dùng chung với danh_gia.py
    import torch
    try:
        import parselmouth
    except ImportError:
        sys.exit("[LỖI] thiếu parselmouth (F0 bằng Praat). Cài trong môi trường này: pip install praat-parselmouth==0.4.5")

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if device == "cpu":
        print("[CHÚ Ý] không thấy GPU: chạy trên CPU (rất chậm với PhoWhisper-large)")
    listen = Path(args.listen)
    kho = listen / "de_cuong"                    # bộ nhớ đệm dùng chung cho mọi lần đo trên thư mục này
    kho.mkdir(parents=True, exist_ok=True)
    out = Path(args.bao_cao_dir) if args.bao_cao_dir else kho      # bao_cao.md, chi_tiet.tsv, am_tiet.tsv
    out.mkdir(parents=True, exist_ok=True)

    with (Path(args.data) / "metadata.tsv").open(encoding="utf-8", newline="") as fh:
        meta = {r["id"]: r for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE) if (r.get("spk") or "").strip()}
    if meta and args.cot_van not in next(iter(meta.values())):
        sys.exit(f"[LỖI] {args.data}/metadata.tsv không có cột {args.cot_van!r} (--cot-van)")
    with open(args.speakers, encoding="utf-8", newline="") as fh:
        pc_of = {int(r["id"]): r["phong_cach"] for r in csv.DictReader(fh, delimiter="\t")}

    conds = sorted([d.name for d in listen.iterdir() if d.is_dir() and any(d.glob("*.wav"))
                    and (not d.name.startswith("_") or d.name == "_goc" or d.name.startswith("_vocoder"))], key=thu_tu)
    if args.chi:                                  # chỉ các cấu hình khớp mẫu (fnmatch); audio thật và mốc vocoder luôn giữ
        conds = [c for c in conds if c == "_goc" or c.startswith("_vocoder") or any(fnmatch.fnmatch(c, m) for m in args.chi)]
    if "_goc" not in conds:
        sys.exit(f"[LỖI] không thấy {listen}/_goc")
    files = []                                    # (cond, id, path)
    for c in conds:
        for p in sorted((listen / c).glob("*.wav")):
            if p.stem in meta:                    # bỏ <id>_spkNN.wav (đọc bằng giọng khác) và file lạ
                files.append((c, p.stem, p))
    ids = sorted({i for c, i, _ in files if c == "_goc"})
    # cột văn bản trống (vd text_kiem của câu bị loại khi kiểm lời tay, matcha_prep/kiem_loi_val.py): bỏ khỏi phép đo
    trong = {i for i in ids if not (meta[i].get(args.cot_van) or "").strip()}
    if trong:
        print(f"[BỎ] {len(trong)} câu có cột {args.cot_van} trống (câu bị loại khi kiểm lời): không đo")
        ids = [i for i in ids if i not in trong]
    giu = set(ids)
    files = [f for f in files if f[1] in giu]
    print(f"[ĐO] {len(ids)} câu, {len(files)} file, cấu hình: {conds}")

    # ---- bộ nhớ đệm ----
    cache_path = kho / "dac_trung.jsonl"
    cache = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cache[r["k"]] = r

    def khoa(c, p):
        st = p.stat()
        return f"{c}/{p.name}|{st.st_size}|{st.st_mtime_ns}"

    def luu():
        tmp = cache_path.with_name(cache_path.name + ".tmp")
        tmp.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in cache.values()), encoding="utf-8")
        tmp.replace(cache_path)

    K = {(c, i): khoa(c, p) for c, i, p in files}
    for k in K.values():
        cache.setdefault(k, {"k": k})
    P = {(c, i): p for c, i, p in files}
    # câu train thật để học bộ phân loại phong cách (--pc-hoc): chỉ căn chỉnh, F0, khoảng ngừng; không ASR, ECAPA, UTMOS
    pc_hoc = doc_pc_hoc(Path(args.pc_hoc), Path(args.data), meta, args.cot_van) if args.pc_hoc else []
    if pc_hoc:
        print(f"[PHONG CÁCH] học trên {len(pc_hoc)} câu train thật, {len({s for _, s, _ in pc_hoc})} giọng ({args.pc_hoc})")
    KH = {i: khoa("_pc_hoc", p) for i, _, p in pc_hoc}
    PH = {i: p for i, _, p in pc_hoc}
    for k in KH.values():
        cache.setdefault(k, {"k": k})

    # ---- 1. ASR ----
    todo = [(c, i) for c, i, _ in files if "asr" not in cache[K[(c, i)]]]
    if todo:
        t0 = time.time()
        print(f"[ASR] {args.asr_model}: {len(todo)} file")
        asr = dg.tao_asr(args.asr_model)
        for gc_ in (getattr(asr, "generation_config", None), asr.model.generation_config):
            if gc_ is not None:
                gc_.max_length = 164
        lo = dg.LoThichNghi(asr, args.batch_size, generate_kwargs={"language": "vi", "task": "transcribe"})
        for j in range(0, len(todo), args.batch_size):
            part = todo[j:j + args.batch_size]
            for ci, t in zip(part, lo([dg.doc_16k(str(P[ci])) for ci in part])):
                cache[K[ci]]["asr"] = (t or "").strip()
            if (j // args.batch_size) % 10 == 9:
                luu()
                print(f"  ASR {min(j + args.batch_size, len(todo))}/{len(todo)} ({time.time() - t0:.0f}s)")
        del asr, lo
        dg.giai_phong_vram()
        luu()
        print(f"  xong {time.time() - t0:.0f}s")

    # ---- 2. ECAPA ----
    todo = [(c, i) for c, i, _ in files if "emb" not in cache[K[(c, i)]]]
    if todo:
        t0 = time.time()
        print(f"[ECAPA] {len(todo)} file")
        e = dg.ecapa_embed([P[ci] for ci in todo], device, args.batch_size)
        for ci in todo:
            cache[K[ci]]["emb"] = [round(float(v), 6) for v in e[P[ci]]]
        luu()
        print(f"  xong {time.time() - t0:.0f}s")

    # ---- 3. UTMOS ----
    utmos_ten = "không đo (--bo-utmos)"
    if not args.bo_utmos:
        utmos_ten = "utmos22_strong (SpeechMOS v1.2.0)"
        todo = [(c, i) for c, i, _ in files if "utmos" not in cache[K[(c, i)]]]
        if todo:
            t0 = time.time()
            print(f"[UTMOS] {len(todo)} file")
            try:
                s = dg.utmos_score([P[ci] for ci in todo], device)
                for ci in todo:
                    cache[K[ci]]["utmos"] = s[P[ci]]
                luu()
                print(f"  xong {time.time() - t0:.0f}s")
            except Exception as ex:   # torch.hub hỏng mạng: không làm mất các chỉ số khác
                utmos_ten = f"LỖI ({type(ex).__name__})"
                print(f"[CẢNH BÁO] bỏ UTMOS: {type(ex).__name__}: {str(ex)[:200]}")

    # ---- 4. căn chỉnh âm tiết ----
    tap_do = set(ids)
    ids_can = ids + [i for i in PH if i not in tap_do]
    at = {i: am_tiet(meta[i][args.cot_van]) for i in ids_can}
    giu = {i: [j for j, s in enumerate(at[i]) if bo_dau(s)] for i in ids_can}  # âm tiết căn được (bỏ chữ số, ký hiệu lạ)
    chu = {i: [bo_dau(at[i][j]) for j in giu[i]] for i in ids_can}
    dau_van = {i: hashlib.md5(" ".join(chu[i]).encode("utf-8")).hexdigest()[:12] for i in ids_can}
    viec_can = [(K[(c, i)], P[(c, i)], i) for c, i, _ in files] + [(KH[i], PH[i], i) for i in PH]
    todo = [(k, p, i) for k, p, i in viec_can if cache[k].get("can_van") != dau_van[i] or "can" not in cache[k]]
    if todo:
        t0 = time.time()
        print(f"[CĂN CHỈNH] MMS_FA: {len(todo)} file")
        kq = can_chinh_mms([(p, chu[i]) for _, p, i in todo], device)
        for k, p, i in todo:
            cache[k]["can"], cache[k]["can_van"] = kq[p], dau_van[i]
        luu()
        print(f"  xong {time.time() - t0:.0f}s")

    # ---- 5. F0 (Praat, CPU), năng lượng, khoảng ngừng ----
    t0 = time.time()
    spk_of = {i: int(meta[i]["spk"]) for i in ids}
    f0_lan1 = defaultdict(list)
    for i in ids:
        x, sr = doc_mono(P[("_goc", i)])
        _, st = f0_praat(x, sr, 60.0, 700.0)
        f0_lan1[spk_of[i]].append(st[~np.isnan(st)])
    san_tran = {}
    for s, vs in f0_lan1.items():
        hz = 100 * 2 ** (np.concatenate(vs) / 12)
        q25, q75 = np.percentile(hz, [25, 75])
        san_tran[s] = (max(40.0, 0.75 * q25), min(900.0, 1.5 * q75))
    print(f"[F0] sàn/trần theo giọng (Hz): {({s: tuple(round(v) for v in st) for s, st in san_tran.items()})}")

    tt = {}                                       # (cond, id) -> dữ liệu âm thanh từng file
    for n_xong, (c, i, p) in enumerate(files, 1):
        x, sr = doc_mono(p)
        t, st = f0_praat(x, sr, *san_tran[spk_of[i]])
        db = muc_db(x, sr)
        so, giay = dg.khoang_ngung_x(x.astype(np.float32), sr, args.ngung_db, args.ngung_min)
        spans = cache[K[(c, i)]].get("can")
        kh = khoang_am_tiet(spans, mat_lang(db, args.ngung_db)) if spans and len(spans) == len(giu[i]) else None
        tt[(c, i)] = {"t": t, "st": st, "db": db, "kh": kh, "ngung_so": so, "ngung_giay": giay}
        if n_xong % 300 == 0:
            print(f"  F0 {n_xong}/{len(files)} ({time.time() - t0:.0f}s)")
    tb_giong = {}                                 # (cond, spk) -> F0 trung bình (nửa cung) của giọng trong nguồn đó
    gop = defaultdict(list)
    for (c, i), d in tt.items():
        gop[(c, spk_of[i])].append(d["st"][~np.isnan(d["st"])])
    for k, vs in gop.items():
        v = np.concatenate(vs)
        tb_giong[k] = float(v.mean()) if v.size else math.nan
    mau_hoc = []                                  # --pc-hoc: đặc trưng phong cách của câu train thật
    for n_xong, (i, s, p) in enumerate(pc_hoc, 1):
        x, sr = doc_mono(p)
        t, st = f0_praat(x, sr, *san_tran.get(s, (60.0, 700.0)))
        db = muc_db(x, sr)
        so, giay = dg.khoang_ngung_x(x.astype(np.float32), sr, args.ngung_db, args.ngung_min)
        spans = cache[KH[i]].get("can")
        kh = khoang_am_tiet(spans, mat_lang(db, args.ngung_db)) if spans and len(spans) == len(giu[i]) else None
        if kh:
            f = dac_trung_phong_cach(kh, t, st, db, so, giay)
            mau_hoc.append({"id": i, "spk": s, "pc": pc_of.get(s, "?"), "x": [f[k] for k in DAC_TRUNG_PC]})
        if n_xong % 300 == 0:
            print(f"  F0 câu học {n_xong}/{len(pc_hoc)} ({time.time() - t0:.0f}s)")
    if pc_hoc:
        print(f"  câu học căn chỉnh được: {len(mau_hoc)}/{len(pc_hoc)}")
    print(f"  F0 xong {time.time() - t0:.0f}s")

    # ---- 6. chỉ số từng câu ----
    rtf = {}
    if (listen / "index.tsv").is_file():
        with (listen / "index.tsv").open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
                rtf[(r["checkpoint"], r["id"])] = float(r["rtf"])
    emb = {ci: np.array(cache[K[ci]]["emb"]) for ci in K}
    tong_giong = defaultdict(lambda: 0)
    for i in ids:
        tong_giong[spk_of[i]] = tong_giong[spk_of[i]] + emb[("_goc", i)]
    spks = sorted(tong_giong)

    rows, am, mau_pc = [], [], []
    for c, i, p in files:
        s = spk_of[i]
        ca = cache[K[(c, i)]]
        ref = meta[i][args.cot_van]
        hyp = dg.p5_build.normalize_text(ca["asr"]) if ca.get("asr") else ""
        d, g = tt[(c, i)], tt[("_goc", i)]
        e = emb[(c, i)]
        sims = {}
        for s2 in spks:
            v = tong_giong[s2] - (emb[("_goc", i)] if s2 == s else 0)
            sims[s2] = float(e @ (v / np.linalg.norm(v)))
        r = {"cond": c, "id": i, "spk": s, "ten": meta[i].get("ten") or str(s), "pc": pc_of.get(s, "?"),
             "ref": ref, "hyp": hyp, "cer": dg.cer(ref, hyp), "wer": dg.ser(ref, hyp),
             "secs": math.nan if c == "_goc" else float(e @ emb[("_goc", i)]),
             "nd_dung": max(sims, key=sims.get) == s, "utmos": ca.get("utmos", math.nan),
             "ngung_so": d["ngung_so"], "ngung_giay": d["ngung_giay"],
             "ngung_so_goc": math.nan if c == "_goc" else float(g["ngung_so"]),
             "rtf": rtf.get((c, i)), "f0_rmse": math.nan, "toc_do": math.nan, "ty_le_dai": math.nan}
        if d["kh"]:
            a0, b1 = d["kh"][0][0], d["kh"][-1][1]
            r["toc_do"] = len(d["kh"]) / max(b1 - a0, 1e-3)
            x = dac_trung_phong_cach(d["kh"], d["t"], d["st"], d["db"], d["ngung_so"], d["ngung_giay"])
            r.update(x)
            mau_pc.append({"cond": c, "id": i, "spk": s, "pc": r["pc"], "that": c == "_goc",
                           "x": [x[k] for k in DAC_TRUNG_PC], "row": r})
            if g["kh"] and c != "_goc":
                r["ty_le_dai"] = (b1 - a0) / max(g["kh"][-1][1] - g["kh"][0][0], 1e-3)
                ms, mg = tb_giong[(c, s)], tb_giong[("_goc", s)]
                vals = []
                for j, ((a, b), (ag, bg)) in enumerate(zip(d["kh"], g["kh"])):
                    ps = diem_f0(d["t"], d["st"], a, b) - ms
                    pg = diem_f0(g["t"], g["st"], ag, bg) - mg
                    v = rmse_am_tiet(ps, pg)
                    vals.append(v)
                    sy = at[i][giu[i][j]]
                    am.append({"cond": c, "id": i, "i": giu[i][j], "am_tiet": sy, "thanh": thanh_cua(sy), "pc": r["pc"],
                               "bat_dau": a, "ket_thuc": b, "f0_rmse": v,
                               "so_diem": int(np.sum(~np.isnan(ps - pg)))})
                vals = [v for v in vals if not math.isnan(v)]
                r["f0_rmse"] = float(np.mean(vals)) if vals else math.nan
        rows.append(r)

    # ---- 7. phân loại phong cách ----
    lop = sorted({m["pc"] for m in mau_pc if m["that"]})
    pc_cach = None
    if len(lop) >= 2:
        if pc_hoc:
            doan = phan_loai_hoc_rieng(mau_hoc, mau_pc, lop)
            pc_cach = (f"Học một lần trên {len(mau_hoc)} câu train thật của {len({m['spk'] for m in mau_hoc})} giọng "
                       f"(`{Path(args.pc_hoc).name}`), rồi phân loại câu val; dòng audio thật = câu val thật (trần của "
                       "phép đo).")
        else:
            doan = phan_loai_loso(mau_pc, lop)
        for j, m in enumerate(mau_pc):
            if j in doan:
                m["row"]["pc_doan"] = doan[j]
                m["row"]["pc_dung"] = doan[j] == m["pc"]
        dung_goc = [m["row"]["pc_dung"] for m in mau_pc if m["that"] and "pc_dung" in m["row"]]
        if dung_goc:
            print(f"[PHONG CÁCH] audio thật val: đúng {100 * np.mean(dung_goc):.1f} % "
                  f"(ngẫu nhiên {100 / len(lop):.1f} %)" + (" · học riêng trên câu train" if pc_hoc else " · LOSO"))
    else:
        print(f"[CHÚ Ý] chỉ có {len(lop)} phong cách trong audio thật: bỏ phân loại phong cách")

    info = {"listen": str(listen), "thiet_bi": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
            "n_cau": len(ids), "asr": args.asr_model, "parselmouth": parselmouth.__version__, "utmos": utmos_ten,
            "cau_moi_giong": sorted(Counter(meta[i].get("ten") or meta[i]["spk"] for i in ids).items()),
            "can_ok": sum(1 for ci in K if tt[ci]["kh"]), "can_tong": len(K),
            "am_tiet_f0": sum(1 for a in am if not math.isnan(a["f0_rmse"])), "pc_cach": pc_cach}
    ghi_bao_cao(rows, am, out, info, mau_pc, lop)
    luu()
    print(f"\n[XONG] {out / 'bao_cao.md'}")
    print((out / "bao_cao.md").read_text(encoding="utf-8").split("## 2.")[0])


# ------------------------------------------------------------------ kiểm thử (không nạp mô hình)

def tu_kiem():
    import tempfile
    assert am_tiet("Ngày xưa, ở một làng nọ.") == ["ngày", "xưa", "ở", "một", "làng", "nọ"]
    assert [thanh_cua(s) for s in ["ngày", "xưa", "ở", "một", "lá", "mã"]] == ["huyền", "ngang", "hỏi", "nặng", "sắc", "ngã"]
    assert bo_dau("Đường") == "duong" and bo_dau("người") == "nguoi" and bo_dau("123") == ""
    # khoảng âm tiết: CTC cắt đuôi; âm tiết 2 có khoảng lặng 0,4 s phía sau
    lang = np.zeros(300, bool)
    lang[120:160] = True
    kh = khoang_am_tiet([[0.10, 0.15], [0.40, 0.45], [1.60, 1.70]], lang)
    assert abs(kh[0][1] - 0.40) < 1e-9, kh            # tới đầu âm tiết sau
    assert abs(kh[1][1] - 1.20) < 1e-9, kh            # dừng ở chỗ lặng bắt đầu 1,20 s
    assert abs(kh[2][1] - 2.00) < 1e-9, kh            # âm tiết cuối: +0,3 s
    # F0: cùng dáng, lệch âm vực 3 nửa cung -> RMSE 0 sau khi trừ trung bình giọng
    t = np.arange(0, 2, F0_BUOC)
    st = 10 + 2 * np.sin(2 * np.pi * t)
    st[(t > 0.5) & (t < 0.6)] = np.nan
    p1 = diem_f0(t, st, 0.2, 0.9) - np.nanmean(st)
    p2 = diem_f0(t, st + 3, 0.2, 0.9) - np.nanmean(st + 3)
    assert rmse_am_tiet(p1, p2) < 1e-9
    assert abs(rmse_am_tiet(p1 + 1.0, p2) - 1.0) < 1e-9
    assert math.isnan(rmse_am_tiet(np.full(10, np.nan), p2))
    assert abs(npvi(np.array([1.0, 1.0, 1.0]))) < 1e-9 and abs(npvi(np.array([1.0, 3.0])) - 100.0) < 1e-9
    x = dac_trung_phong_cach(kh, t, st, np.zeros(300), 1, 0.4)
    assert abs(x["toc_do"] - 3 / 1.9) < 1e-9 and set(x) == set(DAC_TRUNG_PC)
    # phân loại: 4 giọng, 2 lớp tách được bằng đặc trưng 0
    rng = np.random.default_rng(0)
    mau = []
    for s, pc in enumerate(["A", "A", "B", "B"]):
        for _ in range(30):
            v = rng.normal(0, 1, len(DAC_TRUNG_PC))
            v[0] += 4 if pc == "B" else -4
            v[5] = math.nan if rng.random() < 0.1 else v[5]
            mau.append({"spk": s, "pc": pc, "that": True, "x": list(v)})
    doan = phan_loai_loso(mau, ["A", "B"])
    acc = np.mean([doan[j] == m["pc"] for j, m in enumerate(mau)])
    assert len(doan) == len(mau) and acc > 0.95, acc
    # phân loại học riêng (--pc-hoc): học trên nửa số mẫu, đoán nửa còn lại; thiếu lớp trong tập học thì dừng
    hoc = [{"pc": m["pc"], "x": m["x"]} for m in mau[::2]]
    thu = mau[1::2]
    doan2 = phan_loai_hoc_rieng(hoc, thu, ["A", "B"])
    acc2 = np.mean([doan2[j] == m["pc"] for j, m in enumerate(thu)])
    assert len(doan2) == len(thu) and acc2 > 0.95, acc2
    try:
        phan_loai_hoc_rieng([h for h in hoc if h["pc"] == "A"], thu, ["A", "B"])
        raise AssertionError("phải dừng khi tập học thiếu lớp")
    except SystemExit:
        pass
    # đọc filelist câu học: wav lấy từ <data>/wavs/, câu thiếu wav hoặc thiếu lời thì dừng
    with tempfile.TemporaryDirectory() as d:
        dd = Path(d)
        (dd / "wavs" / "podcast" / "g").mkdir(parents=True)
        (dd / "wavs" / "podcast" / "g" / "c1.wav").write_bytes(b"x")
        fl = dd / "hoc.txt"
        fl.write_text("data/clean12/wavs/podcast/g/c1.wav|50|ipa\n", encoding="utf-8")
        assert doc_pc_hoc(fl, dd, {"c1": {"text_norm": "a b"}}, "text_norm") == [("c1", 50, dd / "wavs/podcast/g/c1.wav")]
        for meta_sai in ({"c1": {"text_norm": " "}}, {}):
            try:
                doc_pc_hoc(fl, dd, meta_sai, "text_norm")
                raise AssertionError("phải dừng khi câu học thiếu lời")
            except SystemExit:
                pass
    # bảng: dữ liệu giả
    rows, am, mp = [], [], []
    for c in ["_goc", "_vocoder", "m_step009999_round_t0.3", "m_step009999_round_t0.3_idaudio"]:
        for j in range(6):
            r = {"cond": c, "id": f"u{j}", "spk": j % 2, "ten": f"g{j % 2}", "pc": "A" if j % 2 else "B", "ref": "a b",
                 "hyp": "a b", "cer": 0.01 * j, "wer": 0.02, "f0_rmse": math.nan if c == "_goc" else 1.5,
                 "secs": math.nan if c == "_goc" else 0.7, "nd_dung": True, "utmos": 3.0, "ngung_so": 2,
                 "ngung_giay": 0.8, "ngung_so_goc": math.nan if c == "_goc" else 3.0, "rtf": 0.02, "toc_do": 4.0,
                 "ty_le_dai": math.nan if c == "_goc" else 0.95, "pc_doan": "A", "pc_dung": j % 2 == 1}
            r.update({k: 1.0 for k in DAC_TRUNG_PC})
            rows.append(r)
            mp.append({"cond": c, "pc": r["pc"], "x": [1.0] * len(DAC_TRUNG_PC)})
            am.append({"cond": c, "id": r["id"], "i": 0, "am_tiet": "lá", "thanh": "sắc", "pc": r["pc"], "bat_dau": 0.1,
                       "ket_thuc": 0.3, "f0_rmse": 1.2, "so_diem": 8})
    with tempfile.TemporaryDirectory() as d:
        ghi_bao_cao(rows, am, Path(d), {"listen": "x", "thiet_bi": "giả", "n_cau": 6, "asr": "giả", "parselmouth": "?",
                                        "utmos": "giả", "cau_moi_giong": [("g0", 3), ("g1", 3)], "can_ok": 24,
                                        "can_tong": 24, "am_tiet_f0": 18, "pc_cach": "Học một lần trên 10 câu."},
                    mp, ["A", "B"])
        bc = (Path(d) / "bao_cao.md").read_text(encoding="utf-8")
        assert "| Audio thật (mốc) | 6 |" in bc and "ID + audio mẫu" in bc and "1.20 (n 6)" in bc
        assert "Học một lần trên 10 câu." in bc and "Mức đoán ngẫu nhiên: 50.0 %" in bc
        assert "| A | 3 | 0 | 100.0 |" in bc and "| B | 3 | 0 | 0.0 |" in bc, bc   # ma trận nhầm của audio thật
        assert len((Path(d) / "chi_tiet.tsv").read_text(encoding="utf-8").splitlines()) == 25
    print("[XONG] kiểm thử đạt: văn bản, khoảng âm tiết, F0-RMSE, nPVI, đặc trưng, phân loại LOSO và học riêng, "
          "filelist câu học, ghi bảng")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)   # qua | tee vẫn hiện tiến độ ngay
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listen", help="Thư mục --out của synth_checkpoints.py (_goc, _vocoder, các cấu hình, index.tsv)")
    ap.add_argument("--data", help="Bộ dữ liệu có metadata.tsv (id, spk, ten, text_norm), ví dụ data/da_giong_v2b")
    ap.add_argument("--speakers", default=str(HERE / "speakers.tsv"), help="Cột phong_cach của từng ID")
    ap.add_argument("--cot-van", default="text_norm",
                    help="Cột văn bản gốc trong metadata.tsv (Clean12: text_dau, lời có dấu câu đã chèn, như lúc train)")
    ap.add_argument("--asr-model", default="vinai/PhoWhisper-large")
    ap.add_argument("--batch-size", type=int, default=8, help="Lô ASR/ECAPA; tự giảm khi hết VRAM")
    ap.add_argument("--ngung-db", type=float, default=25.0)
    ap.add_argument("--ngung-min", type=float, default=0.2)
    ap.add_argument("--bo-utmos", action="store_true", help="Không đo UTMOS (cần tải mô hình qua torch.hub)")
    ap.add_argument("--pc-hoc", default=None, metavar="FILELIST",
                    help="Câu train thật (wav|spk|ipa) để học bộ phân loại phong cách một lần; wav lấy từ <data>/wavs/. "
                         "Không có: kiểm định chéo loại trừ theo người nói trên audio thật val")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--chi", nargs="+", default=None, metavar="MẪU",
                    help="Chỉ đo các cấu hình có tên khớp mẫu (fnmatch, vd. 'ct_abc_step019999_*'); _goc và _vocoder* luôn đo")
    ap.add_argument("--bao-cao-dir", default=None,
                    help="Nơi ghi bao_cao.md, chi_tiet.tsv, am_tiet.tsv (mặc định <listen>/de_cuong); bộ nhớ đệm vẫn ở "
                         "<listen>/de_cuong/dac_trung.jsonl")
    ap.add_argument("--tu-kiem", action="store_true", help="Chỉ chạy kiểm thử các hàm tính toán (không nạp mô hình)")
    a = ap.parse_args()
    if a.tu_kiem:
        tu_kiem()
    else:
        if not a.listen or not a.data:
            ap.error("cần --listen và --data (hoặc --tu-kiem)")
        main(a)
