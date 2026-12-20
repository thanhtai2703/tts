#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vẽ bốn hình cần số liệu của chương 2 (docs/BAO_CAO_CHUONG_2.md): Hình 2.2, 2.3, 2.4 và 2.6. Chỉ dùng CPU, không nạp mô
hình. Chạy từ E:/Research/Final trong env matcha_demo (có librosa, praat-parselmouth, matplotlib):

  conda activate matcha_demo
  python matcha_prep/ve_hinh_chuong_2.py                                   # cả bốn hình
  python matcha_prep/ve_hinh_chuong_2.py --hinh 2.2 2.6 --cau <id câu>     # vẽ lại 2.2, 2.6 với câu khác
  python matcha_prep/ve_hinh_chuong_2.py --hinh 2.2 2.6 --cau <id> --doan 3 15   # chỉ định luôn âm tiết đầu, cuối

Đoạn mặc định của Hình 2.2 và 2.6 (CHON_MAC_DINH) được chọn bằng mắt ngày 01/12/2026 trong các đoạn đủ sáu thanh của Hồng
Nhung: hong_nhung_v2_001787, âm tiết 18–29, "hắn khổ sở đã lâu rồi, nhịn nhục cũng đã lâu rồi,". Lý do chọn: ranh giới MAS
khớp với dạng sóng, chỉ một chỗ ngừng ngắn, và cụm "đã lâu rồi" lặp hai lần. Thêm --tu-chon để dùng cách tự chọn bên dưới.

Nguồn số liệu (đều đã có trên máy):
  ranh giới âm tiết, độ dài từng ký hiệu   căn chỉnh MAS giai đoạn B: data/matcha/giai_doan_b/mas/{train,val}.tsv
                                           (tools_vi/can_chinh_mas.py)
  văn bản chữ Việt, để đọc thanh từ dấu    E:/Research/Matcha-TTS/data/da_giong_v2b/metadata.tsv, cột text_norm
  đường dẫn wav                            filelist train/val/test của da_giong_v2b
  sàn, trần F0 Praat của từng giọng        E:/Research/Matcha-TTS/data/p3/nhan_2b/thong_tin.json (hai lượt như
                                           tools_vi/nhan_2b.py); thiếu file thì tự tính hai lượt trên các câu đang dùng

Hình 2.2  dạng sóng, mel-spectrogram (tham số Bảng 2.1, cách tính như matcha.utils.audio.mel_spectrogram) và F0 Praat của
          một đoạn, kèm ranh giới âm tiết MAS và chữ của từng âm tiết. Mặc định dùng CHON_MAC_DINH; với --tu-chon, --cau
          không kèm --doan, hoặc --giong khác hong_nhung thì tự chọn, trong các câu val của --giong có cer_2asr = 0 (hoặc
          trong câu --cau), đoạn dài gần --giay giây nằm giữa hai dấu câu có nhiều thanh khác nhau nhất
Hình 2.3  đường F0 trung bình của sáu thanh trên --so-cau câu train của --giong: nửa cung so với trung vị F0 của giọng,
          tính trên phần hữu thanh của âm tiết, (a) thời gian chuẩn hóa 0–1, (b) theo ms. Bỏ âm tiết đầu câu, cuối câu,
          mang dấu câu hoặc ngay sau dấu câu, âm tiết kết thúc bằng p, t, c, ch, âm tiết dài ngoài 0,08–0,6 s, âm tiết có
          dưới 10 khung F0 hữu thanh hoặc dưới 30 % khung hữu thanh, và âm tiết có dải F0 rộng hơn 12 nửa cung (bắt nhầm
          quãng tám), như ngưỡng của nhan_2b.py. Khung vô thanh ở giữa phần hữu thanh được nội suy tuyến tính
Hình 2.4  mô phỏng hai chiều, không dùng dữ liệu: đường đi có điều kiện từ nhiễu x0 tới dữ liệu x1 của mô hình khuếch tán
          VP (công thức của Lipman et al. 2023, beta_min 0,1, beta_max 20) và của OT-CFM (sigma_min 1e-4), kèm 4 bước Euler
Hình 2.6  ma trận căn chỉnh MAS (ký hiệu đầu vào đã chèn ký hiệu trống × khung mel) của --so-am-tiet âm tiết liền nhau
          trong đoạn của Hình 2.2, nằm giữa một cụm (không dính dấu câu), kèm mel-spectrogram cùng trục khung

Kết quả: <--out>/hinh_2_2.png, hinh_2_3.png, hinh_2_4.png, hinh_2_6.png (300 dpi), và dòng tóm tắt in ra màn hình.
"""
import argparse
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8")
csv.field_size_limit(2 ** 31 - 1)

GOC = Path(__file__).resolve().parents[1]                     # E:/Research/Final
SR, HOP, N_FFT, WIN, N_MELS, FMIN, FMAX = 22050, 256, 1024, 1024, 80, 0, 8000
F0_BUOC = 0.005
DAU = ",;:.!?…"
THANH = ["ngang", "huyền", "sắc", "hỏi", "ngã", "nặng"]
DAU_THANH = {"\u0300": "huyền", "\u0301": "sắc", "\u0309": "hỏi", "\u0303": "ngã", "\u0323": "nặng"}
TEN = {"anh_khoi": "Anh Khôi", "hong_nhung": "Hồng Nhung", "manh_tuan": "Mạnh Tuấn", "thuy_minh": "Thùy Minh"}
CHON_MAC_DINH = ("hong_nhung_v2_001787", 18, 29)       # (id câu, âm tiết đầu, âm tiết cuối) của Hình 2.2, 2.6

# Bảng màu phân loại (6 ô đầu của bảng mặc định, đã kiểm CVD); mỗi thanh có thêm kiểu nét và dấu riêng để in đen trắng
MAU = dict(zip(THANH, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
NET = dict(zip(THANH, ["-", "--", "-.", ":", "-", "--"]))
DAU_CHAM = dict(zip(THANH, ["o", "s", "^", "D", "v", "P"]))
MUC_CHU, MUC_PHU, MUC_LUOI = "#191919", "#666666", "#d9d9d9"


# ---------------------------------------------------------------- dữ liệu

def doc_tsv(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def nap(args):
    mas = {}
    for tap in ("val", "train"):
        for r in doc_tsv(args.mas / f"{tap}.tsv"):
            r["tap"] = tap
            mas[r["id"]] = r
    meta = {r["id"]: r for r in doc_tsv(args.meta)}
    wav = {}
    for ten in ("train.txt", "val.txt", "test.txt"):
        p = args.filelists / ten
        if p.exists():
            for dong in open(p, encoding="utf-8"):
                w = dong.split("|")[0].strip()
                wav[Path(w).stem] = args.matcha / w
    san_tran = {}
    if args.nhan2b.exists():
        san_tran = {int(k): tuple(v) for k, v in json.load(open(args.nhan2b, encoding="utf-8"))["san_tran"].items()}
    return mas, meta, wav, san_tran


def thanh(tu: str) -> str:
    for c in unicodedata.normalize("NFD", tu):
        if c in DAU_THANH:
            return DAU_THANH[c]
    return "ngang"


def co_dau(tu: str) -> bool:
    return any(c in DAU for c in tu)


def tac(tu: str) -> bool:
    """Âm tiết kết thúc bằng phụ âm tắc vô thanh (chỉ mang được sắc, nặng)."""
    return re.sub(r"[^\w]", "", tu.lower()).endswith(("p", "t", "c", "ch"))


def am_tiet(r: dict, m: dict | None):
    """[(chữ, thanh, khung đầu, khung cuối)] theo cột am_tiet của MAS; None nếu số từ chữ Việt khác số từ IPA."""
    if m is None:
        return None
    tu = unicodedata.normalize("NFC", m["text_norm"]).split()
    spans = [tuple(map(int, s.split("-"))) for s in r["am_tiet"].split()]
    if len(tu) != len(spans):
        return None
    return [(w, thanh(w), a, b) for w, (a, b) in zip(tu, spans)]


def doc_wav(p: Path) -> np.ndarray:
    y, sr = sf.read(p, dtype="float64", always_2d=False)
    if sr != SR or y.ndim != 1:
        raise ValueError(f"{p}: cần {SR} Hz mono, có {sr} Hz {y.shape}")
    return y


def mel_log(y: np.ndarray) -> np.ndarray:
    """Mel log [80, T] như matcha.utils.audio.mel_spectrogram (đệm phản xạ (n_fft − hop)/2, center=False, thang Slaney)."""
    import librosa
    pad = (N_FFT - HOP) // 2
    s = librosa.stft(np.pad(y, (pad, pad), mode="reflect"), n_fft=N_FFT, hop_length=HOP, win_length=WIN,
                     window="hann", center=False)
    bien_do = np.sqrt(s.real ** 2 + s.imag ** 2 + 1e-9)
    loc = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    return np.log(np.clip(loc @ bien_do, 1e-5, None))


def f0_praat(y: np.ndarray, san: float, tran: float):
    """(thời điểm (s), F0 Hz; NaN = vô thanh), Praat to_pitch bước 5 ms như tools_vi/nhan_2b.f0_praat."""
    import parselmouth
    p = parselmouth.Sound(y, sampling_frequency=SR).to_pitch(time_step=F0_BUOC, pitch_floor=san, pitch_ceiling=tran)
    f = p.selected_array["frequency"].astype(np.float64)
    f[f <= 0] = np.nan
    return np.asarray(p.xs()), f


def san_tran_cua(spk: int, bang: dict, cac_y: list[np.ndarray]) -> tuple[float, float]:
    if spk in bang:
        return bang[spk]
    f = np.concatenate([f0_praat(y, 60.0, 700.0)[1] for y in cac_y])
    q25, q75 = np.nanpercentile(f, [25, 75])
    return max(40.0, 0.75 * q25), min(900.0, 1.5 * q75)


def ten_giong(m: dict) -> str:
    return TEN.get(m["ten"], m["ten"])


def so_viet(v: float, _=None) -> str:
    """Số trên trục theo cách viết tiếng Việt: dấu phẩy thập phân, dấu trừ thật."""
    return f"{v:g}".replace(".", ",").replace("-", "−")


def truc_viet(*axs, x=True, y=True):
    from matplotlib.ticker import FuncFormatter
    for a in axs:
        if x:
            a.xaxis.set_major_formatter(FuncFormatter(so_viet))
        if y:
            a.yaxis.set_major_formatter(FuncFormatter(so_viet))


# ---------------------------------------------------------------- matplotlib

def plt_chung():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": ["Times New Roman", "DejaVu Sans"], "font.size": 9, "mathtext.fontset": "stix",
        "axes.edgecolor": MUC_PHU, "axes.labelcolor": MUC_CHU, "axes.linewidth": 0.6,
        "xtick.color": MUC_PHU, "ytick.color": MUC_PHU, "xtick.labelcolor": MUC_CHU, "ytick.labelcolor": MUC_CHU,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": "white",
    })
    return plt


# ---------------------------------------------------------------- Hình 2.2

def chon_doan(mas, meta, giong: str, giay: float, cau: str | None):
    """(id, i, k): đoạn âm tiết i..k giữa hai dấu câu, dài gần --giay, nhiều thanh khác nhau nhất."""
    if cau:
        ung_vien = [cau]
    else:
        def cer(m):
            try:
                return float(m.get("cer_2asr") or "nan")
            except ValueError:
                return float("nan")
        ung_vien = sorted(u for u, r in mas.items() if r["tap"] == "val" and u in meta
                          and meta[u]["ten"] == giong and cer(meta[u]) == 0)
    tot = None
    for u in ung_vien:
        at = am_tiet(mas[u], meta.get(u))
        if not at:
            continue
        n = len(at)
        for i in range(n):
            if i > 0 and not co_dau(at[i - 1][0]):
                continue
            for k in range(i, n):
                dai = (at[k][3] - at[i][2]) * HOP / SR
                if dai > giay + 0.7:
                    break
                if dai < giay - 1.0 or not (co_dau(at[k][0]) or k == n - 1):
                    continue
                diem = (len({at[j][1] for j in range(i, k + 1)}), -abs(dai - giay))
                if tot is None or diem > tot[0]:
                    tot = (diem, u, i, k)
    if tot is None and cau:                           # câu chỉ định không có đoạn giữa hai dấu câu: lấy từ đầu câu
        at = am_tiet(mas[cau], meta.get(cau))
        if not at:
            sys.exit(f"[LỖI] {cau}: không có trong MAS/metadata hoặc số từ chữ Việt khác số từ IPA")
        k = max(j for j in range(len(at)) if (at[j][3] - at[0][2]) * HOP / SR <= giay + 0.7)
        return cau, 0, k
    if tot is None:
        sys.exit(f"[LỖI] không tìm được đoạn {giay} s nào cho giọng {giong}; thử --giay khác hoặc --cau")
    return tot[1], tot[2], tot[3]


def ve_22(plt, mas, meta, wav, bang_st, u, i, k, out: Path):
    import librosa
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory
    r, m = mas[u], meta[u]
    at = am_tiet(r, m)
    y = doc_wav(wav[u])
    mel = mel_log(y)
    if mel.shape[1] != int(r["so_khung"]):
        raise AssertionError(f"{u}: mel {mel.shape[1]} khung, MAS {r['so_khung']} khung")
    san, tran = san_tran_cua(int(r["spk"]), bang_st, [y])
    tt, f0 = f0_praat(y, san, tran)

    k0 = max(0, at[i][2] - 8)
    k1 = min(mel.shape[1], at[k][3] + 8)
    t0, dai = k0 * HOP / SR, (k1 - k0) * HOP / SR
    doan = at[i:k + 1]

    fig, (a0, a1, a2) = plt.subplots(3, 1, figsize=(6.5, 5.2), sharex=True,
                                     gridspec_kw=dict(height_ratios=[0.8, 2.0, 1.7], hspace=0.12))
    # (a) dạng sóng
    ys = y[k0 * HOP:k1 * HOP]
    a0.plot(np.arange(len(ys)) / SR, ys, lw=0.35, color=MUC_CHU)
    a0.set_ylabel("Biên độ")
    a0.set_yticks([])
    # (b) mel-spectrogram, trục tung ghi tần số trung tâm của dải mel
    a1.imshow(mel[:, k0:k1], origin="lower", aspect="auto", cmap="magma", interpolation="nearest",
              extent=[0, dai, -0.5, N_MELS - 0.5])
    tam = librosa.mel_frequencies(n_mels=N_MELS + 2, fmin=FMIN, fmax=FMAX)[1:-1]
    moc = [250, 500, 1000, 2000, 4000, 7000]
    a1.set_yticks([int(np.argmin(np.abs(tam - f))) for f in moc], [so_viet(f / 1000) for f in moc])
    a1.set_ylabel("Tần số (kHz)")
    for _, _, a, b in doan:
        for kk in (a, b):
            a1.axvline((kk - k0) * HOP / SR, color="white", lw=0.5, alpha=0.55)
    # (c) F0, chấm theo màu thanh của âm tiết chứa nó
    chon = (tt >= t0) & (tt < t0 + dai)
    a2.scatter(tt[chon] - t0, f0[chon], s=1.2, color="#b3b3b3", lw=0, zorder=2)
    huu = f0[chon][~np.isnan(f0[chon])]
    lo, hi = np.percentile(huu, [1, 99])
    bien = (hi - lo)
    for j, (w, th, a, b) in enumerate(doan):
        x0, x1 = (a - k0) * HOP / SR, (b - k0) * HOP / SR
        if j % 2 == 0:
            a2.axvspan(x0, x1, color="#f2f2f2", lw=0, zorder=0)
        s = (tt >= t0 + x0) & (tt < t0 + x1)
        a2.scatter(tt[s] - t0, f0[s], s=3.5, color=MAU[th], lw=0, zorder=3)
    a2.set_ylim(lo - 0.75 * bien, hi + 0.12 * bien)
    a2.set_ylabel("F0 (Hz)")
    a2.set_xlabel("Thời gian (s)")
    a2.set_xlim(0, dai)
    # chữ của từng âm tiết, hai hàng so le để không chồng nhau
    tr = blended_transform_factory(a2.transData, a2.transAxes)
    for j, (w, th, a, b) in enumerate(doan):
        xc = ((a + b) / 2 - k0) * HOP / SR
        a2.text(xc, 0.13 if j % 2 == 0 else 0.03, w, transform=tr, ha="center", va="bottom", fontsize=7.5,
                color=MUC_CHU)
    thanh_co = [t for t in THANH if any(th == t for _, th, _, _ in doan)]
    a2.legend([Line2D([], [], marker="o", ls="", color=MAU[t], markersize=4) for t in thanh_co], thanh_co,
              loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=len(thanh_co), fontsize=8, handletextpad=0.2,
              columnspacing=1.0, title="Màu chấm F0 theo thanh của âm tiết", title_fontsize=8)
    for a in (a0, a1, a2):
        a.tick_params(labelsize=8)
    truc_viet(a2)
    duong = out / "hinh_2_2.png"
    fig.savefig(duong)
    plt.close(fig)
    cau_chu = " ".join(w for w, _, _, _ in doan)
    print(f"Hình 2.2: {duong}\n  câu {u} ({ten_giong(m)}), âm tiết {i}–{k}, {dai:.2f} s, Praat sàn {san:.0f} Hz, "
          f"trần {tran:.0f} Hz\n  \"{cau_chu}\"\n  thanh có mặt: {', '.join(thanh_co)}")
    return doan


# ---------------------------------------------------------------- Hình 2.3

def ve_23(plt, mas, meta, wav, bang_st, giong: str, so_cau: int, out: Path):
    from matplotlib.lines import Line2D
    ds = sorted(u for u, r in mas.items() if r["tap"] == "train" and u in meta and meta[u]["ten"] == giong
                and u in wav)
    if not ds:
        sys.exit(f"[LỖI] không có câu train nào của giọng {giong}")
    if so_cau and so_cau < len(ds):
        ds = [ds[j] for j in np.linspace(0, len(ds) - 1, so_cau).round().astype(int)]
    spk = int(mas[ds[0]]["spk"])
    san, tran = san_tran_cua(spk, bang_st, [doc_wav(wav[u]) for u in ds[:20]])
    luoi = np.linspace(0, 1, 21)
    duong_hz = {t: [] for t in THANH}
    dai_ms = {t: [] for t in THANH}
    tat_ca, bo = [], {"đầu/cuối câu, dấu câu": 0, "tắc p t c ch": 0, "độ dài": 0, "ít hữu thanh": 0, "dải > 12": 0}
    for n, u in enumerate(ds, 1):
        at = am_tiet(mas[u], meta[u])
        if not at:
            continue
        tt, f0 = f0_praat(doc_wav(wav[u]), san, tran)
        tat_ca.append(f0[~np.isnan(f0)])
        for j, (w, th, a, b) in enumerate(at):
            if j == 0 or j == len(at) - 1 or co_dau(w) or co_dau(at[j - 1][0]):
                bo["đầu/cuối câu, dấu câu"] += 1
                continue
            if tac(w):
                bo["tắc p t c ch"] += 1
                continue
            if not 0.08 <= (b - a) * HOP / SR <= 0.6:
                bo["độ dài"] += 1
                continue
            s = (tt >= a * HOP / SR) & (tt < b * HOP / SR)
            x, f = tt[s], f0[s]
            v = ~np.isnan(f)
            if v.sum() < 10 or v.mean() < 0.3:
                bo["ít hữu thanh"] += 1
                continue
            st = 12 * np.log2(f[v])
            if np.percentile(st, 90) - np.percentile(st, 10) > 12:
                bo["dải > 12"] += 1
                continue
            d, c = np.flatnonzero(v)[[0, -1]]
            x, f = x[d:c + 1], f[d:c + 1]
            vv = ~np.isnan(f)
            f = np.interp(x, x[vv], f[vv])                    # nội suy khung vô thanh ở giữa
            duong_hz[th].append(np.interp(luoi, (x - x[0]) / (x[-1] - x[0]), f))
            dai_ms[th].append((x[-1] - x[0]) * 1000)
        if n % 50 == 0:
            print(f"  Hình 2.3: {n}/{len(ds)} câu", flush=True)
    trung_vi = float(np.median(np.concatenate(tat_ca)))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    cuoi = []
    for t in THANH:
        if not duong_hz[t]:
            continue
        tb = (12 * np.log2(np.array(duong_hz[t]) / trung_vi)).mean(axis=0)
        kieu = dict(color=MAU[t], ls=NET[t], lw=1.6, marker=DAU_CHAM[t], markersize=3.5, markevery=5)
        a1.plot(luoi, tb, **kieu)
        x_ms = luoi * float(np.mean(dai_ms[t]))
        a2.plot(x_ms, tb, **kieu)
        cuoi.append([t, x_ms[-1], tb[-1]])
    # nhãn chữ ở cuối mỗi đường của (b): giãn đều quanh vị trí thật cho khỏi chồng nhau (cách nhau ≥ 0,8 nửa cung)
    cuoi.sort(key=lambda z: z[2])
    for _ in range(100):
        for j in range(1, len(cuoi)):
            if cuoi[j][2] - cuoi[j - 1][2] < 0.8:
                giua = (cuoi[j][2] + cuoi[j - 1][2]) / 2
                cuoi[j - 1][2], cuoi[j][2] = giua - 0.4, giua + 0.4
    for t, x, yv in cuoi:
        a2.text(x + 6, yv, t, va="center", fontsize=8, color=MUC_CHU)
    for a in (a1, a2):
        a.axhline(0, color=MUC_LUOI, lw=0.6, zorder=0)
        a.tick_params(labelsize=8)
    truc_viet(a1, a2)
    a1.set_xlabel("Thời gian chuẩn hóa")
    a2.set_xlabel("Thời gian (ms)")
    a1.set_ylabel("F0 (nửa cung so với trung vị)")
    a1.set_title("(a)", fontsize=9)
    a2.set_title("(b)", fontsize=9)
    a2.set_xlim(right=a2.get_xlim()[1] + 45)
    co = [t for t in THANH if duong_hz[t]]
    fig.legend([Line2D([], [], color=MAU[t], ls=NET[t], lw=1.6, marker=DAU_CHAM[t], markersize=3.5) for t in co],
               [f"{t} (n = {len(duong_hz[t])})" for t in co], fontsize=8, loc="upper center",
               bbox_to_anchor=(0.5, -0.06), ncol=3, handlelength=2.6, columnspacing=1.5)
    duong = out / "hinh_2_3.png"
    fig.savefig(duong)
    plt.close(fig)
    m = meta[ds[0]]
    print(f"Hình 2.3: {duong}\n  giọng {ten_giong(m)}, {len(ds)} câu train, Praat sàn {san:.0f} Hz, trần {tran:.0f} Hz, "
          f"trung vị F0 {trung_vi:.1f} Hz")
    print("  số âm tiết dùng: " + ", ".join(f"{t} {len(duong_hz[t])} (dài TB {np.mean(dai_ms[t]):.0f} ms)"
                                           if duong_hz[t] else f"{t} 0" for t in THANH))
    print("  số âm tiết bỏ: " + ", ".join(f"{k} {v}" for k, v in bo.items()))


# ---------------------------------------------------------------- Hình 2.4

def ve_24(plt, out: Path, so_buoc: int = 4):
    from matplotlib.lines import Line2D
    rng = np.random.default_rng(7)
    n = 6
    x0 = rng.normal(size=(n, 2))
    tam = np.array([[4.5, 2.4], [4.5, -2.4]])
    x1 = tam[np.arange(n) % 2] + 0.3 * rng.normal(size=(n, 2))
    b_min, b_max, s_min = 0.1, 20.0, 1e-4

    def alpha(s):                                       # alpha_s = exp(-T(s)/2), T(s) = tích phân beta từ 0 tới s
        return np.exp(-0.5 * (b_min * s + 0.5 * (b_max - b_min) * s ** 2))

    def vp(t, x0_, x1_):                                # đường đi có điều kiện VP: sigma_t x0 + alpha_{1-t} x1
        a = alpha(1 - t)
        return np.sqrt(1 - a ** 2) * x0_ + a * x1_

    def u_vp(t, x, x1_, h=1e-5):                        # u_t(x|x1) = sigma'_t/sigma_t (x - mu_t) + mu'_t
        mu = lambda s: alpha(1 - s) * x1_
        sg = lambda s: np.sqrt(1 - alpha(1 - s) ** 2)
        return (sg(t + h) - sg(t - h)) / (2 * h) / sg(t) * (x - mu(t)) + (mu(t + h) - mu(t - h)) / (2 * h)

    def ot(t, x0_, x1_):
        return (1 - (1 - s_min) * t) * x0_ + t * x1_

    luoi = np.linspace(0, 1, 200)
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.0), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.06))
    sai = {}
    for a, ten in zip(axs, ("vp", "ot")):
        sai[ten] = []
        for j in range(n):
            duong = np.array([(vp if ten == "vp" else ot)(t, x0[j], x1[j]) for t in luoi])
            a.plot(duong[:, 0], duong[:, 1], color=MAU["ngang"], lw=1.4, zorder=2)
            x = x0[j].copy()
            buoc = [x.copy()]
            for s in range(so_buoc):
                t = s / so_buoc
                v = u_vp(t, x, x1[j]) if ten == "vp" else x1[j] - (1 - s_min) * x0[j]
                x = x + v / so_buoc
                buoc.append(x.copy())
            buoc = np.array(buoc)
            a.plot(buoc[:, 0], buoc[:, 1], color=MAU["huyền"], ls="--", lw=1.0, marker="o", markersize=3.2, zorder=3)
            sai[ten].append(float(np.linalg.norm(buoc[-1] - x1[j])))
        a.scatter(x0[:, 0], x0[:, 1], s=26, facecolor="white", edgecolor=MUC_CHU, lw=0.9, zorder=4)
        a.scatter(x1[:, 0], x1[:, 1], s=26, color=MUC_CHU, lw=0, zorder=4)
        a.set_aspect("equal", adjustable="datalim")
        a.set_xticks([])
        a.set_yticks([])
        for sp in ("left", "bottom"):
            a.spines[sp].set_visible(False)
    axs[0].set_title("(a) Mô hình khuếch tán: đường cong", fontsize=9)
    axs[1].set_title("(b) OT-CFM: đường thẳng", fontsize=9)
    fig.legend([Line2D([], [], color=MAU["ngang"], lw=1.4),
                Line2D([], [], color=MAU["huyền"], ls="--", lw=1.0, marker="o", markersize=3.2),
                Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor=MUC_CHU, markersize=5),
                Line2D([], [], ls="", marker="o", color=MUC_CHU, markersize=5)],
               ["đường đi đúng", f"{so_buoc} bước Euler", "nhiễu $x_0$", "dữ liệu $x_1$"],
               loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    duong = out / "hinh_2_4.png"
    fig.savefig(duong)
    plt.close(fig)
    print(f"Hình 2.4: {duong}\n  khoảng cách TB từ điểm cuối {so_buoc} bước Euler tới x1: khuếch tán "
          f"{np.mean(sai['vp']):.3f}, OT-CFM {np.mean(sai['ot']):.5f}")


# ---------------------------------------------------------------- Hình 2.6

def nhan_ky_hieu(c: str) -> str:
    if c == " ":
        return "␣"
    if unicodedata.combining(c):
        return "◌" + c
    return c


def ve_26(plt, mas, meta, wav, u, i_doan: int, k_doan: int, so_am_tiet: int, out: Path):
    from matplotlib.transforms import blended_transform_factory
    r, m = mas[u], meta[u]
    at = am_tiet(r, m)
    ipa = r["ipa"]
    dd = np.array(list(map(int, r["do_dai"].split())))
    if len(dd) != 2 * len(ipa) + 1:
        raise AssertionError(f"{u}: do_dai có {len(dd)} giá trị, cần {2 * len(ipa) + 1}")
    # chọn so_am_tiet âm tiết liền nhau trong đoạn của Hình 2.2, nằm giữa một cụm: không có dấu câu ở âm tiết đứng trước
    # và ở các âm tiết được chọn, để trong khung hình không có khoảng ngừng (MAS dồn khoảng ngừng vào ký hiệu kề bên)
    i = next((j for j in range(max(1, i_doan), k_doan - so_am_tiet + 2)
              if not any(co_dau(at[q][0]) for q in range(j - 1, j + so_am_tiet))), i_doan)
    k = min(len(at) - 1, i + so_am_tiet - 1)
    # vị trí ký tự của từng từ IPA (từ = âm tiết)
    vt, p = [], 0
    for tu in ipa.split(" "):
        vt.append((p, p + len(tu)))
        p += len(tu) + 1
    c0, c1 = vt[i][0], vt[k][1]                        # ký tự [c0, c1) của các âm tiết i..k
    h0, h1 = 2 * c0, 2 * c1 + 1                        # ký hiệu đã chèn trống: trống trước c0 .. trống sau c1-1
    cong = np.concatenate([[0], np.cumsum(dd)])
    k0, k1 = int(cong[h0]), int(cong[h1])
    nhan = []
    for h in range(h0, h1):
        nhan.append("·" if h % 2 == 0 else nhan_ky_hieu(ipa[(h - 1) // 2]))
    A = np.zeros((h1 - h0, k1 - k0))
    for h in range(h0, h1):
        A[h - h0, cong[h] - k0:cong[h + 1] - k0] = 1

    y = doc_wav(wav[u])
    mel = mel_log(y)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.5, 6.2), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.0, 3.2], hspace=0.06))
    a1.imshow(mel[:, k0:k1], origin="lower", aspect="auto", cmap="magma", interpolation="nearest",
              extent=[k0 - 0.5, k1 - 0.5, -0.5, N_MELS - 0.5])
    a1.set_ylabel("Dải mel")
    tr = blended_transform_factory(a1.transData, a1.transAxes)
    for w, _, a, b in at[i:k + 1]:
        a1.text((a + b) / 2, 1.04, w, transform=tr, ha="center", va="bottom", fontsize=9, color=MUC_CHU)
        for kk in (a, b):
            a1.axvline(kk - 0.5, color="white", lw=0.6, alpha=0.6)
    a2.imshow(A, origin="lower", aspect="auto", cmap="Greys", interpolation="nearest",
              extent=[k0 - 0.5, k1 - 0.5, -0.5, h1 - h0 - 0.5])
    a2.set_yticks(range(h1 - h0), nhan)
    for t in a2.get_yticklabels():
        t.set_fontfamily("DejaVu Sans")
        t.set_fontsize(6.5)
    for h in range(h1 - h0 + 1):
        a2.axhline(h - 0.5, color=MUC_LUOI, lw=0.3, zorder=0)
    a2.set_xlabel("Khung mel (1 khung ≈ 11,6 ms)")
    a2.set_ylabel("Ký hiệu đầu vào (· = ký hiệu trống chèn giữa)")
    for a in (a1, a2):
        a.tick_params(labelsize=8)
    duong = out / "hinh_2_6.png"
    fig.savefig(duong)
    plt.close(fig)
    print(f"Hình 2.6: {duong}\n  câu {u} ({ten_giong(m)}), âm tiết {i}–{k} "
          f"\"{' '.join(w for w, _, _, _ in at[i:k + 1])}\", {h1 - h0} ký hiệu × {k1 - k0} khung")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Vẽ Hình 2.2, 2.3, 2.4, 2.6 của chương 2 (chỉ CPU).")
    ap.add_argument("--hinh", nargs="+", default=["2.2", "2.3", "2.4", "2.6"], choices=["2.2", "2.3", "2.4", "2.6"])
    ap.add_argument("--giong", default="hong_nhung", help="giọng cho Hình 2.2, 2.3, 2.6 (mặc định hong_nhung)")
    ap.add_argument("--cau", default=None, help="id câu cho Hình 2.2 và 2.6 (mặc định CHON_MAC_DINH)")
    ap.add_argument("--doan", nargs=2, type=int, default=None, metavar=("DAU", "CUOI"),
                    help="âm tiết đầu và cuối (đếm từ 0) của đoạn trong --cau; không ghi thì tự chọn trong câu")
    ap.add_argument("--tu-chon", action="store_true", help="tự chọn đoạn trong val thay cho CHON_MAC_DINH")
    ap.add_argument("--giay", type=float, default=5.0, help="độ dài đoạn khi tự chọn (giây)")
    ap.add_argument("--so-am-tiet", type=int, default=3, help="số âm tiết của Hình 2.6")
    ap.add_argument("--so-cau", type=int, default=300, help="số câu train cho Hình 2.3 (0 = tất cả)")
    ap.add_argument("--mas", type=Path, default=GOC / "data/matcha/giai_doan_b/mas")
    ap.add_argument("--matcha", type=Path, default=Path("E:/Research/Matcha-TTS"))
    ap.add_argument("--out", type=Path, default=GOC / "docs/hinh/chuong_2")
    args = ap.parse_args()
    args.meta = args.matcha / "data/da_giong_v2b/metadata.tsv"
    args.filelists = args.matcha / "data/da_giong_v2b/filelists"
    args.nhan2b = args.matcha / "data/p3/nhan_2b/thong_tin.json"
    args.out.mkdir(parents=True, exist_ok=True)

    plt = plt_chung()
    if "2.4" in args.hinh:
        ve_24(plt, args.out)
    if not {"2.2", "2.3", "2.6"} & set(args.hinh):
        return
    mas, meta, wav, bang_st = nap(args)
    if {"2.2", "2.6"} & set(args.hinh):
        if args.cau and args.doan:
            u, (i, k) = args.cau, args.doan
            at = am_tiet(mas[u], meta.get(u)) if u in mas else None
            if not at or not 0 <= i <= k < len(at):
                sys.exit(f"[LỖI] {u}: không có trong MAS/metadata, hoặc --doan {i} {k} ngoài 0–{len(at or []) - 1}")
        elif args.cau or args.tu_chon or args.giong != CHON_MAC_DINH[0].rsplit("_v2_", 1)[0]:
            u, i, k = chon_doan(mas, meta, args.giong, args.giay, args.cau)
        else:
            u, i, k = CHON_MAC_DINH
        if "2.2" in args.hinh:
            ve_22(plt, mas, meta, wav, bang_st, u, i, k, args.out)
        if "2.6" in args.hinh:
            ve_26(plt, mas, meta, wav, u, i, k, args.so_am_tiet, args.out)
    if "2.3" in args.hinh:
        ve_23(plt, mas, meta, wav, bang_st, args.giong, args.so_cau, args.out)


if __name__ == "__main__":
    main()
