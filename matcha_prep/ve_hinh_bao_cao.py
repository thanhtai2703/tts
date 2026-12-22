#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vẽ năm hình của báo cáo cuối kỳ (docs/baocaocuoiky/hinh/). Chỉ dùng CPU, không nạp mô hình. Chạy từ E:/Research/Final trong
env matcha_demo (có librosa, praat-parselmouth, matplotlib):

  conda activate matcha_demo
  python matcha_prep/ve_hinh_bao_cao.py                     # cả năm hình
  python matcha_prep/ve_hinh_bao_cao.py --hinh 4.1 4.3      # vẽ lại vài hình

Hình 3.1  sơ đồ khối của mô hình, đánh dấu ba thay đổi A, B, C. Đường nối theo mã trong matcha/models: mã người nói đi vào
          bộ mã hóa (TextEncoder.forward) và vào đầu vào bộ giải mã (CFM: in_channels + spk_emb_dim) ở mọi phiên bản; A là
          MatchaTTS.vector_giong rồi Decoder.giong_mlp cộng vào biểu diễn thời gian; B chỉ dùng khi zero-shot
Hình 3.2  quy trình dữ liệu giọng đích và số đoạn còn lại (data/matcha/clean12/chon_loai.tsv, bao_cao_xuat.md)
Hình 4.1  tỷ số thời lượng, tốc độ đọc, độ dài trung bình một khoảng ngừng trên 399 câu, đọc từ
          so_lieu_bao_cao/bao_cao_de_cuong.md. Khoảng tin cậy 95 % theo câu; độ dài khoảng ngừng không có khoảng tin cậy
Hình 4.2  tỷ số thời lượng của 12 giọng, đối chứng và A+C, đọc từ so_lieu_bao_cao/bao_cao_doi_chung.md mục 4
Hình 4.3  phổ mel và F0 của một câu ở bản ghi thật, đối chứng, A+C (audio trong do_rtf_cpu/listen, HiFi-GAN dùng chung).
          Cách chọn câu, không nghe và không nhìn hình trước: trong các câu của do_rtf_cpu/listen có bản ghi thật dài 5–8 giây
          và ít nhất hai khoảng ngừng, lấy câu có |tỷ số đối chứng − 0,795| + |tỷ số A+C − 0,962| nhỏ nhất, tức gần trung bình
          399 câu nhất. Khoảng ngừng tính như danh_gia.khoang_ngung_x: khung 10 ms, dưới phân vị 99 trừ 25 dB, dài ≥ 0,2 s
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8")
csv.field_size_limit(2 ** 31 - 1)

GOC = Path(__file__).resolve().parents[1]
RA = GOC / "docs/baocaocuoiky/hinh"
SR, HOP, N_FFT, WIN, N_MELS, FMIN, FMAX = 22050, 256, 1024, 1024, 80, 0, 8000
RONG = 15.5 / 2.54                                             # bề rộng vùng chữ (inch)
CHU, PHU, LUOI = "#191919", "#555555", "#d9d9d9"
# Màu theo đối tượng, cố định ở mọi hình; bản ghi thật là mốc nên dùng màu xám. Ba màu còn lại đã qua validate_palette.js.
MAU = {"that": "#8a8a8a", "goc": "#f47230", "a": "#00b894", "ac": "#257de0"}
TEN = {"that": "Bản ghi\nthật", "goc": "Đối\nchứng", "a": "A", "ac": "A+C"}
THU_MUC = {"that": "_goc", "goc": "ct_moi_doi_chung_step029999_round_t0.3_k1_idaudio",
           "ac": "ct_moi_step029999_round_t0.3_k1_idaudio"}
TB_399 = {"goc": 0.795, "ac": 0.962}


def viet(x: float, n: int = 2) -> str:
    return f"{x:.{n}f}".replace(".", ",")


def so(s: str) -> float:
    return float(s.strip().replace("%", "").replace(",", "."))


def bang(p: Path, cot_dau: str) -> list[list[str]]:
    """Các dòng của bảng Markdown đầu tiên có ô đầu là cot_dau (gồm dòng tiêu đề, bỏ dòng gạch)."""
    ra, dang = [], False
    for d in p.read_text(encoding="utf-8").splitlines():
        if not d.startswith("|"):
            if dang:
                break
            continue
        o = [x.strip() for x in d.strip().strip("|").split("|")]
        dang = dang or o[0] == cot_dau
        if dang and not re.fullmatch(r"[-: ]+", o[0]):
            ra.append(o)
    if not ra:
        raise SystemExit(f"{p}: không thấy bảng có cột đầu '{cot_dau}'")
    return ra


def kieu(plt):
    plt.rcParams.update({
        "font.family": ["Times New Roman", "DejaVu Sans"], "font.size": 10, "mathtext.fontset": "stix",
        "text.color": CHU, "axes.labelcolor": CHU, "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.7,
        "xtick.color": CHU, "ytick.color": PHU, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.6,
        "figure.facecolor": "white", "savefig.facecolor": "white"})


def luu(plt, fig, ten: str):
    p = RA / ten
    fig.savefig(p, dpi=300)
    plt.close(fig)
    print(f"đã ghi {p}")


# ---------------------------------------------------------------- sơ đồ khối

def hop(ax, x0, y0, x1, y1, chu, day=False, net="-", nen="white", co=9.5):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x0 + 0.06, y0 + 0.06), x1 - x0 - 0.12, y1 - y0 - 0.12,
                                boxstyle="round,pad=0.06,rounding_size=0.1", fc=nen, ec=CHU, ls=net,
                                lw=1.6 if day else 0.9, zorder=2))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, chu, ha="center", va="center", fontsize=co, linespacing=1.25, zorder=3)


def ten_mui(ax, diem, net="-", dau=True):
    """Đường gấp khúc qua các điểm, mũi tên ở điểm cuối."""
    x, y = zip(*diem)
    ax.plot(x[:-1] if dau and len(diem) > 2 else x[:1], y[:-1] if dau and len(diem) > 2 else y[:1], color=CHU, lw=0.9,
            ls=net, zorder=1, solid_joinstyle="miter")
    if dau:
        ax.annotate("", xy=diem[-1], xytext=diem[-2],
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color=CHU, ls=net, shrinkA=0, shrinkB=0,
                                    mutation_scale=9), zorder=1)


def nhan(ax, x, y, chu):
    ax.plot(x, y, "o", ms=15, mfc=CHU, mec="white", mew=1.0, zorder=5, clip_on=False)
    ax.text(x, y - 0.015, chu, ha="center", va="center_baseline", fontsize=10, fontweight="bold", color="white", zorder=6)


def hinh_3_1(plt):
    fig, ax = plt.subplots(figsize=(RONG, 6.0))
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.995)
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    xam = "#ececec"
    # đầu vào
    hop(ax, 0.1, 9.1, 3.1, 9.95, "Văn bản tiếng Việt")
    hop(ax, 3.45, 9.1, 6.35, 9.95, "Audio mẫu\n(khoảng 3 giây)")
    hop(ax, 6.9, 9.1, 9.9, 9.95, "Mã người nói\n(mã rỗng khi zero-shot)")
    hop(ax, 0.1, 7.75, 3.1, 8.5, "Chuẩn hóa, phiên âm IPA")
    hop(ax, 3.45, 7.75, 6.35, 8.5, "Phổ mel, 259 khung")
    ten_mui(ax, [(1.6, 9.1), (1.6, 8.5)]); ten_mui(ax, [(4.9, 9.1), (4.9, 8.5)])
    # bộ mã hóa
    hop(ax, 0.1, 6.3, 6.35, 7.15, "Bộ mã hóa dùng chung (6 lớp tự chú ý)\nđọc audio mẫu và chuỗi ký hiệu trên cùng một chuỗi")
    ten_mui(ax, [(1.6, 7.75), (1.6, 7.15)]); ten_mui(ax, [(4.9, 7.75), (4.9, 7.15)])
    ten_mui(ax, [(7.6, 9.1), (7.6, 6.72), (6.35, 6.72)])
    ax.text(7.7, 7.42, "ghép vào\nmọi vị trí", fontsize=8.5, color=PHU, va="center")
    # C, mở rộng chuỗi
    hop(ax, 0.1, 4.75, 3.1, 5.6, "Dự đoán thời lượng\nbằng Flow Matching", day=True, nen=xam)
    nhan(ax, 0.16, 5.56, "C")
    ten_mui(ax, [(1.6, 6.3), (1.6, 5.6)])
    ax.text(1.7, 5.98, "phần văn bản", fontsize=8.5, color=PHU, va="center")
    hop(ax, 0.1, 3.35, 4.7, 4.1, "Mở rộng chuỗi theo thời lượng")
    ten_mui(ax, [(1.6, 4.75), (1.6, 4.1)]); ten_mui(ax, [(3.95, 6.3), (3.95, 4.1)])
    ax.text(4.03, 4.72, "trung bình\nâm học", fontsize=8.5, color=PHU, va="center")
    # A
    hop(ax, 5.2, 4.55, 9.0, 5.6, "Véc-tơ giọng: trung bình đầu ra\nphần audio mẫu, ghép mã người nói", day=True, nen=xam)
    nhan(ax, 5.26, 5.56, "A")
    ten_mui(ax, [(5.75, 6.3), (5.75, 5.6)])
    ax.text(5.65, 5.98, "phần\naudio mẫu", fontsize=8.5, color=PHU, va="center", ha="right")
    ten_mui(ax, [(7.6, 6.72), (7.6, 5.6)])
    # bộ giải mã
    hop(ax, 0.1, 1.75, 9.0, 2.6, "Bộ giải mã phổ mel (mạng U-Net học trường vận tốc, 10 bước Euler từ nhiễu ngẫu nhiên)")
    ten_mui(ax, [(2.4, 3.35), (2.4, 2.6)]); ten_mui(ax, [(7.1, 4.55), (7.1, 2.6)])
    ax.text(7.0, 3.55, "cộng vào biểu diễn thời gian\ncủa từng khối phần dư", fontsize=8.5, color=PHU, va="center",
            ha="right")
    ten_mui(ax, [(9.6, 9.1), (9.6, 2.17), (9.0, 2.17)])
    ax.text(9.5, 3.55, "ghép vào\nđầu vào\nbộ giải mã", fontsize=8.5, color=PHU, va="center", ha="right")
    # B
    hop(ax, 6.0, 0.15, 9.9, 1.05, "Hướng dẫn khi sinh (CFG, $w=2$)\nchỉ dùng khi zero-shot", day=True, net="--", nen=xam)
    nhan(ax, 6.06, 1.01, "B")
    ten_mui(ax, [(7.95, 1.05), (7.95, 1.75)], net="--")
    # vocoder
    hop(ax, 0.1, 0.15, 2.7, 1.05, "HiFi-GAN\n(phổ mel → dạng sóng)")
    hop(ax, 3.3, 0.15, 5.4, 1.05, "Tiếng nói\ntổng hợp")
    ten_mui(ax, [(1.4, 1.75), (1.4, 1.05)]); ten_mui(ax, [(2.7, 0.6), (3.3, 0.6)])
    luu(plt, fig, "hinh_3_1.png")


def hinh_3_2(plt):
    loai = {}
    for r in csv.DictReader(open(GOC / "data/matcha/clean12/chon_loai.tsv", encoding="utf-8"), delimiter="\t"):
        loai[r["ly_do"]] = loai.get(r["ly_do"], 0) + 1
    meta = list(csv.DictReader(open(GOC / "data/matcha/clean12/metadata.tsv", encoding="utf-8"), delimiter="\t"))
    n_tr, n_va = (sum(r["split"] == s for r in meta) for s in ("train", "val"))
    n_chen = sum(1 for d in open(GOC / "data/matcha/clean12/chen.jsonl", encoding="utf-8") if d.strip())
    n_vao = n_chen + sum(loai.values())
    trung_loi = loai["val_trung_train"] + loai["val_text_overlap"]
    qua_so = loai["val_thua"] + loai["gioi_han_val"]
    tu_la = loai["tu_la"] + loai["val_tu_la"]
    f = lambda n: f"{n:,}".replace(",", ".")
    print(f"Hình 3.2: {n_vao} -> loại {sum(loai.values())} {loai} -> {n_chen} -> {n_tr + n_va} = {n_tr} + {n_va}")
    buoc = [("Bản ghi nguồn\n(podcast, YouTube)", "", None),
            ("Tách giọng, phân đoạn", "Demucs, Silero VAD; đoạn 2–11 giây", None),
            ("Chép lời, đối chiếu", "PhoWhisper-large và wav2vec 2.0; tốc độ đọc", None),
            ("Kiểm tra chất lượng âm thanh", "DNSMOS P.835, khoảng ngừng", None),
            ("Kiểm tra người nói", "so với tâm giọng ECAPA-TDNN", None),
            ("Chuẩn hóa âm lượng", "−20 LUFS theo bản ghi nguồn", f(n_vao)),
            ("Khử trùng lặp, chia tập", f"loại {sum(loai.values())}: trùng dạng sóng {loai['duplicate_wave']}, trùng nội dung "
             f"{loai['trung_noi_dung']},\ncâu xác thực trùng lời huấn luyện {trung_loi},\ncâu xác thực vượt số lượng {qua_so}, từ lạ {tu_la}", f(n_chen)),
            ("Chèn dấu câu, phiên âm", f"theo khoảng lặng; loại {n_chen - n_tr - n_va} do chuẩn hóa văn bản", f(n_tr + n_va))]
    cao, cach = 0.78, 0.36
    H = len(buoc) * (cao + cach) + cao + 0.5
    fig, ax = plt.subplots(figsize=(RONG, 6.1))
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.995)
    ax.set_xlim(0, 10); ax.set_ylim(0, H); ax.axis("off")
    y = H - 0.42
    ax.text(9.05, H - 0.05, "Số đoạn còn lại", ha="center", va="top", fontsize=9.5, color=PHU)
    for k, (ten, ghi, n) in enumerate(buoc):
        hop(ax, 0.1, y - cao, 3.7, y, ten, nen="#ececec" if k in (6, 7) else "white", co=10)
        ax.text(3.95, y - cao / 2, ghi, va="center", fontsize=9, color=PHU, linespacing=1.3)
        if n:
            ax.text(9.05, y - cao / 2, n, ha="center", va="center", fontsize=12, fontweight="bold")
        for xm in ((1.9,) if k < len(buoc) - 1 else (0.97, 2.83)):
            ten_mui(ax, [(xm, y - cao), (xm, y - cao - cach)])
        y -= cao + cach
    hop(ax, 0.1, y - cao, 1.85, y, f"Huấn luyện\n{f(n_tr)} câu", day=True, co=10)
    hop(ax, 1.95, y - cao, 3.7, y, f"Xác thực\n{f(n_va)} câu", day=True, co=10)
    luu(plt, fig, "hinh_3_2.png")


# ---------------------------------------------------------------- biểu đồ số liệu

def hinh_4_1(plt):
    b = bang(GOC / "so_lieu_bao_cao/bao_cao_de_cuong.md", "Hệ thống")
    cot = {t: i for i, t in enumerate(b[0])}
    hang = {"that": "Audio thật (mốc)", "goc": "Matcha gốc", "a": "+ A (", "ac": "+ A + C ("}
    dong = {k: next(d for d in b[1:] if d[0].startswith(t)) for k, t in hang.items()}
    khung = [("Tỉ lệ độ dài", "Tỷ số thời lượng", "so với bản ghi thật", 3, 1.2),
             ("Tốc độ đọc (âm tiết/s)", "Tốc độ đọc", "tiếng/giây", 2, 5.7),
             ("Độ dài ngừng TB (s)", "Độ dài trung bình\nmột khoảng ngừng", "giây", 2, 0.61)]
    fig, axs = plt.subplots(1, 3, figsize=(RONG, 2.75))
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.17, top=0.82, wspace=0.27)
    for ax, (c, tieu_de, don_vi, le, tran) in zip(axs, khung):
        for x, (k, d) in enumerate(dong.items()):
            m = re.match(r"([\d,]+)(?: ± ([\d,]+))?", d[cot[c]])
            v, e = so(m.group(1)), so(m.group(2)) if m.group(2) else 0
            ax.bar(x, v, width=0.62, color=MAU[k], edgecolor=CHU if k == "that" else "white", lw=0.6,
                   hatch={"goc": "///", "a": "..."}.get(k), zorder=2)
            if e:
                ax.errorbar(x, v, yerr=e, color=CHU, lw=0.9, capsize=2.5, zorder=3)
            ax.text(x, v + e + tran * 0.018, viet(v, 0 if k == "that" and le == 3 else le), ha="center", va="bottom",
                    fontsize=9.5, zorder=4, bbox=dict(fc="white", ec="none", pad=0.6))
            print(f"Hình 4.1 {tieu_de!r} {k}: {v} ± {e}")
        ax.axhline(so(re.match(r"[\d,]+", dong["that"][cot[c]]).group()), color=PHU, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.set_xticks(range(4), [TEN[k] for k in dong], fontsize=9.5); ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, tran); ax.set_xlim(-0.5, 3.5)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ",")); ax.tick_params(axis="y", labelsize=8.5)
        ax.grid(axis="y", color=LUOI, lw=0.5, zorder=0); ax.set_axisbelow(True)
        dong_td = (f"{tieu_de}\n({don_vi})" if "\n" not in tieu_de else f"{tieu_de} ({don_vi})").split("\n")
        for yt, t in zip((1.135, 1.05), dong_td):               # đặt từng dòng theo đường chân chữ để ba khung thẳng nhau
            ax.text(0.5, yt, t, transform=ax.transAxes, ha="center", va="baseline", fontsize=10)
    luu(plt, fig, "hinh_4_1.png")


def hinh_4_2(plt):
    b = bang(GOC / "so_lieu_bao_cao/bao_cao_doi_chung.md", "ID")
    pc = {"Podcast": "Podcast", "Tiên hiệp": "Truyện tiên hiệp", "Kinh dị": "Truyện kinh dị", "Truyện xã hội": "Truyện xã hội",
          "Thiền": "Thiền", "Nấu ăn": "Hướng dẫn\nnấu ăn"}
    fig, ax = plt.subplots(figsize=(RONG, 4.25))
    fig.subplots_adjust(left=0.345, right=0.80, bottom=0.115, top=0.875)
    ax.axvspan(0.95, 1.05, color="#e6e6e6", lw=0, zorder=0); ax.axvline(1, color=PHU, lw=0.9, ls=(0, (4, 3)), zorder=1)
    y, truoc, nhan_y, vt, dat = 0.0, None, [], [], 0
    nhom = {}
    for d in b[1:]:
        if truoc is not None and d[2] != truoc:
            y += 0.55
        truoc = d[2]
        g, _, ac = (so(v) for v in d[-1].split("/"))
        dat += 0.95 <= ac <= 1.05
        ax.plot([g, ac], [y, y], color="#a8a8a8", lw=1.3, zorder=2)
        a1 = ax.scatter(g, y, s=42, marker="s", fc="white", ec=MAU["goc"], lw=1.6, zorder=3)
        a2 = ax.scatter(ac, y, s=52, marker="o", fc=MAU["ac"], ec="white", lw=0.8, zorder=3)
        for xc, v in ((1.12, g), (1.33, ac)):
            ax.text(xc, y, viet(v, 3), transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=10,
                    fontweight="bold" if v is ac and 0.95 <= ac <= 1.05 else "normal")
        nhan_y.append(d[1]); vt.append(y); nhom.setdefault(pc[d[2]], []).append(y)
        y += 1
    for xc, t in ((1.12, "Đối\nchứng"), (1.33, "A+C")):
        ax.text(xc, -0.75, t, transform=ax.get_yaxis_transform(), ha="center", va="bottom", fontsize=9.5, color=PHU)
    ax.set_yticks(vt, nhan_y, fontsize=10); ax.tick_params(axis="y", length=0, colors=CHU)
    for t, ys in nhom.items():
        ax.text(-0.75, np.mean(ys), t, transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=10, color=PHU)
    ax.set_ylim(y - 0.4, -0.7); ax.set_xlim(0.69, 1.07); ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(lambda v, _: viet(v)); ax.tick_params(axis="x", labelsize=9, colors=PHU)
    ax.grid(axis="x", color=LUOI, lw=0.5); ax.set_axisbelow(True)
    ax.set_xlabel("Tỷ số thời lượng (câu sinh / bản ghi thật)")
    from matplotlib.patches import Patch
    ax.legend([a1, a2, Patch(fc="#e6e6e6")], ["Đối chứng", "A+C", "Khoảng 0,95–1,05"], loc="lower right",
              bbox_to_anchor=(1.02, 1.0), ncol=3, frameon=False, fontsize=9.5, handletextpad=0.4, columnspacing=1.6)
    print(f"Hình 4.2: A+C trong 0,95–1,05 ở {dat}/12 giọng")
    luu(plt, fig, "hinh_4_2.png")


# ---------------------------------------------------------------- phổ mel và F0

def ngung(x: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """[(bắt đầu, dài)] giây của các khoảng ngừng trong câu, như danh_gia.khoang_ngung_x (25 dB, ≥ 0,2 s)."""
    h = int(0.01 * sr)
    n = len(x) // h
    db = 20 * np.log10(np.sqrt((x[: n * h].reshape(n, h) ** 2).mean(1)) + 1e-9)
    lang = db < np.percentile(db, 99) - 25.0
    t = np.flatnonzero(~lang)
    d = np.diff(np.concatenate([[0], lang[t[0]:t[-1] + 1].astype(np.int8), [0]]))
    return [((t[0] + a) * h / sr, (b - a) * h / sr) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))
            if (b - a) * h / sr >= 0.2 - 1e-9]


def mel_log(y: np.ndarray) -> np.ndarray:
    """Mel log [80, T] như matcha.utils.audio.mel_spectrogram (ve_hinh_chuong_2.mel_log)."""
    import librosa
    pad = (N_FFT - HOP) // 2
    s = librosa.stft(np.pad(y, (pad, pad), mode="reflect"), n_fft=N_FFT, hop_length=HOP, win_length=WIN, window="hann",
                     center=False)
    loc = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    return np.log(np.clip(loc @ np.sqrt(s.real ** 2 + s.imag ** 2 + 1e-9), 1e-5, None))


def chon_cau() -> tuple[str, dict]:
    goc, ung = GOC / "do_rtf_cpu/listen", []
    for p in sorted((goc / "_goc").glob("*.wav")):
        x = {k: sf.read(goc / t / p.name, dtype="float32")[0] for k, t in THU_MUC.items()}
        dai = len(x["that"]) / SR
        if 5 <= dai <= 8 and len(ngung(x["that"], SR)) >= 2:
            ung.append((sum(abs(len(x[k]) / SR / dai - TB_399[k]) for k in TB_399), p.stem, x))
    ung.sort(key=lambda u: u[:2])
    print(f"Hình 4.3: {len(ung)} câu đủ điều kiện, chọn {ung[0][1]} (lệch {ung[0][0]:.3f})")
    return ung[0][1], ung[0][2]


def hinh_4_3(plt):
    import librosa
    import parselmouth
    cau, x = chon_cau()
    r = next(d for d in csv.DictReader(open(GOC / "data/matcha/clean12/metadata.tsv", encoding="utf-8"), delimiter="\t")
             if d["id"] == cau)
    print(f"  {r['ten']} ({r['phong_cach']}): {r['text_dau']}")
    f0 = lambda y, a, b: parselmouth.Sound(y.astype("float64"), SR).to_pitch_ac(time_step=0.005, pitch_floor=a, pitch_ceiling=b)
    v = f0(x["that"], 60, 500).selected_array["frequency"]     # hai lượt: sàn, trần theo tứ phân vị của bản ghi thật
    q1, q3 = np.percentile(v[v > 0], [25, 75])
    san, tran = 0.75 * q1, 1.5 * q3
    print(f"  Praat: sàn {san:.0f}, trần {tran:.0f} Hz")
    T = max(len(y) for y in x.values()) / SR
    fig = plt.figure(figsize=(RONG, 6.9))
    luoi = fig.add_gridspec(3, 1, left=0.098, right=0.985, top=0.966, bottom=0.065, hspace=0.2)
    axs = [fig.add_subplot(o) for h in luoi for o in h.subgridspec(2, 1, height_ratios=[1.45, 1], hspace=0.08)]
    moc = f0(x["that"], san, tran).selected_array["frequency"]
    ylo, yhi = san * 0.95, tran * 1.02
    ten = {"that": "Bản ghi thật", "goc": "Mô hình đối chứng", "ac": "Mô hình A+C"}
    for k, (key, y) in enumerate(x.items()):
        a, b = axs[2 * k], axs[2 * k + 1]
        m, dai, ng = mel_log(y), len(y) / SR, ngung(y, SR)
        a.imshow(m, origin="lower", aspect="auto", cmap="gray_r", vmin=-11.5, vmax=1.0, interpolation="nearest",
                 extent=(0, m.shape[1] * HOP / SR, 0, N_MELS), rasterized=True)
        moc_hz = [0, 1000, 4000, 8000]
        tan = librosa.mel_frequencies(n_mels=N_MELS + 2, fmin=FMIN, fmax=FMAX)
        a.set_yticks([np.interp(h, tan, np.arange(N_MELS + 2) - 0.5).clip(0, N_MELS) for h in moc_hz], ["0", "1", "4", "8"])
        a.set_ylim(0, N_MELS); a.set_ylabel("Tần số\n(kHz)", fontsize=9)
        ty = "" if key == "that" else f", tỷ số {viet(dai / (len(x['that']) / SR))}"
        a.text(0, 1.03, f"({'abc'[k]}) {ten[key]}: dài {viet(dai)} giây{ty}", transform=a.transAxes, va="bottom", fontsize=10)
        p = f0(y, san, tran)
        v = p.selected_array["frequency"].copy(); v[v == 0] = np.nan
        nhay = np.abs(12 * np.log2(v[1:] / v[:-1])) > 6         # nhảy quãng tám của bộ dò: ngắt nét, không nối dọc
        v = np.insert(v, np.flatnonzero(nhay) + 1, np.nan)
        xs = np.insert(p.xs(), np.flatnonzero(nhay) + 1, np.nan)
        b.plot(xs, v, color=MAU["ac"], lw=1.6, solid_capstyle="round")
        b.set_ylim(ylo, yhi); b.set_ylabel("$F_0$ (Hz)", fontsize=9); b.grid(axis="y", color=LUOI, lw=0.5)
        for t0, d in ng:
            for q in (a, b):
                q.axvspan(t0, t0 + d, fc="none", ec=MAU["goc"], hatch="////", lw=0.8, alpha=0.9)
            b.text(t0 + d / 2, yhi - (yhi - ylo) * 0.06, f"{viet(d)} s", ha="center", va="top", fontsize=9,
                   bbox=dict(fc="white", ec="none", pad=1.2))
        for q in (a, b):
            q.axvline(dai, color=CHU, lw=1.0, ls=(0, (4, 2))); q.tick_params(labelsize=8.5)
            q.set_xlim(0, T * 1.005)
        a.spines["bottom"].set_visible(False); a.tick_params(axis="x", length=0, labelbottom=False)
        b.tick_params(axis="x", labelbottom=k == 2)
        print(f"  {key}: dài {dai:.2f} s, ngừng " + "; ".join(f"{t0:.2f}–{t0 + d:.2f} s (dài {d:.2f})" for t0, d in ng))
    axs[-1].set_xlabel("Thời gian (giây)")
    axs[-1].xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    luu(plt, fig, "hinh_4_3.png")


HINH = {"3.1": hinh_3_1, "3.2": hinh_3_2, "4.1": hinh_4_1, "4.2": hinh_4_2, "4.3": hinh_4_3}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hinh", nargs="+", choices=list(HINH), default=list(HINH))
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kieu(plt)
    RA.mkdir(parents=True, exist_ok=True)
    for h in a.hinh:
        HINH[h](plt)


if __name__ == "__main__":
    main()
