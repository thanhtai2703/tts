#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cắt đoạn ngắn 1–5 s cho P3 (docs/KE_HOACH_KHOA_LUAN.md mục 3.7, giai đoạn B bước B3) từ audio THẬT của các clip train dự
án, theo ranh giới âm tiết MAS (tools_vi/can_chinh_mas.py -> data/matcha/giai_doan_b/mas/train.tsv). Mỗi clip gốc tối đa một
đoạn; mỗi đoạn kèm vùng audio mẫu ngoài trong phần còn lại của clip gốc. Dựng luôn trang nghe kiểm 20 đoạn (bước B4). Chỉ
cần CPU, khoảng 2–3 phút.

  python matcha_prep/cat_doan_ngan.py

Cách cắt:
  - Chỗ ngừng ứng viên (cùng luật với dung_val_ngan.py): sau âm tiết có dấu câu, có đoạn lặng liên tục >= 0,15 s trong khoảng
    từ cuối âm tiết đó - 50 ms tới đầu âm tiết kế + 50 ms (khung năng lượng 220 mẫu, khoảng 10 ms; lặng = thấp hơn p99 của
    clip 25 dB, như do_de_cuong.py). Thời điểm đổi sang chỉ số khung theo đúng bước 220/22 050 s.
  - Đoạn: từ đầu clip hoặc một chỗ ngừng, tới chỗ ngừng sau dấu kết câu (. ? !) hoặc cuối clip; phần có tiếng (đầu âm tiết
    đầu tới cuối âm tiết cuối, theo cột am_tiet đã bỏ lặng) dài 1–5 s. Không lấy đoạn kết thúc ở dấu phẩy và giữ nguyên dấu
    câu của câu gốc: clip train đều kết thúc bằng . hoặc ?, nên văn bản phải khớp ngữ điệu cuối đoạn (val ngắn đổi dấu
    phẩy cuối thành dấu chấm vì chỉ dùng để đo).
  - Bỏ đoạn có âm tiết dài hơn 0,6 s (nghi MAS căn sai), đoạn có biên rơi vào khung có tiếng, đoạn mà phần còn lại của clip
    không có vùng liền đủ so_khung khung audio mẫu, hoặc vùng đó có dưới 2 s tiếng nói. Bỏ clip có số từ văn bản khác số từ
    IPA (không ghép được văn bản của đoạn).
  - Biên đoạn: điểm giữa đoạn lặng, nhưng lặng đầu và lặng cuối không dài hơn trung vị của clip cùng giọng (đo bằng MAS), để
    đoạn ngắn có lặng hai đầu như clip thường (lặng cuối clip chỉ khoảng 60–130 ms; để nguyên nửa chỗ ngừng thì mô hình học
    kéo dài lặng cuối câu). Biên luôn nằm trong đoạn lặng, cách hai đầu đoạn lặng ít nhất 30 ms. Đầu, cuối clip giữ nguyên.
    Fade 10 ms hai đầu như dung_val_ngan.py.
  - Mỗi clip một đoạn: chọn tầng độ dài tiếng (1–2, 2–3,5, 3,5–5 s) đang có ít đoạn nhất trong các tầng clip đó có (cân bằng
    tầng); trong tầng, ưu tiên đoạn trọn câu (bắt đầu ở đầu clip hoặc sau dấu kết câu) hơn đoạn đuôi câu (bắt đầu sau dấu
    phẩy); còn lại ngẫu nhiên. Clip xét theo thứ tự ngẫu nhiên, cùng seed.
Audio mẫu ngoài: vùng liền dài nhất của clip gốc nằm ngoài đoạn (trước điểm cắt đầu hoặc sau điểm cắt cuối), ghi ở cột thứ tư
của filelist dạng <wav gốc>#<mẫu đầu>-<mẫu cuối> (mẫu 22 050 Hz, nửa mở; wav gốc viết như trong filelist gốc). Lúc train,
datamodule cắt ngẫu nhiên so_khung khung trong vùng này làm audio mẫu, không che loss (mã ở bước B8), như ct_abc cắt ngẫu nhiên
audio mẫu trong chính clip. Dòng không có cột thứ tư thì như cũ.
Kết quả:
  --out (mặc định E:/Research/Matcha-TTS/data/doan_ngan, cạnh da_giong_v2b; trên máy thuê để ở ~/doan_ngan và liên kết
  data/doan_ngan như da_giong_v2b): wavs/<giọng>/<id gốc>_n1.wav; metadata.tsv (j0, j1 = âm tiết đầu, cuối trong clip
  gốc, cho nhãn 2b; mau_dau, mau_cuoi = biên đoạn theo mẫu trong clip gốc); filelists/train.txt (wav|spk|ipa|audio mẫu
  ngoài, đường dẫn tính từ --goc); thong_tin.json (tham số, md5 đầu vào và filelist, số đếm).
  --trang (mặc định listen_kiem_doan_ngan): trang nghe kiểm 20 đoạn, 4 mỗi giọng (mỗi tầng một đoạn và một đoạn thêm), mở
  index.html.
"""
import argparse
import csv
import hashlib
import html
import json
import random
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from do_de_cuong import HOP_NL, mat_lang, muc_db  # noqa: E402
from trang_nghe import tao_trang_kiem_cat  # noqa: E402

csv.field_size_limit(1 << 30)
HOP_MEL = 256            # mẫu mỗi khung mel (cột am_tiet, so_khung của MAS)
LANG_MIN = 0.15          # đoạn lặng liên tục ngắn nhất ở chỗ ngừng (giây), như dung_val_ngan.py
LE = 0.05                # nới khoảng tìm lặng quanh ranh giới âm tiết (giây), như dung_val_ngan.py
CACH = 0.03              # biên đoạn cách hai đầu đoạn lặng ít nhất (giây)
NOI_MIN, NOI_MAX = 1.0, 5.0
TANG = [(1.0, 2.0), (2.0, 3.5), (3.5, 5.0)]
AM_TIET_MAX = 0.6
AM_NOI_MIN = 2.0         # giây tiếng nói (khung không lặng) tối thiểu trong vùng audio mẫu
FADE = 0.01
DAU_KET, DAU_PHAY = ".!?…", ",;:"
TAO_BOI = "matcha_prep/cat_doan_ngan.py"
COT = ["id", "ten", "spk", "episode", "goc", "loai", "bat_dau_sau", "ket_thuc_dau", "j0", "j1", "so_am_tiet", "giay_noi",
       "duration_s", "bat_dau", "ket_thuc", "mau_dau", "mau_cuoi", "lang_dau", "lang_cuoi", "audio_mau",
       "giay_vung_audio_mau", "text_norm", "ipa"]


def md5_file(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for khoi in iter(lambda: fh.read(1 << 20), b""):
            h.update(khoi)
    return h.hexdigest()


def doc_tsv(p: Path) -> list[dict]:
    with Path(p).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def tang_cua(noi: float) -> int:
    for k, (a, b) in enumerate(TANG):
        if a <= noi < b or (k == len(TANG) - 1 and noi <= b):
            return k
    raise ValueError(noi)


def spans_giay(r: dict, sr: int) -> list[tuple[float, float]]:
    return [(int(a) * HOP_MEL / sr, int(b) * HOP_MEL / sr) for a, b in (s.split("-") for s in r["am_tiet"].split())]


def khoang_lang(spans, lang, hop, loai) -> dict:
    """{j: (đầu, cuối) đoạn lặng liên tục dài nhất (giây)} sau âm tiết j có dấu câu, như dung_val_ngan.diem_cat nhưng trả cả
    đoạn lặng và đổi giây -> khung theo đúng bước hop của mặt nạ lặng."""
    out = {}
    for j in range(len(spans) - 1):
        if not loai[j]:
            continue
        a = int(max(0.0, spans[j][1] - LE) / hop)
        b = min(int((spans[j + 1][0] + LE) / hop) + 1, len(lang))
        tot, cur, bd = (0, a), 0, a
        for k in range(a, b):
            if lang[k]:
                if cur == 0:
                    bd = k
                cur += 1
                if cur > tot[0]:
                    tot = (cur, bd)
            else:
                cur = 0
        if tot[0] * hop >= LANG_MIN:
            out[j] = (tot[1] * hop, (tot[1] + tot[0]) * hop)
    return out


def ung_vien(spans, tu, n_mau, sr, lang, hop, cap_dau, cap_cuoi, so_mau_am, bo) -> list[dict]:
    """Mọi đoạn hợp lệ của một clip (xem docstring đầu file). bo: Counter lý do bỏ."""
    loai = ["." if t[-1] in DAU_KET else "," if t[-1] in DAU_PHAY else "" for t in tu]
    kl = khoang_lang(spans, lang, hop, loai)
    dai = n_mau / sr
    bien = [(-1, None)] + sorted(kl.items()) + [(len(spans) - 1, None)]

    def la_lang(t):
        return bool(lang[min(max(int(t / hop), 0), len(lang) - 1)])

    out = []
    for u in range(len(bien) - 1):
        for v in range(u + 1, len(bien)):
            j0, j1 = bien[u][0] + 1, bien[v][0]
            noi = spans[j1][1] - spans[j0][0]
            if noi > NOI_MAX:
                break
            if noi < NOI_MIN:
                continue
            dau_clip, cuoi_clip = u == 0, v == len(bien) - 1
            if not cuoi_clip and loai[j1] != ".":
                continue                                   # kết thúc ở dấu phẩy: không phải ứng viên
            if max(b - a for a, b in spans[j0:j1 + 1]) > AM_TIET_MAX:
                bo["âm tiết dài hơn 0,6 s"] += 1
                continue
            if dau_clip:
                ca = s = 0.0
            else:
                t0, t1 = bien[u][1]
                ca = (t0 + t1) / 2
                s = min(max(ca, spans[j0][0] - cap_dau), t1 - CACH)
            if cuoi_clip:
                cb = e = dai
            else:
                t0, t1 = bien[v][1]
                cb = (t0 + t1) / 2
                e = max(min(cb, spans[j1][1] + cap_cuoi), t0 + CACH)
            if s > spans[j0][0] or e < spans[j1][1]:
                bo["biên lệch MAS"] += 1
                continue
            if (not dau_clip and not la_lang(s)) or (not cuoi_clip and not la_lang(e)):
                bo["biên rơi vào khung có tiếng"] += 1
                continue
            vung = max([(0, int(round(ca * sr))), (int(round(cb * sr)), n_mau)], key=lambda p: p[1] - p[0])
            if vung[1] - vung[0] < so_mau_am:
                bo["phần còn lại thiếu vùng liền đủ audio mẫu"] += 1
                continue
            k0, k1 = int(vung[0] / sr / hop), min(int(vung[1] / sr / hop), len(lang))
            if float((~lang[k0:k1]).sum()) * hop < AM_NOI_MIN:
                bo["vùng audio mẫu dưới 2 s tiếng nói"] += 1
                continue
            sau = "đầu clip" if dau_clip else tu[bien[u][0]][-1]
            out.append({"j0": j0, "j1": j1, "noi": noi, "tang": tang_cua(noi), "s": s, "e": e, "vung": vung,
                        "loai": "tron_cau" if dau_clip or loai[bien[u][0]] == "." else "duoi_cau", "bat_dau_sau": sau,
                        "ket_thuc_dau": tu[j1][-1], "dau_clip": dau_clip, "cuoi_clip": cuoi_clip})
    return out


def cua_so_nhieu_tieng(x, sr, lang, hop, vung, so_mau_am) -> np.ndarray:
    """Ví dụ audio mẫu cho trang nghe: so_mau_am mẫu trong vùng, cửa sổ có nhiều khung không lặng nhất."""
    a, b = vung
    k0, k1 = int(np.ceil(a / sr / hop)), min(int((b - so_mau_am) / sr / hop), len(lang) - 1)
    w = int(round(so_mau_am / sr / hop))
    if k1 <= k0:
        return x[a:a + so_mau_am]
    c = np.concatenate([[0], np.cumsum(~lang)])
    dem = [c[min(k + w, len(lang))] - c[k] for k in range(k0, k1 + 1)]
    k = k0 + int(np.argmax(dem))
    s = min(max(a, int(round(k * hop * sr))), b - so_mau_am)
    return x[s:s + so_mau_am]


def chon_doan(ung: dict, seed: int) -> dict:
    """{uid: đoạn đã chọn}: mỗi clip một đoạn, cân bằng tầng, ưu tiên trọn câu (docstring đầu file)."""
    rng = random.Random(seed)
    thu_tu = sorted(ung)
    rng.shuffle(thu_tu)
    dem = Counter()
    chon = {}
    for uid in thu_tu:
        cs = ung[uid]
        if not cs:
            continue
        tangs = sorted({c["tang"] for c in cs})
        it = min(dem[t] for t in tangs)
        t = rng.choice([t for t in tangs if dem[t] == it])
        ct = [c for c in cs if c["tang"] == t]
        tron = [c for c in ct if c["loai"] == "tron_cau"]
        chon[uid] = rng.choice(tron or ct)
        dem[t] += 1
    return chon


def chon_nghe(hang: list[dict], so_moi_giong: int, seed: int) -> list[dict]:
    """Mỗi giọng: mỗi tầng một đoạn, rồi thêm đoạn khác loại (trọn câu / đuôi câu) với các đoạn đã chọn nếu còn."""
    rng = random.Random(seed)
    theo = defaultdict(list)
    for h in hang:
        theo[h["ten"]].append(h)
    out = []
    for ten in sorted(theo, key=lambda t: min(int(h["spk"]) for h in theo[t])):
        ds = sorted(theo[ten], key=lambda h: h["id"])
        rng.shuffle(ds)
        lay = []
        for k in range(len(TANG)):
            for h in ds:
                if tang_cua(float(h["giay_noi"])) == k and h not in lay:
                    lay.append(h)
                    break
        thieu = {"tron_cau", "duoi_cau"} - {h["loai"] for h in lay}
        for h in ds:
            if len(lay) >= so_moi_giong:
                break
            if h not in lay and (not thieu or h["loai"] in thieu):
                lay.append(h)
                thieu.discard(h["loai"])
        out += lay[:so_moi_giong]
    return out


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mas", default=str(ROOT / "data/matcha/giai_doan_b/mas"), help="Thư mục kết quả can_chinh_mas.py")
    ap.add_argument("--data", default="E:/Research/Matcha-TTS/data/da_giong_v2b")
    ap.add_argument("--goc", default="E:/Research/Matcha-TTS", help="Gốc của đường dẫn tương đối trong filelist")
    ap.add_argument("--out", default="E:/Research/Matcha-TTS/data/doan_ngan")
    ap.add_argument("--trang", default=str(ROOT / "listen_kiem_doan_ngan"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ngung-db", type=float, default=25.0)
    ap.add_argument("--so-nghe", type=int, default=4, help="Số đoạn nghe kiểm mỗi giọng")
    ap.add_argument("--gioi-han", type=int, default=0, help="Chỉ N clip rải đều theo độ dài (chạy thử)")
    ap.add_argument("--ghi-de", action="store_true", help="Xóa --out cũ (chỉ khi do script này tạo) rồi cắt lại")
    a = ap.parse_args()

    mas_dir, data, goc, out = Path(a.mas), Path(a.data), Path(a.goc).resolve(), Path(a.out).resolve()
    try:
        tien_to = out.relative_to(goc).as_posix()
    except ValueError:
        sys.exit(f"[LỖI] --out {out} phải nằm trong --goc {goc} (filelist ghi đường dẫn tương đối)")
    if out.exists() and any(out.iterdir()):
        tt = out / "thong_tin.json"
        cua_minh = tt.is_file() and json.loads(tt.read_text(encoding="utf-8")).get("tao_boi") == TAO_BOI
        if not a.ghi_de or not cua_minh:
            sys.exit(f"[LỖI] {out} đã có dữ liệu" + (": thêm --ghi-de để cắt lại" if cua_minh else
                                                     " không do cat_doan_ngan.py tạo: chọn --out khác"))
        shutil.rmtree(out)

    so_khung = int(json.loads((mas_dir / "cau_hinh.json").read_text(encoding="utf-8"))["so_khung_audio_mau"])
    so_mau_am = so_khung * HOP_MEL
    p_mas, p_fl, p_meta = mas_dir / "train.tsv", data / "filelists" / "train.txt", data / "metadata.tsv"
    mas = doc_tsv(p_mas)
    meta = {r["id"]: r for r in doc_tsv(p_meta)}
    fl = {}
    for ln in p_fl.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            w, spk, ipa = ln.split("|", 2)
            fl[Path(w).stem] = (w, int(spk), ipa)
    if a.gioi_han:                      # rải đều: train.tsv của MAS xếp clip từ ngắn tới dài
        mas = mas[::max(1, len(mas) // a.gioi_han)][:a.gioi_han]

    # trần lặng đầu / cuối theo giọng: trung vị trên các clip train của giọng đó (cột am_tiet đã bỏ lặng)
    dau_g, cuoi_g = defaultdict(list), defaultdict(list)
    for r in doc_tsv(p_mas):
        at = r["am_tiet"].split()
        dau_g[int(r["spk"])].append(int(at[0].split("-")[0]) * HOP_MEL)
        cuoi_g[int(r["spk"])].append((int(r["so_khung"]) - int(at[-1].split("-")[1])) * HOP_MEL)
    sr0 = sf.info(str(goc / next(iter(fl.values()))[0])).samplerate
    cap = {g: (float(np.median(dau_g[g])) / sr0, float(np.median(cuoi_g[g])) / sr0) for g in dau_g}

    t0 = time.time()
    ung, bo, bo_clip, nguon = {}, Counter(), Counter(), {}
    for k, r in enumerate(mas, 1):
        uid = r["id"]
        w, spk, ipa = fl[uid]
        if ipa != r["ipa"]:
            sys.exit(f"[LỖI] {uid}: IPA trong MAS khác filelist (MAS chạy trên filelist khác?)")
        m = meta[uid]
        tu, tv = ipa.split(" "), m["text_norm"].replace("-", " ").split()
        spans = spans_giay(r, sr0)
        if len(tv) != len(tu):
            bo_clip["số từ văn bản khác số từ IPA"] += 1
            continue
        if len(spans) != len(tu):
            sys.exit(f"[LỖI] {uid}: {len(spans)} âm tiết MAS, {len(tu)} từ IPA")
        info = sf.info(str(goc / w))
        if info.samplerate != sr0:
            sys.exit(f"[LỖI] {w}: {info.samplerate} Hz, cần {sr0}")
        x, sr = sf.read(str(goc / w), dtype="float64", always_2d=True)
        x = x.mean(1)
        lang = mat_lang(muc_db(x, sr), a.ngung_db)
        hop = int(HOP_NL * sr) / sr
        ung[uid] = ung_vien(spans, tu, len(x), sr, lang, hop, *cap[spk], so_mau_am, bo)
        if not ung[uid]:
            bo_clip["không có đoạn hợp lệ"] += 1
        nguon[uid] = (w, spk, m, tu, tv)
        if k % 500 == 0 or k == len(mas):
            print(f"  quét {k}/{len(mas)} clip | {time.time() - t0:.0f} s", flush=True)

    chon = chon_doan(ung, a.seed)
    (out / "filelists").mkdir(parents=True, exist_ok=True)
    hang, dong_fl = [], []
    for uid in sorted(chon):
        c = chon[uid]
        w, spk, m, tu, tv = nguon[uid]
        x, sr = sf.read(str(goc / w), dtype="float64", always_2d=True)
        x = x.mean(1)
        a0, b0 = int(round(c["s"] * sr)), int(round(c["e"] * sr))
        y = x[a0:b0].copy()
        f = min(int(FADE * sr), len(y) // 4)
        if f:
            y[:f] *= np.linspace(0, 1, f)
            y[-f:] *= np.linspace(1, 0, f)
        sid = f"{uid}_n1"
        dich = out / "wavs" / m["ten"] / f"{sid}.wav"
        dich.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dich), y, sr, subtype="PCM_16")
        j0, j1 = c["j0"], c["j1"]
        ipa = " ".join(tu[j0:j1 + 1])
        am = f"{w}#{c['vung'][0]}-{c['vung'][1]}"
        hang.append({"id": sid, "ten": m["ten"], "spk": spk, "episode": m["episode"], "goc": uid, "loai": c["loai"],
                     "bat_dau_sau": c["bat_dau_sau"], "ket_thuc_dau": c["ket_thuc_dau"], "j0": j0, "j1": j1,
                     "so_am_tiet": j1 - j0 + 1, "giay_noi": f"{c['noi']:.3f}", "duration_s": f"{len(y) / sr:.3f}",
                     "bat_dau": f"{c['s']:.3f}", "ket_thuc": f"{c['e']:.3f}", "mau_dau": a0, "mau_cuoi": b0,
                     "lang_dau": "", "lang_cuoi": "",
                     "audio_mau": am, "giay_vung_audio_mau": f"{(c['vung'][1] - c['vung'][0]) / sr:.3f}",
                     "text_norm": " ".join(tv[j0:j1 + 1]), "ipa": ipa})
        dong_fl.append(f"{tien_to}/wavs/{m['ten']}/{sid}.wav|{spk}|{ipa}|{am}")
    # lặng đầu / cuối thật của đoạn (giây), để so với trần
    mas_id = {r["id"]: r for r in mas}
    for h in hang:
        sp = spans_giay(mas_id[h["goc"]], sr0)
        h["lang_dau"] = f"{sp[h['j0']][0] - h['mau_dau'] / sr0:.3f}"
        h["lang_cuoi"] = f"{h['mau_cuoi'] / sr0 - sp[h['j1']][1]:.3f}"

    with (out / "metadata.tsv").open("w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=COT, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE, escapechar="\\")
        wr.writeheader()
        wr.writerows(hang)
    p_ra = out / "filelists" / "train.txt"
    p_ra.write_text("\n".join(dong_fl) + "\n", encoding="utf-8")

    # trang nghe kiểm
    nghe = chon_nghe(hang, a.so_nghe, a.seed)
    muc = []
    with tempfile.TemporaryDirectory() as tam:
        for h in nghe:
            w, spk, m, tu, tv = nguon[h["goc"]]
            x, sr = sf.read(str(goc / w), dtype="float64", always_2d=True)
            x = x.mean(1)
            lang = mat_lang(muc_db(x, sr), a.ngung_db)
            vung = tuple(int(v) for v in h["audio_mau"].rsplit("#", 1)[1].split("-"))
            p_am = Path(tam) / f"{h['id']}_am.wav"
            sf.write(str(p_am), cua_so_nhieu_tieng(x, sr, lang, int(HOP_NL * sr) / sr, vung, so_mau_am), sr,
                     subtype="PCM_16")
            j0, j1 = int(h["j0"]), int(h["j1"])
            nguon_html = " ".join((f"<mark>{html.escape(t)}</mark>" if j0 <= i <= j1 else html.escape(t))
                                  for i, t in enumerate(tv))
            loai = "trọn câu" if h["loai"] == "tron_cau" else "đuôi câu (bắt đầu sau dấu phẩy)"
            muc.append({"giong": h["ten"], "cau": h["id"], "text_html": f"<b>{html.escape(h['text_norm'])}</b>",
                        "nguon_html": nguon_html, "wav": out / "wavs" / h["ten"] / f"{h['id']}.wav", "wav_am": p_am,
                        "wav_goc": goc / w,
                        "the": f"{float(h['giay_noi']):.1f} s tiếng, cả đoạn {float(h['duration_s']):.1f} s · {loai} · "
                               f"lặng đầu {float(h['lang_dau']) * 1000:.0f} ms, cuối {float(h['lang_cuoi']) * 1000:.0f} ms"
                               f" · clip gốc {h['goc']}"})
        so = tao_trang_kiem_cat(Path(a.trang), muc, "kiem_doan_ngan", "Nghe kiểm đoạn ngắn P3",
                                "Mỗi đoạn cắt từ audio thật của một clip train, tại chỗ ngừng có dấu câu. Nghe đoạn cắt và "
                                "so với chữ in đậm: đầu và cuối đoạn không được mất hay lẹm tiếng, không thừa hay thiếu chữ. "
                                "Audio mẫu chỉ cần nghe lướt: không được chứa câu của đoạn. Clip gốc để đối chiếu khi cần.")

    gio = sum(float(h["duration_s"]) for h in hang) / 3600
    tk = {"tao_boi": TAO_BOI, "ngay": time.strftime("%Y-%m-%d %H:%M"),
          "dau_vao": {"mas": str(p_mas), "md5_mas": md5_file(p_mas), "filelist": str(p_fl), "md5_filelist": md5_file(p_fl),
                      "metadata": str(p_meta), "md5_metadata": md5_file(p_meta)},
          "tham_so": {"seed": a.seed, "ngung_db": a.ngung_db, "lang_min": LANG_MIN, "le": LE, "cach": CACH,
                      "giay_noi": [NOI_MIN, NOI_MAX], "tang": TANG, "am_tiet_max": AM_TIET_MAX, "so_khung_audio_mau": so_khung,
                      "am_noi_min": AM_NOI_MIN, "fade": FADE, "gioi_han": a.gioi_han},
          "so_clip": len(mas), "clip_co_doan_hop_le": sum(1 for v in ung.values() if v), "so_doan": len(hang),
          "gio": round(gio, 3), "bo_clip": dict(bo_clip), "bo_ung_vien": dict(bo),
          "theo_giong": dict(Counter(h["ten"] for h in hang)),
          "theo_tang_giay_noi": {f"{lo}-{hi}": sum(1 for h in hang if tang_cua(float(h["giay_noi"])) == k)
                                 for k, (lo, hi) in enumerate(TANG)},
          "theo_loai": dict(Counter(h["loai"] for h in hang)), "ket_thuc_dau": dict(Counter(h["ket_thuc_dau"] for h in hang)),
          "bat_dau_sau": dict(Counter(h["bat_dau_sau"] for h in hang)),
          "tran_lang_theo_spk_giay": {str(g): [round(v[0], 3), round(v[1], 3)] for g, v in sorted(cap.items())},
          "lang_doan_trung_vi_theo_giong_giay": {
              t: [round(float(np.median([float(h["lang_dau"]) for h in hang if h["ten"] == t])), 3),
                  round(float(np.median([float(h["lang_cuoi"]) for h in hang if h["ten"] == t])), 3)]
              for t in sorted({h["ten"] for h in hang})},
          "md5_filelist_ra": md5_file(p_ra), "nghe_kiem": [h["id"] for h in nghe]}
    (out / "thong_tin.json").write_text(json.dumps(tk, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in tk.items() if k not in ("dau_vao", "nghe_kiem")}, ensure_ascii=False, indent=1))
    print(f"[XONG] {len(hang)} đoạn, {gio:.2f} giờ -> {out} ({time.time() - t0:.0f} s)")
    print(f"[TRANG NGHE] {so} đoạn: {Path(a.trang) / 'index.html'}")


if __name__ == "__main__":
    main()
