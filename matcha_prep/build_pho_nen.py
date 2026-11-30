#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PhoAudiobook (parquet của Hugging Face, thivux/phoaudiobook) -> bộ dữ liệu Matcha cho mô hình nền lai ID + audio mẫu
(matcha_prep/CODE_MO_HINH_LAI.md bước 6; kế hoạch docs/KE_HOACH_KHOA_LUAN.md mục 6.2). Chỉ dùng CPU.

File tải về là dữ liệu không tin cậy: để trong thư mục riêng, đọc bằng `python -I` (script này nằm ở chỗ khác).

  # 1. Khảo sát, chỉ đọc (vài file train rải đều + val + test): định dạng audio, tần số lấy mẫu, độ dài (có hai cụm
  #    không), người nói mỗi file / số file mỗi người, văn bản mẫu, dấu câu so với chỗ ngừng đo trên audio
  python -I matcha_prep/build_pho_nen.py --khao-sat --pho data/PhoAudiobook --out data/pho_khao_sat
  # 2. Dựng (máy thuê, chạy từ ~/Matcha-TTS để đường dẫn trong filelist đúng)
  python3 -I ~/vi-style-tts/matcha_prep/build_pho_nen.py --pho ~/PhoAudiobook --out data/pho_nen \
      --them data/da_giong_v2b --loai-tru-test ~/pho/test_loai_tru.tsv [--bo-dau-phay] [--dinh-dang flac]

Đầu vào --pho: data/train-*.parquet, data/validation-*.parquet, data/test-*.parquet; cột audio (struct bytes, path),
text, speaker. Train: mẫu ghép 10–20 s cộng "audio ngắn tăng cường" (chính các mẫu đó chưa ghép, < 10 s, trùng nội dung):
cửa sổ --cua-so 10 15 giữ phần ghép và tự loại phần ngắn. Khảo sát phải cho thấy hai cụm trước khi chốt cửa sổ.

Lọc (train), dùng lại build_da_giong.py và pipeline/p4_filter.py: ngoài cửa sổ độ dài; văn bản rỗng; câu ảo giác quen
thuộc của Whisper (AO_GIAC); lặp vòng; tốc độ ngoài --min-rate..--max-rate âm tiết/giây; quá --max-tu-la từ ngoài cấu
trúc âm tiết tiếng Việt (tu_la); IPA rỗng hoặc có ký hiệu ngoài bảng 229 ký hiệu (bảng cố định, không thêm); trùng câu
test cố định của dự án (--loai-tru-test, chứa >= một nửa 4-gram của một câu test). Val/test của PhoAudiobook không lọc
(đã kiểm tay), chỉ bỏ câu có IPA lỗi.

Xử lý: 22 050 Hz mono 16-bit (soxr VHQ); một hệ số độ to mỗi người về --lufs (cách tính của build_da_giong.py, trên
--n-mau-lufs mẫu cố định của người đó); IPA qua vi_frontend; --bo-dau-phay bỏ , ; : (giữ . ! ?) nếu khảo sát cho thấy
dấu phẩy không khớp chỗ ngừng. ID 100–809 cấp một lần trong --speakers-pho (matcha_prep/speakers_pho.tsv): chạy lại giữ
ID cũ, người mới nhận ID trống tiếp theo. Cách chọn val / chạy thử dùng bộ sinh số ngẫu nhiên riêng từng người nên ổn
định giữa các lần chạy. Wav đã có và cùng hệ số độ to thì không ghi lại.

Kết quả trong --out:
  wavs/<ID>/<file>_<dòng>.wav             người có trong train (ID 100–809)
  wavs/val_zs/..., wavs/test/...          val và test của PhoAudiobook
  filelists/train.txt                     PhoAudiobook train + train của --them (dữ liệu dự án)
  filelists/val.txt                       val của --them (232 câu) + 1 câu mỗi người cho --n-val-giong người (bỏ khỏi train)
  filelists/train_thu.txt                 --phut-thu phút mỗi người PhoAudiobook + train của --them: cho chạy thử
  val_zs.tsv, test_pabs.tsv, test_pabu.tsv   val PhoAudiobook (người chưa gặp) và test tách theo người có trong train
                                          hay không (PAB-S / PAB-U); cột id, wav, speaker, spk, duration, text, IPA
  metadata.tsv                            mọi mẫu trong cửa sổ + val/test + dữ liệu dự án: lý do loại, độ dài, hệ số
  report.txt                              số liệu, md5 các filelist
"""
import argparse
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

SR = 22050
ID_DAU, ID_CUOI = 100, 809           # dải ID PhoAudiobook (QUY_UOC.md); 0–99 dự án, 1023 ID rỗng
NGUNG_DB, NGUNG_MIN = 25.0, 0.2       # chỗ ngừng như danh_gia.py: lặng < p99 - 25 dB, dài >= 0,2 s, bên trong câu
COT = ["audio", "text", "speaker"]
# Tên người nói trong test của PhoAudiobook có tiền tố: "sachnoi-seen-<tên trong train>" (PAB-S) và "sachnoi-unseen-<tên>"
# (PAB-U); train và validation không có tiền tố (khảo sát 8/11/2026). Không bóc tiền tố thì không người test nào khớp train.
TIEN_TO_TEST = re.compile(r"^sachnoi-(seen|unseen)-(.+)$")


def utf8():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")


def nfc(s):
    return unicodedata.normalize("NFC", str(s if s is not None else "")).strip()


def bo_dau_phay(s):
    """Bỏ , ; : (giữ . ! ?), trên văn bản chuẩn hóa hoặc IPA."""
    return re.sub(r"\s+", " ", re.sub(r"\s*[,;:]\s*", " ", s)).strip()


def ngram4(text):
    from pipeline.p4_filter import norm_for_cer

    w = norm_for_cer(text).split()
    return {tuple(w[i:i + 4]) for i in range(len(w) - 3)} or {tuple(w)}


def doc_bang(path, cot=COT):
    """Đọc parquet; trả về (bytes audio, path gốc, text, speaker) dạng list. Chấp nhận audio là struct {bytes, path}
    (định dạng Audio của datasets) hoặc cột nhị phân."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=[c for c in cot if c in pq.read_schema(path).names])
    a = t.column("audio").combine_chunks() if "audio" in t.column_names else None
    if a is None:
        raise ValueError(f"{path}: không có cột audio (có {t.column_names})")
    if pa.types.is_struct(a.type):
        b, p = a.field("bytes").to_pylist(), a.field("path").to_pylist()
    else:
        b, p = a.to_pylist(), [None] * len(a)
    n = len(b)
    text = t.column("text").to_pylist() if "text" in t.column_names else [""] * n
    spk = t.column("speaker").to_pylist() if "speaker" in t.column_names else [""] * n
    return b, p, text, spk


def doc_audio(b, sr_dich=SR):
    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != sr_dich:
        import soxr

        x = soxr.resample(x, sr, sr_dich, quality="VHQ").astype(np.float32)   # như build_da_giong.py
    return x


# ---------------------------------------------------------------------------------------------------- khảo sát
def _khao_sat_file(task):
    path, phan, cfg = task
    from danh_gia import khoang_ngung_x

    import pyarrow.parquet as pq

    schema = str(pq.read_schema(path))
    b, p, text, spk = doc_bang(path)
    rng = random.Random(f"{cfg['seed']}/{Path(path).name}")
    dong, mau_ngung = [], []
    lo, hi = cfg["cua_so"]
    trong = []
    for i, (bi, ti, si) in enumerate(zip(b, text, spk)):
        try:
            info = sf.info(io.BytesIO(bi))
            dur, sr, ch, dd = info.frames / info.samplerate, info.samplerate, info.channels, f"{info.format}/{info.subtype}"
        except Exception as e:  # noqa: BLE001
            dur, sr, ch, dd = math.nan, 0, 0, f"LỖI {type(e).__name__}"
        t = nfc(ti)
        dau_trong = len(re.findall(r"[,;:]", t)) + len(re.findall(r"[.!?…](?=\s*\S)", t))
        dong.append({"dur": dur, "sr": sr, "ch": ch, "dd": dd, "spk": nfc(si), "n_tu": len(t.split()),
                     "phay": t.count(","), "dau_trong": dau_trong, "so": bool(re.search(r"\d", t)),
                     "ket": t[-1:] if t else ""})
        if lo <= dur <= hi:
            trong.append(i)
    for i in rng.sample(trong, min(cfg["n_ngung"], len(trong))):
        try:
            x = doc_audio(b[i])
        except Exception:  # noqa: BLE001
            continue
        n_ngung, giay = khoang_ngung_x(x, SR, NGUNG_DB, NGUNG_MIN)
        t = nfc(text[i])
        mau_ngung.append({"dau_trong": dong[i]["dau_trong"], "phay": dong[i]["phay"], "ngung": n_ngung,
                          "ngung_03": khoang_ngung_x(x, SR, NGUNG_DB, 0.3)[0], "giay_ngung": giay,
                          "dur": dong[i]["dur"], "text": t})
    vi_du = [{"dur": dong[i]["dur"], "spk": dong[i]["spk"], "text": nfc(text[i])}
             for i in rng.sample(range(len(dong)), min(3, len(dong)))]
    return {"file": path, "phan": phan, "schema": schema, "dong": dong, "ngung": mau_ngung, "vi_du": vi_du,
            "path_vi_du": [p[i] for i in range(min(2, len(p)))]}


def khao_sat(args, files):
    tasks = [(str(f), ph, {"seed": args.seed, "cua_so": args.cua_so, "n_ngung": args.n_ngung_moi_file})
             for ph, fs in files.items() for f in fs]
    if not tasks:
        sys.exit(f"[LỖI] không thấy parquet trong {args.pho}/data/")
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(args.nproc, len(tasks))) as pool:
        kq = sorted(pool.imap_unordered(_khao_sat_file, tasks), key=lambda r: r["file"])
    L = [f"Khảo sát PhoAudiobook: {args.pho} ({time.strftime('%Y-%m-%d %H:%M')}, {time.time() - t0:.0f} s)",
         f"file: " + ", ".join(f"{ph} {len(fs)}" for ph, fs in files.items()), "",
         "schema (file đầu):", *("  " + s for s in kq[0]["schema"].splitlines()[:12]),
         f"audio.path ví dụ: {kq[0]['path_vi_du']}", ""]
    for ph in files:
        rs = [d for r in kq if r["phan"] == ph for d in r["dong"]]
        if not rs:
            continue
        dur = np.array([d["dur"] for d in rs if not math.isnan(d["dur"])])
        L += [f"===== {ph}: {len(rs)} mẫu, {dur.sum() / 3600:.2f} giờ, {len({d['spk'] for d in rs})} người",
              f"định dạng audio: {dict(Counter(d['dd'] for d in rs))}",
              f"tần số lấy mẫu : {dict(Counter(d['sr'] for d in rs))} | số kênh: {dict(Counter(d['ch'] for d in rs))}",
              f"độ dài (s)     : min {dur.min():.2f} | p10 {np.percentile(dur, 10):.2f} | p25 {np.percentile(dur, 25):.2f}"
              f" | p50 {np.median(dur):.2f} | p75 {np.percentile(dur, 75):.2f} | p90 {np.percentile(dur, 90):.2f}"
              f" | max {dur.max():.2f} | trung bình {dur.mean():.2f}"]
        if ph == "train":
            L += ["phân bố độ dài (giây: số mẫu, giờ) — mẫu ghép 10–20 s và mẫu ngắn < 10 s phải thành hai cụm:"]
            bien = list(range(0, 26)) + [1e9]
            h = np.histogram(dur, bins=bien)[0]
            for k in range(len(bien) - 1):
                trong_k = dur[(dur >= bien[k]) & (dur < bien[k + 1])]
                if h[k]:
                    L.append(f"  {bien[k]:>2}–{bien[k + 1] if bien[k + 1] < 1e9 else '∞'}  {h[k]:7d}  "
                             f"{trong_k.sum() / 3600:7.2f} giờ  {'#' * int(60 * h[k] / h.max())}")
            lo, hi = args.cua_so
            o = (dur >= lo) & (dur <= hi)
            L += [f"< 10 s: {(dur < 10).sum()} mẫu {dur[dur < 10].sum() / 3600:.2f} giờ | 10–20 s: "
                  f"{((dur >= 10) & (dur <= 20)).sum()} mẫu {dur[(dur >= 10) & (dur <= 20)].sum() / 3600:.2f} giờ | "
                  f"> 20 s: {(dur > 20).sum()} mẫu",
                  f"cửa sổ {lo:g}–{hi:g} s: {o.sum()} mẫu = {dur[o].sum() / 3600:.2f} giờ "
                  f"({100 * dur[o].sum() / dur.sum():.1f} % số giờ đã đọc)"]
            n_all = args.so_file_train
            if n_all and len(files["train"]) < n_all:
                gio = dur[o].sum() / 3600 * n_all / len(files["train"])
                L += [f"ước tính cả {n_all} file train: {gio:.0f} giờ trong cửa sổ -> wav 22 050 Hz 16-bit ≈ "
                      f"{gio * 3600 * SR * 2 / 1e9:.0f} GB (flac ≈ {0.55 * gio * 3600 * SR * 2 / 1e9:.0f} GB, ước lượng)"]
            theo_file = [len({d["spk"] for d in r["dong"]}) for r in kq if r["phan"] == "train"]
            so_file = Counter(s for r in kq if r["phan"] == "train" for s in {d["spk"] for d in r["dong"]})
            L += [f"số người mỗi file: min {min(theo_file)} | trung vị {int(np.median(theo_file))} | max {max(theo_file)}",
                  f"số file mỗi người (trong {len(files['train'])} file đã đọc): "
                  f"{dict(sorted(Counter(so_file.values()).items()))} (số file: số người)"]
        n_tu = np.array([d["n_tu"] for d in rs])
        L += [f"văn bản: số từ p50 {np.median(n_tu):.0f} (min {n_tu.min()}, max {n_tu.max()}) | có chữ số "
              f"{100 * np.mean([d['so'] for d in rs]):.1f} % | ký tự cuối {dict(Counter(d['ket'] for d in rs).most_common(5))}"
              f" | dấu phẩy mỗi mẫu {np.mean([d['phay'] for d in rs]):.2f}"]
        L += ["ví dụ:"] + [f"  [{v['dur']:.1f}s | {v['spk']}] {v['text'][:160]}"
                           for r in kq if r["phan"] == ph for v in r["vi_du"]][:10]
        ng = [m for r in kq if r["phan"] == ph for m in r["ngung"]]
        if ng:
            d_ = np.array([m["dau_trong"] for m in ng], float)
            n_ = np.array([m["ngung"] for m in ng], float)
            r_ = float(np.corrcoef(d_, n_)[0, 1]) if d_.std() > 0 and n_.std() > 0 else math.nan
            L += [f"dấu câu so với chỗ ngừng ({len(ng)} mẫu trong cửa sổ; ngừng = lặng < p99 − {NGUNG_DB:g} dB):",
                  f"  dấu câu bên trong mỗi mẫu (, ; : và . ! ? giữa câu): {d_.mean():.2f} | dấu phẩy "
                  f"{np.mean([m['phay'] for m in ng]):.2f}",
                  f"  chỗ ngừng ≥ {NGUNG_MIN:g} s mỗi mẫu: {n_.mean():.2f} (≥ 0,3 s: {np.mean([m['ngung_03'] for m in ng]):.2f})"
                  f" | giây ngừng mỗi mẫu {np.mean([m['giay_ngung'] for m in ng]):.2f}",
                  f"  tổng chỗ ngừng / tổng dấu câu: {n_.sum() / max(d_.sum(), 1):.2f} | tương quan theo mẫu r = {r_:.2f}",
                  "  Dữ liệu dự án v2 (Whisper-v3 + dấu phẩy ở ranh giới đoạn): mật độ dấu câu ≈ mật độ chỗ ngừng. Ở đây "
                  "tỉ lệ thấp hẳn 1 (nhiều dấu phẩy không có chỗ ngừng) hoặc tương quan yếu -> cân nhắc --bo-dau-phay."]
            L += ["  ví dụ (dấu câu trong / chỗ ngừng):"] + [f"    {m['dau_trong']:2d} / {m['ngung']:2d}  {m['text'][:150]}"
                                                         for m in ng[:8]]
        L.append("")
    if "train" in files and any(files.get(k) for k in ("validation", "test")):
        tr = {d["spk"] for r in kq if r["phan"] == "train" for d in r["dong"]}
        for ph in ("validation", "test"):
            ss = {d["spk"] for r in kq if r["phan"] == ph for d in r["dong"]}
            if ss:
                L.append(f"{ph}: {len(ss)} người, {len(ss & tr)} người có trong các file train đã đọc "
                         "(test: PAB-S có trong train, PAB-U không; đọc hết 803 file mới tách chính xác)")
    txt = "\n".join(L) + "\n"
    print(txt)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "khao_sat.txt").write_text(txt, encoding="utf-8")
    print(f"[XONG] {out / 'khao_sat.txt'}")


# ---------------------------------------------------------------------------------------------------- dựng
def _loc_file(task):
    """Lượt A: độ dài (đọc header), lọc văn bản, IPA. Không giải mã audio."""
    path, phan, cfg = task
    import vi_frontend
    from build_da_giong import AO_GIAC, tu_la
    from pipeline.p4_filter import lap_vong

    b, p, text, spk = doc_bang(path)
    stem = Path(path).stem
    lo, hi = cfg["cua_so"]
    out, dem, gio, nguoi = [], Counter(), Counter(), set()
    for i, (bi, pi, ti, si) in enumerate(zip(b, p, text, spk)):
        s = nfc(si)
        nguoi.add(s)
        try:
            info = sf.info(io.BytesIO(bi))
            dur, sr = info.frames / info.samplerate, info.samplerate
        except Exception:  # noqa: BLE001
            dem["doc_audio_loi"] += 1
            continue
        if phan == "train" and not lo <= dur <= hi:
            dem["ngoai_cua_so"] += 1
            gio["ngoai_cua_so"] += dur
            continue
        raw = nfc(ti)
        r = {"key": f"{stem}/{i}", "file": path, "row": i, "phan": phan, "speaker": s, "path_goc": nfc(pi),
             "duration": round(dur, 4), "sr_goc": sr, "raw": raw, "normalized": "", "ipa": "", "n_syll": 0,
             "rate": 0.0, "ly_do": ""}
        loc = phan == "train"
        if not raw:
            r["ly_do"] = "transcript_rong"
        elif loc and AO_GIAC.search(raw.lower()):
            r["ly_do"] = "ao_giac_whisper"
        elif loc and lap_vong(raw):
            r["ly_do"] = "lap_vong"
        if not r["ly_do"]:
            normalized, ipa = vi_frontend.text_to_ipa(raw)
            if cfg["bo_dau_phay"]:
                normalized, ipa = bo_dau_phay(normalized), bo_dau_phay(ipa)
            plain = re.sub(r"[^\w\s]", " ", normalized)
            r.update(normalized=normalized, ipa=ipa, n_syll=len(plain.split()))
            r["rate"] = round(r["n_syll"] / dur, 3) if dur else 0.0
            unk = vi_frontend.unknown_symbols(ipa)
            if not ipa:
                r["ly_do"] = "ipa_rong"
            elif unk:
                r["ly_do"] = "ky_hieu_ngoai_bang"
                r["unk"] = "".join(sorted(unk))
            elif loc and not cfg["min_rate"] <= r["rate"] <= cfg["max_rate"]:
                r["ly_do"] = "toc_do_bat_thuong"
            elif loc and len(tu_la(plain)) > cfg["max_tu_la"]:
                r["ly_do"] = "viet_tat_tu_muon"
        dem[r["ly_do"] or "giu"] += 1
        gio[r["ly_do"] or "giu"] += dur
        out.append(r)
    return path, phan, out, dem, gio, nguoi


def _do_to_file(task):
    """Lượt B: độ to (LUFS, đỉnh) của các dòng được chọn làm mẫu đo."""
    path, rows = task
    import pyloudnorm
    from build_da_giong import do_to_clip

    b = doc_bang(path, ["audio"])[0]
    meter = pyloudnorm.Meter(SR)
    out = []
    for i, s in rows:
        m = do_to_clip(meter, doc_audio(b[i]), SR)
        if m:
            out.append((s, float(m[0]), float(m[1])))
    return out


def _ghi_file(task):
    """Lượt C: giải mã, 22 050 Hz, nhân hệ số độ to, ghi 16-bit (ghi ra .tmp rồi đổi tên: bị ngắt không để file dở)."""
    path, rows, dinh_dang = task
    b = doc_bang(path, ["audio"])[0]
    n, chan = 0, Counter()
    for i, dst, g, s in rows:
        x = doc_audio(b[i]) * np.float32(10 ** (g / 20))
        chan[s] += int((np.abs(x) > 1.0).sum())
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        sf.write(tmp, np.clip(x, -1.0, 1.0), SR, format=dinh_dang.upper(), subtype="PCM_16")
        os.replace(tmp, dst)
        n += 1
    return n, chan


def doc_speakers_pho(path):
    if not path.is_file():
        return {}
    rows = [l.split("\t") for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    head = rows[0]
    return {r[head.index("ten")]: {k: v for k, v in zip(head, r)} for r in rows[1:]}


def cap_id(cu, nguoi_moi):
    """{tên: ID}: giữ ID cũ, cấp ID trống nhỏ nhất trong [ID_DAU, ID_CUOI] cho người mới (theo thứ tự tên)."""
    ids = {t: int(r["id"]) for t, r in cu.items()}
    if len(set(ids.values())) != len(ids):
        sys.exit("[LỖI] speakers_pho.tsv có ID trùng")
    dung = set(ids.values())
    trong = (k for k in range(ID_DAU, ID_CUOI + 1) if k not in dung)
    moi = []
    for t in sorted(nguoi_moi):
        if t not in ids:
            k = next(trong, None)
            if k is None:
                sys.exit(f"[LỖI] hết ID trong {ID_DAU}–{ID_CUOI} ({len(ids)} người đã cấp)")
            ids[t] = k
            moi.append(t)
    return ids, moi


def ten_test(s):
    """(nhãn 'seen' | 'unseen' | None, tên như trong train) của một tên người nói trong val/test."""
    m = TIEN_TO_TEST.match(s)
    return (m.group(1), m.group(2)) if m else (None, s)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def dung(args, files):
    t_bat_dau = time.time()
    out = Path(args.out)
    wavs = out / "wavs"
    (out / "filelists").mkdir(parents=True, exist_ok=True)
    ext = args.dinh_dang
    cfg = {"cua_so": args.cua_so, "bo_dau_phay": args.bo_dau_phay, "min_rate": args.min_rate,
           "max_rate": args.max_rate, "max_tu_la": args.max_tu_la}
    import vi_frontend

    print(f"[PHO] espeak-ng {vi_frontend.espeak_version()} | {', '.join(f'{k} {len(v)} file' for k, v in files.items())}"
          f" | {args.nproc} tiến trình -> {out}", flush=True)

    # ---- lượt A: lọc + IPA ----
    t0 = time.time()
    tasks = [(str(f), ph, cfg) for ph, fs in files.items() for f in fs]
    rows, dem, gio, nguoi_train = [], Counter(), Counter(), set()
    dem_phan = defaultdict(Counter)
    with mp.get_context("spawn").Pool(min(args.nproc, len(tasks))) as pool:
        for k, (path, ph, rs, d, g, ng) in enumerate(pool.imap_unordered(_loc_file, tasks), 1):
            rows += rs
            dem_phan[ph].update(d)
            if ph == "train":
                dem.update(d)
                gio.update(g)
                nguoi_train |= ng
            if k % 20 == 0 or k == len(tasks):
                print(f"  lượt A {k}/{len(tasks)} file, {time.time() - t0:.0f} s", flush=True)
    rows.sort(key=lambda r: (r["file"], r["row"]))
    unk = Counter(ch for r in rows if r.get("unk") for ch in r["unk"])

    # ---- trùng câu test cố định của dự án (theo 4-gram, như build_da_giong.py) ----
    n_trung = 0
    if args.loai_tru_test:
        lines = [l for l in Path(args.loai_tru_test).read_text(encoding="utf-8").splitlines() if l.strip()]
        head = lines[0].split("\t")
        test_g = [ngram4(vi_frontend.normalize(l.split("\t")[head.index("text_raw")])) for l in lines[1:]]
        chi_muc = defaultdict(list)
        for k, gs in enumerate(test_g):
            for gr in gs:
                chi_muc[gr].append(k)
        for r in rows:
            if r["phan"] == "train" and not r["ly_do"]:
                trung = Counter(k for gr in ngram4(r["normalized"]) for k in chi_muc.get(gr, ()))
                if any(n >= 0.5 * len(test_g[k]) for k, n in trung.items()):
                    r["ly_do"] = "trung_test"
                    n_trung += 1
                    dem["giu"] -= 1
                    dem["trung_test"] += 1
                    gio["giu"] -= r["duration"]
                    gio["trung_test"] += r["duration"]

    # ---- ID và chia tập ----
    giu = [r for r in rows if r["phan"] == "train" and not r["ly_do"]]
    if not giu:
        sys.exit("[LỖI] không còn mẫu train nào sau khi lọc")
    theo = defaultdict(list)
    for r in giu:
        theo[r["speaker"]].append(r)
    sp_path = Path(args.speakers_pho)
    cu = doc_speakers_pho(sp_path)
    ids, moi = cap_id(cu, theo)
    for r in giu:
        r["spk"], r["split"] = ids[r["speaker"]], "train"
    du = sorted(s for s, rs in theo.items() if len(rs) >= 2)
    val_spk = sorted(random.Random(args.seed).sample(du, min(args.n_val_giong, len(du))))
    for s in val_spk:
        random.Random(f"{args.seed}/val/{s}").choice(sorted(theo[s], key=lambda r: r["key"]))["split"] = "val"
    for s, rs in theo.items():
        tr = sorted((r for r in rs if r["split"] == "train"), key=lambda r: r["key"])
        random.Random(f"{args.seed}/thu/{s}").shuffle(tr)
        tong = 0.0
        for r in tr:
            if tong >= args.phut_thu * 60:
                break
            r["thu"] = True
            tong += r["duration"]
    mau_dg = [r for r in rows if r["phan"] != "train" and not r["ly_do"]]
    nhan_test, lech_nhan = Counter(), set()
    for r in mau_dg:
        nhan, ten = ten_test(r["speaker"])
        r["ten_train"] = ten
        co_trong_train = ten in nguoi_train
        if r["phan"] == "validation":
            r["split"], gap = "val_zs", co_trong_train
        else:
            nhan_test[nhan or "không nhãn"] += 1
            gap = (nhan == "seen") if nhan else co_trong_train   # có nhãn thì theo nhãn của bộ dữ liệu
            if nhan and gap != co_trong_train:
                lech_nhan.add(r["speaker"])
            r["split"] = "test_pabs" if gap else "test_pabu"
        r["spk"] = ids.get(ten, "") if gap else ""

    # đường dẫn wav: người có ID theo ID; val/test của PhoAudiobook theo tập
    for r in giu + mau_dg:
        thu_muc = str(r["spk"]) if r["phan"] == "train" else ("val_zs" if r["phan"] == "validation" else "test")
        r["rel"] = f"{thu_muc}/{Path(r['file']).stem}_{r['row']:06d}.{ext}"
        r["wav"] = f"{args.wav_prefix}/{r['rel']}"

    # ---- lượt B: hệ số độ to mỗi người (mẫu cố định của chính người đó) ----
    t0 = time.time()
    can_do = defaultdict(list)
    theo_all = defaultdict(list)
    for r in giu + mau_dg:
        theo_all[r["speaker"]].append(r)
    for s, rs in theo_all.items():
        for r in random.Random(f"{args.seed}/lufs/{s}").sample(sorted(rs, key=lambda r: r["key"]),
                                                               min(args.n_mau_lufs, len(rs))):
            can_do[r["file"]].append((r["row"], s))
    do_to = defaultdict(lambda: ([], []))
    with mp.get_context("spawn").Pool(min(args.nproc, len(can_do))) as pool:
        for kq in pool.imap_unordered(_do_to_file, list(can_do.items())):
            for s, l, pk in kq:
                do_to[s][0].append(l)
                do_to[s][1].append(pk)
    from build_da_giong import he_so_do_to

    gain = {s: he_so_do_to(*do_to[s], args.lufs) for s in theo_all if do_to[s][0]}
    thieu_lufs = sorted(set(theo_all) - set(gain))
    for s in thieu_lufs:
        gain[s] = 0.0
    print(f"  độ to: {len(gain)} người ({len(thieu_lufs)} người không đo được, giữ 0 dB), "
          f"{sum(len(v) for v in can_do.values())} mẫu đo, {time.time() - t0:.0f} s", flush=True)

    # ---- lượt C: ghi wav ----
    t0 = time.time()
    gain_file = wavs / "_gain.json"
    gain_cu = json.loads(gain_file.read_text(encoding="utf-8")) if gain_file.is_file() else {}
    wavs.mkdir(parents=True, exist_ok=True)
    gain_file.write_text(json.dumps(gain, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    can_ghi = defaultdict(list)
    n_bo_qua = 0
    for r in giu + mau_dg:
        r["gain_db"] = gain[r["speaker"]]
        if r["phan"] == "train" and r["split"] not in ("train", "val"):
            continue
        dst = wavs / r["rel"]
        if dst.is_file() and gain_cu.get(r["speaker"]) == gain[r["speaker"]]:
            n_bo_qua += 1
            continue
        can_ghi[r["file"]].append((r["row"], str(dst), gain[r["speaker"]], r["speaker"]))
    n_ghi, chan = 0, Counter()
    if can_ghi:
        with mp.get_context("spawn").Pool(min(args.nproc, len(can_ghi))) as pool:
            for k, (n, c) in enumerate(pool.imap_unordered(
                    _ghi_file, [(f, rs, ext) for f, rs in can_ghi.items()]), 1):
                n_ghi += n
                chan.update(c)
                if k % 20 == 0 or k == len(can_ghi):
                    print(f"  lượt C {k}/{len(can_ghi)} file, {n_ghi} wav, {time.time() - t0:.0f} s", flush=True)
    print(f"  wav: ghi mới {n_ghi}, giữ nguyên {n_bo_qua}, {time.time() - t0:.0f} s", flush=True)

    # ---- dữ liệu dự án (--them) ----
    them = {"train": [], "val": []}
    them_meta = {}
    if args.them:
        tm = Path(args.them)
        for ph in them:
            them[ph] = [l for l in (tm / "filelists" / f"{ph}.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        sai = sorted({int(l.split("|")[1]) for ph in them for l in them[ph]} - set(range(ID_DAU)))
        if sai:
            sys.exit(f"[LỖI] --them {tm}: ID {sai} ngoài dải dự án 0–{ID_DAU - 1}")
        if (tm / "metadata.tsv").is_file():
            import csv

            with (tm / "metadata.tsv").open(encoding="utf-8", newline="") as fh:
                them_meta = {r["id"]: r for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)}

    # ---- ghi filelist, tsv, metadata ----
    def dong(r):
        return f"{r['wav']}|{r['spk']}|{r['ipa']}"

    fl = out / "filelists"
    pho_train = sorted(dong(r) for r in giu if r["split"] == "train")
    pho_val = sorted(dong(r) for r in giu if r["split"] == "val")
    pho_thu = sorted(dong(r) for r in giu if r["split"] == "train" and r.get("thu"))
    for ten, ls in (("train", pho_train + them["train"]), ("val", them["val"] + pho_val),
                    ("train_thu", pho_thu + them["train"])):
        (fl / f"{ten}.txt").write_text("\n".join(ls) + "\n", encoding="utf-8", newline="\n")
    cot_tsv = ["id", "wav", "speaker", "spk", "duration", "text_raw", "text_norm", "ipa"]
    for ten in ("val_zs", "test_pabs", "test_pabu"):
        with (out / f"{ten}.tsv").open("w", encoding="utf-8", newline="\n") as fh:
            fh.write("\t".join(cot_tsv) + "\n")
            for r in sorted((r for r in mau_dg if r["split"] == ten), key=lambda r: (r["speaker"], r["key"])):
                fh.write(f"{Path(r['rel']).stem}\t{r['wav']}\t{r['speaker']}\t{r['spk']}\t{r['duration']:.3f}\t"
                         f"{r['raw']}\t{r['normalized']}\t{r['ipa']}\n")
    with (out / "metadata.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("id\twav\tnguon\tspeaker\tspk\tsplit\tthu\tduration_s\tsr_goc\tparquet\trow\tpath_goc\tn_syll"
                 "\tsyll_per_s\tgain_db\ttext_raw\ttext_norm\tipa\n")
        for r in rows:
            sp = r.get("split") or (f"loai:{r['ly_do']}" if r["ly_do"] else "")
            fh.write(f"{Path(r.get('rel') or r['key'].replace('/', '_')).stem}\t{r.get('wav', '')}\tpho\t{r['speaker']}\t"
                     f"{r.get('spk', '')}\t{sp}\t{int(bool(r.get('thu')))}\t{r['duration']:.3f}\t{r['sr_goc']}\t"
                     f"{Path(r['file']).name}\t{r['row']}\t{r['path_goc']}\t{r['n_syll']}\t{r['rate']:.2f}\t"
                     f"{r.get('gain_db', '')}\t{r['raw']}\t{r['normalized']}\t{r['ipa']}\n")
        for ph, ls in them.items():
            for l in ls:
                p, s, ipa = l.split("|", 2)
                m = them_meta.get(Path(p).stem, {})
                fh.write(f"{Path(p).stem}\t{p}\tdu_an\t{m.get('ten', '')}\t{s}\t{ph}\t{int(ph == 'train')}\t"
                         f"{m.get('duration_s', '')}\t{m.get('orig_sr', '')}\t\t\t\t{m.get('n_syll', '')}\t"
                         f"{m.get('syll_per_s', '')}\t{m.get('gain_db', '')}\t{m.get('text_raw', '')}\t"
                         f"{m.get('text_norm', '')}\t{ipa}\n")

    # ---- speakers_pho.tsv: ID cố định, số liệu cập nhật mỗi lần dựng ----
    hom_nay = date.today().isoformat()
    so = Counter(r["speaker"] for r in giu if r["split"] == "train")
    giay = Counter()
    for r in giu:
        if r["split"] == "train":
            giay[r["speaker"]] += r["duration"]
    sp_path.parent.mkdir(parents=True, exist_ok=True)
    with sp_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("id\tten\tngay_cap\tso_mau_train\tgio_train\tgain_db\n")
        for t, k in sorted(ids.items(), key=lambda kv: kv[1]):
            fh.write(f"{k}\t{t}\t{cu.get(t, {}).get('ngay_cap', hom_nay)}\t{so[t]}\t{giay[t] / 3600:.3f}\t"
                     f"{gain.get(t, '')}\n")

    # ---- report ----
    def h(rs):
        return sum(r["duration"] for r in rs) / 3600

    def gio_them(ph):
        return sum(float(them_meta.get(Path(l.split('|')[0]).stem, {}).get("duration_s") or 0) for l in them[ph]) / 3600

    tr = [r for r in giu if r["split"] == "train"]
    thu = [r for r in tr if r.get("thu")]
    gs = np.array(list(gain.values())) if gain else np.zeros(1)
    durs = np.array([r["duration"] for r in tr]) if tr else np.zeros(1)
    pabs_spk = {r["ten_train"] for r in mau_dg if r["split"] == "test_pabs"}
    L = [f"build_pho_nen.py {time.strftime('%Y-%m-%d %H:%M')} ({time.time() - t_bat_dau:.0f} s) | espeak-ng "
         f"{vi_frontend.espeak_version()} | --pho {args.pho}",
         f"tùy chọn: cửa sổ {args.cua_so[0]:g}–{args.cua_so[1]:g} s | bỏ dấu phẩy {args.bo_dau_phay} | tốc độ "
         f"{args.min_rate:g}–{args.max_rate:g} âm tiết/s | từ lạ tối đa {args.max_tu_la} | {args.lufs:g} LUFS trên "
         f"{args.n_mau_lufs} mẫu/người | {ext} | seed {args.seed}",
         f"file: " + ", ".join(f"{k} {len(v)}" for k, v in files.items()), "",
         "train PhoAudiobook theo lý do (mẫu, giờ):",
         *[f"  {k:20s} {dem[k]:8d}  {gio[k] / 3600:8.2f}" for k in sorted(dem, key=lambda k: -gio[k])],
         f"  ký hiệu ngoài bảng gặp: {dict(unk.most_common(20)) or 'không'}",
         f"  trùng câu test cố định (4-gram, {args.loai_tru_test or 'không có --loai-tru-test'}): {n_trung}", "",
         f"người train: {len(theo)} (ID mới {len(moi)}, giữ {len(theo) - len(moi)}, dải {min(ids.values())}–"
         f"{max(ids.values())}; trong {sp_path.name}: {len(ids)}) | có mặt trong file train (trước lọc): {len(nguoi_train)}",
         f"PhoAudiobook train {len(tr)} mẫu {h(tr):.2f} giờ | val {len(pho_val)} câu ({len(val_spk)} người) | "
         f"chạy thử {len(thu)} mẫu {h(thu):.2f} giờ ({args.phut_thu:g} phút/người)",
         f"dữ liệu dự án (--them {args.them or 'không'}): train {len(them['train'])} mẫu {gio_them('train'):.2f} giờ"
         f" | val {len(them['val'])} câu",
         f"filelist: train {len(pho_train) + len(them['train'])} | val {len(pho_val) + len(them['val'])} | train_thu "
         f"{len(pho_thu) + len(them['train'])} (= {h(thu) + gio_them('train'):.2f} giờ)",
         f"độ dài train (s): min {durs.min():.2f} | p50 {np.median(durs):.2f} | trung bình {durs.mean():.2f} | "
         f"max {durs.max():.2f}",
         f"giờ train mỗi người: min {min(giay.values()) / 3600:.2f} | p50 {np.median(list(giay.values())) / 3600:.2f} | "
         f"max {max(giay.values()) / 3600:.2f}",
         f"dấu câu trong IPA train: {dict(Counter(ch for r in tr for ch in r['ipa'] if ch in ',;:.!?'))}",
         f"hệ số độ to (dB): min {gs.min():+.2f} | p50 {np.median(gs):+.2f} | max {gs.max():+.2f} | mẫu bị chặn biên độ: "
         f"{sum(chan.values())} ({len([s for s in chan if chan[s]])} người)", "",
         "val/test PhoAudiobook (không lọc nội dung; chỉ bỏ câu IPA lỗi):",
         *[f"  {ph:10s} {dict(dem_phan[ph])}" for ph in files if ph != "train"],
         f"  val_zs {sum(r['split'] == 'val_zs' for r in mau_dg)} câu, "
         f"{len({r['speaker'] for r in mau_dg if r['split'] == 'val_zs'})} người "
         f"({len({r['ten_train'] for r in mau_dg if r['split'] == 'val_zs'} & nguoi_train)} người có trong train)",
         f"  nhãn trong tên người test (câu): {dict(nhan_test)} | nhãn seen/unseen lệch với việc có mặt trong train: "
         f"{len(lech_nhan)} người {sorted(lech_nhan)[:5]}",
         f"  test_pabs {sum(r['split'] == 'test_pabs' for r in mau_dg)} câu, {len(pabs_spk)} người | test_pabu "
         f"{sum(r['split'] == 'test_pabu' for r in mau_dg)} câu, "
         f"{len({r['speaker'] for r in mau_dg if r['split'] == 'test_pabu'})} người | PAB-S có ID: "
         f"{len({r['ten_train'] for r in mau_dg if r['split'] == 'test_pabs' and r['spk'] != ''})}/{len(pabs_spk)} người",
         *[f"  PAB-S {s}: {so[s]} mẫu train sau lọc" for s in sorted(pabs_spk) if so[s] < 20],
         "",
         "md5 filelist: " + " | ".join(f"{n} {md5(fl / f'{n}.txt')}" for n in ("train", "val", "train_thu")),
         "md5 tsv     : " + " | ".join(f"{n} {md5(out / f'{n}.tsv')}" for n in ("val_zs", "test_pabs", "test_pabu")),
         f"wav ghi mới {n_ghi}, giữ nguyên {n_bo_qua}", "",
         "3 dòng train đầu:", *[f"  {l[:200]}" for l in pho_train[:3]], "",
         "10 mẫu bị loại ngẫu nhiên (trừ ngoài cửa sổ):",
         *[f"  {r['key']}  {r['ly_do']}  {r['duration']:.2f}s  {r['rate']:.2f} ât/s  {r['raw'][:120]}"
           for r in random.Random(1).sample([r for r in rows if r["ly_do"]], min(10, sum(bool(r["ly_do"]) for r in rows)))]]
    (out / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n" + "\n".join(L[:25]))
    print(f"\n[XONG] {out}/report.txt, filelists/{{train,val,train_thu}}.txt, val_zs.tsv, test_pabs.tsv, test_pabu.tsv, "
          f"metadata.tsv; {sp_path}")


def tim_file(pho):
    d = Path(pho) / "data"
    return {ph: sorted(d.glob(f"{ph}-*.parquet")) for ph in ("train", "validation", "test")}


def main():
    utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pho", required=True, help="Thư mục tải PhoAudiobook (chứa data/*.parquet)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--khao-sat", action="store_true", help="Chỉ đọc và báo cáo, không dựng")
    ap.add_argument("--wav-prefix", default="data/pho_nen/wavs", help="Đường dẫn tới wavs trong filelist, tính từ gốc Matcha-TTS")
    ap.add_argument("--speakers-pho", default=str(HERE / "speakers_pho.tsv"))
    ap.add_argument("--them", default=None, help="Bộ dữ liệu dự án (filelists/train.txt, val.txt, metadata.tsv), ví dụ data/da_giong_v2b")
    ap.add_argument("--loai-tru-test", default=None, help="test_loai_tru.tsv (pho_chuan_bi.py): loại mẫu trùng câu test")
    ap.add_argument("--cua-so", type=float, nargs=2, default=[10.0, 15.0], metavar=("TU", "DEN"), help="Cửa sổ độ dài (s)")
    ap.add_argument("--bo-dau-phay", action="store_true", help="Bỏ , ; : trong văn bản và IPA (giữ . ! ?)")
    ap.add_argument("--min-rate", type=float, default=1.5)
    ap.add_argument("--max-rate", type=float, default=8.0)
    ap.add_argument("--max-tu-la", type=int, default=2)
    ap.add_argument("--lufs", type=float, default=-20.0)
    ap.add_argument("--n-mau-lufs", type=int, default=50, help="Số mẫu mỗi người để đo độ to")
    ap.add_argument("--n-val-giong", type=int, default=200, help="Số người PhoAudiobook có 1 câu trong val.txt")
    ap.add_argument("--phut-thu", type=float, default=8.0, help="Phút mỗi người trong train_thu.txt")
    ap.add_argument("--dinh-dang", choices=["wav", "flac"], default="wav",
                    help="flac: cùng mẫu 16-bit, nhỏ hơn khoảng một nửa (torchaudio đọc được); khảo sát in ước tính dung lượng")
    ap.add_argument("--nproc", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-ngung-moi-file", type=int, default=20, help="Khảo sát: số mẫu mỗi file để đo chỗ ngừng")
    ap.add_argument("--so-file-train", type=int, default=803, help="Khảo sát: tổng số file train để ước tính")
    args = ap.parse_args()
    files = tim_file(args.pho)
    if args.khao_sat:
        khao_sat(args, files)
        return
    if not files["train"]:
        sys.exit(f"[LỖI] không thấy {args.pho}/data/train-*.parquet")
    dung(args, files)


if __name__ == "__main__":
    main()
