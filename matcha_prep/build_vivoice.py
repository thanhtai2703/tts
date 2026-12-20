#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
viVoice (Hugging Face capleaf/viVoice) -> dữ liệu Matcha cho bước 3 của lộ trình 07/12/2026, H2 thử nhỏ
(docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4). Chỉ dùng CPU.

viVoice: 186 kênh YouTube, 887 772 câu, khoảng 1 017 giờ, 24 kHz, đã có lời, đã khử nhiễu và nhạc. Giấy phép CC-BY-NC-SA-4.0,
chỉ cho nghiên cứu (phải đăng ký trên Hugging Face). Cột: audio (struct bytes, path), text, channel. Mỗi kênh là một giọng,
theo cách bộ dữ liệu chia; script không kiểm lại.

Không chạy lại ASR, cắt đoạn hay tách người nói. Chỉ đưa về đúng định dạng dữ liệu train hiện tại (build_pho_nen.py), bằng
đúng các hàm của nó:
  - 22 050 Hz mono 16-bit (soxr VHQ, doc_audio). Datamodule bắt buộc đúng 22 050 Hz.
  - Mỗi kênh một hệ số độ to về --lufs (-20 LUFS như PhoAudiobook), đo trên --n-mau-lufs mẫu cố định của kênh; chặn để p99
    đỉnh không vượt -1 dBFS (he_so_do_to).
  - IPA qua vi_frontend; bỏ câu IPA rỗng hoặc có ký hiệu ngoài bảng (bảng cố định, không thêm).
  - Cùng các bộ lọc rẻ của train PhoAudiobook: lời rỗng, câu ảo giác quen thuộc của Whisper, lặp vòng, tốc độ ngoài
    --min-rate..--max-rate âm tiết/s, quá --max-tu-la từ ngoài cấu trúc âm tiết tiếng Việt, trùng câu test cố định của dự án
    (--loai-tru-test).
  - Cửa sổ độ dài --cua-so (mặc định 5–15 s). Nhánh audio mẫu chỉ cắt được đoạn 3 s khi câu có ít nhất 259 + 86 khung (khoảng
    4 s; configs/model/matcha.yaml); câu ngắn hơn vào train sẽ không có audio mẫu, vô ích cho zero-shot. viVoice trung bình chỉ
    khoảng 4,1 s/câu. Trần 15 s như PhoAudiobook, để bộ nhớ GPU như mô hình nền. Chốt cửa sổ sau --khao-sat.
  - ID: mỗi kênh một ID cố định trong 810–1022 (--speakers-vv, mặc định matcha_prep/speakers_vivoice.tsv; chạy lại giữ ID
    cũ). PhoAudiobook 100–809, dự án 0–99, 1023 là ID rỗng, n_spks 1024. Có ID thì mẫu viVoice cũng được bỏ ID ngẫu nhiên
    (p_bo_id 0,5) như mẫu PhoAudiobook, nên hai lần train của thử nghiệm, K (đối chứng) và V, chỉ khác dữ liệu.
viVoice chỉ vào train. Tập đo vẫn là người chưa gặp của PhoAudiobook (val_zs, PAB-U). Kênh trùng giọng với họ bị bỏ ở bước sau
(kiem_trung_vivoice.py); bước đó cũng ghép filelist train của lần V.

File tải về là dữ liệu không tin cậy: để trong thư mục riêng, đọc bằng `python -I` (script này nằm ở chỗ khác). File parquet
được đọc từng lô (--lo dòng), không nạp cả file vào bộ nhớ.

  # 1. Khảo sát, chỉ đọc (vài file train là đủ): định dạng audio, tần số, phân bố độ dài và số giờ giữ được theo cửa sổ,
  #    kênh, văn bản (chữ số, dấu câu), thử IPA và các bộ lọc trên mẫu ngẫu nhiên
  python -I matcha_prep/build_vivoice.py --khao-sat --vv <thư mục tải viVoice> --out <thư mục báo cáo>
  # 2. Dựng (máy thuê, chạy từ ~/Matcha-TTS để đường dẫn trong filelist đúng)
  python3 -I ~/vi-style-tts/matcha_prep/build_vivoice.py --vv ~/viVoice --out data/vivoice \
      --loai-tru-test ~/pho/test_loai_tru.tsv --nproc 12

Đầu vào --vv: data/train-*.parquet. Kết quả trong --out:
  wavs/<ID>/<file>_<dòng>.wav     22 050 Hz mono 16-bit
  filelists/train.txt             chỉ viVoice, dạng wav|ID|IPA như filelist PhoAudiobook
  kenh.tsv                        ID, kênh, số câu, số giờ, hệ số độ to của các kênh còn câu
  metadata.tsv                    mọi câu trong cửa sổ: lý do loại, độ dài, hệ số độ to, văn bản, IPA
  report.txt                      số liệu, md5 filelist
Chạy lại: wav đã có và cùng hệ số độ to thì không ghi lại.
"""
import argparse
import io
import json
import math
import multiprocessing as mp
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from build_pho_nen import SR, bo_dau_phay, doc_audio, md5, nfc, ngram4, utf8  # noqa: E402  (cùng cách xử lý PhoAudiobook)

ID_DAU, ID_CUOI = 810, 1022          # dải ID viVoice; PhoAudiobook 100–809, dự án 0–99, 1023 ID rỗng (n_spks 1024)
COT = ("audio", "text", "channel")
TONG_GIO_VV = 1016.97                # thẻ dữ liệu viVoice: 887 772 câu, 1 016,97 giờ
KHUNG_AM = 259 + 86                  # so_khung + khung_ngoai_toi_thieu của model.audio_mau (configs/model/matcha.yaml)
CUA_SO_THU = ((3, 15), (4, 15), (5, 15), (6, 15), (8, 15), (10, 15))


def duyet(path, cot=COT, lo=256):
    """Duyệt từng dòng của một file parquet viVoice theo lô: (chỉ số dòng, bytes audio, path gốc, text, kênh). Cột audio là
    struct {bytes, path} (Audio của datasets) hoặc nhị phân. Không nạp cả file vào bộ nhớ."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    co = pf.schema_arrow.names
    thieu = [c for c in cot if c not in co]
    if thieu:
        raise ValueError(f"{path}: thiếu cột {thieu} (có {co})")
    i = 0
    for rb in pf.iter_batches(batch_size=lo, columns=list(cot)):
        n = rb.num_rows
        b, p = [None] * n, [None] * n
        if "audio" in cot:
            a = rb.column(rb.schema.get_field_index("audio"))
            if pa.types.is_struct(a.type):
                ten = [a.type.field(k).name for k in range(a.type.num_fields)]   # chạy được với pyarrow 17 của máy thuê
                con = dict(zip(ten, a.flatten()))   # flatten: đúng cả khi lô là lát cắt có offset
                b = con["bytes"].to_pylist()
                p = con["path"].to_pylist() if "path" in con else [None] * n
            else:
                b = a.to_pylist()
        text = rb.column(rb.schema.get_field_index("text")).to_pylist() if "text" in cot else [""] * n
        kenh = rb.column(rb.schema.get_field_index("channel")).to_pylist() if "channel" in cot else [""] * n
        for k in range(n):
            yield i, b[k], p[k], text[k], kenh[k]
            i += 1


def thong_tin(b):
    """(độ dài s, tần số, số kênh, định dạng) từ header, không giải mã."""
    info = sf.info(io.BytesIO(b))
    return info.frames / info.samplerate, info.samplerate, info.channels, f"{info.format}/{info.subtype}"


def phan_loai(raw, dur, cfg):
    """Như lượt A của build_pho_nen.py cho mẫu train: (lý do loại hoặc "", normalized, ipa, số âm tiết, tốc độ, ký hiệu lạ)."""
    import vi_frontend
    from build_da_giong import AO_GIAC, tu_la
    from pipeline.p4_filter import lap_vong

    if not raw:
        return "transcript_rong", "", "", 0, 0.0, ""
    if AO_GIAC.search(raw.lower()):
        return "ao_giac_whisper", "", "", 0, 0.0, ""
    if lap_vong(raw):
        return "lap_vong", "", "", 0, 0.0, ""
    normalized, ipa = vi_frontend.text_to_ipa(raw)
    if cfg["bo_dau_phay"]:
        normalized, ipa = bo_dau_phay(normalized), bo_dau_phay(ipa)
    plain = re.sub(r"[^\w\s]", " ", normalized)
    n_syll = len(plain.split())
    rate = round(n_syll / dur, 3) if dur else 0.0
    unk = vi_frontend.unknown_symbols(ipa)
    if not ipa:
        ly_do = "ipa_rong"
    elif unk:
        ly_do = "ky_hieu_ngoai_bang"
    elif not cfg["min_rate"] <= rate <= cfg["max_rate"]:
        ly_do = "toc_do_bat_thuong"
    elif len(tu_la(plain)) > cfg["max_tu_la"]:
        ly_do = "viet_tat_tu_muon"
    else:
        ly_do = ""
    return ly_do, normalized, ipa, n_syll, rate, "".join(sorted(unk))


# ---------------------------------------------------------------------------------------------------- khảo sát
def _khao_sat_file(task):
    path, cfg = task
    rng = random.Random(f"{cfg['seed']}/{Path(path).name}")
    lo, hi = cfg["cua_so"]
    dong, trong = [], []
    texts = []
    for i, bi, pi, ti, ki in duyet(path, lo=cfg["lo"]):
        try:
            dur, sr, ch, dd = thong_tin(bi) if bi is not None else (math.nan, 0, 0, "KHÔNG CÓ BYTES")
        except Exception as e:  # noqa: BLE001
            dur, sr, ch, dd = math.nan, 0, 0, f"LỖI {type(e).__name__}"
        t = nfc(ti)
        dong.append({"dur": dur, "sr": sr, "ch": ch, "dd": dd, "kenh": nfc(ki), "n_tu": len(t.split()),
                     "so": bool(re.search(r"\d", t)), "hoa": bool(re.search(r"[A-ZÀ-Ỹ]", t)), "phay": t.count(","),
                     "ket": t[-1:] if t else "", "path": pi})
        texts.append(t)
        if lo <= dur <= hi:
            trong.append(i)
    thu = []
    for i in rng.sample(trong, min(cfg["n_ipa"], len(trong))):
        ly_do, normalized, ipa, n_syll, rate, unk = phan_loai(texts[i], dong[i]["dur"], cfg)
        thu.append({"ly_do": ly_do or "giu", "rate": rate, "unk": unk, "raw": texts[i], "ipa": ipa,
                    "dur": dong[i]["dur"], "kenh": dong[i]["kenh"]})
    import pyarrow.parquet as pq

    return {"file": path, "byte": os.path.getsize(path), "dong": dong, "thu": thu, "schema": str(pq.read_schema(path))}


def khao_sat(args, files):
    if not files:
        sys.exit(f"[LỖI] không thấy parquet trong {args.vv}/data/")
    cfg = {"seed": args.seed, "cua_so": args.cua_so, "n_ipa": args.n_ipa_moi_file, "lo": args.lo,
           "bo_dau_phay": args.bo_dau_phay, "min_rate": args.min_rate, "max_rate": args.max_rate,
           "max_tu_la": args.max_tu_la}
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(args.nproc, len(files))) as pool:
        kq = sorted(pool.imap_unordered(_khao_sat_file, [(str(f), cfg) for f in files]), key=lambda r: r["file"])
    rs = [d for r in kq for d in r["dong"]]
    dur = np.array([d["dur"] for d in rs if not math.isnan(d["dur"])])
    if not dur.size:
        sys.exit("[LỖI] không đọc được audio nào (xem định dạng ở khao_sat.txt)")
    kb = np.array([r["byte"] for r in kq]) / 1e6
    L = [f"Khảo sát viVoice: {args.vv} ({time.strftime('%Y-%m-%d %H:%M')}, {time.time() - t0:.0f} s)",
         f"file đã đọc: {len(files)} (MB mỗi file: min {kb.min():.0f} | trung vị {np.median(kb):.0f} | max {kb.max():.0f})",
         "", "schema (file đầu):", *("  " + s for s in kq[0]["schema"].splitlines()[:10]),
         f"audio.path ví dụ: {[d['path'] for d in rs[:2]]}", "",
         f"===== {len(rs)} câu, {dur.sum() / 3600:.2f} giờ, {len({d['kenh'] for d in rs})} kênh",
         f"định dạng audio: {dict(Counter(d['dd'] for d in rs))}",
         f"tần số lấy mẫu : {dict(Counter(d['sr'] for d in rs))} | số kênh âm thanh: {dict(Counter(d['ch'] for d in rs))}",
         f"độ dài (s): min {dur.min():.2f} | p10 {np.percentile(dur, 10):.2f} | p25 {np.percentile(dur, 25):.2f} | "
         f"p50 {np.median(dur):.2f} | p75 {np.percentile(dur, 75):.2f} | p90 {np.percentile(dur, 90):.2f} | "
         f"max {dur.max():.2f} | trung bình {dur.mean():.2f}",
         "phân bố độ dài (giây: số câu, giờ):"]
    bien = list(range(0, 21)) + [30, 1e9]
    h = np.histogram(dur, bins=bien)[0]
    for k in range(len(bien) - 1):
        if h[k]:
            trong_k = dur[(dur >= bien[k]) & (dur < bien[k + 1])]
            L.append(f"  {bien[k]:>2}–{bien[k + 1] if bien[k + 1] < 1e9 else '∞'}  {h[k]:7d}  {trong_k.sum() / 3600:7.2f} giờ"
                     f"  {'#' * int(60 * h[k] / h.max())}")
    L += [f"số giờ giữ được theo cửa sổ (ước cả bộ = tỉ lệ giờ × {TONG_GIO_VV:g} giờ; wav 22 050 Hz 16-bit):"]
    for lo, hi in sorted(set(CUA_SO_THU) | {tuple(args.cua_so)}):
        o = (dur >= lo) & (dur <= hi)
        ti_le = dur[o].sum() / dur.sum()
        gio = ti_le * TONG_GIO_VV
        L.append(f"  {lo:g}–{hi:g} s: {o.sum():7d} câu ({100 * o.mean():5.1f} %) | {dur[o].sum() / 3600:7.2f} giờ "
                 f"({100 * ti_le:5.1f} % số giờ) -> cả bộ khoảng {gio:5.0f} giờ, {gio * 3600 * SR * 2 / 1e9:4.0f} GB"
                 + ("   <- --cua-so" if [lo, hi] == list(args.cua_so) else ""))
    L.append(f"  > 15 s: {(dur > 15).sum()} câu | < {KHUNG_AM * 256 / SR:.2f} s (không cắt được audio mẫu 3 s): "
             f"{(dur < KHUNG_AM * 256 / SR).sum()} câu, {dur[dur < KHUNG_AM * 256 / SR].sum() / 3600:.2f} giờ")
    # kênh
    theo_kenh = defaultdict(list)
    for d in rs:
        if not math.isnan(d["dur"]):
            theo_kenh[d["kenh"]].append(d["dur"])
    lo, hi = args.cua_so
    gk = sorted(((sum(v) / 3600, sum(x for x in v if lo <= x <= hi) / 3600, len(v), k) for k, v in theo_kenh.items()),
                reverse=True)
    gio_k = np.array([g[0] for g in gk])
    L += ["", f"kênh trong các file đã đọc: {len(gk)} | giờ mỗi kênh: min {gio_k.min():.2f} | trung vị "
              f"{np.median(gio_k):.2f} | max {gio_k.max():.2f}",
          f"số kênh mỗi file: min {min(len({d['kenh'] for d in r['dong']}) for r in kq)} | max "
          f"{max(len({d['kenh'] for d in r['dong']}) for r in kq)}",
          "kênh nhiều giờ nhất (giờ, giờ trong cửa sổ, số câu, tên kênh):",
          *[f"  {g:6.2f}  {gw:6.2f}  {n:6d}  {k}" for g, gw, n, k in gk[:10]],
          f"ví dụ giá trị cột channel: {[g[3] for g in gk[:5]]}"]
    # văn bản
    n_tu = np.array([d["n_tu"] for d in rs])
    L += ["", f"văn bản: số từ p50 {np.median(n_tu):.0f} (min {n_tu.min()}, max {n_tu.max()}) | có chữ số "
              f"{100 * np.mean([d['so'] for d in rs]):.1f} % | có chữ hoa {100 * np.mean([d['hoa'] for d in rs]):.1f} % | "
              f"ký tự cuối {dict(Counter(d['ket'] for d in rs).most_common(6))} | dấu phẩy mỗi câu "
              f"{np.mean([d['phay'] for d in rs]):.2f}"]
    thu = [t for r in kq for t in r["thu"]]
    if thu:
        dem = Counter(t["ly_do"] for t in thu)
        rate = np.array([t["rate"] for t in thu if t["rate"] > 0])
        L += [f"thử IPA và bộ lọc trên {len(thu)} câu ngẫu nhiên trong cửa sổ:",
              "  " + " | ".join(f"{k} {v} ({100 * v / len(thu):.1f} %)" for k, v in dem.most_common()),
              f"  tốc độ (âm tiết/s): p5 {np.percentile(rate, 5):.2f} | p50 {np.median(rate):.2f} | p95 "
              f"{np.percentile(rate, 95):.2f}" if rate.size else "  tốc độ: —",
              f"  ký hiệu ngoài bảng gặp: {dict(Counter(c for t in thu for c in t['unk']).most_common(10)) or 'không'}",
              "  ví dụ (giữ):", *[f"    [{t['dur']:.1f}s | {t['kenh'][:24]}] {t['raw'][:110]}  ->  {t['ipa'][:70]}"
                                   for t in thu if t["ly_do"] == "giu"][:6],
              "  ví dụ (loại):", *[f"    {t['ly_do']}: [{t['dur']:.1f}s] {t['raw'][:120]}"
                                    for t in thu if t["ly_do"] != "giu"][:8]]
    txt = "\n".join(L) + "\n"
    print(txt)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "khao_sat.txt").write_text(txt, encoding="utf-8")
    print(f"[XONG] {out / 'khao_sat.txt'}")


# ---------------------------------------------------------------------------------------------------- dựng
def _loc_file(task):
    """Lượt A: độ dài (đọc header), cửa sổ, lọc văn bản, IPA. Không giải mã audio."""
    path, cfg = task
    stem = Path(path).stem
    lo, hi = cfg["cua_so"]
    out, dem, gio, kenh_doc = [], Counter(), Counter(), set()
    for i, bi, pi, ti, ki in duyet(path, lo=cfg["lo"]):
        kenh = nfc(ki)
        kenh_doc.add(kenh)
        try:
            dur, sr = thong_tin(bi)[:2]
        except Exception:  # noqa: BLE001
            dem["doc_audio_loi"] += 1
            continue
        if not lo <= dur <= hi:
            dem["ngoai_cua_so"] += 1
            gio["ngoai_cua_so"] += dur
            continue
        raw = nfc(ti)
        ly_do, normalized, ipa, n_syll, rate, unk = phan_loai(raw, dur, cfg)
        r = {"key": f"{stem}/{i}", "file": path, "row": i, "kenh": kenh, "path_goc": nfc(pi), "duration": round(dur, 4),
             "sr_goc": sr, "raw": raw, "normalized": normalized, "ipa": ipa, "n_syll": n_syll, "rate": rate,
             "ly_do": ly_do}
        if unk:
            r["unk"] = unk
        dem[ly_do or "giu"] += 1
        gio[ly_do or "giu"] += dur
        out.append(r)
    return path, out, dem, gio, kenh_doc


def _do_to_file(task):
    """Lượt B: độ to (LUFS, đỉnh) của các dòng được chọn làm mẫu đo, như build_pho_nen._do_to_file."""
    path, rows, lo = task
    import pyloudnorm
    from build_da_giong import do_to_clip

    can = dict(rows)                 # dòng -> kênh
    meter = pyloudnorm.Meter(SR)
    out = []
    for i, bi, _, _, _ in duyet(path, ("audio",), lo):
        if i in can:
            m = do_to_clip(meter, doc_audio(bi), SR)
            if m:
                out.append((can[i], float(m[0]), float(m[1])))
    return out


def _ghi_file(task):
    """Lượt C: giải mã, 22 050 Hz, nhân hệ số độ to, ghi 16-bit qua .tmp, như build_pho_nen._ghi_file."""
    path, rows, dinh_dang, lo = task
    can = {i: (dst, g, k) for i, dst, g, k in rows}
    n, chan = 0, Counter()
    for i, bi, _, _, _ in duyet(path, ("audio",), lo):
        if i not in can:
            continue
        dst, g, k = can[i]
        x = doc_audio(bi) * np.float32(10 ** (g / 20))
        chan[k] += int((np.abs(x) > 1.0).sum())
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        sf.write(tmp, np.clip(x, -1.0, 1.0), SR, format=dinh_dang.upper(), subtype="PCM_16")
        os.replace(tmp, dst)
        n += 1
    return n, chan


def doc_speakers(path):
    if not path.is_file():
        return {}
    rows = [l.split("\t") for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    head = rows[0]
    return {r[head.index("kenh")]: {k: v for k, v in zip(head, r)} for r in rows[1:]}


def cap_id(cu, kenh_moi):
    """{kênh: ID}: giữ ID cũ, cấp ID trống nhỏ nhất trong [ID_DAU, ID_CUOI] cho kênh mới (theo thứ tự tên)."""
    ids = {t: int(r["id"]) for t, r in cu.items()}
    if len(set(ids.values())) != len(ids):
        sys.exit("[LỖI] speakers_vivoice.tsv có ID trùng")
    if any(not ID_DAU <= k <= ID_CUOI for k in ids.values()):
        sys.exit(f"[LỖI] speakers_vivoice.tsv có ID ngoài {ID_DAU}–{ID_CUOI}")
    trong = (k for k in range(ID_DAU, ID_CUOI + 1) if k not in set(ids.values()))
    moi = []
    for t in sorted(kenh_moi):
        if t not in ids:
            k = next(trong, None)
            if k is None:
                sys.exit(f"[LỖI] hết ID trong {ID_DAU}–{ID_CUOI} ({len(ids)} kênh đã cấp)")
            ids[t] = k
            moi.append(t)
    return ids, moi


def dung(args, files):
    t_bat_dau = time.time()
    out = Path(args.out)
    wavs = out / "wavs"
    (out / "filelists").mkdir(parents=True, exist_ok=True)
    ext = args.dinh_dang
    cfg = {"cua_so": args.cua_so, "bo_dau_phay": args.bo_dau_phay, "min_rate": args.min_rate, "max_rate": args.max_rate,
           "max_tu_la": args.max_tu_la, "lo": args.lo}
    import vi_frontend

    print(f"[VV] espeak-ng {vi_frontend.espeak_version()} | {len(files)} file | {args.nproc} tiến trình -> {out}", flush=True)

    # ---- lượt A: cửa sổ, lọc, IPA ----
    t0 = time.time()
    rows, dem, gio, kenh_doc = [], Counter(), Counter(), set()
    with mp.get_context("spawn").Pool(min(args.nproc, len(files))) as pool:
        for k, (path, rs, d, g, kd) in enumerate(pool.imap_unordered(_loc_file, [(str(f), cfg) for f in files]), 1):
            rows += rs
            dem.update(d)
            gio.update(g)
            kenh_doc |= kd
            if k % 10 == 0 or k == len(files):
                print(f"  lượt A {k}/{len(files)} file, {time.time() - t0:.0f} s", flush=True)
    rows.sort(key=lambda r: (r["file"], r["row"]))
    unk = Counter(ch for r in rows if r.get("unk") for ch in r["unk"])

    # ---- trùng câu test cố định của dự án (theo 4-gram, như build_pho_nen.py) ----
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
            if not r["ly_do"]:
                trung = Counter(k for gr in ngram4(r["normalized"]) for k in chi_muc.get(gr, ()))
                if any(n >= 0.5 * len(test_g[k]) for k, n in trung.items()):
                    r["ly_do"] = "trung_test"
                    n_trung += 1
                    dem["giu"] -= 1
                    dem["trung_test"] += 1
                    gio["giu"] -= r["duration"]
                    gio["trung_test"] += r["duration"]

    # ---- ID theo kênh ----
    giu = [r for r in rows if not r["ly_do"]]
    if not giu:
        sys.exit("[LỖI] không còn câu nào sau khi lọc")
    theo = defaultdict(list)
    for r in giu:
        theo[r["kenh"]].append(r)
    sp_path = Path(args.speakers_vv)
    cu = doc_speakers(sp_path)
    ids, moi = cap_id(cu, theo)
    for r in giu:
        r["spk"] = ids[r["kenh"]]
        r["rel"] = f"{r['spk']}/{Path(r['file']).stem}_{r['row']:06d}.{ext}"
        r["wav"] = f"{args.wav_prefix}/{r['rel']}"

    # ---- lượt B: hệ số độ to mỗi kênh (mẫu cố định của chính kênh đó) ----
    t0 = time.time()
    can_do = defaultdict(list)
    for k, rs in theo.items():
        for r in random.Random(f"{args.seed}/lufs/{k}").sample(sorted(rs, key=lambda r: r["key"]),
                                                               min(args.n_mau_lufs, len(rs))):
            can_do[r["file"]].append((r["row"], k))
    do_to = defaultdict(lambda: ([], []))
    with mp.get_context("spawn").Pool(min(args.nproc, len(can_do))) as pool:
        for kq in pool.imap_unordered(_do_to_file, [(f, rs, args.lo) for f, rs in can_do.items()]):
            for k, l, pk in kq:
                do_to[k][0].append(l)
                do_to[k][1].append(pk)
    from build_da_giong import he_so_do_to

    gain = {k: he_so_do_to(*do_to[k], args.lufs) for k in theo if do_to[k][0]}
    thieu_lufs = sorted(set(theo) - set(gain))
    for k in thieu_lufs:
        gain[k] = 0.0
    print(f"  độ to: {len(gain)} kênh ({len(thieu_lufs)} kênh không đo được, giữ 0 dB), "
          f"{sum(len(v) for v in can_do.values())} mẫu đo, {time.time() - t0:.0f} s", flush=True)

    # ---- lượt C: ghi wav ----
    t0 = time.time()
    gain_file = wavs / "_gain.json"
    gain_cu = json.loads(gain_file.read_text(encoding="utf-8")) if gain_file.is_file() else {}
    wavs.mkdir(parents=True, exist_ok=True)
    gain_file.write_text(json.dumps(gain, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    can_ghi = defaultdict(list)
    n_bo_qua = 0
    for r in giu:
        r["gain_db"] = gain[r["kenh"]]
        dst = wavs / r["rel"]
        if dst.is_file() and gain_cu.get(r["kenh"]) == gain[r["kenh"]]:
            n_bo_qua += 1
            continue
        can_ghi[r["file"]].append((r["row"], str(dst), gain[r["kenh"]], r["kenh"]))
    n_ghi, chan = 0, Counter()
    if can_ghi:
        with mp.get_context("spawn").Pool(min(args.nproc, len(can_ghi))) as pool:
            for k, (n, c) in enumerate(pool.imap_unordered(
                    _ghi_file, [(f, rs, ext, args.lo) for f, rs in can_ghi.items()]), 1):
                n_ghi += n
                chan.update(c)
                if k % 10 == 0 or k == len(can_ghi):
                    print(f"  lượt C {k}/{len(can_ghi)} file, {n_ghi} wav, {time.time() - t0:.0f} s", flush=True)
    print(f"  wav: ghi mới {n_ghi}, giữ nguyên {n_bo_qua}, {time.time() - t0:.0f} s", flush=True)

    # ---- filelist, kenh.tsv, metadata ----
    fl = out / "filelists" / "train.txt"
    fl.write_text("\n".join(sorted(f"{r['wav']}|{r['spk']}|{r['ipa']}" for r in giu)) + "\n", encoding="utf-8",
                  newline="\n")
    so = Counter(r["kenh"] for r in giu)
    giay = Counter()
    for r in giu:
        giay[r["kenh"]] += r["duration"]
    with (out / "kenh.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("id\tkenh\tso_cau\tgio\tgain_db\n")
        for k in sorted(theo, key=lambda k: ids[k]):
            fh.write(f"{ids[k]}\t{k}\t{so[k]}\t{giay[k] / 3600:.3f}\t{gain[k]}\n")
    with (out / "metadata.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("id\twav\tnguon\tkenh\tspk\tsplit\tduration_s\tsr_goc\tparquet\trow\tpath_goc\tn_syll\tsyll_per_s"
                 "\tgain_db\ttext_raw\ttext_norm\tipa\n")
        for r in rows:
            sp = f"loai:{r['ly_do']}" if r["ly_do"] else "train"
            ten = Path(r.get("rel") or f"{Path(r['file']).stem}_{r['row']:06d}").stem
            fh.write(f"{ten}\t{r.get('wav', '')}\tvivoice\t{r['kenh']}\t{r.get('spk', '')}\t{sp}\t{r['duration']:.3f}\t"
                     f"{r['sr_goc']}\t{Path(r['file']).name}\t{r['row']}\t{r['path_goc']}\t{r['n_syll']}\t"
                     f"{r['rate']:.2f}\t{r.get('gain_db', '')}\t{r['raw']}\t{r['normalized']}\t{r['ipa']}\n")

    # ---- speakers_vivoice.tsv: ID cố định, số liệu cập nhật mỗi lần dựng ----
    hom_nay = date.today().isoformat()
    sp_path.parent.mkdir(parents=True, exist_ok=True)
    with sp_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("id\tkenh\tngay_cap\tso_cau_train\tgio_train\tgain_db\n")
        for t, k in sorted(ids.items(), key=lambda kv: kv[1]):
            fh.write(f"{k}\t{t}\t{cu.get(t, {}).get('ngay_cap', hom_nay)}\t{so[t]}\t{giay[t] / 3600:.3f}\t"
                     f"{gain.get(t, '')}\n")

    # ---- report ----
    durs = np.array([r["duration"] for r in giu])
    gk = np.array([giay[k] / 3600 for k in theo])
    gs = np.array(list(gain.values()))
    nhieu = sorted(theo, key=lambda k: -giay[k])[:5]
    L = [f"build_vivoice.py {time.strftime('%Y-%m-%d %H:%M')} ({time.time() - t_bat_dau:.0f} s) | espeak-ng "
         f"{vi_frontend.espeak_version()} | --vv {args.vv}",
         f"tùy chọn: cửa sổ {args.cua_so[0]:g}–{args.cua_so[1]:g} s | bỏ dấu phẩy {args.bo_dau_phay} | tốc độ "
         f"{args.min_rate:g}–{args.max_rate:g} âm tiết/s | từ lạ tối đa {args.max_tu_la} | {args.lufs:g} LUFS trên "
         f"{args.n_mau_lufs} mẫu/kênh | {ext} | seed {args.seed}",
         f"file: {len(files)}", "",
         "câu theo lý do (câu, giờ):",
         *[f"  {k:20s} {dem[k]:8d}  {gio[k] / 3600:8.2f}" for k in sorted(dem, key=lambda k: -gio[k])],
         f"  ký hiệu ngoài bảng gặp: {dict(unk.most_common(20)) or 'không'}",
         f"  trùng câu test cố định (4-gram, {args.loai_tru_test or 'không có --loai-tru-test'}): {n_trung}", "",
         f"kênh: đọc {len(kenh_doc)} | còn câu {len(theo)} (ID mới {len(moi)}, giữ {len(theo) - len(moi)}, dải "
         f"{min(ids[k] for k in theo)}–{max(ids[k] for k in theo)}; trong {sp_path.name}: {len(ids)})",
         f"train viVoice: {len(giu)} câu, {durs.sum() / 3600:.2f} giờ",
         f"độ dài (s): min {durs.min():.2f} | p50 {np.median(durs):.2f} | trung bình {durs.mean():.2f} | max {durs.max():.2f}",
         f"giờ mỗi kênh: min {gk.min():.2f} | p50 {np.median(gk):.2f} | max {gk.max():.2f} | 5 kênh nhiều nhất: "
         + ", ".join(f"{k[:30]} {giay[k] / 3600:.1f}" for k in nhieu),
         f"dấu câu trong IPA: {dict(Counter(ch for r in giu for ch in r['ipa'] if ch in ',;:.!?'))}",
         f"hệ số độ to (dB): min {gs.min():+.2f} | p50 {np.median(gs):+.2f} | max {gs.max():+.2f} | mẫu bị chặn biên độ: "
         f"{sum(chan.values())} ({len([k for k in chan if chan[k]])} kênh)", "",
         f"md5 filelist: train {md5(fl)}",
         f"wav ghi mới {n_ghi}, giữ nguyên {n_bo_qua}", "",
         "3 dòng train đầu:", *[f"  {l[:200]}" for l in fl.read_text(encoding="utf-8").splitlines()[:3]], "",
         "10 câu bị loại ngẫu nhiên (trừ ngoài cửa sổ):",
         *[f"  {r['key']}  {r['ly_do']}  {r['duration']:.2f}s  {r['rate']:.2f} ât/s  {r['raw'][:120]}"
           for r in random.Random(1).sample([r for r in rows if r["ly_do"]], min(10, sum(bool(r["ly_do"]) for r in rows)))]]
    (out / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n" + "\n".join(L[:22]))
    print(f"\n[XONG] {out}/report.txt, filelists/train.txt, kenh.tsv, metadata.tsv; {sp_path}")


def tim_file(vv):
    return sorted((Path(vv) / "data").glob("train-*.parquet"))


def main():
    utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vv", required=True, help="Thư mục tải viVoice (chứa data/train-*.parquet)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--khao-sat", action="store_true", help="Chỉ đọc và báo cáo, không dựng")
    ap.add_argument("--wav-prefix", default="data/vivoice/wavs", help="Đường dẫn tới wavs trong filelist, tính từ gốc Matcha-TTS")
    ap.add_argument("--speakers-vv", default=str(HERE / "speakers_vivoice.tsv"), help="Bảng ID cố định theo kênh")
    ap.add_argument("--loai-tru-test", default=None, help="test_loai_tru.tsv (pho_chuan_bi.py): loại câu trùng câu test")
    ap.add_argument("--cua-so", type=float, nargs=2, default=[5.0, 15.0], metavar=("TU", "DEN"), help="Cửa sổ độ dài (s)")
    ap.add_argument("--bo-dau-phay", action="store_true", help="Bỏ , ; : trong văn bản và IPA (giữ . ! ?); mô hình nền không bỏ")
    ap.add_argument("--min-rate", type=float, default=1.5)
    ap.add_argument("--max-rate", type=float, default=8.0)
    ap.add_argument("--max-tu-la", type=int, default=2)
    ap.add_argument("--lufs", type=float, default=-20.0)
    ap.add_argument("--n-mau-lufs", type=int, default=50, help="Số mẫu mỗi kênh để đo độ to")
    ap.add_argument("--dinh-dang", choices=["wav", "flac"], default="wav")
    ap.add_argument("--nproc", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--lo", type=int, default=256, help="Số dòng mỗi lô khi đọc parquet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-ipa-moi-file", type=int, default=40, help="Khảo sát: số câu mỗi file để thử IPA và bộ lọc")
    args = ap.parse_args()
    if not 0 < args.cua_so[0] < args.cua_so[1]:
        ap.error("--cua-so TU DEN cần 0 < TU < DEN")
    if args.cua_so[0] * SR / 256 < KHUNG_AM and not args.khao_sat:
        print(f"[CHÚ Ý] --cua-so bắt đầu {args.cua_so[0]:g} s < {KHUNG_AM * 256 / SR:.2f} s: câu ngắn hơn không có audio "
              "mẫu khi train", flush=True)
    files = tim_file(args.vv)
    if not files:
        sys.exit(f"[LỖI] không thấy {args.vv}/data/train-*.parquet")
    if args.khao_sat:
        khao_sat(args, files)
        return
    dung(args, files)


if __name__ == "__main__":
    main()
