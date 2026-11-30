#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bộ clip data/Processed + transcript ASR -> wav + filelist Matcha-TTS (QUY_UOC.md).  Chỉ dùng CPU.

  python matcha_prep/build_da_giong.py --asr data/Processed/_asr/PhoWhisper-large.jsonl

Giọng = thư mục: mỗi dòng của speakers.tsv (trừ trang_thai = bo) là một giọng, clip lấy từ
data/Processed/<phong_cach>/<ten>/ — thêm giọng mới = thêm thư mục + một dòng speakers.tsv.

Đầu vào
  data/Processed/<phong_cach>/<ten>/clips.csv + wavs/   clip đã cắt sẵn (22 050 Hz; Podcast 44 100 Hz)
  --asr                                                  kết quả asr_processed.py (clips.csv không có văn bản)
  matcha_prep/speakers.tsv                               ID số, phong_cach, ten, min_sim của từng giọng

Kết quả trong --out (mặc định data/matcha/da_giong):
  wavs/<phong_cach>/<ten>/<file>.wav      22 050 Hz mono PCM 16-bit, mỗi giọng một hệ số độ to
  filelists/train.txt|val.txt|test.txt    <wav-prefix>/<phong_cach>/<ten>/<file>.wav|<spk>|<IPA>
  metadata.tsv                            mọi clip (kể cả bị loại, lý do ở cột split)
  report.txt

Lọc: similarity dưới min_sim của giọng (trống = không lọc), chưa có transcript, quá ngắn, câu ảo giác quen thuộc
của Whisper, lặp vòng, tốc độ đọc bất thường, viết tắt / từ mượn / tên nước ngoài còn sót SAU chuẩn hóa (số đã được
đọc thành chữ nên câu có số vẫn giữ), ký hiệu ngoài bảng. Dấu câu được giữ nếu ASR có ghi.
Val / test: các clip CUỐI mỗi tập (episode), chia theo tỉ lệ số clip của tập: clip liền nhau giống nhau về ngữ cảnh
và âm học, lấy ngẫu nhiên thì val/test nằm sát ngay clip train.
Độ to: hệ số đưa trung vị LUFS của giọng về --lufs, chặn để p99 đỉnh không vượt -1 dBFS. Hệ số tính trên một mẫu
cố định của MỌI clip của giọng, không phụ thuộc transcript, nên chạy lại sau khi bổ sung ASR vẫn ra cùng số.

Chạy lại được: wav đã có và cùng hệ số độ to thì không ghi lại; IPA luôn tính lại.

Dữ liệu xử lý lại theo PhoAudiobook (pho_b4_ghep.py -> data/Processed_v2, có cột text_v3):
  python3 matcha_prep/build_da_giong.py --processed ~/Processed_v2 --asr ~/Processed_v2/_asr/PhoWhisper-large.jsonl \
      --out data/da_giong_v2 --wav-prefix data/da_giong_v2/wavs --van-ban v3 --chon-val deu --n-test 0 \
      --max-tu-la 2 --loai-tru-test ~/pho/test_loai_tru.tsv [--max-cer-2asr X]
  văn bản lấy từ Whisper-large-v3 (có dấu câu), PhoWhisper-large chỉ để đối chiếu (bước 5); chạy lần đầu không có
  --max-cer-2asr để xem bảng giờ giữ lại theo ngưỡng trong report.txt rồi mới chọn. Tập test là 120 câu cố định của v1
  (test_sach), không dựng lại; mọi mẫu mới trùng nội dung với chúng bị loại khỏi train/val.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vi_frontend  # noqa: E402  (thêm cả thư mục gốc project vào sys.path)
from chon_test_sach import MO_KET  # noqa: E402
from pipeline.p4_filter import cer, lap_vong, norm_for_cer  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

MIN_DURATION = 1.0      # giây
N_MAU_LUFS = 300
# Câu Whisper hay bịa ở đoạn lặng / nhạc (học từ phụ đề YouTube); tốc độ đọc thường vẫn bình thường nên lọc riêng
AO_GIAC = re.compile(r"subscribe|ghiền mì gõ|đăng ký kênh|nhấn nút đăng ký|bấm chuông|like và share")
# Âm tiết tiếng Việt = (phụ âm đầu) + nguyên âm + (âm cuối). Từ không theo cấu trúc này là viết tắt ("hlv"), từ mượn
# ("virus") hoặc tên nước ngoài ("pierre", "natasha", "moskva" — có trong sách nói): không biết người đọc đã nói gì,
# espeak "vi" đọc chúng lệch hẳn audio.
_VOWELS = "aàáảãạăằắẳẵặâầấẩẫậeèéẻẽẹêềếểễệiìíỉĩịoòóỏõọôồốổỗộơờớởỡợuùúủũụưừứửữựyỳýỷỹỵ"
_AM_TIET = re.compile(rf"^(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdđghklmnprstvx])?[{_VOWELS}]+(ch|nh|ng|[cmnpt])?$")


def tu_la(text: str) -> list[str]:
    return [w for w in text.split() if not _AM_TIET.match(w) or re.search(r"[fjwz]", w)]


def do_to_clip(meter, x: np.ndarray, sr: int):
    """(LUFS tích hợp, đỉnh dBFS) của một clip; None nếu clip ngắn hơn 0,5 s hoặc LUFS không hữu hạn.
    Dùng chung với build_pho_nen.py."""
    if x.size < 0.5 * sr:
        return None
    l = meter.integrated_loudness(x.astype(np.float64))
    if not np.isfinite(l):
        return None
    return l, 20 * np.log10(np.abs(x).max() + 1e-12)


def he_so_do_to(lufs: list, peak: list, lufs_dich: float) -> float:
    """Hệ số (dB) của một giọng: đưa trung vị LUFS về lufs_dich, chặn để p99 đỉnh không vượt -1 dBFS.
    Dùng chung với build_pho_nen.py."""
    med, p99 = float(np.median(lufs)), float(np.percentile(peak, 99))
    return round(min(lufs_dich - med, -1.0 - p99), 2)


def allocate(total: int, sizes: dict[str, int]) -> dict[str, int]:
    """chia `total` clip cho các tập theo tỉ lệ số clip (phần dư lớn nhất)"""
    n = sum(sizes.values())
    exact = {k: total * v / n for k, v in sizes.items()}
    out = {k: int(x) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - out[k], reverse=True)[: total - sum(out.values())]:
        out[k] += 1
    return out


def chon_deu(rs: list[dict], gio_dich: float, rng: random.Random) -> list[dict]:
    """Chọn clip rải đều các tập (episode) tới khi đủ gio_dich giờ: xáo trong từng tập, mỗi vòng lấy mỗi tập một clip.
    Giữ được độ đa dạng (nội dung, điều kiện thu của từng tập) tốt hơn lấy ngẫu nhiên hay lấy đầu danh sách."""
    theo_tap = defaultdict(list)
    for r in rs:
        theo_tap[r["episode"]].append(r)
    hang = [sorted(v, key=lambda r: r["id"]) for _, v in sorted(theo_tap.items())]
    for v in hang:
        rng.shuffle(v)
    chon, tong, dich = [], 0.0, gio_dich * 3600
    while tong < dich and any(hang):
        for v in hang:
            if v and tong < dich:
                r = v.pop()
                chon.append(r)
                tong += r["duration"]
    return chon


def gioi_han(train: dict[str, list[dict]], toi_da_gio: float, seed: int = 0, rieng: dict | None = None) -> None:
    """Giọng có hơn toi_da_gio giờ train: giữ ~toi_da_gio giờ chọn rải đều các tập, phần còn lại
    split = "du_gioi_han" (không vào filelist). Giọng ít hơn giữ nguyên, không lặp.
    rieng = {giọng: giờ}: giới hạn riêng (<= 0 = không giới hạn). Bộ sinh ngẫu nhiên chung vẫn chạy qua mọi giọng y như khi
    không có `rieng`, nên giọng không đổi giới hạn giữ ĐÚNG lựa chọn cũ (v2b chỉ thêm dữ liệu cho hong_nhung, manh_tuan)."""
    rng = random.Random(seed)
    rieng = rieng or {}
    for t in sorted(train):
        rs = train[t]
        tong = sum(r["duration"] for r in rs) / 3600
        giu = {r["id"] for r in chon_deu(rs, toi_da_gio, rng)} if tong > toi_da_gio else None
        if t in rieng:
            gh = rieng[t]
            giu = None if gh <= 0 or tong <= gh else {r["id"] for r in chon_deu(rs, gh, random.Random(f"{seed}/{t}"))}
        if giu is not None:
            for r in rs:
                if r["id"] not in giu:
                    r["split"] = "du_gioi_han"


def doc_tsv(path: Path) -> list[dict]:
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    return list(csv.DictReader(lines, delimiter="\t"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/Processed")
    ap.add_argument("--asr", required=True, help="jsonl của asr_processed.py")
    ap.add_argument("--speakers", default=str(HERE / "speakers.tsv"))
    ap.add_argument("--out", default="data/matcha/da_giong")
    ap.add_argument("--wav-prefix", default="data/da_giong/wavs",
                    help="Đường dẫn tới wavs ghi trong filelist, tính từ thư mục gốc Matcha-TTS")
    ap.add_argument("--sr", type=int, default=22050)
    ap.add_argument("--n-val", type=int, default=40, help="Số clip val MỖI giọng")
    ap.add_argument("--n-test", type=int, default=20, help="Số clip test MỖI giọng")
    ap.add_argument("--lufs", type=float, default=-20.0, help="Độ to đích (LUFS)")
    ap.add_argument("--min-rate", type=float, default=1.5, help="âm tiết/giây (config/voices.yaml min_wps)")
    ap.add_argument("--max-rate", type=float, default=8.0, help="âm tiết/giây; tin tức đọc nhanh")
    ap.add_argument("--keep-non-vietnamese", action="store_true")
    ap.add_argument("--max-tu-la", type=int, default=0,
                    help="Số từ ngoài cấu trúc âm tiết tiếng Việt (tên nước ngoài, viết tắt) tối đa mỗi mẫu; 0 = như v1. "
                         "espeak đọc chúng theo tiếng Anh còn người đọc phát âm kiểu Việt -> IPA lệch audio ở đúng các từ đó; "
                         "mẫu v2 dài 10–15 s nên loại cả mẫu vì một từ thì mất nửa dữ liệu tin tức")
    ap.add_argument("--toi-da-gio", type=float, default=3.0,
                    help="Giới hạn giờ TRAIN mỗi giọng (chọn rải đều các tập; val/test không đổi); <= 0 = không giới hạn")
    ap.add_argument("--toi-da-gio-giong", default="",
                    help="Giới hạn riêng từng giọng, ví dụ hong_nhung=0,manh_tuan=0 (0 = không giới hạn); giọng khác giữ "
                         "--toi-da-gio và đúng lựa chọn như khi không có tùy chọn này")
    # --- dữ liệu xử lý lại theo PhoAudiobook (pho_b4_ghep.py); mặc định giữ đúng cách dựng v1 ---
    ap.add_argument("--van-ban", choices=["asr", "v3"], default="asr",
                    help="asr: văn bản = transcript --asr (v1). v3: văn bản = cột text_v3 của clips.csv (Whisper-large-v3, "
                         "có dấu câu); transcript --asr (PhoWhisper-large) chỉ dùng để đối chiếu (PhoAudiobook bước 5)")
    ap.add_argument("--max-cer-2asr", type=float, default=None,
                    help="Với --van-ban v3: loại mẫu có CER giữa hai ASR lớn hơn ngưỡng (PhoAudiobook: khớp hoàn toàn = 0). "
                         "Bỏ trống = chỉ đo, ghi phân bố vào report.txt để chọn ngưỡng")
    ap.add_argument("--loai-tru-test", default=None,
                    help="TSV (id, text_raw) các câu test cố định (pho_chuan_bi.py: test_loai_tru.tsv): loại khỏi train/val "
                         "mọi mẫu trùng nội dung với chúng")
    ap.add_argument("--chon-val", choices=["cuoi", "deu"], default="cuoi",
                    help="cuoi: val/test là các clip cuối mỗi tập (v1). deu: rải đều các tập, không lấy câu mở/kết chương trình")
    args = ap.parse_args()

    import pyloudnorm  # chỉ cần cho script này: pip install pyloudnorm==0.1.1

    processed, out = Path(args.processed), Path(args.out)
    giong = [r for r in doc_tsv(Path(args.speakers)) if r["trang_thai"].strip() != "bo"]
    ids = Counter(r["id"] for r in giong)
    if any(n > 1 for n in ids.values()):
        sys.exit(f"[LỖI] ID trùng trong {args.speakers}: {[i for i, n in ids.items() if n > 1]}")

    # ---- clip của từng giọng: data/Processed/<phong_cach>/<ten>/clips.csv ----
    clips = []
    for g in giong:
        thu_muc = f"{g['phong_cach']}/{g['ten']}"
        csv_path = processed / thu_muc / "clips.csv"
        if not csv_path.is_file():
            sys.exit(f"[LỖI] {g['ten']} (id {g['id']}): không thấy {csv_path}")
        min_sim = (g.get("min_sim") or "").strip()
        with csv_path.open(encoding="utf-8-sig", newline="") as fh:
            for c in csv.DictReader(fh):
                if c.get("status", "active") != "active":
                    continue
                clips.append({"id": Path(c["file"]).stem, "key": f"{thu_muc}/{c['file']}", "ten": g["ten"],
                              "spk": int(g["id"]), "rel": f"{thu_muc}/{c['file']}",
                              "episode": unicodedata.normalize("NFC", c["episode"]), "start": float(c["start"]),
                              "end": float(c["end"]), "nguon": unicodedata.normalize("NFC", c.get("source_clip", "")),
                              "sim": float(c["similarity"]), "min_sim": float(min_sim) if min_sim else None,
                              "duration_csv": round(float(c["duration"]), 3), "text_v3": c.get("text_v3"),
                              "src": processed / thu_muc / "wavs" / c["file"]})
    if args.van_ban == "v3" and any(c["text_v3"] is None for c in clips):
        sys.exit(f"[LỖI] --van-ban v3 cần cột text_v3 trong clips.csv (dữ liệu của pho_b4_ghep.py)")
    khac = sorted(f"{p.parent.parent.name}/{p.parent.name}" for p in processed.glob("*/*/clips.csv")
                  if f"{p.parent.parent.name}/{p.parent.name}" not in {f"{g['phong_cach']}/{g['ten']}" for g in giong})
    if khac:
        print(f"[CHÚ Ý] thư mục giọng chưa có trong {args.speakers} (bỏ qua): {khac}")
    dup = [k for k, n in Counter(c["id"] for c in clips).items() if n > 1]
    if dup:
        sys.exit(f"[LỖI] tên file trùng giữa các thư mục: {dup[:5]}")

    asr = {}
    for line in Path(args.asr).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            asr[r["key"]] = r
    models = Counter(r.get("asr_model") for r in asr.values())
    print(f"[INFO] espeak-ng {vi_frontend.espeak_version()} | {len(clips)} clip, {len(giong)} giọng | "
          f"ASR {len(asr)} dòng {dict(models)} -> {out}")

    # ---- hệ số độ to mỗi giọng: mẫu cố định của MỌI clip (không phụ thuộc transcript) ----
    def doc(path: Path) -> tuple[np.ndarray, int]:
        x, sr = sf.read(path, dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != args.sr:
            x = soxr.resample(x, sr, args.sr, quality="VHQ").astype(np.float32)
        return x, sr

    meter = pyloudnorm.Meter(args.sr)
    t0 = time.time()
    gain_db, do_to = {}, {}
    for ten in [g["ten"] for g in giong]:
        cua = sorted((c for c in clips if c["ten"] == ten), key=lambda c: c["id"])
        if not cua:
            continue
        lufs, peak = [], []
        for c in random.Random(0).sample(cua, min(N_MAU_LUFS, len(cua))):
            x, _ = doc(c["src"])
            m = do_to_clip(meter, x, args.sr)
            if m:
                lufs.append(m[0])
                peak.append(m[1])
        med, p99 = float(np.median(lufs)), float(np.percentile(peak, 99))
        gain_db[ten] = he_so_do_to(lufs, peak, args.lufs)
        do_to[ten] = (med, p99, len(lufs))
    print(f"  độ to: {len(gain_db)} giọng, {time.time() - t0:.0f}s")

    # ---- transcript -> lọc -> IPA ----
    t0 = time.time()
    rows, unknown = [], Counter()
    for c in clips:
        info = sf.info(c["src"])
        duration = info.frames / info.samplerate
        a = asr.get(c["key"])
        asr_text = unicodedata.normalize("NFC", a["text_raw"]).strip() if a else ""
        raw = unicodedata.normalize("NFC", c["text_v3"]).strip() if args.van_ban == "v3" else asr_text
        reason, normalized, ipa, n_syll, cer2 = "", "", "", 0, None
        if c["min_sim"] is not None and c["sim"] < c["min_sim"]:
            reason = "similarity_thap"
        elif a is None:
            reason = "chua_co_asr"
        elif abs(a["duration"] - c["duration_csv"]) >= 1e-3:
            reason = "asr_lech_clip"
        elif not raw:
            reason = "transcript_rong"
        elif duration < MIN_DURATION:
            reason = "qua_ngan"
        elif AO_GIAC.search(raw.lower()):
            reason = "ao_giac_whisper"
        elif lap_vong(raw):
            reason = "lap_vong"
        if not reason:
            normalized, ipa = vi_frontend.text_to_ipa(raw)
            plain = re.sub(r"[^\w\s]", " ", normalized)
            n_syll = len(plain.split())
            rate = n_syll / duration
            if args.van_ban == "v3":
                # hai ASR chuẩn hóa như nhau (số -> chữ) rồi so theo ký tự, bỏ dấu câu (pipeline.p4_filter.cer)
                cer2 = cer(normalized, vi_frontend.normalize(asr_text)) if asr_text else 1.0
            if args.max_cer_2asr is not None and cer2 is not None and cer2 > args.max_cer_2asr:
                reason = "hai_asr_lech"
            elif not (args.min_rate <= rate <= args.max_rate):
                reason = "toc_do_bat_thuong"
            elif not args.keep_non_vietnamese and len(tu_la(plain)) > args.max_tu_la:
                reason = "viet_tat_tu_muon"
            elif not ipa:
                reason = "ipa_rong"
            elif vi_frontend.unknown_symbols(ipa):
                unknown.update(vi_frontend.unknown_symbols(ipa))
                reason = "ky_hieu_ngoai_bang"
        rows.append({**c, "split": f"loai:{reason}" if reason else "", "duration": duration, "cer2": cer2,
                     "orig_sr": info.samplerate, "n_syll": n_syll, "rate": n_syll / duration if duration else 0.0,
                     "co_so": bool(re.search(r"\d", raw)), "raw": raw, "normalized": normalized, "ipa": ipa})
    print(f"  transcript + IPA: {len(rows)} clip, {time.time() - t0:.0f}s")

    if unknown:
        print("\n[LỖI] IPA có ký hiệu ngoài symbols_vi.py — thêm vào CUỐI _appended rồi chạy lại:")
        for ch, n in unknown.most_common():
            print(f"    {ch!r} U+{ord(ch):04X} x{n}")
        sys.exit(1)
    kept = [r for r in rows if not r["split"]]
    if not kept:
        sys.exit("[LỖI] không còn clip nào sau khi lọc — xem cột split trong metadata.tsv")

    # ---- loại mẫu trùng câu test cố định (test không bao giờ lọt vào train/val) ----
    # (a) trùng nội dung: chứa ≥ một nửa 4-gram của một câu test; (b) phủ lên audio của câu test (bất kỳ khoảng nào) trong cùng file
    # gốc (cột file_id/start/end của pho_chuan_bi.py; mẫu v2 có source_clip = file_id). (b) bắt cả câu test bị chia ra hai
    # mẫu hoặc được Whisper ghi khác PhoWhisper — lần dựng 2026-10-18 chỉ có (a) lọt 14/120 câu; ngưỡng 0,3 s còn để 5 mẫu
    # chứa 0,14–0,2 s có tiếng ở cuối câu test (đo năng lượng audio gốc), nên trùng bất kỳ khoảng nào cũng loại.
    n_trung_test = n_trung_thoi_gian = 0
    if args.loai_tru_test:
        def ngram(text: str) -> set:
            w = norm_for_cer(text).split()
            return {tuple(w[i:i + 4]) for i in range(len(w) - 3)} or {tuple(w)}
        test_rows = doc_tsv(Path(args.loai_tru_test))
        test_g = [ngram(vi_frontend.normalize(r["text_raw"])) for r in test_rows]
        chi_muc = defaultdict(list)
        for k, gs in enumerate(test_g):
            for gr in gs:
                chi_muc[gr].append(k)
        doan_test = defaultdict(list)                       # file gốc -> [(giây đầu, giây cuối)] của câu test
        for r in test_rows:
            if r.get("file_id") and r.get("start"):
                doan_test[unicodedata.normalize("NFC", r["file_id"])].append((float(r["start"]), float(r["end"])))
        for r in kept:
            trung = Counter(k for gr in ngram(r["normalized"]) for k in chi_muc.get(gr, ()))
            if any(n >= 0.5 * len(test_g[k]) for k, n in trung.items()):   # chứa ≥ một nửa câu test
                r["split"] = "loai:trung_test"
                n_trung_test += 1
            elif any(min(b, r["end"]) - max(a, r["start"]) > 0 for a, b in doan_test.get(r["nguon"], ())):
                r["split"] = "loai:trung_test"
                n_trung_thoi_gian += 1
        kept = [r for r in kept if not r["split"]]
        if args.van_ban == "v3" and not doan_test:
            sys.exit(f"[LỖI] {args.loai_tru_test} không có cột file_id/start/end — chạy lại pho_chuan_bi.py")

    # ---- chia train / val / test mỗi giọng ----
    n_split = {}
    rng_val = random.Random(0)
    for ten in gain_db:
        cua = [r for r in kept if r["ten"] == ten]
        if not cua:
            continue
        # giọng còn ít clip (ASR mới chạy một phần): giữ >= 80 % cho train
        n_t, n_v = min(args.n_test, len(cua) // 10), min(args.n_val, len(cua) // 10)
        by_ep = defaultdict(list)
        for r in cua:
            by_ep[r["episode"]].append(r)
        if args.chon_val == "cuoi":
            # v1: các clip cuối mỗi tập, chia theo tỉ lệ số clip của tập
            sizes = {e: len(rs) for e, rs in by_ep.items()}
            at, av = allocate(n_t, sizes), allocate(n_v, sizes)
            for e, rs in by_ep.items():
                rs.sort(key=lambda r: r["start"])
                for i, r in enumerate(reversed(rs)):
                    r["split"] = "test" if i < at[e] else ("val" if i < at[e] + av[e] else "train")
        else:
            # rải đều các tập (mỗi vòng mỗi tập một mẫu), không lấy câu mở/kết chương trình vào val/test
            hang = [sorted((r for r in rs if not MO_KET.search(r["raw"].lower())), key=lambda r: r["id"])
                    for _, rs in sorted(by_ep.items())]
            for v in hang:
                rng_val.shuffle(v)
            chon = []
            while len(chon) < n_t + n_v and any(hang):
                for v in hang:
                    if v and len(chon) < n_t + n_v:
                        chon.append(v.pop())
            for r in cua:
                r["split"] = "train"
            for i, r in enumerate(chon):
                r["split"] = "test" if i < n_t else "val"
        n_split[ten] = (n_v, n_t)

    # ---- giới hạn giờ TRAIN mỗi giọng (val/test giữ nguyên để số đo so được giữa các lần dựng) ----
    train_theo = {ten: [r for r in kept if r["ten"] == ten and r["split"] == "train"] for ten in gain_db}
    gio_truoc = {t: sum(r["duration"] for r in rs) / 3600 for t, rs in train_theo.items()}
    if args.toi_da_gio > 0:
        rieng = {}
        for muc in filter(None, (m.strip() for m in args.toi_da_gio_giong.split(","))):
            ten, _, gio = muc.partition("=")
            if ten not in train_theo:
                sys.exit(f"[LỖI] --toi-da-gio-giong: không có giọng {ten}")
            rieng[ten] = float(gio)
        gioi_han(train_theo, args.toi_da_gio, rieng=rieng)

    # ---- ghi wav: đúng 22 050 Hz mono PCM 16-bit, nhân hệ số độ to của giọng ----
    wav_dir = out / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    (out / "filelists").mkdir(exist_ok=True)
    gain_file = wav_dir / "_gain.json"
    gain_cu = json.loads(gain_file.read_text(encoding="utf-8")) if gain_file.is_file() else {}
    t0 = time.time()
    n_written, n_clip_samples = 0, Counter()
    for r in kept:
        dst = wav_dir / r["rel"]
        if r["split"] == "du_gioi_han" or (dst.exists() and gain_cu.get(r["ten"]) == gain_db[r["ten"]]):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        x, _ = doc(r["src"])
        x = x * np.float32(10 ** (gain_db[r["ten"]] / 20))
        n_clip_samples[r["ten"]] += int((np.abs(x) > 1.0).sum())
        sf.write(dst, np.clip(x, -1.0, 1.0), args.sr, subtype="PCM_16")
        n_written += 1
    gain_file.write_text(json.dumps(gain_db, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"  wav: ghi mới {n_written}, {time.time() - t0:.0f}s")

    for split in ("train", "val", "test"):
        with (out / "filelists" / f"{split}.txt").open("w", encoding="utf-8", newline="\n") as fh:
            for r in sorted((r for r in kept if r["split"] == split), key=lambda r: r["id"]):
                fh.write(f"{args.wav_prefix}/{r['rel']}|{r['spk']}|{r['ipa']}\n")

    with (out / "metadata.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("id\tten\tspk\tepisode\tstart_s\tsplit\tduration_s\torig_sr\tn_syll\tsyll_per_s\tgain_db\tco_chu_so"
                 "\tsimilarity\tcer_2asr\ttext_raw\ttext_norm\tipa\n")
        for r in rows:
            c2 = "" if r["cer2"] is None else f"{r['cer2']:.4f}"
            fh.write(f"{r['id']}\t{r['ten']}\t{r['spk']}\t{r['episode']}\t{r['start']:.3f}\t{r['split']}\t"
                     f"{r['duration']:.3f}\t{r['orig_sr']}\t{r['n_syll']}\t{r['rate']:.2f}\t{gain_db.get(r['ten'], 0)}\t"
                     f"{int(r['co_so'])}\t{r['sim']:.3f}\t{c2}\t{r['raw']}\t{r['normalized']}\t{r['ipa']}\n")

    # ---- kiểm tra lại mọi wav sẽ dùng ----
    dung_r = [r for r in kept if r["split"] != "du_gioi_han"]
    bad_wav = []
    for r in dung_r:
        info = sf.info(wav_dir / r["rel"])
        if (info.samplerate, info.channels, info.subtype) != (args.sr, 1, "PCM_16"):
            bad_wav.append(r["id"])
    dung = {r["rel"] for r in dung_r}
    stale = sorted(p.relative_to(wav_dir).as_posix() for p in wav_dir.rglob("*.wav")
                   if p.relative_to(wav_dir).as_posix() not in dung)

    def gio(rs, split=None):
        return sum(r["duration"] for r in rs if split is None or r["split"] == split) / 3600

    bang = [f"{'giọng':13s} {'spk':>3s} {'clip':>5s} {'có ASR':>6s} {'giữ':>5s}  {'train':>5s} {'val':>4s} {'test':>4s} giờ"
            f"   gain dB  (LUFS p50 / đỉnh p99 trước, n mẫu)  loại"]
    for ten in gain_db:
        tat_ca = [r for r in rows if r["ten"] == ten]
        giu = [r for r in kept if r["ten"] == ten]
        loai = Counter(r["split"][5:] for r in tat_ca if r["split"].startswith("loai:"))
        med, p99, n = do_to[ten]
        bang.append(f"{ten:13s} {tat_ca[0]['spk']:3d} {len(tat_ca):5d} {sum(r['key'] in asr for r in tat_ca):6d}"
                    f" {len(giu):5d}  {gio(giu, 'train'):5.2f} {gio(giu, 'val'):4.2f} {gio(giu, 'test'):4.2f}"
                    f"     {gain_db[ten]:+6.2f}  ({med:6.1f} / {p99:5.1f}, {n})  {dict(loai.most_common())}")
    # bảng mô tả dữ liệu cho báo cáo: chỉ tính clip giữ lại
    thong_ke = [f"{'giọng':13s} {'tập':>4s} {'clip':>6s} {'giờ':>6s} {'giây/clip p50':>13s} {'p10–p90':>11s}"
                f" {'âm tiết/giây p50':>17s} {'p10–p90':>11s} {'giữ %':>6s}"]
    for ten in gain_db:
        giu = [r for r in kept if r["ten"] == ten]
        if not giu:
            continue
        d = np.array([r["duration"] for r in giu])
        v = np.array([r["rate"] for r in giu])
        thong_ke.append(f"{ten:13s} {len({r['episode'] for r in giu}):4d} {len(giu):6d} {gio(giu):6.2f} {np.median(d):13.2f}"
                        f" {np.percentile(d, 10):5.2f}–{np.percentile(d, 90):<5.2f} {np.median(v):17.2f}"
                        f" {np.percentile(v, 10):5.2f}–{np.percentile(v, 90):<5.2f}"
                        f" {len(giu) / sum(r['ten'] == ten for r in rows) * 100:6.1f}")
    # bảng giới hạn giờ train mỗi giọng
    can = [(f"giới hạn train mỗi giọng: {args.toi_da_gio:g} giờ" if args.toi_da_gio > 0 else "giới hạn train: TẮT")
           + (f" | riêng: {args.toi_da_gio_giong} (0 = không giới hạn)" if args.toi_da_gio_giong else ""),
           f"{'giọng':13s} {'train trước':>11s} {'train dùng':>10s} {'clip dư':>7s}  giờ"]
    for t, rs in train_theo.items():
        if rs:
            can.append(f"{t:13s} {gio_truoc[t]:11.2f} {gio(rs, 'train'):10.2f} {sum(r['split'] == 'du_gioi_han' for r in rs):7d}")
    # PhoAudiobook bước 5: giữ được bao nhiêu giờ ở mỗi ngưỡng CER giữa hai ASR (tính trên mẫu đã qua mọi bộ lọc khác,
    # trước giới hạn giờ train) — dùng để chọn --max-cer-2asr
    bang_2asr = []
    if args.van_ban == "v3":
        nen = [r for r in rows if r["cer2"] is not None
               and (not r["split"].startswith("loai:") or r["split"] == "loai:hai_asr_lech")]
        nguong = [0.0, 0.02, 0.05, 0.10, 0.20]
        bang_2asr = ["giờ giữ lại theo ngưỡng CER giữa Whisper-large-v3 và PhoWhisper-large (0 = khớp hoàn toàn như PhoAudiobook):",
                     f"{'giọng':13s} " + " ".join(f"{'≤' + format(t, 'g'):>7s}" for t in nguong) + f" {'tất cả':>7s}"]
        for ten in list(gain_db) + ["TỔNG"]:
            rs = nen if ten == "TỔNG" else [r for r in nen if r["ten"] == ten]
            bang_2asr.append(f"{ten:13s} " + " ".join(f"{sum(r['duration'] for r in rs if r['cer2'] <= t) / 3600:7.2f}"
                                                      for t in nguong) + f" {sum(r['duration'] for r in rs) / 3600:7.2f}")
    # mẫu giữ lại có từ nước ngoài (--max-tu-la > 0): bao nhiêu, từ nào — để báo cáo phần IPA lệch audio đã chấp nhận
    tu_la_giu = Counter()
    n_co_tu_la = 0
    for r in kept:
        w = tu_la(re.sub(r"[^\w\s]", " ", r["normalized"]))
        n_co_tu_la += bool(w)
        tu_la_giu.update(w)
    durs = np.array([r["duration"] for r in kept])
    rates = np.array([r["rate"] for r in kept])
    ipa_len = np.array([len(r["ipa"]) for r in kept])
    lines = [
        f"nguồn            : {processed} + {args.speakers} | ASR {args.asr} {dict(models)}",
        f"espeak-ng        : {vi_frontend.espeak_version()}",
        f"tổng clip        : {len(rows)} | giữ {len(kept)} = {gio(kept):.2f} giờ"
        f" | loại {len(rows) - len(kept)}: "
        f"{dict(Counter(r['split'][5:] for r in rows if r['split'].startswith('loai:')).most_common())}",
        f"train / val / test: {sum(r['split'] == 'train' for r in kept)} / {sum(r['split'] == 'val' for r in kept)}"
        f" / {sum(r['split'] == 'test' for r in kept)} clip"
        f" = {gio(kept, 'train'):.2f} / {gio(kept, 'val'):.2f} / {gio(kept, 'test'):.2f} giờ"
        f" | dư do giới hạn {sum(r['split'] == 'du_gioi_han' for r in kept)} clip",
        "",
        *bang,
        "",
        *can,
        "",
        "thống kê clip giữ lại (dùng cho bảng mô tả dữ liệu):",
        *thong_ke,
        "",
        f"độ dài (s)       : min {durs.min():.2f} | p50 {np.median(durs):.2f} | p99 {np.percentile(durs, 99):.2f}"
        f" | max {durs.max():.2f}",
        f"tốc độ (ât/s)    : p5 {np.percentile(rates, 5):.2f} | p50 {np.median(rates):.2f} | p95 {np.percentile(rates, 95):.2f}",
        f"độ dài IPA (ký tự): p50 {int(np.median(ipa_len))} | max {ipa_len.max()}",
        f"clip giữ có chữ số trong transcript (đã đọc thành chữ): {sum(r['co_so'] for r in kept)}",
        f"từ nước ngoài / viết tắt tối đa mỗi clip: {args.max_tu_la} | clip giữ có từ như vậy: {n_co_tu_la}"
        f" ({sum(tu_la_giu.values())} từ) | hay gặp: {', '.join(f'{w}×{n}' for w, n in tu_la_giu.most_common(15))}",
        f"dấu câu trong IPA train: {dict(Counter(ch for r in kept if r['split'] == 'train' for ch in r['ipa'] if ch in ',;:.!?'))}"
        " — chỉ có '.' thì demo/synth --text dùng --chi-dau-cham",
        f"mẫu bị chặn biên độ sau nhân hệ số: {dict(n_clip_samples) or 0}",
        f"val/test mỗi giọng: {n_split} | chọn val/test: {args.chon_val} | loại vì trùng câu test cố định: {n_trung_test} theo nội dung"
        f" + {n_trung_thoi_gian} theo thời gian trong file gốc",
        f"văn bản          : {args.van_ban}" + (f" | lọc hai ASR lệch: CER > {args.max_cer_2asr}" if args.max_cer_2asr is not None
                                                 else (" | hai ASR: chỉ đo, chưa lọc" if args.van_ban == "v3" else "")),
        *bang_2asr,
        "md5 filelist     : " + " | ".join(
            f"{s} {hashlib.md5((out / 'filelists' / f'{s}.txt').read_bytes()).hexdigest()}" for s in ("train", "val", "test")),
        f"wav ghi mới      : {n_written}",
        f"wav sai định dạng: {len(bad_wav)} {bad_wav[:5]}",
        f"wav thừa trong {wav_dir.name}/ (không nằm trong filelist, vô hại): {len(stale)} {stale[:5]}",
        "",
        "3 dòng train đầu:",
        *[f"  {line}" for line in (out / "filelists" / "train.txt").read_text(encoding="utf-8").splitlines()[:3]],
        "",
        "20 clip bị loại ngẫu nhiên (trừ chua_co_asr):",
        *[f"  {r['id']}  {r['split']}  {r['duration']:.2f}s  {r['rate']:.2f} ât/s  {r['raw']}"
          for r in random.Random(1).sample([r for r in rows if r["split"].startswith("loai:")
                                            and r["split"] != "loai:chua_co_asr"],
                                           min(20, sum(r["split"].startswith("loai:") and r["split"] != "loai:chua_co_asr"
                                                       for r in rows)))],
    ]
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[: 6 + len(bang) + len(can) + 1]))   # tới hết bảng cân bằng; còn lại xem report.txt
    if bad_wav:
        sys.exit(1)


if __name__ == "__main__":
    main()
