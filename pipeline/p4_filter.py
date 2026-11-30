#!/usr/bin/env python3
"""
B4 — Lọc chất lượng nhiều tầng.

Tầng lọc (rẻ -> đắt, để loại sớm cho nhanh):
  1. Độ dài đoạn, số từ, tốc độ đọc (từ/giây), vòng lặp từ (dấu hiệu Whisper ảo giác)
  2. Ký tự lạ / tỉ lệ chữ Latin không dấu bất thường (dấu hiệu ngoại ngữ)
  3. Điểm cắt cứng giữa vùng nói liền (p2 ghi cat_cung_db), SNR ước lượng
  4. ASR lần hai bằng mô hình khác họ, so với transcript B3            [--cer]
     ghi cả CER (theo ký tự) và SER (theo âm tiết). Tiếng Việt sai một dấu thanh là sai cả
     âm tiết nhưng chỉ sai 1/100 ký tự, nên SER nhạy hơn CER khoảng 4 lần.
  5. UTMOS: điểm chất lượng cảm nhận                                    [--utmos]

Tầng 4 và 5 mặc định TẮT vì tốn thời gian. Bật khi chạy bản cuối.

Kết quả:
  meta/p4_filtered.jsonl   các đoạn giữ lại (đầu vào p5)
  meta/p4_all.jsonl        MỌI đoạn kèm số đo và `ly_do_loai` ("" = giữ) — để hiệu chỉnh ngưỡng sau khi nghe
  meta/p4_kiem_tra.jsonl   transcript của ASR lần hai, ghi dần từng lô. Chạy lại p4 (đổi ngưỡng, hoặc sau khi
                           Colab ngắt) sẽ dùng lại, chỉ chạy mô hình cho đoạn chưa có.
"""
import argparse
import sys
import json
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _asr import LoThichNghi, doc_16k, giai_phong_vram, pth, tao_asr  # noqa: E402

# Console Windows mac dinh cp1252, khong in duoc tieng Viet
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")


VI_CHARS = set(
    "aàáảãạăằắẳẵặâầấẩẫậbcdđeèéẻẽẹêềếểễệghiìíỉĩịklmnoòóỏõọôồốổỗộơờớởỡợ"
    "pqrstuùúủũụưừứửữựvxyỳýỷỹỵ"
)
ALLOWED_EXTRA = set("fjwz")  # xuất hiện trong từ mượn, chấp nhận được
PUNCT = set(" .,!?;:'-\"()")

# Mặc định khi config chưa khai báo. Đo trên dan-huong-04: 2,6–5,0 từ/giây (kể cả 100 ms đệm hai đầu).
MAC_DINH = {"min_wps": 1.5, "max_wps": 8.0, "max_ser": None, "max_cat_cung_db": None}


def estimate_snr(wav_path: str) -> float:
    """SNR thô: tỉ lệ năng lượng percentile cao / percentile thấp."""
    try:
        x, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    except Exception:
        return 0.0
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.size < sr // 2:
        return 0.0

    frame = max(1, int(0.02 * sr))
    n = x.size // frame
    if n < 5:
        return 0.0
    energies = (x[: n * frame].reshape(n, frame) ** 2).mean(axis=1) + 1e-12
    sig = np.percentile(energies, 90)
    noise = np.percentile(energies, 10)
    return float(10.0 * np.log10(sig / max(noise, 1e-12)))


def norm_for_cer(s: str) -> str:
    s = unicodedata.normalize("NFC", s.lower())
    s = re.sub(r"[^\w\sàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]",
               " ", s)
    return re.sub(r"\s+", " ", s).strip()


def edit_distance(ref, hyp) -> int:
    """Levenshtein hai hàng, dùng chung cho chuỗi ký tự và danh sách âm tiết."""
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i]
        for j, hc in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    ref, hyp = norm_for_cer(ref), norm_for_cer(hyp)
    return edit_distance(ref, hyp) / len(ref) if ref else 1.0


def ser(ref: str, hyp: str) -> float:
    """Tỉ lệ lỗi theo âm tiết (tiếng Việt: mỗi từ cách nhau dấu cách là một âm tiết)."""
    ref, hyp = norm_for_cer(ref).split(), norm_for_cer(hyp).split()
    return edit_distance(ref, hyp) / len(ref) if ref else 1.0


def char_ok(text: str) -> tuple[bool, str]:
    t = unicodedata.normalize("NFC", text.lower())
    if not t.strip():
        return False, "text_rong"
    bad = [c for c in t if c not in VI_CHARS and c not in ALLOWED_EXTRA
           and c not in PUNCT and not c.isdigit()]
    if bad:
        return False, f"ky_tu_la:{''.join(sorted(set(bad))[:6])}"
    # chuỗi dài toàn chữ không dấu -> nghi ngờ tiếng Anh
    if re.search(r"\b[a-z]{9,}\b", t):
        return False, "nghi_ngoai_ngu"
    return True, ""


def lap_vong(text: str, n: int = 4, toi_da: int = 3) -> bool:
    """Cụm n âm tiết lặp từ `toi_da` lần trở lên trong một đoạn <= 11 s: Whisper đang lặp vòng."""
    w = norm_for_cer(text).split()
    dem = Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    return bool(dem) and max(dem.values()) >= toi_da


def doc_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def khoa(r: dict) -> tuple:
    """Định danh một đoạn audio cụ thể: id bị dùng lại khi p2 cắt lại, nên kèm cả wav/độ dài/mốc."""
    return (r["id"], pth(r["wav"]), round(r["duration"], 3), r.get("start_s"))


def chay_kiem_tra(stage1: list[dict], model: str, la_whisper: bool, batch_size: int,
                  cache_path: Path) -> dict:
    """Transcript của mô hình kiểm tra cho từng đoạn, dùng lại kết quả đã lưu trong cache_path."""
    cache = {}
    for c in doc_jsonl(cache_path):
        if c.get("model") == model:
            cache[(c["id"], pth(c["wav"]), round(c["duration"], 3), c.get("start_s"))] = c["hyp"]
    todo = [r for r in stage1 if khoa(r) not in cache]
    print(f"[LỌC] ASR kiểm tra {model}: đã có {len(stage1) - len(todo)}, cần chạy {len(todo)}")
    if not todo:
        return cache

    asr = tao_asr(model)
    # generate_kwargs chỉ dành cho mô hình sinh (Whisper); mô hình CTC sẽ báo lỗi.
    # Mô hình CTC chạy từng đoạn: wav2vec2-base không dùng attention mask, đệm 0 khi gộp lô làm lệch kết quả.
    kw = {"generate_kwargs": {"language": "vi", "task": "transcribe"}} if la_whisper else {}
    B = batch_size if la_whisper else 1
    lo = LoThichNghi(asr, B, **kw)
    n_ok = n_loi = 0
    t0 = t_in = time.time()
    with cache_path.open("a", encoding="utf-8") as fh:
        for i in range(0, len(todo), B):
            batch = todo[i:i + B]
            hyps, loi_lo = {}, False
            try:
                hyps = dict(enumerate(lo([doc_16k(r["wav"]) for r in batch])))
            except Exception:
                loi_lo = True
            if loi_lo:
                # thử lại từng đoạn NGOÀI khối except (để VRAM của lô hỏng được trả lại), chỉ mất đúng đoạn hỏng
                giai_phong_vram()
                for k, r in enumerate(batch):
                    try:
                        hyps[k] = lo([doc_16k(r["wav"])])[0]
                    except Exception as e:
                        n_loi += 1
                        if n_loi <= 5:
                            print(f"    [LỖI] {r['wav']}: {type(e).__name__}: {str(e)[:200]}")
            for k, r in enumerate(batch):
                if k not in hyps:
                    continue
                hyp = (hyps[k] or "").strip()
                cache[khoa(r)] = hyp
                fh.write(json.dumps({"id": r["id"], "wav": pth(r["wav"]), "duration": r["duration"],
                                     "start_s": r.get("start_s"), "model": model, "hyp": hyp},
                                    ensure_ascii=False) + "\n")
                n_ok += 1
            fh.flush()
            if n_ok == 0 and n_loi >= min(10, len(todo)):
                sys.exit("[LỖI] ASR kiểm tra lỗi liên tiếp ngay từ đầu — nhiều khả năng do môi trường. "
                         "Xem lỗi phía trên.")
            xong = min(i + B, len(todo))
            if time.time() - t_in >= 30 or xong == len(todo):
                t_in = time.time()
                toc_do = xong / max(t_in - t0, 1e-6)
                print(f"  {xong}/{len(todo)}  {toc_do:.1f} đoạn/s  "
                      f"còn ~{(len(todo) - xong) / max(toc_do, 1e-6) / 60:.0f} phút", flush=True)
    if n_loi:
        print(f"[CHÚ Ý] {n_loi} đoạn lỗi ở ASR kiểm tra (bị loại với lý do loi_kiem_tra). "
              f"Chạy lại p4 để thử lại riêng các đoạn đó.")
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/voices.yaml")
    ap.add_argument("--cer", action="store_true", help="Bật ASR lần hai + CER/SER (chậm)")
    ap.add_argument("--utmos", action="store_true", help="Bật lọc UTMOS (chậm)")
    ap.add_argument("--p3-model", default=None,
                    help="Mô hình đã dùng ở bước p3, chỉ để cảnh báo khi đối chiếu cùng họ")
    # Mặc định là mô hình CTC KHÁC HỌ với PhoWhisper: hai mô hình cùng họ sai giống nhau
    # nên CER không phát hiện được (đo trên dan-huong-04: CER trung vị 0,036 mà nghe vẫn sai tên riêng).
    ap.add_argument("--asr-model", default="nguyenvulebinh/wav2vec2-base-vietnamese-250h",
                    help="Model nhẹ hơn cho vòng ASR kiểm tra")
    ap.add_argument("--batch-size", type=int, default=16, help="Chỉ dùng khi mô hình kiểm tra là Whisper")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    filt = {**MAC_DINH, **cfg["filtering"]}
    seg = cfg["segmentation"]
    meta_root = Path(cfg["paths"]["meta"])

    rows = doc_jsonl(meta_root / "p3_asr.jsonl")
    if not rows:
        sys.exit(f"[LỖI] {meta_root / 'p3_asr.jsonl'} chưa có hoặc trống — chưa nguồn nào chạy xong p3")
    print(f"[LỌC] đầu vào {len(rows)} đoạn")
    # File thiếu sẽ bị đo SNR = 0 và loại hết với lý do "snr_thap" — trông như dữ liệu xấu chứ không như lỗi.
    thieu = [r for r in rows if not Path(pth(r["wav"])).is_file()]
    if thieu:
        sys.exit(f"[LỖI] {len(thieu)}/{len(rows)} đoạn trong p3_asr.jsonl không có file wav, ví dụ {thieu[0]['wav']}\n"
                 f"      Phiên Colab mới? Chạy lại chay_audiobook.py --buoc cut,p2,p3 để dựng lại đoạn "
                 f"(transcript đã có được dùng lại), rồi mới chạy p4.")
    models = Counter(r.get("asr_model", "<không ghi>") for r in rows)
    print(f"[LỌC] transcript từ: {dict(models)}")

    reasons = Counter()
    all_rows = []      # mọi đoạn, kèm ly_do_loai
    stage1 = []

    def loai(r, why):
        r["ly_do_loai"] = why
        reasons[why.split(":")[0]] += 1

    for r in rows:
        r = dict(r)
        all_rows.append(r)
        r["ly_do_loai"] = ""
        d = r.get("duration", 0)
        if not (seg["min_duration"] <= d <= seg["max_duration"] + 0.5):
            loai(r, "do_dai")
            continue

        text = (r.get("text_raw") or "").strip()
        nw = len(text.split())
        r["wps"] = round(nw / d, 2) if d else 0.0
        if not (filt["min_words"] <= nw <= filt["max_words"]):
            loai(r, "so_tu")
            continue
        # Số từ tuyệt đối không bắt được ảo giác ở đoạn ngắn: 2 s mà 40 từ vẫn lọt qua max_words.
        if not (filt["min_wps"] <= r["wps"] <= filt["max_wps"]):
            loai(r, "toc_do_doc")
            continue
        if lap_vong(text):
            loai(r, "lap_vong")
            continue

        ok, why = char_ok(text)
        if not ok:
            loai(r, why)
            continue

        cc = r.get("cat_cung_db")
        if cc is not None and filt["max_cat_cung_db"] is not None and cc > filt["max_cat_cung_db"]:
            loai(r, "cat_giua_tieng")
            continue

        snr = estimate_snr(pth(r["wav"]))
        r["snr_db"] = round(snr, 2)
        if snr < filt["min_snr_db"]:
            loai(r, "snr_thap")
            continue
        stage1.append(r)

    print(f"[LỌC] sau tầng 1-3: {len(stage1)}")

    # ---- Tầng 4: ASR lần hai, CER + SER ----
    if args.cer and stage1:
        la_whisper = "whisper" in args.asr_model.lower()
        if la_whisper and "whisper" in (args.p3_model or "whisper").lower():
            print("[CHÚ Ý] mô hình đối chiếu cùng họ Whisper với bước p3 — hai mô hình cùng họ "
                  "sai giống nhau, nên CER sẽ bỏ lọt lỗi tên riêng và từ Hán Việt")
        cache = chay_kiem_tra(stage1, args.asr_model, la_whisper, args.batch_size,
                              meta_root / "p4_kiem_tra.jsonl")
        kept = []
        for r in stage1:
            hyp = cache.get(khoa(r))
            if hyp is None:
                loai(r, "loi_kiem_tra")
                continue
            r["text_kiem_tra"] = hyp
            r["cer"] = round(cer(r["text_raw"], hyp), 4)
            r["ser"] = round(ser(r["text_raw"], hyp), 4)
            if r["cer"] > filt["max_cer"]:
                loai(r, "cer_cao")
            elif filt["max_ser"] is not None and r["ser"] > filt["max_ser"]:
                loai(r, "ser_cao")
            else:
                kept.append(r)
        da_do = [r for r in stage1 if "ser" in r]
        if da_do:
            q = [0.1, 0.25, 0.5, 0.75, 0.9]
            print("[LỌC] phân bố trên các đoạn qua tầng 1-3 (để chọn ngưỡng sau khi nghe):")
            print("       phân vị      " + "  ".join(f"{int(p * 100):>5d}%" for p in q))
            for k in ("cer", "ser"):
                v = np.quantile([r[k] for r in da_do], q)
                print(f"       {k.upper():<12} " + "  ".join(f"{x:6.3f}" for x in v))
        stage1 = kept
        print(f"[LỌC] sau CER/SER: {len(stage1)}")

    # ---- Tầng 5: UTMOS ----
    min_utmos = filt.get("min_utmos")
    if args.utmos and min_utmos and stage1:
        try:
            import torch
            print("[LỌC] UTMOS ...")
            predictor = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong",
                                       trust_repo=True)
            kept = []
            for i, r in enumerate(stage1):
                try:
                    x, sr = sf.read(pth(r["wav"]), dtype="float32", always_2d=False)
                    if x.ndim > 1:
                        x = x.mean(axis=1)
                    score = float(predictor(torch.from_numpy(x).unsqueeze(0), sr).item())
                except Exception:
                    score = 0.0
                r["utmos"] = round(score, 3)
                if score >= min_utmos:
                    kept.append(r)
                else:
                    loai(r, "utmos_thap")
                if (i + 1) % 200 == 0:
                    print(f"  {i + 1}/{len(stage1)}")
            stage1 = kept
            print(f"[LỌC] sau UTMOS: {len(stage1)}")
        except Exception as e:
            print(f"[CẢNH BÁO] Không chạy được UTMOS ({e}), bỏ qua tầng này")

    out = meta_root / "p4_filtered.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for r in stage1:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (meta_root / "p4_all.jsonl").open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n=== LÝ DO LOẠI BỎ ===")
    for k, v in reasons.most_common():
        print(f"  {k:20s} {v}")

    by_spk = Counter(r["speaker_id"] for r in stage1)
    hours = {}
    for r in stage1:
        hours[r["speaker_id"]] = hours.get(r["speaker_id"], 0) + r["duration"]

    print("\n=== CÒN LẠI THEO GIỌNG ===")
    for spk, n in by_spk.most_common():
        h = hours[spk] / 3600
        flag = "" if h >= 1.5 else "   <-- THIẾU, cần thu thêm"
        print(f"  {spk:22s} {n:6d} đoạn  {h:5.2f} giờ{flag}")

    print(f"\n[XONG] {len(stage1)} đoạn -> {out}")
    print(f"       mọi đoạn kèm lý do loại -> {meta_root / 'p4_all.jsonl'}")


if __name__ == "__main__":
    main()
