#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Nhận dạng lời nói (ASR) cho bộ clip đã cắt sẵn trong data/Processed — cần GPU, chạy trên máy thuê hoặc Colab.

  python3 matcha_prep/asr_processed.py --processed data/Processed
  python3 matcha_prep/asr_processed.py --processed data/Processed --only news_02 thuyminh     # một vài thư mục giọng

Đầu vào: <processed>/<Phong cách>/<giọng>/clips.csv (cột file, status, duration, ...) + wavs/<file>.
  clips.csv không có văn bản, nên đây là bước bắt buộc trước build_da_giong.py.

Kết quả: <processed>/_asr/<tên mô hình>.jsonl, mỗi dòng
  {"key": "News/news_01/news_01_000001.wav", "duration": 3.663, "text_raw": "...", "asr_model": "vinai/PhoWhisper-large"}
  Tên file theo mô hình, nên kết quả của hai mô hình không bao giờ lẫn vào nhau.

Chạy lại được: clip đã có kết quả thì bỏ qua. Kết quả chỉ tính là "đã có" khi độ dài clip vẫn khớp clips.csv —
cắt lại clip cùng tên thì transcript cũ bị bỏ. Clip lỗi KHÔNG ghi vào file, lần sau tự thử lại.
Phần đọc audio, nạp mô hình và tự giảm cỡ lô khi hết VRAM dùng chung với pipeline/p3_transcribe.py (pipeline/_asr.py).
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline"))
from _asr import LoThichNghi, doc_16k, giai_phong_vram, tao_asr  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")


def doc_clips(processed: Path, only: list[str] | None) -> list[dict]:
    """Mọi clip status=active trong <processed>/*/*/clips.csv, sắp theo độ dài để lô giải mã ít phải đệm."""
    rows = []
    for csv_path in sorted(processed.glob("*/*/clips.csv")):
        giong = csv_path.parent
        if only and giong.name not in only:
            continue
        with csv_path.open(encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("status", "active") != "active":
                    continue
                rows.append({"key": f"{giong.parent.name}/{giong.name}/{r['file']}",
                             "wav": str(giong / "wavs" / r["file"]),
                             "duration": round(float(r["duration"]), 3)})
    rows.sort(key=lambda r: r["duration"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/Processed")
    ap.add_argument("--model", default="vinai/PhoWhisper-large")
    ap.add_argument("--out", default=None, help="Mặc định <processed>/_asr/<tên mô hình>.jsonl")
    ap.add_argument("--only", nargs="+", default=None, help="Tên thư mục giọng, ví dụ news_01 thuyminh")
    ap.add_argument("--batch-size", type=int, default=16,
                    help="Số clip chạy cùng lúc trên GPU. Hết VRAM thì tự chia đôi và giữ cỡ nhỏ hơn")
    ap.add_argument("--num-beams", type=int, default=1, help="1 = greedy (nhanh); 5 = beam search, chậm 2-3 lần")
    ap.add_argument("--max-new-tokens", type=int, default=160,
                    help="Clip <= 12 s chỉ cần ~120; trần thấp chặn vòng lặp ảo giác chạy tới 448 token")
    args = ap.parse_args()

    processed = Path(args.processed)
    rows = doc_clips(processed, args.only)
    if not rows:
        sys.exit(f"[LỖI] không thấy clip nào trong {processed}/*/*/clips.csv"
                 + (f" thuộc {args.only}" if args.only else ""))
    out_path = Path(args.out) if args.out else processed / "_asr" / f"{args.model.split('/')[-1]}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Kết quả cũ: giữ dòng còn khớp độ dài clip hiện tại, bỏ dòng trùng / lệch / của mô hình khác
    tat_ca = {r["key"]: r for r in doc_clips(processed, None)}
    cu = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()] \
        if out_path.is_file() else []
    giu = {}
    for r in cu:
        hien_tai = tat_ca.get(r.get("key"))
        if (r.get("asr_model") == args.model and hien_tai is not None
                and abs(r.get("duration", -1.0) - hien_tai["duration"]) < 1e-3):
            giu[r["key"]] = r
    if len(giu) != len(cu):
        tmp = out_path.with_name(out_path.name + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            for r in giu.values():
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, out_path)
        print(f"[ASR] bỏ {len(cu) - len(giu)} dòng cũ (trùng, clip đã bị cắt lại, hoặc khác mô hình)")

    todo = [r for r in rows if r["key"] not in giu]
    gio = sum(r["duration"] for r in todo) / 3600
    print(f"[ASR] {len(rows)} clip, đã có {len(rows) - len(todo)}, cần xử lý {len(todo)} ({gio:.2f} giờ) -> {out_path}")
    if not todo:
        return

    asr = tao_asr(args.model)
    # Pipeline giữ bản sao generation_config riêng -> sửa cả hai (xem p3_transcribe.py)
    for gc_ in (getattr(asr, "generation_config", None), asr.model.generation_config):
        if gc_ is not None:
            gc_.max_length = args.max_new_tokens + 4
    gen = {"language": "vi", "task": "transcribe"}
    if args.num_beams > 1:
        gen["num_beams"] = args.num_beams

    B = args.batch_size
    lo = LoThichNghi(asr, B, generate_kwargs=gen)
    n_ok = n_loi = 0
    t0 = t_in = time.time()
    with out_path.open("a", encoding="utf-8", newline="\n") as fh:
        for i in range(0, len(todo), B):
            batch = todo[i:i + B]
            audio = []
            for r in batch:
                try:
                    audio.append(doc_16k(r["wav"]))
                except Exception as e:
                    print(f"    [LỖI] đọc {r['wav']}: {e}")
                    audio.append(None)
            idx = [k for k, a in enumerate(audio) if a is not None and a.size]

            texts, loi_lo = {}, None
            try:
                texts = dict(zip(idx, lo([audio[k] for k in idx]))) if idx else {}
            except Exception as e:      # hết VRAM đã được LoThichNghi xử lý; tới đây là lỗi khác
                loi_lo = f"{type(e).__name__}: {str(e)[:200]}"
            if loi_lo:
                giai_phong_vram()       # chạy lại từng clip NGOÀI khối except để bộ nhớ lô hỏng được trả lại
                print(f"  [CẢNH BÁO] lô {i // B} lỗi ({loi_lo}), chạy lại từng clip")
                for k in idx:
                    try:
                        texts[k] = lo([audio[k]])[0]
                    except Exception as e2:
                        print(f"    [LỖI] {batch[k]['wav']}: {type(e2).__name__}: {str(e2)[:200]}")

            for k, r in enumerate(batch):
                if k not in texts:
                    n_loi += 1
                    continue
                fh.write(json.dumps({"key": r["key"], "duration": r["duration"],
                                     "text_raw": (texts[k] or "").strip(), "asr_model": args.model},
                                    ensure_ascii=False) + "\n")
                n_ok += 1
            fh.flush()

            if n_ok == 0 and n_loi >= len(batch):
                sys.exit("[LỖI] cả lô đầu tiên đều lỗi — nhiều khả năng do môi trường "
                         "(thiếu thư viện, hết VRAM, sai đường dẫn). Xem lỗi phía trên.")

            xong = min(i + B, len(todo))
            if time.time() - t_in >= 30 or xong == len(todo):
                t_in = time.time()
                toc_do = xong / max(t_in - t0, 1e-6)
                print(f"  {xong}/{len(todo)}  {toc_do:.1f} clip/s  còn ~{(len(todo) - xong) / max(toc_do, 1e-6) / 60:.0f} phút",
                      flush=True)

    print(f"\n[XONG] ghi {n_ok} kết quả -> {out_path}  ({(time.time() - t0) / 60:.1f} phút)")
    if n_loi:
        print(f"[CHÚ Ý] {n_loi} clip lỗi, chưa ghi. Chạy lại đúng lệnh này để thử lại riêng các clip đó.")
        sys.exit(1)


if __name__ == "__main__":
    main()
