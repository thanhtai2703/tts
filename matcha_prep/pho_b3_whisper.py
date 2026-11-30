#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PhoAudiobook bước 3: transcript + dấu thời gian bằng Whisper-large-v3 trên file dài. Cần GPU (máy thuê, môi trường ~/asr).

  python3 matcha_prep/pho_b3_whisper.py --raw ~/Raw --pho ~/pho
  python3 matcha_prep/pho_b3_whisper.py --raw ~/Raw --pho ~/pho --chi news/-aSmEMu92Rc     # thử 1 file
  python3 matcha_prep/pho_b3_whisper.py --raw ~/Raw --pho ~/pho --phan 0/3    # 3 tiến trình song song: 0/3, 1/3, 2/3

Mỗi file trong pho/manifest.tsv (pho_chuan_bi.py) -> pho/asr_v3/<file_id>.jsonl, mỗi dòng một đoạn Whisper:
  {"file_id", "i", "start", "end", "text"}     giây tính từ đầu file gốc; text giữ nguyên dấu câu Whisper ghi.
Giải mã audio dài theo thuật toán gốc của Whisper (cửa sổ 30 s nối tiếp, dịch theo mốc thời gian dự đoán): đoạn thường dài
vài giây và kết thúc ở chỗ ngừng tự nhiên, đúng như PhoAudiobook mô tả. File dài được chia thành khối ~20 phút, cắt ở chỗ
lặng nhất quanh mỗi mốc 20 phút để không cắt giữa từ.
Chống bịa chữ trên đoạn lặng: không dựa vào câu trước (condition_on_prev_tokens=False), lùi nhiệt độ khi nén quá mức hoặc
xác suất thấp, bỏ cửa sổ không có tiếng nói — các ngưỡng mặc định của OpenAI Whisper. Đoạn bịa còn sót bị loại ở bước 5
(so với PhoWhisper-large).
Chạy lại được: file đã có .jsonl thì bỏ qua (ghi file tạm rồi mới đổi tên, không để lại file dở).
Chạy song song: giải mã từng khối một (batch 1) chỉ dùng một phần nhỏ GPU, nên N tiến trình --phan I/N (mỗi tiến trình
một bản mô hình, ~4 GB VRAM) cho tổng tốc độ gần gấp N. Phần I = các file thứ I, I+N, I+2N... theo thứ tự manifest: cố
định, không trùng nhau. Trước mỗi file kiểm tra lại .jsonl, nên file đã xong ở tiến trình khác được bỏ qua.
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline"))
from _asr import doc_16k  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

SR = 16000
TOKEN_DAC_BIET = re.compile(r"<\|[^|]*\|>")


def chia_khoi(x: np.ndarray, khoi_s: float, tim_s: float = 15.0) -> list[tuple[int, int]]:
    """Ranh giới khối ~khoi_s giây, đặt ở cửa sổ 0,3 s lặng nhất trong ±tim_s quanh mỗi mốc. Đuôi < 60 s nhập khối cuối."""
    n, win, hop = len(x), int(0.3 * SR), int(0.01 * SR)
    bien = [0]
    while n - bien[-1] > (khoi_s + 60) * SR:
        moc = bien[-1] + int(khoi_s * SR)
        a, b = moc - int(tim_s * SR), moc + int(tim_s * SR)
        c = np.concatenate([[0.0], np.cumsum(x[a:b].astype(np.float64) ** 2)])
        e = (c[win:] - c[:-win])[::hop]
        bien.append(a + int(np.argmin(e)) * hop + win // 2)
    bien.append(n)
    return list(zip(bien[:-1], bien[1:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/Raw")
    ap.add_argument("--pho", default="data/pho", help="Thư mục của pho_chuan_bi.py (manifest.tsv)")
    ap.add_argument("--model", default="openai/whisper-large-v3")
    ap.add_argument("--chi", nargs="+", default=None, help="Chỉ chạy các file_id này (thử)")
    ap.add_argument("--khoi-phut", type=float, default=20.0, help="Độ dài khối giải mã (phút)")
    ap.add_argument("--phan", default=None, metavar="I/N",
                    help="Chạy song song N tiến trình; tiến trình này lấy phần I (0..N-1) của danh sách file")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    raw, pho = Path(args.raw), Path(args.pho)
    with (pho / "manifest.tsv").open(encoding="utf-8", newline="") as fh:
        files = [r for r in csv.DictReader(fh, delimiter="\t")]
    if args.chi:
        files = [r for r in files if r["file_id"] in args.chi]
    ten_phan = ""
    if args.phan:
        i, n = (int(x) for x in args.phan.split("/"))
        if not 0 <= i < n:
            sys.exit(f"[LỖI] --phan {args.phan}: cần 0 <= I < N")
        files = [r for k, r in enumerate(files) if k % n == i]
        ten_phan = f" | phần {i}/{n}"
    out_dir = pho / "asr_v3"
    todo = [r for r in files if not (out_dir / f"{r['file_id']}.jsonl").exists()]
    gio = sum(float(r["giay"]) for r in todo) / 3600
    print(f"[V3] {len(files)} file{ten_phan}, đã có {len(files) - len(todo)}, cần chạy {len(todo)} ({gio:.1f} giờ audio)")
    if not todo:
        return

    import torch
    from transformers import AutoProcessor, WhisperForConditionalGeneration

    dev = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, torch_dtype=dtype).to(dev).eval()
    print(f"[V3] {args.model} trên {dev} ({dtype})")
    gen = dict(language="vi", task="transcribe", return_timestamps=True, return_segments=True,
               condition_on_prev_tokens=False, temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
               compression_ratio_threshold=1.35, logprob_threshold=-1.0, no_speech_threshold=0.6)

    t_tong, s_tong = time.time(), 0.0
    for k, r in enumerate(todo, 1):
        fid = r["file_id"]
        if (out_dir / f"{fid}.jsonl").exists():          # xong ở tiến trình khác trong lúc chờ
            print(f"  [{k}/{len(todo)}] {fid}: đã có, bỏ qua", flush=True)
            continue
        path = next(raw.glob(f"{fid}.*"), None)
        if path is None:
            sys.exit(f"[LỖI] không thấy file gốc {raw}/{fid}.*")
        t0 = time.time()
        x = doc_16k(str(path))
        if len(x) < 60 * SR:
            print(f"  [BỎ QUA] {fid}: ngắn hơn 60 s")
            continue
        doan = []
        khoi = chia_khoi(x, args.khoi_phut * 60)
        for j, (a, b) in enumerate(khoi, 1):
            feats = processor(x[a:b], sampling_rate=SR, return_tensors="pt", truncation=False, padding="longest",
                              return_attention_mask=True)
            with torch.inference_mode():
                out = model.generate(input_features=feats.input_features.to(dev, dtype),
                                     attention_mask=feats.attention_mask.to(dev), **gen)
            for seg in out["segments"][0]:
                text = TOKEN_DAC_BIET.sub("", processor.tokenizer.decode(seg["tokens"], skip_special_tokens=True)).strip()
                start = a / SR + float(seg["start"])
                end = min(a / SR + float(seg["end"]), b / SR)
                if text and end > start:
                    doan.append((start, end, text))
            print(f"    {fid}: khối {j}/{len(khoi)} xong, {len(doan)} đoạn ({time.time() - t0:.0f}s)", flush=True)
        doan.sort()
        out_dir.joinpath(fid).parent.mkdir(parents=True, exist_ok=True)
        dst = out_dir / f"{fid}.jsonl"
        tmp = dst.with_name(dst.name + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            for i, (start, end, text) in enumerate(doan):
                fh.write(json.dumps({"file_id": fid, "i": i, "start": round(start, 3), "end": round(end, 3),
                                     "text": text}, ensure_ascii=False) + "\n")
        tmp.replace(dst)
        s_tong += len(x) / SR
        dt = time.time() - t_tong
        con = sum(float(q["giay"]) for q in todo[k:]) / max(s_tong / dt, 1e-6)
        print(f"  [{k}/{len(todo)}] {fid}: {len(x) / SR / 60:.1f} phút, {len(doan)} đoạn, "
              f"{len(x) / SR / (time.time() - t0):.0f}x thời gian thực | còn ~{con / 60:.0f} phút", flush=True)
    print(f"\n[XONG] {out_dir} ({(time.time() - t_tong) / 60:.1f} phút)")


if __name__ == "__main__":
    main()
