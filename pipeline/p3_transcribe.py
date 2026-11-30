#!/usr/bin/env python3
"""
B3 — Nhận dạng lời nói (ASR) bằng PhoWhisper.

Mặc định: vinai/PhoWhisper-large.
  --model vinai/PhoWhisper-medium  -> nhanh hơn, kém chính xác hơn
  --model openai/whisper-large-v3  -> dự phòng

Kết quả: meta/p3_asr.jsonl  (thêm field "text_raw", "asr_model")

Chạy lại được: đoạn đã có kết quả thì bỏ qua. Một kết quả chỉ tính là "đã có" khi
  - cùng mô hình: file đang chứa kết quả của mô hình khác thì dừng và yêu cầu đổi tên file cũ;
  - đoạn đó vẫn y như trong p2_segments.jsonl hiện tại (cùng file wav, độ dài, mốc thời gian).
    p2 chạy lại với --xoa-doan-cu sẽ đánh số lại từ seg_000001, nên nếu chỉ so id thì
    đoạn mới sẽ nhận nhầm transcript của đoạn cũ.
Đoạn bị lỗi khi chạy thì KHÔNG ghi vào file, để lần sau tự thử lại.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _asr import LoThichNghi, doc_16k, giai_phong_vram, pth, tao_asr  # noqa: E402

# Console Windows mac dinh cp1252, khong in duoc tieng Viet
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")


def doc_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def khop(r3: dict, r2: dict | None) -> bool:
    """Kết quả ASR cũ có còn ứng với đúng đoạn audio hiện tại trong p2 không."""
    return (r2 is not None
            and pth(r3.get("wav", "")) == pth(r2["wav"])
            and abs(r3.get("duration", -1.0) - r2["duration"]) < 1e-3
            and r3.get("start_s") == r2.get("start_s"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/voices.yaml")
    ap.add_argument("--model", default="vinai/PhoWhisper-large")
    ap.add_argument("--batch-size", type=int, default=16,
                    help="Số đoạn chạy cùng lúc trên GPU. Hết VRAM thì tự chia đôi và giữ cỡ nhỏ hơn cho phần còn lại")
    ap.add_argument("--num-beams", type=int, default=1,
                    help="1 = greedy (nhanh). 5 = beam search, chính xác hơn một chút, chậm 2-3 lần")
    ap.add_argument("--max-new-tokens", type=int, default=160,
                    help="Trần số token mỗi đoạn. Đoạn <= 11 s chỉ cần ~120; trần thấp chặn vòng lặp ảo giác "
                         "chạy tới 448 token (p4 sẽ loại các đoạn đó nhờ tốc độ đọc bất thường)")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    meta_root = Path(cfg["paths"]["meta"])

    rows_p2 = doc_jsonl(meta_root / "p2_segments.jsonl")
    p2_by_id = {r["id"]: r for r in rows_p2}
    rows = [r for r in rows_p2 if not args.only or r["speaker_id"] == args.only]
    if not rows:
        sys.exit(f"[LỖI] p2_segments.jsonl không có đoạn nào"
                 + (f" của {args.only}" if args.only else "") + " — chạy p2_segment.py trước")

    out_path = meta_root / "p3_asr.jsonl"
    cu = doc_jsonl(out_path)

    khac = Counter(r.get("asr_model", "<không ghi tên mô hình>") for r in cu
                   if r.get("asr_model") != args.model)
    if khac:
        sys.exit(f"[LỖI] {out_path} đang chứa kết quả của mô hình khác: {dict(khac)}\n"
                 f"      Gộp hai mô hình vào một file thì không biết dòng nào của mô hình nào.\n"
                 f"      Đổi tên file cũ rồi chạy lại, ví dụ:\n"
                 f"        mv {out_path.as_posix()} {out_path.with_name('p3_asr_cu.jsonl').as_posix()}")

    # Bỏ kết quả không còn khớp đoạn hiện tại (chỉ xét các giọng của lần chạy này) và dòng trùng id
    giu, n_hong = {}, 0
    for r in cu:
        trong_pham_vi = not args.only or r["speaker_id"] == args.only
        if trong_pham_vi and not khop(r, p2_by_id.get(r["id"])):
            n_hong += 1
            continue
        giu[r["id"]] = r
    if n_hong or len(giu) != len(cu):
        tmp = out_path.with_name(out_path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for r in giu.values():
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, out_path)
        print(f"[ASR] bỏ {n_hong} kết quả cũ không còn khớp p2 (đoạn đã bị cắt lại), "
              f"{len(cu) - n_hong - len(giu)} dòng trùng")

    todo = [r for r in rows if r["id"] not in giu]
    print(f"[ASR] {len(rows)} đoạn, đã có {len(rows) - len(todo)}, cần xử lý {len(todo)}")
    if not todo:
        return

    asr = tao_asr(args.model)
    # Trần độ dài đặt thẳng vào generation_config (max_length tính cả 4 token mở đầu của Whisper) thay vì
    # truyền max_new_tokens: truyền cả hai thì transformers in một dòng cảnh báo cho MỖI lô.
    # Pipeline giữ BẢN SAO generation_config riêng (asr.generation_config) và đưa bản đó vào generate,
    # nên phải sửa cả bản sao; bản của model để phòng transformers cũ không có bản sao.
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
    with out_path.open("a", encoding="utf-8") as fh:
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
                # chạy lại từng đoạn NGOÀI khối except, để bộ nhớ của lô hỏng được trả lại trước
                giai_phong_vram()
                print(f"  [CẢNH BÁO] lô {i // B} lỗi ({loi_lo}), chạy lại từng đoạn")
                for k in idx:
                    try:
                        texts[k] = lo([audio[k]])[0]
                    except Exception as e2:
                        print(f"    [LỖI] {batch[k]['wav']}: {type(e2).__name__}: {str(e2)[:200]}")

            for k, r in enumerate(batch):
                if k not in texts:
                    n_loi += 1
                    continue
                r = dict(r)
                r["text_raw"] = (texts[k] or "").strip()
                r["asr_model"] = args.model
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_ok += 1
            fh.flush()

            if n_ok == 0 and n_loi >= len(batch):
                sys.exit("[LỖI] cả lô đầu tiên đều lỗi — nhiều khả năng do môi trường "
                         "(thiếu thư viện, hết VRAM, sai đường dẫn). Xem lỗi phía trên.")

            xong = min(i + B, len(todo))
            if time.time() - t_in >= 30 or xong == len(todo):
                t_in = time.time()
                toc_do = xong / max(t_in - t0, 1e-6)
                con = (len(todo) - xong) / max(toc_do, 1e-6)
                print(f"  {xong}/{len(todo)}  {toc_do:.1f} đoạn/s  còn ~{con / 60:.0f} phút", flush=True)

    print(f"\n[XONG] ghi {n_ok} kết quả -> {out_path}  ({(time.time() - t0) / 60:.1f} phút)")
    if n_loi:
        print(f"[CHÚ Ý] {n_loi} đoạn lỗi, chưa ghi. Chạy lại đúng lệnh này để thử lại riêng các đoạn đó.")
        sys.exit(1)


if __name__ == "__main__":
    main()
