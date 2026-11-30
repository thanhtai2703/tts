#!/usr/bin/env python3
"""
Kiểm tra "một người đọc" trên MẪU NGẪU NHIÊN, thay vì chạy diarization cho mọi đoạn.

`p2_segment.py` chạy pyannote cho từng đoạn một: đo được ~2,2 s/đoạn, nên 26 giờ audio
(~17 nghìn đoạn) sẽ mất hơn 10 giờ GPU. Lấy mẫu vài trăm đoạn cho ra cùng kết luận
("nguồn này có lẫn giọng khác không") với chi phí vài phút, kèm khoảng tin cậy.

  python3 matcha_prep/kiem_tra_da_giong.py --n 200
  python3 matcha_prep/kiem_tra_da_giong.py --n 200 --only narrative_01 narrative_02

Kết quả:
  bảng theo từng giọng: số đoạn có >1 người nói, tỉ lệ, khoảng tin cậy 95%
  data/_da_giong/<giọng>/*.wav  các đoạn bị gắn cờ, để nghe xác nhận
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")


def khoang_tin_cay(k: int, n: int) -> tuple[float, float]:
    """Khoảng tin cậy 95% cho tỉ lệ (Wilson) — mẫu nhỏ nên không dùng công thức chuẩn thường."""
    if n == 0:
        return 0.0, 0.0
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    tam = (p + z * z / (2 * n)) / d
    nua = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, tam - nua), min(1.0, tam + nua)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/meta/p2_segments.jsonl")
    ap.add_argument("--n", type=int, default=200, help="Số đoạn lấy mẫu mỗi giọng")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--out", default="data/_da_giong")
    args = ap.parse_args()

    meta = Path(args.meta)
    if not meta.is_file():
        sys.exit(f"[LỖI] không thấy {meta} — chạy p2_segment.py trước")
    rows = [json.loads(l) for l in meta.read_text(encoding="utf-8").splitlines() if l.strip()]
    theo_giong = defaultdict(list)
    for r in rows:
        if not args.only or r["speaker_id"] in args.only:
            theo_giong[r["speaker_id"]].append(r)
    if not theo_giong:
        sys.exit("[LỖI] không có đoạn nào khớp")

    token = os.environ.get("HF_TOKEN")
    try:
        import torch
        from pyannote.audio import Pipeline
        try:
            pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=token)
        except TypeError:
            pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=token)
        if pipe is None:
            raise RuntimeError("from_pretrained trả về None — thường là chưa chấp nhận điều khoản model")
        if torch.cuda.is_available():
            pipe.to(torch.device("cuda"))
            print("[GPU] cuda")
    except Exception as e:
        sys.exit(f"[LỖI] không tải được pyannote: {e}\n"
                 f"      Cần HF_TOKEN và đã chấp nhận điều khoản tại "
                 f"huggingface.co/pyannote/speaker-diarization-3.1")

    out_root = Path(args.out)
    print(f"\n{'giọng':<16}{'mẫu':>6}{'>1 người':>10}{'tỉ lệ':>8}{'khoảng tin cậy 95%':>22}")
    print("-" * 64)
    for spk, ds in sorted(theo_giong.items()):
        mau = random.Random(args.seed).sample(ds, min(args.n, len(ds)))
        co_do = out_root / spk
        if co_do.exists():
            shutil.rmtree(co_do)
        k = 0
        for i, r in enumerate(mau, 1):
            wav = str(r["wav"]).replace("\\", "/")
            try:
                ann = pipe(wav)
                nguoi = len(set(ann.labels()))
            except Exception as e:
                print(f"  [LỖI] {wav}: {e}")
                continue
            if nguoi > 1:
                k += 1
                co_do.mkdir(parents=True, exist_ok=True)
                shutil.copy2(wav, co_do / f"{nguoi}nguoi_{Path(wav).name}")
            if i % 50 == 0:
                print(f"  {spk}: {i}/{len(mau)} ...")
        lo, hi = khoang_tin_cay(k, len(mau))
        print(f"{spk:<16}{len(mau):>6}{k:>10}{k / max(len(mau), 1) * 100:>7.1f}%"
              f"{f'{lo * 100:.1f}% – {hi * 100:.1f}%':>22}")

    print("\nCác đoạn bị gắn cờ nằm trong", out_root, "— NGHE để xác nhận trước khi kết luận.")
    print("pyannote cũng gắn cờ sai khi người đọc đổi giọng nhân vật, nên tỉ lệ này là mức TRẦN,")
    print("không phải số người nói thật.")


if __name__ == "__main__":
    main()
