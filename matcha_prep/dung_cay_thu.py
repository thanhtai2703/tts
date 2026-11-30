#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dựng một cây Matcha-TTS để kiểm thử trên CPU, đúng cách setup_rental.sh (bước 1 và 3) dựng trên máy thuê:
  git archive bd4d90d (matcha/, configs/) -> matcha_prep/symbols_vi.py thành matcha/text/symbols.py
  -> chép đè matcha_prep/matcha_overlay/.

Không đụng vào bản clone (chỉ đọc bằng git archive). Thư mục --out bị xóa và dựng lại mỗi lần chạy.

  python matcha_prep/dung_cay_thu.py --out <thư mục>          # cây có overlay: mã đang sửa
  python matcha_prep/dung_cay_thu.py --out <thư mục> --goc    # như trên, nhưng các file mô hình về bản gốc bd4d90d
                                                              # (dựng lại mốc hồi quy của CODE_MO_HINH_LAI.md bước 1)
  --vi-tts   chép thêm matcha_prep/ và pipeline/ vào <out>/vi_tts như setup bước 3 (chạy thử đầu cuối, bước 10)

Rồi chạy kiểm thử với cây đó đứng đầu sys.path, ví dụ:
  CUDA_VISIBLE_DEVICES=-1 <python matcha_demo> <out>/tools_vi/kiem_thu_lai.py moc --out <thư mục mốc>
"""
import argparse
import io
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

COMMIT = "bd4d90d"
GOC = [  # file mô hình mà overlay sửa (CODE_MO_HINH_LAI.md bước 1): --goc lấy lại bản gốc của chúng
    "matcha/models/matcha_tts.py",
    "matcha/models/components/text_encoder.py",
    "matcha/models/components/flow_matching.py",
    "matcha/models/components/decoder.py",          # bước 12, sửa đổi A
    "matcha/models/baselightningmodule.py",
    "configs/model/matcha.yaml",
]
HERE = Path(__file__).resolve().parent          # matcha_prep/


def main():
    for s in (sys.stdout, sys.stderr):      # Windows: console/ống dẫn mặc định cp1252
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="Thư mục cây thử (bị xóa và dựng lại)")
    ap.add_argument("--clone", default="E:/Research/Matcha-TTS", help="Bản clone Matcha-TTS (chỉ đọc)")
    ap.add_argument("--goc", action="store_true", help="Đưa các file mô hình về bản gốc bd4d90d sau khi chép overlay")
    ap.add_argument("--vi-tts", action="store_true", help="Chép matcha_prep/ và pipeline/ vào <out>/vi_tts")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    if out == HERE or HERE in out.parents or out in HERE.parents:
        sys.exit(f"[LỖI] --out {out} nằm trong/chứa thư mục dự án")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    def git(*a):
        return subprocess.run(["git", "-C", args.clone, *a], check=True, capture_output=True).stdout

    rev = git("rev-parse", "--short", COMMIT).decode().strip()
    with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", COMMIT, "matcha", "configs"))) as tar:
        tar.extractall(out)
    shutil.copy2(HERE / "symbols_vi.py", out / "matcha/text/symbols.py")
    shutil.copytree(HERE / "matcha_overlay", out, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if args.goc:
        for f in GOC:
            (out / f).write_bytes(git("show", f"{COMMIT}:{f}"))
    if args.vi_tts:
        for d in ("matcha_prep", "pipeline"):
            shutil.copytree(HERE.parent / d, out / "vi_tts" / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    n = sum(1 for p in out.rglob("*") if p.is_file())
    print(f"[OK] {out}: Matcha @ {rev} + symbols_vi + overlay{' (file mô hình gốc)' if args.goc else ''}"
          f"{' + vi_tts' if args.vi_tts else ''}, {n} file")


if __name__ == "__main__":
    main()
