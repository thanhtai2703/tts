#!/usr/bin/env python3
"""Đổi khóa cache đo trên Colab sang khóa của máy nhà, để chạy `phan-tich` tại nhà từ số đo Colab.

Khóa cache (zs_tang1.khoa) gồm đường dẫn tuyệt đối, cỡ và thời điểm sửa của file. Trên Colab đường dẫn bắt đầu bằng
/content/Final và thời điểm sửa là của lúc giải nén, nên tại nhà không khớp. Script này khớp từng bản ghi theo đường dẫn tương
đối và cỡ byte, rồi ghi khóa mới vào <kết quả>/do/dac_trung.jsonl (thư mục do/ không vào gói Colab). Bản ghi thiếu file hoặc
lệch cỡ thì bỏ và báo số lượng.

  python matcha_prep/doi_khoa_cache_colab.py E:/Research/Final/do_zs_chan_doan/dac_trung_colab.jsonl \
      E:/Research/Final/do_zs_chan_doan/do/dac_trung.jsonl
  python matcha_prep/zs_chan_doan.py phan-tich
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zs_tang1 as zs  # noqa: E402

GOC_NHA = Path("E:/Research/Final")
GOC_COLAB = "/content/Final/"


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    vao, ra = Path(sys.argv[1]), Path(sys.argv[2])
    n = thieu = lech = 0
    ra.parent.mkdir(parents=True, exist_ok=True)
    tmp = ra.with_name(ra.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for line in open(vao, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            duong, co, _ = r["k"].rsplit("|", 2)
            p = GOC_NHA / duong.removeprefix(GOC_COLAB)
            if not p.is_file():
                thieu += 1
                continue
            if p.stat().st_size != int(co):
                lech += 1
                continue
            r["k"] = zs.khoa(p)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(ra)
    print(f"đổi khóa {n} bản ghi; thiếu file {thieu}; lệch cỡ {lech} -> {ra}")


if __name__ == "__main__":
    main()
