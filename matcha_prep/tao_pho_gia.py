#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tạo vài file parquet GIẢ cùng định dạng Audio của Hugging Face như PhoAudiobook (thivux/phoaudiobook), để kiểm thử
build_pho_nen.py trên CPU (CODE_MO_HINH_LAI.md bước 6 và 10). Không tải gì, không cần GPU.

  python matcha_prep/tao_pho_gia.py --out <thư mục>      # -> <out>/data/{train,validation,test}-*.parquet + test_loai_tru.tsv

Định dạng: cột audio = struct {bytes: wav đã mã hóa, path}, text, speaker; schema có khóa "huggingface" như datasets ghi.
Audio là tiếng tổng hợp (chuỗi tông như âm tiết, ngừng ở dấu phẩy), không phải giọng người; văn bản là tiếng Việt thật
để espeak phiên âm được. Độ dài có hai cụm như PhoAudiobook: mẫu ghép 10–20 s và mẫu ngắn 2–9 s. Có sẵn vài câu dính bộ
lọc (ảo giác Whisper, lặp vòng, đọc quá nhanh, nhiều từ nước ngoài, trùng câu test) và người nói chỉ có ở val/test.
"""
import argparse
import io
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf

TU = ("hôm nay trời mưa to tôi đi học về nhà mẹ nấu cơm chiều bà kể chuyện ngày xưa có một cậu bé rất chăm chỉ làm "
      "việc trên cánh đồng lúa xanh những con đường làng quê yên bình người nông dân cần cù sớm mùa gặt đến rồi ai "
      "cũng vui vẻ tiếng cười vang khắp xóm anh em bạn bè thầy cô giáo trường lớp sách vở bút mực gió thổi mây bay "
      "dòng sông nhỏ chảy qua cây cầu tre ông lão ngồi câu cá bên bờ ao chiếc thuyền nan trôi chậm buổi sáng").split()
TEST_GIA = ["ngày ấy ông lão đánh cá ngồi bên bờ biển xanh nhìn những con sóng bạc đầu vỗ vào ghềnh đá mãi không thôi.",
            "cô gái nhỏ ôm chiếc giỏ mây đi qua cánh đồng hoa cải vàng rực rỡ dưới nắng chiều cuối tháng ba."]


def cau(rng, n_am_tiet, phay_moi=(5, 9)):
    """Câu n_am_tiet âm tiết, dấu phẩy sau mỗi 5–9 âm tiết, kết thúc bằng dấu chấm."""
    w, k = [], rng.randint(*phay_moi)
    for i in range(n_am_tiet):
        w.append(rng.choice(TU))
        if i + 1 == k and i + 1 < n_am_tiet - 2:
            w[-1] += ","
            k += rng.randint(*phay_moi)
    return " ".join(w) + "."


def am_thanh(rng, giay, text, sr, f0):
    """Tông như âm tiết (f0 riêng mỗi người), ngừng 0,35 s ở mỗi dấu phẩy; đúng `giay` giây."""
    n_phay = text.count(",")
    n_am = len(text.split())
    t_am = max(0.08, (giay - 0.35 * n_phay - 0.3) / max(1, n_am))
    out = [np.zeros(int(0.15 * sr), np.float32)]
    for tu in text.split():
        t = np.arange(int(t_am * sr)) / sr
        f = f0 * (1 + 0.1 * rng.uniform(-1, 1))
        x = sum(np.sin(2 * np.pi * f * h * t) / h for h in (1, 2, 3)) * np.hanning(t.size)
        out.append((0.25 * x).astype(np.float32))
        if tu.endswith(","):
            out.append(np.zeros(int(0.35 * sr), np.float32))
    x = np.concatenate(out)
    n = int(round(giay * sr))
    x = np.pad(x, (0, max(0, n - x.size)))[:n]
    return x + (1e-3 * rng.standard_normal(n)).astype(np.float32)


def wav_bytes(x, sr):
    b = io.BytesIO()
    sf.write(b, x, sr, format="WAV", subtype="PCM_16")
    return b.getvalue()


def ghi(path, rows, sr):
    import pyarrow as pa
    import pyarrow.parquet as pq

    kieu = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    bang = pa.table({"audio": pa.array([{"bytes": r["bytes"], "path": r["path"]} for r in rows], type=kieu),
                     "text": pa.array([r["text"] for r in rows], type=pa.string()),
                     "speaker": pa.array([r["speaker"] for r in rows], type=pa.string())})
    hf = {"info": {"features": {"audio": {"sampling_rate": sr, "_type": "Audio"},
                                "text": {"dtype": "string", "_type": "Value"},
                                "speaker": {"dtype": "string", "_type": "Value"}}}}
    bang = bang.replace_schema_metadata({"huggingface": json.dumps(hf)})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(bang, path, row_group_size=16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sr", type=int, default=16000, help="Tần số lấy mẫu của audio giả (khác 22 050 để thử đổi tần số)")
    ap.add_argument("--n-file", type=int, default=3, help="Số file train")
    ap.add_argument("--n-giong", type=int, default=12, help="Số người nói train")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)
    out = Path(args.out)
    giong = [f"Người đọc {i:02d}" for i in range(1, args.n_giong + 1)]
    giong[-1] = "Thu Hà (giọng Huế)"                           # tên có dấu cách, ngoặc: thư mục ra phải theo ID
    f0 = {g: 110 + 12 * i for i, g in enumerate(giong + ["Khách A", "Khách B", "Khách C", "Khách D"])}

    def mau(g, giay, text=None, rate=None):
        rate = rate or rng.uniform(3.0, 4.5)
        text = text or cau(rng, max(4, int(giay * rate)))
        return {"speaker": g, "text": text, "bytes": wav_bytes(am_thanh(nrng, giay, text, args.sr, f0[g]), args.sr),
                "path": f"{g.replace(' ', '_')}_{rng.randrange(10**6):06d}.wav"}

    for k in range(args.n_file):
        rows = []
        for g in giong[k::max(1, args.n_file - 1)][:6] + giong[k + 1: k + 3]:
            rows += [mau(g, rng.uniform(10.2, 14.8)) for _ in range(3)]      # mẫu ghép trong cửa sổ 10–15 s
            rows += [mau(g, rng.uniform(15.5, 19.5))]                        # mẫu ghép dài hơn 15 s
            rows += [mau(g, rng.uniform(2.0, 9.0)) for _ in range(3)]        # "audio ngắn tăng cường"
        g = giong[k]
        rows += [mau(g, 12.0, "hãy nhấn nút đăng ký kênh để ủng hộ chúng tôi, cảm ơn các bạn đã lắng nghe câu "
                              "chuyện hôm nay, hẹn gặp lại các bạn vào tập sau nhé."),
                 mau(g, 12.0, " ".join(["tôi đi học về"] * 6) + "."),
                 mau(g, 10.5, cau(rng, 110)),                                  # ~10,5 âm tiết/giây: quá nhanh
                 mau(g, 12.0, "pierre và natasha đến moskva gặp boris, rồi cùng nhau đi dạo quanh hồ nước xanh "
                              "trong buổi chiều mùa thu."),
                 mau(g, 12.0, "năm 2005 có 3 người đi qua cây cầu tre, ông lão ngồi câu cá bên bờ ao suốt buổi sáng.")]
        if k == 0:
            rows.append(mau(g, 11.0, TEST_GIA[0]))                             # trùng câu test cố định
        rng.shuffle(rows)
        ghi(out / f"data/train-{k:05d}-of-{args.n_file:05d}.parquet", rows, args.sr)
    ghi(out / "data/validation-00000-of-00001.parquet",
        [mau(g, rng.uniform(10.5, 14.5)) for g in ("Khách A", "Khách B") for _ in range(4)], args.sr)
    ghi(out / "data/test-00000-of-00001.parquet",
        [{**mau(g, rng.uniform(10.5, 14.5)), "speaker": f"sachnoi-{nhan}-{g}"}       # tên test thật có tiền tố (khảo sát 8/11)
         for g, nhan in ((giong[0], "seen"), (giong[1], "seen"), ("Khách C", "unseen"), ("Khách D", "unseen"))
         for _ in range(3)], args.sr)
    with (out / "test_loai_tru.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("id\tten\ttext_raw\tfile_id\tstart\tend\n")
        for i, t in enumerate(TEST_GIA):
            fh.write(f"test_gia_{i}\tgia\t{t}\t\t\t\n")
    n = sum(1 for _ in (out / "data").glob("*.parquet"))
    print(f"[OK] {out}: {n} file parquet giả ({args.n_file} train, val, test), {args.sr} Hz, {len(giong)} người train")


if __name__ == "__main__":
    main()
