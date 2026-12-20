#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kiểm thử CPU cho build_vivoice.py và kiem_trung_vivoice.py trên viVoice GIẢ (không tải gì, không cần GPU).

  python -I matcha_prep/kiem_thu_vivoice.py --tam <thư mục tạm, sẽ bị xóa và tạo lại> --pho <thư mục build_pho_nen.py>

--pho cần val_zs.tsv, test_pabu.tsv, filelists/train.txt và wav của val/test (ở máy nhà: data/matcha/pho_nen).
Dữ liệu giả cùng định dạng Audio của Hugging Face như viVoice (cột audio struct {bytes, path}, text, channel), 24 kHz:
  - 5 kênh tiếng tổng hợp (tao_pho_gia.am_thanh), câu 1–17 s, có câu dính từng bộ lọc (ảo giác Whisper, lặp vòng, đọc quá
    nhanh, nhiều từ nước ngoài, lời rỗng, trùng câu test);
  - 1 kênh "rò rỉ" là giọng thật của một người val_zs (đổi lên 24 kHz): kiem_trung_vivoice.py phải bỏ đúng kênh này.
Các bước: khảo sát; dựng; dựng lại (không ghi lại wav, filelist y hệt); thêm file có kênh mới (ID cũ giữ nguyên); kiểm trùng.
"""
import argparse
import csv
import hashlib
import io
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import tao_pho_gia as tg  # noqa: E402

SR_VV = 24000
KENH = ["Kênh Tin Tức A", "Kênh Podcast B", "Kênh Sách C", "Kênh D (Huế)", "Kênh E"]
KENH_RO = "Kênh Rò Rỉ"
KENH_MOI = "AAA Kênh Mới"            # tên xếp trước mọi kênh cũ: ID cũ vẫn phải giữ nguyên
KENH_NHIEU = "Kênh Nhiều Giọng"


def ghi_parquet(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    kieu = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    bang = pa.table({"channel": pa.array([r["channel"] for r in rows], type=pa.string()),
                     "text": pa.array([r["text"] for r in rows], type=pa.string()),
                     "audio": pa.array([{"bytes": r["bytes"], "path": r["path"]} for r in rows], type=kieu)})
    hf = {"info": {"features": {"channel": {"dtype": "string", "_type": "Value"},
                                "text": {"dtype": "string", "_type": "Value"},
                                "audio": {"sampling_rate": SR_VV, "_type": "Audio"}}}}
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(bang.replace_schema_metadata({"huggingface": json.dumps(hf)}), path, row_group_size=8)


def tao_du_lieu(tam, pho, seed=0):
    rng, nrng = random.Random(seed), np.random.default_rng(seed)
    f0 = {k: 120 + 25 * i for i, k in enumerate(KENH + [KENH_MOI])}

    def mau(k, giay, text=None, rate=None):
        rate = rate or rng.uniform(3.0, 4.5)
        text = tg.cau(rng, max(4, int(giay * rate))) if text is None else text
        x = tg.am_thanh(nrng, giay, text or "a", SR_VV, f0[k])
        return {"channel": k, "text": text, "bytes": tg.wav_bytes(x, SR_VV), "path": f"{rng.randrange(10**8):08d}.wav"}

    files = [[], []]
    for i, k in enumerate(KENH):
        rows = [mau(k, rng.uniform(5.5, 14.0)) for _ in range(6)]
        rows += [mau(k, rng.uniform(1.0, 4.5)) for _ in range(3)] + [mau(k, rng.uniform(15.5, 17.0))]
        files[i % 2] += rows
    k = KENH[0]
    files[0] += [mau(k, 12.0, "hãy nhấn nút đăng ký kênh để ủng hộ chúng tôi, cảm ơn các bạn đã theo dõi video hôm nay."),
                 mau(k, 12.0, " ".join(["tôi đi học về"] * 6) + "."),
                 mau(k, 10.5, tg.cau(rng, 110)),
                 mau(k, 6.0, "pierre và natasha đến moskva gặp boris, rồi cùng nhau đi dạo quanh hồ nước xanh."),
                 mau(k, 8.0, ""),
                 mau(k, 11.0, tg.TEST_GIA[0])]
    # kênh rò rỉ: giọng thật của một người val_zs, các câu 5,5–14 s
    vz = [r for r in csv.DictReader(open(pho / "val_zs.tsv", encoding="utf-8", newline=""), delimiter="\t",
                                    quoting=csv.QUOTE_NONE)]
    nguoi = sorted({r["speaker"] for r in vz})[0]
    import soxr

    ro = []
    for r in [r for r in vz if r["speaker"] == nguoi and 5.5 <= float(r["duration"]) <= 14.0][:8]:
        x, sr = sf.read(pho / "wavs" / r["wav"].split("/wavs/", 1)[1], dtype="float32")
        x = soxr.resample(x, sr, SR_VV, quality="VHQ").astype(np.float32)
        ro.append({"channel": KENH_RO, "text": r["text_raw"], "bytes": tg.wav_bytes(x, SR_VV), "path": Path(r["wav"]).name})
    files[1] += ro
    # kênh nhiều giọng (như nền tảng sách nói): 30 câu của sáu người train PhoAudiobook + 2 câu của một người val_zs khác.
    # Mức câu phải bỏ 2 câu của người val_zs; tỉ lệ câu bị bỏ dưới 10 % nên không bỏ cả kênh.
    meta = {r["wav"]: r for r in csv.DictReader(open(pho / "metadata.tsv", encoding="utf-8", newline=""), delimiter="\t",
                                                 quoting=csv.QUOTE_NONE) if r["split"] == "train"}
    nhieu = []
    for spk_dir, n in (("100", 5), ("101", 5), ("102", 5), ("103", 5), ("104", 5), ("105", 5)):
        ws = sorted((pho / "wavs" / spk_dir).glob("*.wav"))
        ws = [w for w in ws if f"data/pho_nen/wavs/{spk_dir}/{w.name}" in meta][:n]
        for w in ws:
            x, sr = sf.read(w, dtype="float32")
            nhieu.append({"channel": KENH_NHIEU, "text": meta[f"data/pho_nen/wavs/{spk_dir}/{w.name}"]["text_raw"],
                          "bytes": tg.wav_bytes(soxr.resample(x, sr, SR_VV, quality="VHQ").astype(np.float32), SR_VV),
                          "path": w.name})
    nguoi2 = sorted({r["speaker"] for r in vz})[1]
    cai = [r for r in vz if r["speaker"] == nguoi2 and 5.5 <= float(r["duration"]) <= 14.0][:2]
    for r in cai:
        x, sr = sf.read(pho / "wavs" / r["wav"].split("/wavs/", 1)[1], dtype="float32")
        nhieu.append({"channel": KENH_NHIEU, "text": r["text_raw"],
                      "bytes": tg.wav_bytes(soxr.resample(x, sr, SR_VV, quality="VHQ").astype(np.float32), SR_VV),
                      "path": Path(r["wav"]).name})
    files[0] += nhieu
    for rows in files:
        rng.shuffle(rows)
    vv = tam / "vv"
    for i, rows in enumerate(files):
        ghi_parquet(vv / "data" / f"train-{i:05d}-of-00002.parquet", rows)
    with open(tam / "test_loai_tru.tsv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("id\ttext_raw\n" + "".join(f"t{i}\t{t}\n" for i, t in enumerate(tg.TEST_GIA)))
    moi = [mau(KENH_MOI, rng.uniform(6.0, 12.0)) for _ in range(3)]
    return nguoi, nguoi2, {Path(r["wav"]).name for r in cai}, moi


def chay(cmd, cwd):
    r = subprocess.run([sys.executable, "-I", *map(str, cmd)], cwd=str(cwd), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        sys.exit(f"[LỖI] lệnh dừng (mã {r.returncode}): {' '.join(map(str, cmd))}")
    return r.stdout


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tam", required=True)
    ap.add_argument("--pho", required=True)
    a = ap.parse_args()
    tam, pho = Path(a.tam).resolve(), Path(a.pho).resolve()
    if tam.exists():
        shutil.rmtree(tam)
    tam.mkdir(parents=True)
    nguoi_ro, nguoi_cai, ten_cai, moi = tao_du_lieu(tam, pho)
    ket = []

    def kiem(ten, dk, chi_tiet=""):
        ket.append(bool(dk))
        print(f"  [{'ĐẠT' if dk else 'HỎNG'}] {ten}" + (f" — {chi_tiet}" if chi_tiet else ""), flush=True)

    bv, kt = HERE / "build_vivoice.py", HERE / "kiem_trung_vivoice.py"
    out, sp = tam / "data" / "vivoice", tam / "speakers_vivoice.tsv"
    lenh = [bv, "--vv", tam / "vv", "--out", out, "--speakers-vv", sp, "--loai-tru-test", tam / "test_loai_tru.tsv",
            "--nproc", "2"]

    print("1. khảo sát", flush=True)
    chay([bv, "--khao-sat", "--vv", tam / "vv", "--out", tam / "khao_sat", "--nproc", "2", "--n-ipa-moi-file", "15"], tam)
    ks = (tam / "khao_sat" / "khao_sat.txt").read_text(encoding="utf-8")
    kiem("khảo sát đọc đúng tần số 24 kHz, đủ 7 kênh, in số giờ theo cửa sổ 5–15 s",
         "24000" in ks and "kênh trong các file đã đọc: 7 " in ks and "5–15 s:" in ks)

    print("2. dựng", flush=True)
    chay(lenh, tam)
    rep = (out / "report.txt").read_text(encoding="utf-8")
    dong = [l for l in (out / "filelists" / "train.txt").read_text(encoding="utf-8").splitlines() if l]
    meta = list(csv.DictReader(open(out / "metadata.tsv", encoding="utf-8", newline=""), delimiter="\t",
                               quoting=csv.QUOTE_NONE))
    ly_do = {r["split"] for r in meta}
    can = {"loai:ao_giac_whisper", "loai:lap_vong", "loai:toc_do_bat_thuong", "loai:viet_tat_tu_muon",
           "loai:transcript_rong", "loai:trung_test"}
    kiem("đủ các lý do loại (ảo giác, lặp vòng, tốc độ, từ lạ, lời rỗng, trùng test) và ngoài cửa sổ",
         can <= ly_do and "ngoai_cua_so" in rep, f"thiếu {sorted(can - ly_do)}" if not can <= ly_do else "")
    import vi_frontend

    ok_dong = all(len(l.split("|")) == 3 and l.startswith("data/vivoice/wavs/") and 810 <= int(l.split("|")[1]) <= 1022
                  and l.split("|")[2] and not vi_frontend.unknown_symbols(l.split("|")[2]) for l in dong)
    kiem("filelist dạng wav|ID|IPA, đường dẫn data/vivoice/wavs/, ID 810–1022, IPA trong bảng", ok_dong and dong,
         f"{len(dong)} dòng")
    tt = [sf.info(tam / l.split("|")[0]) for l in dong]
    kiem("wav 22 050 Hz, mono, PCM_16, dài 5–15 s",
         all(i.samplerate == 22050 and i.channels == 1 and i.subtype == "PCM_16" and 4.99 <= i.duration <= 15.01 for i in tt))
    ids = {}
    for l in dong:
        ids.setdefault(l.split("|")[0].split("/")[3], set()).add(int(l.split("|")[1]))
    bang = {r["kenh"]: int(r["id"]) for r in csv.DictReader(open(sp, encoding="utf-8", newline=""), delimiter="\t",
                                                             quoting=csv.QUOTE_NONE)}
    kiem("mỗi kênh một ID, cấp từ 810 theo thứ tự tên, thư mục wav theo ID",
         sorted(bang.values()) == list(range(810, 810 + len(bang))) and len(bang) == 7
         and [k for k, _ in sorted(bang.items(), key=lambda kv: kv[1])] == sorted(bang)
         and all(d == str(next(iter(v))) and len(v) == 1 for d, v in ids.items()), str(bang))
    import pyloudnorm

    meter, theo_kenh = pyloudnorm.Meter(22050), {}
    for l in dong:
        x, _ = sf.read(tam / l.split("|")[0], dtype="float64")
        theo_kenh.setdefault(int(l.split("|")[1]), []).append((meter.integrated_loudness(x), 20 * np.log10(np.abs(x).max())))
    lech = {k: (round(float(np.median([v[0] for v in vs])), 2), round(float(np.percentile([v[1] for v in vs], 99)), 2))
            for k, vs in theo_kenh.items()}
    kiem("độ to mỗi kênh: trung vị -20 LUFS, hoặc thấp hơn khi bị chặn đỉnh -1 dBFS",
         all((abs(l_ + 20) <= 0.6 or (l_ < -19.4 and p > -1.6)) for l_, p in lech.values()), str(lech))

    print("3. dựng lại", flush=True)
    m1, s1 = md5(out / "filelists" / "train.txt"), md5(sp)
    chay(lenh, tam)
    rep2 = (out / "report.txt").read_text(encoding="utf-8")
    kiem("dựng lại: không ghi lại wav nào, filelist và bảng ID y hệt",
         "wav ghi mới 0," in rep2 and md5(out / "filelists" / "train.txt") == m1 and md5(sp) == s1)

    print("4. thêm file có kênh mới", flush=True)
    ghi_parquet(tam / "vv" / "data" / "train-00002-of-00003.parquet", moi)
    chay(lenh, tam)
    bang2 = {r["kenh"]: int(r["id"]) for r in csv.DictReader(open(sp, encoding="utf-8", newline=""), delimiter="\t",
                                                              quoting=csv.QUOTE_NONE)}
    kiem("kênh cũ giữ ID cũ, kênh mới nhận ID trống kế tiếp",
         all(bang2[k] == v for k, v in bang.items()) and bang2.get(KENH_MOI) == 810 + len(bang), str(bang2.get(KENH_MOI)))
    dong = [l for l in (out / "filelists" / "train.txt").read_text(encoding="utf-8").splitlines() if l]

    print("5. kiểm trùng giọng với tập đo (ECAPA, CPU)", flush=True)
    o = chay([kt, "--pho", pho, "--vv", out, "--goc", tam, "--cpu"], tam)
    print("\n".join("     " + l for l in o.splitlines()[-26:]))
    kt_rows = list(csv.DictReader(open(out / "kenh_trung.tsv", encoding="utf-8", newline=""), delimiter="\t",
                                  quoting=csv.QUOTE_NONE))
    ct_rows = list(csv.DictReader(open(out / "cau_trung.tsv", encoding="utf-8", newline=""), delimiter="\t",
                                  quoting=csv.QUOTE_NONE))
    bo = {r["kenh"] for r in kt_rows if r["bo_ca_kenh"] == "1"}
    cau_ro = [r for r in ct_rows if r["kenh"] == KENH_RO]
    kiem("mức kênh: chỉ kênh rò rỉ bị bỏ cả kênh (mọi câu của nó bị mức câu bắt, đúng người đã cài); kênh nhiều giọng không",
         bo == {KENH_RO} and cau_ro and all(r["nguoi_do"] == nguoi_ro for r in cau_ro), f"bỏ {sorted(bo)}")
    wav_cai = {r["wav"] for r in csv.DictReader(open(out / "metadata.tsv", encoding="utf-8", newline=""), delimiter="\t",
                                                 quoting=csv.QUOTE_NONE) if r["kenh"] == KENH_NHIEU and r["path_goc"] in ten_cai}
    cau_nhieu = [r for r in ct_rows if r["kenh"] == KENH_NHIEU]
    them_nhieu = [r for r in cau_nhieu if r["wav"] not in wav_cai]
    cau_khac = [r for r in ct_rows if r["kenh"] not in (KENH_NHIEU, KENH_RO)]
    kiem("mức câu: bắt đủ các câu của người val_zs đã cài trong kênh nhiều giọng; bỏ nhầm tối đa 1 câu giọng thật khác; kênh "
         "tiếng tổng hợp không bị bỏ câu nào",
         len(wav_cai) == len(ten_cai) and wav_cai <= {r["wav"] for r in cau_nhieu}
         and all(r["nguoi_do"] == nguoi_cai for r in cau_nhieu if r["wav"] in wav_cai) and len(them_nhieu) <= 1
         and not cau_khac,
         f"bắt {len(wav_cai & {r['wav'] for r in cau_nhieu})}/{len(ten_cai)} câu cài, bỏ nhầm {len(them_nhieu)} câu "
         f"({', '.join(r['do_giong'] for r in them_nhieu) or '—'}), {len(cau_khac)} câu ở kênh tổng hợp")
    h2 = [l for l in (out / "filelists" / "train_h2.txt").read_text(encoding="utf-8").splitlines() if l]
    n_pho = sum(1 for l in (pho / "filelists" / "train.txt").read_text(encoding="utf-8").splitlines() if l.strip())
    id_bo = {bang2[k] for k in bo}
    n_kenh_bo = sum(int(l.split("|")[1]) in id_bo for l in dong)
    wav_bo = {r["wav"] for r in ct_rows if int(r["id"]) not in id_bo}
    kiem("train_h2.txt = filelist PhoAudiobook + viVoice trừ kênh bị bỏ và các câu bị bỏ",
         len(h2) == n_pho + len(dong) - n_kenh_bo - len(wav_bo) and n_kenh_bo > 0
         and not any(int(l.split("|")[1]) in id_bo or l.split("|")[0] in wav_bo for l in h2),
         f"{n_pho} + {len(dong)} - {n_kenh_bo} - {len(wav_bo)} = {len(h2)}")

    print(f"\n[{'ĐẠT' if all(ket) else 'HỎNG'}] {sum(ket)}/{len(ket)} mục")
    sys.exit(0 if all(ket) else 1)


if __name__ == "__main__":
    main()
