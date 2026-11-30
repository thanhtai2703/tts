#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Xử lý lại dữ liệu theo pipeline PhoAudiobook (arXiv 2506.01322, mục 2.1) — bước chuẩn bị trên máy nhà, chỉ dùng CPU.

  python matcha_prep/pho_chuan_bi.py

Audio gốc trong data/Raw đã qua Demucs (bước 2 của PhoAudiobook). Script này không xử lý audio, chỉ chuẩn bị các thứ
cho các bước chạy trên máy thuê:
  1. manifest.tsv — file gốc nào thuộc giọng nào. Mỗi tập (episode) trong data/Processed/<phong_cach>/<giọng>/clips.csv
     ứng với một file trong data/Raw cùng tên (chien-tranh-1_pXX -> chien-tranh-1). Một file có thể thuộc nhiều giọng
     (tin tức: nhiều người dẫn trong một video). File không thuộc giọng nào đang dùng thì bỏ qua.
  2. mau_giong/<giọng>/ — --n-mau clip đã gán nhãn cho MỖI BỘ THU của mỗi giọng (bo_thu.tsv; rải đều các tập, chép
     nguyên wav) làm mẫu cho bước gán giọng bằng ECAPA (pho_b6_gan_giong.py), kèm _nguon.tsv (clip -> bộ thu, tập, file
     gốc). Gồm cả giọng trang_thai = bo (news_03): biết trước người này để đoạn của họ không bị gán nhầm cho
     news_01/news_02. mau_giong/_nghe.csv: bảng nghe xác nhận clip mẫu (ket_qua = khac: không phải người của giọng đó —
     bước gán bỏ clip khỏi tâm giọng và dùng làm mẫu "người khác"); chạy lại giữ nguyên các ô đã điền.
     loai_file.tsv: cặp (giọng, file gốc) không lấy dữ liệu, có lý do (thuyminh / iPoiiEbFgkA: người nói chính là người
     khác); giọng đó bị bỏ khỏi ung_vien của file, file không còn giọng nào thì không vào manifest. Clip mẫu không đổi.
  3. test_loai_tru.tsv — 120 câu test cố định: văn bản (cả bản đã sửa tay nếu có) và vị trí trong file gốc (file_id, start,
     end, giây) để build_da_giong.py loại khỏi train/val mọi mẫu trùng nội dung HOẶC phủ lên audio của câu test. So chữ
     không đủ: câu test có thể bị chia ra hai mẫu v2, hoặc Whisper ghi khác PhoWhisper (lần dựng 2026-10-18 lọt 14 câu).
     Tập chien-tranh-1_pXX là các khối 30 phút liên tiếp của file gốc (khớp văn bản v1 với Whisper-v3: độ lệch đúng
     1 800·XX giây ở cả 13 phần), nên giây trong file gốc = giây trong phần + 1 800·XX.
  4. test_asr/<phong_cach>/<giọng>/{clips.csv, wavs/} — clip của 120 câu test, cùng định dạng data/Processed, để chạy
     Whisper-large-v3 (asr_processed.py --model openai/whisper-large-v3, THUE_MAY.md 3.2): văn bản test lấy cùng nguồn
     với văn bản train v2 (có dấu câu) rồi nghe kiểm tra tay (test_sach_v3.py) — PhoAudiobook: tập test đi qua cùng
     pipeline, sau đó kiểm tra tay từng mẫu.

Kết quả trong --out (mặc định data/pho): manifest.tsv (file_id, nhom, ung_vien, giay, sr_goc, mb), mau_giong/,
test_loai_tru.tsv, test_asr/. In ra danh sách thư mục data/Raw cần đẩy lên máy thuê và tổng dung lượng.
"""
import argparse
import csv
import random
import re
import shutil
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import soundfile as sf

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")


PHAN_GIAY = 1800        # tập <tên>_pXX = khối thứ XX dài 30 phút của file gốc <tên>


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def doc_bo_thu(path) -> dict[str, list[tuple[str, re.Pattern]]]:
    """bo_thu.tsv -> {giọng: [(bộ thu, mẫu tên file)]}; giọng không có trong bảng = một bộ thu."""
    luat = defaultdict(list)
    if Path(path).is_file():
        dong = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
        for r in csv.DictReader(dong, delimiter="\t"):
            luat[r["ten"]].append((r["bo_thu"], re.compile(nfc(r["mau_file"]))))
    return dict(luat)


def bo_thu_cua(luat: dict, ten: str, file_id: str) -> str:
    """Bộ thu của file gốc file_id (đường dẫn trong data/Raw, không đuôi) với giọng ten; '' nếu giọng chỉ có một bộ thu."""
    if ten not in luat:
        return ""
    khop = [b for b, mau in luat[ten] if mau.search(nfc(Path(file_id).name))]
    if len(khop) != 1:
        raise ValueError(f"{ten}: file gốc {file_id} khớp {khop or 'không'} bộ thu nào trong bo_thu.tsv (cần đúng một)")
    return khop[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/Raw")
    ap.add_argument("--processed", default="data/Processed")
    ap.add_argument("--speakers", default=str(Path(__file__).resolve().parent / "speakers.tsv"))
    ap.add_argument("--out", default="data/pho")
    ap.add_argument("--n-mau", type=int, default=100, help="Số clip mẫu giọng mỗi bộ thu của mỗi giọng cho ECAPA")
    ap.add_argument("--bo-thu", default=str(Path(__file__).resolve().parent / "bo_thu.tsv"))
    ap.add_argument("--loai-file", default=str(Path(__file__).resolve().parent / "loai_file.tsv"))
    ap.add_argument("--test-sach", default="data/matcha/da_giong/filelists/test_sach.tsv",
                    help="Tập test cố định (chon_test_sach.py); xuất test_loai_tru.tsv để build_da_giong.py loại khỏi "
                         "train/val mọi mẫu mới trùng nội dung")
    ap.add_argument("--kiem-tra", default="data/_nghe/test_sach/kiem_tra_test_sach.csv",
                    help="Bảng sửa tay tập test (nếu có): thêm cả văn bản đã sửa vào danh sách loại trừ")
    args = ap.parse_args()

    raw, processed, out = Path(args.raw), Path(args.processed), Path(args.out)
    with open(args.speakers, encoding="utf-8", newline="") as fh:
        giong = {r["ten"]: r for r in csv.DictReader(fh, delimiter="\t")}

    # ---- 1. file gốc -> các giọng có tập trong file đó ----
    goc = defaultdict(list)                         # stem NFC -> đường dẫn file gốc
    for p in sorted(raw.rglob("*.wav")):
        goc[nfc(p.stem)].append(p)
    trung = {k: v for k, v in goc.items() if len(v) > 1}
    if trung:
        sys.exit(f"[LỖI] tên file gốc trùng nhau, không biết tập nào ứng với file nào: {list(trung)[:5]}")

    ung_vien = defaultdict(set)
    clip_theo_giong = defaultdict(list)
    vi_tri = {}                                     # id clip -> (file_id, giây đầu, giây cuối) trong file gốc
    thieu = defaultdict(set)
    for csv_path in sorted(processed.glob("*/*/clips.csv")):
        ten = csv_path.parent.name
        if ten not in giong:
            continue
        with csv_path.open(encoding="utf-8-sig", newline="") as fh:
            for c in csv.DictReader(fh):
                if c.get("status", "active") != "active":
                    continue
                ep = re.sub(r"_p\d+$", "", nfc(c["episode"]))     # chien-tranh-1_p03 -> chien-tranh-1
                if ep not in goc:
                    thieu[ten].add(ep)
                    continue
                ung_vien[goc[ep][0]].add(ten)
                fid = goc[ep][0].relative_to(raw).with_suffix("").as_posix()
                clip_theo_giong[ten].append((csv_path.parent / "wavs" / c["file"], nfc(c["episode"]), fid))
                phan = re.search(r"_p(\d+)$", nfc(c["episode"]))
                lech = int(phan.group(1)) * PHAN_GIAY if phan else 0
                vi_tri[Path(c["file"]).stem] = (fid, float(c["start"]) + lech, float(c["end"]) + lech)
    if thieu:
        sys.exit(f"[LỖI] tập không có file gốc trong {raw}: { {k: sorted(v)[:3] for k, v in thieu.items()} }")

    # cặp (giọng, file gốc) không lấy dữ liệu (loai_file.tsv); clip mẫu giọng vẫn giữ nguyên
    if Path(args.loai_file).is_file():
        dong = [l for l in Path(args.loai_file).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
        loai = [(r["ten"], nfc(r["file_id"]), r["ly_do"]) for r in csv.DictReader(dong, delimiter="\t")]
        theo_id = {nfc(p.relative_to(raw).with_suffix("").as_posix()): p for p in ung_vien}
        for ten, fid, ly_do in loai:
            if fid not in theo_id or ten not in ung_vien[theo_id[fid]]:
                sys.exit(f"[LỖI] loai_file.tsv: {ten} / {fid} không có trong dữ liệu — sửa lại bảng")
            ung_vien[theo_id[fid]].discard(ten)
            print(f"[INFO] bỏ {fid} khỏi giọng {ten}: {ly_do}")

    dung = {p: v for p, v in ung_vien.items() if any(giong[t]["trang_thai"].strip() != "bo" for t in v)}
    bo_qua = sorted(p.name for p in ung_vien if p not in dung)
    out.mkdir(parents=True, exist_ok=True)
    tong_gio = tong_mb = 0.0
    thu_muc = defaultdict(float)
    with (out / "manifest.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("file_id\tnhom\tung_vien\tgiay\tsr_goc\tmb\n")
        for p in sorted(dung, key=lambda p: p.as_posix()):
            rel = p.relative_to(raw).with_suffix("")
            info = sf.info(p)
            mb = p.stat().st_size / 2**20
            fh.write(f"{rel.as_posix()}\t{rel.parts[0]}\t{','.join(sorted(dung[p]))}\t{info.duration:.2f}\t"
                     f"{info.samplerate}\t{mb:.1f}\n")
            tong_gio += info.duration / 3600
            tong_mb += mb
            thu_muc[p.parent.relative_to(raw).as_posix()] += mb
    print(f"[INFO] {len(dung)} file gốc = {tong_gio:.1f} giờ, {tong_mb / 1024:.1f} GB"
          f" | bỏ qua {len(bo_qua)} file không còn giọng nào dùng: {bo_qua[:5]}")
    print("  thư mục data/Raw cần đẩy lên máy thuê:")
    for d, mb in sorted(thu_muc.items()):
        print(f"    {d:28s} {mb / 1024:5.2f} GB")

    # ---- 2. clip mẫu giọng cho ECAPA: mỗi bộ thu --n-mau clip, rải đều các tập ----
    luat = doc_bo_thu(args.bo_thu)
    mau_nghe = []                                   # (giọng, bộ thu, file) cho bảng nghe xác nhận
    for ten in sorted(clip_theo_giong):
        theo_bo = defaultdict(lambda: defaultdict(list))   # bộ thu -> tập -> [wav]
        for wav, ep, fid in clip_theo_giong[ten]:
            theo_bo[bo_thu_cua(luat, ten, fid)][ep].append((wav, fid))
        chon = []                                   # (wav, bộ thu, tập, file gốc)
        for bo, theo_tap in sorted(theo_bo.items()):
            rng = random.Random(f"{ten}/{bo}")      # seed riêng mỗi bộ thu: thêm/bớt bộ thu không đổi lựa chọn của giọng khác
            hang = [[(w, ep, f) for w, f in sorted(v)] for ep, v in sorted(theo_tap.items())]
            for v in hang:
                rng.shuffle(v)
            lay = []
            while len(lay) < args.n_mau and any(hang):
                for v in hang:
                    if v and len(lay) < args.n_mau:
                        lay.append(v.pop())
            chon += [(w, bo, ep, f) for w, ep, f in lay]
            print(f"  mẫu giọng {ten + ('/' + bo if bo else ''):26s}: {len(lay)} clip từ {len(theo_tap)} tập"
                  + ("  (trang_thai = bo: chỉ dùng để nhận diện, không lấy dữ liệu)"
                     if giong[ten]["trang_thai"].strip() == "bo" else ""))
        thu_muc_mau = out / "mau_giong" / ten
        thu_muc_mau.mkdir(parents=True, exist_ok=True)
        ten_chon = {w.name for w, *_ in chon}
        for cu in thu_muc_mau.glob("*.wav"):        # clip của lần chọn trước không còn trong lựa chọn
            if cu.name not in ten_chon:
                cu.unlink()
        for w, *_ in chon:
            if not (thu_muc_mau / w.name).exists():
                shutil.copy2(w, thu_muc_mau / w.name)
        with (thu_muc_mau / "_nguon.tsv").open("w", encoding="utf-8", newline="\n") as fh:
            fh.write("file\tbo_thu\tepisode\tfile_id\n")
            for w, bo, ep, f in sorted(chon, key=lambda c: c[0].name):
                fh.write(f"{w.name}\t{bo}\t{ep}\t{f}\n")
        mau_nghe += [(ten, bo, w.name) for w, bo, _, _ in sorted(chon, key=lambda c: (c[1], c[0].name))]
    mb_mau = sum(f.stat().st_size for f in (out / "mau_giong").rglob("*.wav")) / 2**20

    # bảng nghe xác nhận clip mẫu: giữ ô đã điền của lần chạy trước
    p_nghe = out / "mau_giong" / "_nghe.csv"
    da_nghe = {}
    if p_nghe.is_file():
        with p_nghe.open(encoding="utf-8-sig", newline="") as fh:
            da_nghe = {(r["giong"], r["file"]): r for r in csv.DictReader(fh)}
    try:
        with p_nghe.open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["stt", "giong", "bo_thu", "file", "ket_qua", "ghi_chu"])
            for k, (ten, bo, f) in enumerate(mau_nghe, 1):
                cu = da_nghe.get((ten, f), {})
                w.writerow([k, ten, bo, f, cu.get("ket_qua", ""), cu.get("ghi_chu", "")])
    except PermissionError:
        sys.exit(f"[LỖI] không ghi được {p_nghe} — đóng file trong Excel rồi chạy lại")
    n_khac = sum(1 for (t, f), r in da_nghe.items() if r.get("ket_qua", "").strip().lower() == "khac"
                 and f in {x[2] for x in mau_nghe if x[0] == t})
    print(f"  bảng nghe xác nhận clip mẫu: {p_nghe} ({len(mau_nghe)} clip, đã đánh dấu khac: {n_khac})")

    # ---- 3. câu test cố định: không mẫu mới nào trùng nội dung được vào train/val ----
    with open(args.test_sach, encoding="utf-8", newline="") as fh:
        test_sach = [(r["id"], r["ten"], r["text_raw"]) for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)]
    test = list(test_sach)
    if Path(args.kiem_tra).is_file():
        with open(args.kiem_tra, encoding="utf-8-sig", newline="") as fh:
            test += [(r["id"], r["giong"], r["van_ban_dung"]) for r in csv.DictReader(fh)
                     if r["van_ban_dung"].strip() and r["van_ban_dung"].strip() != r["asr"].strip()]
    thieu_vt = sorted({i for i, _, _ in test if i not in vi_tri})
    if thieu_vt:
        sys.exit(f"[LỖI] không tìm thấy vị trí trong file gốc của câu test: {thieu_vt[:5]}")
    with (out / "test_loai_tru.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("id\tten\ttext_raw\tfile_id\tstart\tend\n")
        for i, t, v in test:
            fid, a, b = vi_tri[i]
            fh.write(f"{i}\t{t}\t{v}\t{fid}\t{a:.3f}\t{b:.3f}\n")
    print(f"  câu test cố định cần loại trừ: {len(test)} dòng (văn bản + vị trí trong file gốc) -> {out}/test_loai_tru.tsv")

    # ---- 4. clip của câu test cho Whisper-large-v3 (cùng định dạng data/Processed để asr_processed.py chạy thẳng) ----
    theo_giong = defaultdict(list)
    for i, t, _ in test_sach:
        theo_giong[t].append(i)
    for t, ids in sorted(theo_giong.items()):
        thu_muc = out / "test_asr" / giong[t]["phong_cach"] / t
        (thu_muc / "wavs").mkdir(parents=True, exist_ok=True)
        dong = []
        for i in sorted(ids):
            src = processed / giong[t]["phong_cach"] / t / "wavs" / f"{i}.wav"
            dst = thu_muc / "wavs" / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
            dong.append(f"{src.name},active,{sf.info(dst).duration:.3f}\n")
        (thu_muc / "clips.csv").write_text("file,status,duration\n" + "".join(dong), encoding="utf-8", newline="\n")
    mb_test = sum(f.stat().st_size for f in (out / "test_asr").rglob("*.wav")) / 2**20
    print(f"  clip câu test cho Whisper-large-v3: {len(test_sach)} -> {out}/test_asr/ ({mb_test:.0f} MB)")
    print(f"\n[XONG] {out}/manifest.tsv, {out}/mau_giong/ ({mb_mau:.0f} MB), {out}/test_loai_tru.tsv, {out}/test_asr/")


if __name__ == "__main__":
    main()
