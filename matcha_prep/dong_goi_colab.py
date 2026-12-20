#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đóng gói mọi thứ do_de_cuong.sh cần để sinh + đo theo đề cương trên Google Colab, thành MỘT file zip để tải lên Drive.
Chạy trên máy này bằng môi trường có torch + lightning (conda env matcha_demo):

  /c/Users/taith/anaconda3/envs/matcha_demo/python.exe matcha_prep/dong_goi_colab.py
  /c/Users/taith/anaconda3/envs/matcha_demo/python.exe matcha_prep/dong_goi_colab.py --giai-doan-a     # gói giai đoạn A

Kết quả trong --out (mặc định e:/Research/Final/_colab):
  colab_de_cuong.zip        giải nén vào /content/dc trên Colab, gồm:
      matcha_prep/          do_de_cuong.py/.sh, danh_gia.py, kiem_tra_da_giong.py, speakers.tsv, requirements_colab.txt,
                            phan_tich_sau.py, chot_phuong_an.py, do_chot_phuong_an.sh, bo_thu.tsv
      pipeline/             _asr.py, p4_filter.py, p5_build.py (chuẩn hóa văn bản và ASR dùng chung với danh_gia.py)
      _demo_moi/            cây mã Matcha (matcha/, tools_vi/, configs/) đang dùng cho demo: có sửa đổi A, B, C
      runs/...              checkpoint đã bỏ trạng thái optimizer (suy luận không cần; ~85 MB thay vì ~256 MB mỗi file)
      Matcha-TTS/data/da_giong_v2b/   metadata.tsv, filelists/val.txt, wav của các câu val thuộc --ids và audio mẫu
      data/matcha/ct/speakers_colab.tsv   speakers_demo_ct.tsv với audio_mau đổi sang /content/dc/Matcha-TTS/...
      data/matcha/ct/speakers_colab_uv1.tsv, _uv2.tsv   2 bộ audio mẫu ứng viên (do_chot_phuong_an.sh), clip kèm trong gói
  do_de_cuong_colab.ipynb   notebook chạy trên Colab (bản sao của matcha_prep/do_de_cuong_colab.ipynb)
--giai-doan-a (docs/KE_HOACH_KHOA_LUAN.md mục 3.7; mặc định chỉ checkpoint v1 ct_abc 19999) gói thêm: do_giai_doan_a.sh,
  giai_doan_a.py, trang_nghe.py; data/matcha/val_ngan/ (100 đoạn); data/matcha/giai_doan_a/the_2a.tsv và
  cau_tieng_anh.tsv (câu bỏ khỏi số đo, sửa 25/11/2026); HiFi-GAN tinh chỉnh
  runs/hifigan_ft/g_00050000; audio mẫu hong_nhung 001414 và data/matcha/ct/speakers_colab_hn1414.tsv.
"""
import argparse
import csv
import io
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GOC_COLAB = "/content/dc"
CKPT_V1 = "runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt"
HIFI_FT = "runs/hifigan_ft/g_00050000"
CKPT_MAC_DINH = ["runs/matcha_ct_a/checkpoints/ct_a_step=009999.ckpt",
                 "runs/matcha_ct_abc/checkpoints/ct_abc_step=009999.ckpt",
                 "runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt"]


def rut_gon_ckpt(path: Path) -> bytes:
    """Checkpoint Lightning bỏ optimizer_states và lr_schedulers (load_from_checkpoint để suy luận không cần)."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "state_dict" not in ck:
        raise ValueError(f"{path}: không có state_dict")
    for k in ("optimizer_states", "lr_schedulers"):
        ck.pop(k, None)
    buf = io.BytesIO()
    torch.save(ck, buf)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "_colab"))
    ap.add_argument("--matcha", default="E:/Research/Matcha-TTS", help="Thư mục gốc chứa data/da_giong_v2b")
    ap.add_argument("--ids", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--ckpt", nargs="+", default=None,
                    help="Đường dẫn tính từ thư mục gốc dự án (mặc định ct_a 9999, ct_abc 9999, ct_abc 19999; với "
                         "--giai-doan-a chỉ ct_abc 19999)")
    ap.add_argument("--giai-doan-a", action="store_true",
                    help="Gói thêm những gì do_giai_doan_a.sh cần (val ngắn, thẻ 2a, HiFi-GAN tinh chỉnh, audio mẫu 001414)")
    ap.add_argument("--speakers-demo", default=str(ROOT / "data/matcha/ct/speakers_demo_ct.tsv"))
    ap.add_argument("--giu-optimizer", action="store_true", help="Không rút gọn checkpoint")
    args = ap.parse_args()
    if args.ckpt is None:
        args.ckpt = [CKPT_V1] if args.giai_doan_a else CKPT_MAC_DINH

    matcha = Path(args.matcha)
    ds = matcha / "data" / "da_giong_v2b"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    zpath = out / "colab_de_cuong.zip"

    files = {}                                           # tên trong zip -> đường dẫn nguồn
    for f in ["do_de_cuong.py", "do_de_cuong.sh", "danh_gia.py", "kiem_tra_da_giong.py", "speakers.tsv",
              "requirements_colab.txt", "phan_tich_sau.py", "chot_phuong_an.py", "do_chot_phuong_an.sh", "bo_thu.tsv",
              "giai_doan_a.py", "trang_nghe.py", "do_giai_doan_a.sh"]:
        files[f"matcha_prep/{f}"] = HERE / f
    for f in ["__init__.py", "_asr.py", "p4_filter.py", "p5_build.py"]:
        files[f"pipeline/{f}"] = ROOT / "pipeline" / f
    for thu_muc in ("matcha", "tools_vi", "configs"):   # không đi vào _demo_moi/data (liên kết tới dữ liệu thật), logs
        for p in sorted((ROOT / "_demo_moi" / thu_muc).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyd", ".so"):
                files[p.relative_to(ROOT).as_posix()] = p
    files["Matcha-TTS/data/da_giong_v2b/metadata.tsv"] = ds / "metadata.tsv"
    files["Matcha-TTS/data/da_giong_v2b/filelists/val.txt"] = ds / "filelists" / "val.txt"

    n_val = 0
    for line in (ds / "filelists" / "val.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        wav, spk = line.split("|")[:2]
        if int(spk) in args.ids:
            files[f"Matcha-TTS/{wav}"] = matcha / wav          # wav = data/da_giong_v2b/wavs/<phong cách>/<tên>/x.wav
            n_val += 1

    tien_to = str(matcha).replace("\\", "/").rstrip("/")
    with open(args.speakers_demo, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    for r in rows:
        am = (r.get("audio_mau") or "").replace("\\", "/")
        if int(r["id"]) in args.ids:
            if not am.startswith(tien_to + "/"):
                sys.exit(f"[LỖI] audio mẫu giọng {r['id']} không nằm dưới {tien_to}: {am}")
            files["Matcha-TTS/" + am[len(tien_to) + 1:]] = Path(am)
        if am.startswith(tien_to + "/"):
            r["audio_mau"] = f"{GOC_COLAB}/Matcha-TTS/" + am[len(tien_to) + 1:]
    def tsv(rs):
        b = io.StringIO()
        w = csv.DictWriter(b, fieldnames=list(rs[0].keys()), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rs)
        return b.getvalue()
    sp = tsv(rows)

    # audio mẫu ứng viên cho do_chot_phuong_an.sh (cùng cách chọn với "chot_phuong_an.py ung-vien")
    from chot_phuong_an import chon_ung_vien, doc_bo_thu, doc_tsv, duong_wav
    uv = chon_ung_vien(doc_tsv(ds / "metadata.tsv"), doc_bo_thu(HERE / "bo_thu.tsv"), rows, args.ids)
    pc = {r["ten"]: r["phong_cach"] for r in rows}
    ten_of = {int(r["id"]): r["ten"] for r in rows}
    ds_rel = ds.relative_to(matcha).as_posix()
    sp_uv = {}
    for k, ch in uv.items():
        rs = [dict(r) for r in rows]
        for r in rs:
            s = int(r["id"])
            if s in ch:
                rel = duong_wav(ds_rel, pc, ten_of[s], ch[s][0])
                files[f"Matcha-TTS/{rel}"] = matcha / rel
                r["audio_mau"] = f"{GOC_COLAB}/Matcha-TTS/{rel}"
        sp_uv[k] = tsv(rs)
        print(f"[{k}] " + ", ".join(f"{ten_of[s]} {i} ({n})" for s, (i, n) in ch.items()))

    sp_hn = None
    if args.giai_doan_a:
        for p in sorted((ROOT / "data/matcha/val_ngan").rglob("*")):
            if p.is_file():
                files[p.relative_to(ROOT).as_posix()] = p
        files["data/matcha/giai_doan_a/the_2a.tsv"] = ROOT / "data/matcha/giai_doan_a/the_2a.tsv"
        files["data/matcha/giai_doan_a/cau_tieng_anh.tsv"] = ROOT / "data/matcha/giai_doan_a/cau_tieng_anh.tsv"
        files[HIFI_FT] = ROOT / HIFI_FT
        with open(ROOT / "data/matcha/ct/speakers_hn1414.tsv", encoding="utf-8", newline="") as fh:
            rows_hn = list(csv.DictReader(fh, delimiter="\t"))
        for r in rows_hn:
            am = (r.get("audio_mau") or "").replace("\\", "/")
            if am.startswith(tien_to + "/"):
                if int(r["id"]) in args.ids:
                    files["Matcha-TTS/" + am[len(tien_to) + 1:]] = Path(am)
                r["audio_mau"] = f"{GOC_COLAB}/Matcha-TTS/" + am[len(tien_to) + 1:]
        sp_hn = tsv(rows_hn)
        print("[GIAI ĐOẠN A] val ngắn, thẻ 2a, HiFi-GAN tinh chỉnh, speakers_colab_hn1414.tsv")

    thieu = [str(p) for p in files.values() if not Path(p).is_file()]
    thieu += [c for c in args.ckpt if not (ROOT / c).is_file()]
    if thieu:
        sys.exit(f"[LỖI] thiếu {len(thieu)} file: {thieu[:5]}")

    print(f"[GÓI] {len(files)} file ({n_val} câu val của giọng {args.ids}), {len(args.ckpt)} checkpoint -> {zpath}")
    with zipfile.ZipFile(zpath, "w") as z:
        for ten, src in files.items():
            nen = zipfile.ZIP_STORED if src.suffix == ".wav" else zipfile.ZIP_DEFLATED
            z.write(src, ten, compress_type=nen)
        z.writestr("data/matcha/ct/speakers_colab.tsv", sp, compress_type=zipfile.ZIP_DEFLATED)
        for k, t in sp_uv.items():
            z.writestr(f"data/matcha/ct/speakers_colab_{k}.tsv", t, compress_type=zipfile.ZIP_DEFLATED)
        if sp_hn is not None:
            z.writestr("data/matcha/ct/speakers_colab_hn1414.tsv", sp_hn, compress_type=zipfile.ZIP_DEFLATED)
        for c in args.ckpt:
            src = ROOT / c
            if args.giu_optimizer:
                z.write(src, c, compress_type=zipfile.ZIP_STORED)
                print(f"  {c}: {src.stat().st_size / 2**20:.0f} MB (giữ nguyên)")
            else:
                b = rut_gon_ckpt(src)
                z.writestr(c, b, compress_type=zipfile.ZIP_STORED)
                print(f"  {c}: {src.stat().st_size / 2**20:.0f} MB -> {len(b) / 2**20:.0f} MB")
    nb = HERE / "do_de_cuong_colab.ipynb"
    (out / nb.name).write_bytes(nb.read_bytes())
    print(f"[XONG] {zpath} ({zpath.stat().st_size / 2**20:.0f} MB) và {out / nb.name}\n"
          f"Tải CẢ HAI file lên Google Drive, thư mục My Drive/colab_de_cuong/, rồi mở notebook bằng Google Colaboratory.")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    main()
