#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đóng gói mọi thứ do_day_du.sh cần (đo đầy đủ chỉ số đề cương, chế độ chọn giọng: ba bản đối chứng + bản demo;
docs/KE_HOACH_KHOA_LUAN.md mục 4) để sinh và chấm trên Google Colab, thành MỘT file zip. Chạy trên máy này bằng env
matcha_demo (cần torch để rút gọn checkpoint):

  /c/Users/taith/anaconda3/envs/matcha_demo/python.exe matcha_prep/dong_goi_colab_day_du.py

Kết quả trong --out (mặc định e:/Research/Final/_colab):
  colab_day_du.zip         giải nén vào /content/ct trên Colab; cùng bố cục với thư mục dự án:
      matcha_prep/         do_day_du.sh, so_doi_chung.py, chon_moc_ct_moi.py, danh_gia.py, do_de_cuong.py,
                           kiem_tra_da_giong.py, speakers.tsv, requirements_colab.txt
      pipeline/            _asr.py, p4_filter.py, p5_build.py
      _demo_moi/           matcha/, tools_vi/, configs/ (không gói data/, logs/)
      runs/...             ct_moi_doi_chung, ct_moi_a, ct_moi ở mốc 29 999 (đã bỏ trạng thái optimizer) và bộ sinh
                           HiFi-GAN ft020k (runs/hifigan_c12/g_00020000)
      data/matcha/clean12/ metadata.tsv, filelists/val.txt, filelists/du_an.txt; wav của 399 câu val, 30 câu dựng tâm và
                           60 câu học phong cách mỗi giọng (chon_moc_ct_moi.cau_tam, cau_pc), audio mẫu cố định của 12 giọng
      data/matcha/clean12_kiem/  metadata.tsv và filelists/val_kiem.txt, NẾU đã có (sau kiểm lời tay, dung_val_kiem.py)
      do_rtf_cpu/rtf_cpu.tsv     NẾU đã đo RTF trên CPU ở máy nhà (do_rtf_cpu.py): ghép vào bảng đề cương
  do_day_du_colab.ipynb    notebook chạy trên Colab (bản sao của matcha_prep/do_day_du_colab.ipynb)
Tải CẢ HAI file lên Google Drive, thư mục My Drive/colab_doi_chung/ (cùng thư mục lần đo đối chứng, để dùng lại audio đã
sinh), rồi mở notebook bằng Google Colaboratory.
"""
import argparse
import csv
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from chon_moc_ct_moi import cau_pc, cau_tam  # noqa: E402

C12 = "data/matcha/clean12"
KIEM = "data/matcha/clean12_kiem"
IDS = range(50, 62)
CKPTS = ["runs/matcha_ct_moi_doi_chung/checkpoints/ct_moi_doi_chung_step=029999.ckpt",
         "runs/matcha_ct_moi_a/checkpoints/ct_moi_a_step=029999.ckpt",
         "runs/matcha_ct_moi/checkpoints/ct_moi_step=029999.ckpt"]
VOC_FT = "runs/hifigan_c12/g_00020000"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "_colab"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    zpath = out / "colab_day_du.zip"

    files = {}                                           # tên trong zip -> đường dẫn nguồn
    for f in ["do_day_du.sh", "so_doi_chung.py", "chon_moc_ct_moi.py", "danh_gia.py", "do_de_cuong.py",
              "kiem_tra_da_giong.py", "speakers.tsv", "requirements_colab.txt"]:
        files[f"matcha_prep/{f}"] = HERE / f
    for f in ["__init__.py", "_asr.py", "p4_filter.py", "p5_build.py"]:
        files[f"pipeline/{f}"] = ROOT / "pipeline" / f
    for thu_muc in ("matcha", "tools_vi", "configs"):    # không đi vào _demo_moi/data: đó là liên kết tới dữ liệu thật
        for p in sorted((ROOT / "_demo_moi" / thu_muc).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyd", ".so"):
                files[p.relative_to(ROOT).as_posix()] = p
    for f in ["metadata.tsv", "filelists/val.txt", "filelists/du_an.txt"]:
        files[f"{C12}/{f}"] = ROOT / C12 / f
    files[VOC_FT] = ROOT / VOC_FT
    co_kiem = (ROOT / KIEM / "metadata.tsv").is_file() and (ROOT / KIEM / "filelists/val_kiem.txt").is_file()
    if co_kiem:
        for f in ["metadata.tsv", "filelists/val_kiem.txt"]:
            files[f"{KIEM}/{f}"] = ROOT / KIEM / f
    co_rtf = (ROOT / "do_rtf_cpu/rtf_cpu.tsv").is_file()
    if co_rtf:
        files["do_rtf_cpu/rtf_cpu.tsv"] = ROOT / "do_rtf_cpu/rtf_cpu.tsv"

    def them_wav(rel: str) -> None:                      # rel = data/clean12/wavs/...
        duoi = rel.split("/wavs/", 1)[1]
        files[f"{C12}/wavs/{duoi}"] = ROOT / C12 / "wavs" / duoi

    val = [d for d in (ROOT / C12 / "filelists/val.txt").read_text(encoding="utf-8").splitlines() if d.strip()]
    du_an = (ROOT / C12 / "filelists/du_an.txt").read_text(encoding="utf-8").splitlines()
    tam, pc = cau_tam(du_an), cau_pc(du_an)
    for d in val + tam + pc:
        them_wav(d.split("|", 1)[0])
    with open(HERE / "speakers.tsv", encoding="utf-8", newline="") as fh:
        am = {int(r["id"]): (r.get("audio_mau") or "").strip() for r in csv.DictReader(fh, delimiter="\t")}
    thieu_am = [s for s in IDS if not am.get(s, "").startswith("data/clean12/wavs/")]
    if thieu_am:
        sys.exit(f"[LỖI] speakers.tsv: giọng {thieu_am} chưa có audio mẫu trong data/clean12/wavs/")
    for s in IDS:
        them_wav(am[s])

    thieu = [str(p) for p in files.values() if not Path(p).is_file()]
    thieu += [c for c in CKPTS if not (ROOT / c).is_file()]
    if thieu:
        sys.exit(f"[LỖI] thiếu {len(thieu)} file: {thieu[:5]}")
    n_wav = sum(1 for t in files if t.endswith(".wav"))
    print(f"[GÓI] {len(files)} file ({n_wav} wav: val {len(val)}, dựng tâm {len(tam)}, học phong cách {len(pc)}, audio mẫu "
          f"{len(IDS)}), {len(CKPTS)} checkpoint + vocoder ft020k; lời kiểm tay: {'có' if co_kiem else 'chưa có'}; "
          f"RTF CPU: {'có' if co_rtf else 'chưa có'} -> {zpath}")

    from dong_goi_colab import rut_gon_ckpt
    with zipfile.ZipFile(zpath, "w") as z:
        for ten, src in files.items():
            nen = zipfile.ZIP_STORED if src.suffix == ".wav" or ten == VOC_FT else zipfile.ZIP_DEFLATED
            z.write(src, ten, compress_type=nen)
        for c in CKPTS:
            b = rut_gon_ckpt(ROOT / c)
            z.writestr(c, b, compress_type=zipfile.ZIP_STORED)
            print(f"  {c}: {(ROOT / c).stat().st_size / 2**20:.0f} MB -> {len(b) / 2**20:.0f} MB")
    nb = HERE / "do_day_du_colab.ipynb"
    (out / nb.name).write_bytes(nb.read_bytes())
    print(f"[XONG] {zpath} ({zpath.stat().st_size / 2**20:.0f} MB) và {out / nb.name}\n"
          f"Tải CẢ HAI file lên Google Drive, thư mục My Drive/colab_doi_chung/, rồi mở notebook bằng Google Colaboratory.")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    main()
