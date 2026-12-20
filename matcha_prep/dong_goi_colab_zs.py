#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đóng gói bước 3–4 của đo zero-shot mức 1 (matcha_prep/zs_muc1.py do, phan-tich; luật Z2 trong
docs/KE_HOACH_KHOA_LUAN.md mục 3.7) để chạy trên Google Colab khi GPU máy nhà không đủ bộ nhớ. Bước 1–2 (gan-nhat, sinh) đã
chạy ở máy nhà; Colab chỉ đo (ECAPA, WavLM-SV, PhoWhisper-medium) và phân tích, không sinh lại audio nào, nên số đo không phụ
thuộc thiết bị.

  python matcha_prep/dong_goi_colab_zs.py                  # mặc định ghi vào G:/My Drive/colab_zs_muc1 (Drive for desktop)
  python matcha_prep/dong_goi_colab_zs.py --out <thư mục>  # rồi tự tải hai file lên My Drive/<tên thư mục>/
  # Kiểm lại trên câu mới (luật Z2-2): thư mục kết quả khác, bỏ 25 câu đầu khi phân tích
  python matcha_prep/dong_goi_colab_zs.py --kq E:/Research/Final/do_zs_muc1_lai --out "G:/My Drive/colab_zs_muc1_lai" --bo-dau 25
  # Cổng G1 (H1, mục 3.8): đo kết quả của matcha_prep/zs_h1.py sinh
  python matcha_prep/dong_goi_colab_zs.py --kq E:/Research/Final/do_zs_h1 --out "G:/My Drive/colab_zs_h1" --trinh zs_h1.py
  # Bước 2 (ba thử nghiệm ngắn, mục 3.8.4): sau zs_buoc2.py sinh
  python matcha_prep/dong_goi_colab_zs.py --kq E:/Research/Final/do_zs_buoc2 --out "G:/My Drive/colab_zs_buoc2" --trinh zs_buoc2.py
  # Bước 3, H2 thử nhỏ (mục 3.8.4): sau zs_h2.py sinh (câu PAB-U: gói thêm wavs/test của các câu trong val_zs_nha.tsv)
  python matcha_prep/dong_goi_colab_zs.py --kq E:/Research/Final/do_zs_h2 --out "G:/My Drive/colab_zs_h2" --trinh zs_h2.py
  # Mốc tham chiếu (F5 tiếng Việt, mục 3.8.4): sau zs_tham_chieu.py chuan-bi; F5 sinh trên Colab
  python matcha_prep/dong_goi_colab_zs.py --kq E:/Research/Final/do_zs_tham_chieu --out "G:/My Drive/colab_zs_tham_chieu" --trinh zs_tham_chieu.py
  # G1 lần 2 (H1 buộc, mục 3.8.4): kết quả của zs_h1.py --lan2 sinh
  python matcha_prep/dong_goi_colab_zs.py --kq E:/Research/Final/do_zs_h1_buoc --out "G:/My Drive/colab_zs_h1_buoc" --trinh zs_h1.py
  # Vòng chẩn đoán sau bước 3 (mục 3.8.4): sau zs_chan_doan.py sinh (gồm cả thư mục da_gap/ của người đã gặp)
  python matcha_prep/dong_goi_colab_zs.py --kq E:/Research/Final/do_zs_chan_doan --out "G:/My Drive/colab_zs_chan_doan" --trinh zs_chan_doan.py
  # Bước Z3 (mục 3.8.4): sau zs_z3.py sinh --pha <vòng>; phân tích trên Colab theo luật của vòng đó
  python matcha_prep/dong_goi_colab_zs.py --kq E:/Research/Final/do_zs_z3 --out "G:/My Drive/colab_zs_z3" --trinh zs_z3.py --pha z3_0
Thư mục kết quả không có rieng/ (sinh với --rieng không kèm file) thì gói không có audio của Tài và lệnh trên Colab chạy
với --rieng rỗng. Thư mục trên Drive mà notebook đọc là My Drive/<tên thư mục --out>.

Ghi ra hai file:
  zs_muc1.zip          giải nén vào /content/Final trên Colab, gồm:
      matcha_prep/     zs_muc1.py, zs_tang1.py, danh_gia.py, kiem_tra_da_giong.py, requirements_colab.txt
      pipeline/        __init__.py, _asr.py, p4_filter.py, p5_build.py
      do_zs_muc1/      kết quả bước 1–2, trừ do/ (khóa của số đo gồm đường dẫn file nên đo lại trên Colab);
                       val_zs_nha.tsv đổi đường dẫn E:/Research/Final thành /content/Final
      data/matcha/pho_nen/wavs/val_zs/   câu nguồn audio mẫu (chọn bản của chon8 so với cả câu nguồn)
      zeroshot_nam.wav, zeroshot_nu.wav  audio của Tài (phần "rieng")
  zs_muc1_colab.ipynb  notebook: chạy lần lượt từng ô; kết quả ghi vào My Drive/colab_zs_muc1/ket_qua/
Chép bao_cao_muc1.md, tom_tat.json, nghe.html từ ket_qua về E:/Research/Final/do_zs_muc1/: trang nghe dùng đường dẫn tương
đối, cùng cấu trúc thư mục với máy nhà nên nghe được ngay.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GOC = "/content/Final"
MA = ["matcha_prep/zs_muc1.py", "matcha_prep/zs_h1.py", "matcha_prep/zs_tham_chieu.py", "matcha_prep/zs_buoc2.py", "matcha_prep/zs_h2.py",
      "matcha_prep/zs_chan_doan.py", "matcha_prep/zs_z3.py",
      "matcha_prep/zs_tang1.py",
      "matcha_prep/danh_gia.py",
      "matcha_prep/kiem_tra_da_giong.py", "matcha_prep/requirements_colab.txt", "pipeline/__init__.py", "pipeline/_asr.py",
      "pipeline/p4_filter.py", "pipeline/p5_build.py"]
TRINH = ("zs_muc1.py", "zs_h1.py", "zs_tham_chieu.py", "zs_buoc2.py", "zs_h2.py",   # Z2, G1, mốc F5, bước 2, bước 3 (3.8.4)
         "zs_chan_doan.py", "zs_z3.py")                                       # vòng chẩn đoán, bước Z3 (3.8.4)
PHA_Z3 = ("z3_0", "b1", "b2", "a1", "a2", "ghep")                             # vòng của zs_z3.py (--pha)
F5_GIT, F5_COMMIT = "https://github.com/nguyenthienhy/F5-TTS-Vietnamese", "e74db9d5a5e521bb930490e7cd7912438bf7ae84"
F5_REPO, F5_FILE = "hynt/F5-TTS-Vietnamese-ViVoice", ["model_last.pt", "config.json", "model_last_6000h.pt",
                                                     "config_6000h.json"]
RIENG = ["zeroshot_nam.wav", "zeroshot_nu.wav"]
VAL_ZS = "data/matcha/pho_nen/wavs/val_zs"


def o_md(*dong):
    return {"cell_type": "markdown", "metadata": {}, "source": "\n".join(dong)}


def o_ma(*dong):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": "\n".join(dong)}


def o_f5(ten_kq: str) -> list:
    """Ô của mốc tham chiếu: venv F5 riêng (Python 3.10, torch 2.4.0 như README của tác giả, mã ghim commit), tải hai
    checkpoint, sinh bằng F5 (matcha_prep/zs_tham_chieu.py sinh). Venv đo (ô 3) dựng sau, không lẫn thư viện."""
    tai = "; ".join(f"print(hf_hub_download('{F5_REPO}', '{f}', local_dir='/content/f5vi'))" for f in F5_FILE)
    return [
        o_md("## 2a. Môi trường F5-TTS tiếng Việt (venv riêng) và tải hai checkpoint (khoảng 10 phút)", "",
             f"Mã F5 ghim commit `{F5_COMMIT[:7]}` của {F5_GIT}. Checkpoint {F5_REPO} (CC-BY-NC-SA-4.0), chỉ để đo mốc."),
        o_ma("%%bash", "set -e", "export MPLBACKEND=Agg", "unset PYTHONPATH",
             "pip install -q uv",
             "rm -rf /content/venv_f5 /content/F5-TTS-Vietnamese",
             f"git clone -q {F5_GIT} /content/F5-TTS-Vietnamese",
             f"cd /content/F5-TTS-Vietnamese && git checkout -q {F5_COMMIT} && git log -1 --format='mã F5: %H %cd'",
             "uv venv -q --seed --python 3.10 /content/venv_f5",
             "uv pip install -q --python /content/venv_f5/bin/python torch==2.4.0 torchaudio==2.4.0 "
             "--index-url https://download.pytorch.org/whl/cu124",
             "uv pip install -q --python /content/venv_f5/bin/python -e /content/F5-TTS-Vietnamese",
             "/content/venv_f5/bin/python -c \"import torch, f5_tts; print('torch', torch.__version__, '| GPU:', "
             "torch.cuda.get_device_name(0))\"",
             f"/content/venv_f5/bin/python -c \"from huggingface_hub import hf_hub_download; {tai}\"",
             "ls -la /content/f5vi"),
        o_md("## 2b. Sinh bằng F5 (khoảng 40–70 phút: 125 câu x 4 cách)", "",
             "Hai cách của luật (audio mẫu ≤ 10 s) chạy trước. Lỗi giữa chừng trong cùng phiên thì chạy lại ô này: câu đã "
             "sinh được bỏ qua. Phiên bị ngắt hẳn (mất /content) thì chạy lại từ ô 1. Dòng cuối phải là `[XONG] sinh F5`."),
        o_ma("%%bash", "set -e", "export MPLBACKEND=Agg", "unset PYTHONPATH", f"cd {GOC}",
             f"/content/venv_f5/bin/python matcha_prep/zs_tham_chieu.py sinh --out {GOC}/{ten_kq} --f5-dir /content/f5vi"),
    ]


def notebook(ten_kq: str, ten_drive: str, co_rieng: bool, bo_dau: int, trinh: str = "zs_muc1.py", pha: str = "") -> dict:
    drive_dir = f"/content/drive/MyDrive/{ten_drive}"
    rieng = f"--rieng {GOC}/zeroshot_nam.wav {GOC}/zeroshot_nu.wav" if co_rieng else "--rieng"
    lenh = f"/content/venv/bin/python matcha_prep/{trinh} {{}} --out {GOC}/{ten_kq} {rieng}"
    dau_bash = ["%%bash", "set -e", "export MPLBACKEND=Agg", "unset PYTHONPATH", f"cd {GOC}"]
    lan2 = trinh == "zs_h1.py" and "buoc" in ten_kq          # G1 lần 2, H1 buộc (zs_h1.py --lan2, mục 3.8.4)
    if trinh == "zs_tham_chieu.py":
        tieu_de = "Mốc tham chiếu zero-shot: sinh bằng F5-TTS tiếng Việt rồi đo (mục 3.8.4)"
    elif trinh == "zs_h2.py":
        tieu_de = ("Bước 3, H2 thử nhỏ: V (PhoAudiobook + viVoice) so với mô hình nền 400k, 25 người chưa gặp, đo trên Colab "
                   "(mục 3.8.4)")
    elif trinh == "zs_buoc2.py":
        tieu_de = "Bước 2: ba thử nghiệm ngắn (mốc 20k) so với mô hình nền, đo trên Colab (mục 3.8.4)"
    elif trinh == "zs_chan_doan.py":
        tieu_de = ("Vòng chẩn đoán sau bước 3: cách sinh, dấu vết giọng máy, người đã gặp và chưa gặp, đo trên Colab "
                   "(mục 3.8.4)")
    elif trinh == "zs_z3.py":
        tieu_de = f"Bước Z3, vòng {pha}: đo trên Colab và phân tích theo luật của vòng (mục 3.8.4)"
    elif trinh == "zs_h1.py":
        tieu_de = ("Cổng G1 lần 2 (H1 buộc, mục 3.8.4)" if lan2 else "Cổng G1 (H1, mục 3.8)") + ": đo trên Colab"
    else:
        tieu_de = "Zero-shot mức 1 (luật Z2): " + ("kiểm lại trên câu mới (luật Z2-2)" if bo_dau else "bước 3–4 trên Colab")
    o = [
        o_md(f"# {tieu_de}",
             "",
             f"Đo (`{trinh} do`) và phân tích (`{trinh} phan-tich`) các file đã sinh ở máy nhà. Không sinh lại audio.",
             "",
             f"Chuẩn bị: thư mục **My Drive/{ten_drive}/** có `zs_muc1.zip` (tạo bằng `matcha_prep/dong_goi_colab_zs.py`).",
             "Runtime phải là GPU: *Runtime → Change runtime type → T4 GPU*. Chạy lần lượt từng ô từ trên xuống.",
             "Phiên bị ngắt thì chạy lại từ ô 1."),
        o_md("## 1. Kiểm tra GPU"),
        o_ma("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        o_md("## 2. Gắn Drive, giải nén gói"),
        o_ma("from google.colab import drive",
             "drive.mount('/content/drive')",
             "import os",
             f"DRIVE = '{drive_dir}'",
             "assert os.path.isfile(f'{DRIVE}/zs_muc1.zip'), f'Chưa thấy zs_muc1.zip trong {DRIVE}'",
             f"!rm -rf {GOC} && mkdir -p {GOC} && cp \"{{DRIVE}}/zs_muc1.zip\" /content/ && "
             f"unzip -q -o /content/zs_muc1.zip -d {GOC}",
             f"!echo \"wav: $(find {GOC} -name '*.wav' | wc -l)\" && grep -c '{GOC}/data' {GOC}/{ten_kq}/val_zs_nha.tsv"),
        *(o_f5(ten_kq) if trinh == "zs_tham_chieu.py" else []),
        o_md("## 3. Môi trường: Python 3.10 + torch 2.4.1 như các lần Colab trước (khoảng 5 phút)"),
        o_ma("%%bash", "set -e", "unset PYTHONPATH",
             "pip install -q uv",
             "rm -rf /content/venv",
             "uv venv -q --seed --python 3.10 /content/venv",
             "uv pip install -q --python /content/venv/bin/python torch==2.4.1 torchaudio==2.4.1 "
             "--index-url https://download.pytorch.org/whl/cu124",
             f"uv pip install -q --python /content/venv/bin/python -r {GOC}/matcha_prep/requirements_colab.txt",
             "/content/venv/bin/python -c \"import torch, transformers, speechbrain, parselmouth; "
             "print('torch', torch.__version__, '| transformers', transformers.__version__, '| GPU:', "
             "torch.cuda.get_device_name(0))\""),
        o_md("## 4. Đo: ECAPA mọi file, WavLM-SV " + ("mọi file" if trinh in ("zs_tham_chieu.py", "zs_buoc2.py", "zs_h2.py",
                                                                  "zs_chan_doan.py", "zs_z3.py")
                                                    else "khi có bản ứng viên")
             + ", CER bằng PhoWhisper-medium (" + ("khoảng 30–50 phút" if trinh == "zs_chan_doan.py" else
                                                   "khoảng 10–30 phút; file đã đo ở vòng trước được dùng lại"
                                                   if trinh == "zs_z3.py" else
                                                   "khoảng 10–20 phút") + ")",
             "",
             "Dòng cuối phải là `[XONG] đo`."),
        o_ma(*dau_bash, lenh.format("do --gpu")),
        o_md("## 5. Phân tích theo luật " + ("mốc tham chiếu" if trinh == "zs_tham_chieu.py" else
                                             "bước 2" if trinh == "zs_buoc2.py" else
                                             "bước 3 (H2)" if trinh == "zs_h2.py" else
                                             "vòng chẩn đoán (câu 1–3)" if trinh == "zs_chan_doan.py" else
                                             f"bước Z3, vòng {pha}" if trinh == "zs_z3.py" else
                                             ("G1 lần 2" if lan2 else "G1") if trinh == "zs_h1.py" else
                                             ("Z2-2, bỏ " + str(bo_dau) + " câu đầu đã dùng ở lượt đầu" if bo_dau else "Z2"))
             + " (dưới 1 phút)"),
        o_ma(*dau_bash, lenh.format("phan-tich" + (f" --bo-dau {bo_dau}" if bo_dau else "")
                                    + (f" --pha {pha}" if trinh == "zs_z3.py" else ""))),
        o_md("## 6. Lưu kết quả về Drive",
             "",
             f"Chép `bao_cao_*.md`, `tom_tat.json`, `nghe.html` từ **My Drive/{ten_drive}/ket_qua/** về",
             f"`E:\\Research\\Final\\{ten_kq}\\` ở máy nhà."),
        o_ma("%%bash", "set -e",
             f"KQ={drive_dir}/ket_qua",
             "mkdir -p \"$KQ\"",
             f"cd {GOC}/{ten_kq}",
             "cp bao_cao_*.md tom_tat*.json nghe.html \"$KQ/\"",
             "cp do/dac_trung.jsonl \"$KQ/dac_trung_colab.jsonl\"",
             *(["cp sinh_f5.json goi_y_f5.tsv \"$KQ/\"",
                "(cd val_zs && zip -qr \"$KQ/f5vi_wav.zip\" f5vi_* _audio_mau_f5)"] if trinh == "zs_tham_chieu.py" else []),
             "ls -la \"$KQ\""),
    ]
    return {"cells": o, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                     "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                     "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="G:/My Drive/colab_zs_muc1", help="Thư mục ghi zs_muc1.zip và notebook")
    ap.add_argument("--kq", default=str(ROOT / "do_zs_muc1"), help="Thư mục kết quả bước 1–2 (zs_muc1.py --out)")
    ap.add_argument("--trinh", choices=TRINH, default="zs_muc1.py",
                    help="Driver đo chạy trên Colab: zs_muc1.py (Z2) hoặc zs_h1.py (cổng G1, cần dieu_kien.json trong --kq)")
    ap.add_argument("--pha", choices=PHA_Z3, default=None, help="zs_z3.py: vòng phân tích trên Colab (bắt buộc với zs_z3.py)")
    ap.add_argument("--bo-dau", type=int, default=0,
                    help="phan-tich trên Colab bỏ N câu đầu (kiểm lại trên câu mới, luật Z2-2: 25)")
    a = ap.parse_args()
    if (a.trinh == "zs_z3.py") != (a.pha is not None):
        ap.error("--pha dùng (và bắt buộc) đúng khi --trinh zs_z3.py")
    kq = Path(a.kq).resolve()
    if kq.parent != ROOT:
        sys.exit(f"[LỖI] --kq phải là thư mục ngay trong {ROOT} (đường dẫn tương đối trong trang nghe phải giữ nguyên)")
    co_rieng = (kq / "rieng" / "cap.tsv").is_file()
    rieng_wav = RIENG if co_rieng else []
    thieu = [p for p in MA + rieng_wav if not (ROOT / p).is_file()]
    thieu += [str(kq / "val_zs" / "cap.tsv")] if not (kq / "val_zs" / "cap.tsv").is_file() else []
    thieu += [str(kq / "val_zs_nha.tsv")] if not (kq / "val_zs_nha.tsv").is_file() else []
    wav_vz = sorted((ROOT / VAL_ZS).glob("*.wav"))
    if not wav_vz:
        thieu.append(str(ROOT / VAL_ZS))
    if thieu:
        sys.exit(f"[LỖI] thiếu: {thieu}. Bước 2 (zs_muc1.py sinh) đã chạy xong chưa?")
    out = Path(a.out)
    if not out.parent.is_dir():
        sys.exit(f"[LỖI] không thấy {out.parent} (Google Drive for desktop chưa chạy?). Dùng --out <thư mục khác> rồi tự "
                 f"tải lên My Drive/{out.name}/")
    out.mkdir(parents=True, exist_ok=True)
    zip_path, tmp = out / "zs_muc1.zip", out / "zs_muc1.zip.tmp"
    n, byte = 0, 0

    def them(z, f: Path, ten: str):
        nonlocal n, byte
        z.write(f, ten, compress_type=zipfile.ZIP_STORED if f.suffix == ".wav" else zipfile.ZIP_DEFLATED)
        n, byte = n + 1, byte + f.stat().st_size

    with zipfile.ZipFile(tmp, "w") as z:
        for p in MA + rieng_wav:
            them(z, ROOT / p, p)
        for f in sorted(kq.rglob("*")):
            rel = f.relative_to(kq)
            if not f.is_file() or rel.parts[0] == "do":
                continue
            ten = f"{kq.name}/{rel.as_posix()}"
            if rel.as_posix() == "val_zs_nha.tsv":
                txt = f.read_text(encoding="utf-8").replace(ROOT.as_posix(), GOC)
                if ":/" in "".join(line.split("\t")[1] for line in txt.splitlines()[1:]):
                    sys.exit("[LỖI] val_zs_nha.tsv còn đường dẫn Windows sau khi đổi; báo lại để sửa script")
                z.writestr(ten, txt)
                n += 1
            else:
                them(z, f, ten)
        for f in wav_vz:
            them(z, f, f"{VAL_ZS}/{f.name}")
        # wav khác mà val_zs_nha.tsv trỏ tới (bước 3: câu PAB-U trong wavs/test), cùng đường dẫn tương đối như máy nhà
        import csv

        with open(kq / "val_zs_nha.tsv", encoding="utf-8", newline="") as fh:
            ngoai = sorted({Path(r["wav"]) for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)}
                           - {f.resolve() for f in wav_vz} - set(wav_vz))
        for f in ngoai:
            f = f.resolve()
            if ROOT not in f.parents or not f.is_file():
                sys.exit(f"[LỖI] val_zs_nha.tsv trỏ tới {f}: không có, hoặc không nằm trong {ROOT}")
            if f.parent != (ROOT / VAL_ZS).resolve():
                them(z, f, f.relative_to(ROOT).as_posix())
    tmp.replace(zip_path)
    if a.trinh in ("zs_h1.py", "zs_tham_chieu.py", "zs_buoc2.py", "zs_h2.py", "zs_chan_doan.py", "zs_z3.py") \
            and not (kq / "dieu_kien.json").is_file():
        sys.exit(f"[LỖI] {kq / 'dieu_kien.json'} chưa có: chạy python matcha_prep/{a.trinh} "
                 f"{'chuan-bi' if a.trinh == 'zs_tham_chieu.py' else 'sinh'} trước")
    nb = notebook(kq.name, out.name, co_rieng, a.bo_dau, a.trinh, a.pha or "")
    (out / "zs_muc1_colab.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[XONG] {zip_path}: {n} file, {byte / 1e6:.0f} MB, {'có' if co_rieng else 'không có'} audio của Tài; notebook "
          f"{out / 'zs_muc1_colab.ipynb'} đọc từ My Drive/{out.name}/" + (f", phân tích bỏ {a.bo_dau} câu đầu" if a.bo_dau
                                                                         else "") + ".\n"
          "Đợi Google Drive for desktop tải lên xong (biểu tượng Drive hết vòng xoay), rồi mở notebook trên Colab.")


if __name__ == "__main__":
    main()
