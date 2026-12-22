#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đo RTF trên CPU ở máy nhà (chỉ số đề cương "RTF"; ngưỡng mục 5.4: RTF trên CPU < 1). Không dùng GPU. Chạy bằng env
matcha_demo từ gốc dự án, đóng các chương trình nặng khác trước khi đo:

  python matcha_prep/do_rtf_cpu.py                     # 4 hệ thống × (3 câu khởi động + 48 câu đo), khoảng 30–40 phút
  python matcha_prep/do_rtf_cpu.py --he demo           # chỉ bản demo
  python matcha_prep/do_rtf_cpu.py --tu-kiem           # kiểm các hàm, không sinh

Cách đo (ghi 21/12/2026 trong docs/KE_HOACH_KHOA_LUAN.md mục 4, trước khi đo):
  - Câu: 4 câu val đầu tiên của mỗi giọng trong 12 giọng (48 câu, thứ tự filelist val), cộng 3 câu khởi động đứng trước
    (câu thứ 5 của ba giọng đầu) không tính vào số đo.
  - Hệ thống: Matcha gốc, + A, + A + C (HiFi-GAN universal khử rè 0,00025) và bản demo (+ A + C, HiFi-GAN ft020k không khử
    rè), mốc 29 999; chế độ chọn giọng như web: ID + audio mẫu chính thức, T 0,3, K1, không CFG, 10 bước.
  - RTF của một câu = thời gian từ chuỗi IPA tới sóng âm (mô hình âm học + vocoder, như tools_vi/synth_checkpoints.py) chia
    độ dài audio sinh ra. Báo trung vị, trung bình và phân vị 90 trên 48 câu. Thời gian frontend (chuẩn hóa văn bản +
    espeak-ng ra IPA) đo riêng trên cùng 48 câu, rồi báo thêm RTF gồm frontend = (sinh + frontend) / độ dài audio.
  - Ghi tên CPU, số lõi logic và số luồng torch.
Kết quả: <out>/rtf_cpu.tsv (cột tag khớp tên thư mục của các lần đo trên Colab, để so_doi_chung.py bang_de_cuong
--rtf-cpu ghép vào bảng đề cương), <out>/rtf_cpu.md, wav ở <out>/listen. Chạy lại: hệ thống đã sinh đủ thì giữ số cũ;
--lam-lai để đo lại.
"""
import argparse
import csv
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CAY = ROOT / "_demo_moi"
C12 = ROOT / "data" / "matcha" / "clean12"
SPK = HERE / "speakers.tsv"
VOC_FT = ROOT / "runs" / "hifigan_c12" / "g_00020000"
CHON = ["--temperature", "0.3", "--cfg-w", "1", "--cfg-kieu", "giong", "--cach-do-dai", "tb"]
# khóa, checkpoint, vocoder thêm, tên trong bảng, tên thư mục (như synth_checkpoints.py đặt)
HE = [("doi_chung", "runs/matcha_ct_moi_doi_chung/checkpoints/ct_moi_doi_chung_step=029999.ckpt", [], "Matcha gốc",
       "ct_moi_doi_chung_step029999_round_t0.3_k1_idaudio"),
      ("a", "runs/matcha_ct_moi_a/checkpoints/ct_moi_a_step=029999.ckpt", [], "+ A", "ct_moi_a_step029999_round_t0.3_k1_idaudio"),
      ("moi", "runs/matcha_ct_moi/checkpoints/ct_moi_step=029999.ckpt", [], "+ A + C",
       "ct_moi_step029999_round_t0.3_k1_idaudio"),
      ("demo", "runs/matcha_ct_moi/checkpoints/ct_moi_step=029999.ckpt",
       ["--vocoder", "hifigan_ft", "--hifigan-ft", str(VOC_FT), "--khu-re", "0"], "Demo (+ A + C, HiFi-GAN ft020k)",
       "ct_moi_step029999_round_t0.3_k1_hifigan_ft_idaudio")]


def chon_cau(dong: list[str], n_moi: int = 4, khoi: int = 3) -> tuple[list[str], list[str]]:
    """(câu khởi động, câu đo): n_moi câu đầu của mỗi giọng theo thứ tự filelist; khởi động = câu thứ n_moi + 1 của
    `khoi` giọng đầu (theo ID). Câu khởi động không trùng câu đo."""
    theo = {}
    for d in dong:
        if d.strip():
            theo.setdefault(int(d.split("|", 2)[1]), []).append(d.rstrip("\n"))
    do = [d for s in sorted(theo) for d in theo[s][:n_moi]]
    kd = [theo[s][n_moi] for s in sorted(theo)[:khoi] if len(theo[s]) > n_moi]
    return kd, do


def thong_ke(v: list[float]) -> dict:
    v = sorted(v)
    if not v:
        return {"trung_vi": float("nan"), "tb": float("nan"), "p90": float("nan")}
    return {"trung_vi": statistics.median(v), "tb": sum(v) / len(v),
            "p90": v[min(len(v) - 1, max(0, round(0.9 * (len(v) - 1))))]}


def doc_index(path: Path) -> dict:
    """index.tsv của synth_checkpoints.py -> {(tag, id): (giây audio, rtf)}; dòng sau ghi đè dòng trước (lần đo mới nhất)."""
    ra = {}
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
                ra[(r["checkpoint"], r["id"])] = (float(r["seconds"]), float(r["rtf"]))
    return ra


def ten_cpu() -> str:
    if os.name == "nt":
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                               capture_output=True, text=True, timeout=30)
            if r.stdout.strip():
                return " / ".join(s.strip() for s in r.stdout.splitlines() if s.strip())
        except Exception:
            pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "?"


def do_frontend(ids: list[str], meta: dict) -> dict:
    """Thời gian frontend (vi_frontend.text_to_ipa: chuẩn hóa + espeak-ng) của từng câu, giây. Chạy một lượt khởi động trước."""
    sys.path.insert(0, str(HERE))
    import vi_frontend
    vi_frontend.text_to_ipa(meta[ids[0]]["text_dau"])
    ra = {}
    for i in ids:
        t0 = time.perf_counter()
        vi_frontend.text_to_ipa(meta[i]["text_dau"])
        ra[i] = time.perf_counter() - t0
    return ra


def main(a) -> None:
    import torch
    out = Path(a.out)
    (out / "listen").mkdir(parents=True, exist_ok=True)
    he = [h for h in HE if h[0] in a.he]
    thieu = [str(ROOT / h[1]) for h in he if not (ROOT / h[1]).is_file()]
    thieu += [str(VOC_FT)] if any(h[0] == "demo" for h in he) and not VOC_FT.is_file() else []
    thieu += [str(p) for p in (C12 / "filelists" / "val.txt", C12 / "metadata.tsv", CAY / "data" / "clean12" / "wavs")
              if not p.exists()]
    if thieu:
        sys.exit(f"[LỖI] thiếu: {thieu}")
    kd, do = chon_cau((C12 / "filelists" / "val.txt").read_text(encoding="utf-8").splitlines(), a.n_moi_giong, a.khoi_dong)
    (out / "cau.txt").write_text("\n".join(kd + do) + "\n", encoding="utf-8")
    ids_do = [Path(d.split("|", 1)[0]).stem for d in do]
    with (C12 / "metadata.tsv").open(encoding="utf-8", newline="") as fh:
        meta = {r["id"]: r for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)}
    cpu, luong = ten_cpu(), torch.get_num_threads()
    print(f"[MÁY] {cpu} · {os.cpu_count()} lõi logic · torch {torch.__version__}, {luong} luồng")
    print(f"[CÂU] {len(kd)} câu khởi động + {len(do)} câu đo ({len({d.split('|')[1] for d in do})} giọng)")

    for k, ck, them, ten, tag in he:
        if a.lam_lai and (out / "listen" / tag).is_dir():
            shutil.rmtree(out / "listen" / tag)
        print(f"\n===== {ten} ({k}): {ck}", flush=True)
        lenh = [sys.executable, "tools_vi/sinh_audio_mau.py", "--ckpt", str(ROOT / ck), "--du-an", str(out / "cau.txt"),
                "--speakers", str(SPK), "--out", str(out / "listen"), "--cpu", *CHON, *them]
        r = subprocess.run(lenh, cwd=CAY, env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
                                               "CUDA_VISIBLE_DEVICES": ""})
        if r.returncode != 0:
            sys.exit(f"[LỖI] sinh {k} thoát mã {r.returncode}")

    print("\n[FRONTEND] đo thời gian chuẩn hóa + espeak-ng trên các câu đo")
    fe = do_frontend(ids_do, meta)
    idx = doc_index(out / "listen" / "index.tsv")
    dong, md_dong = [], []
    for k, ck, them, ten, tag in he:
        thieu_id = [i for i in ids_do if (tag, i) not in idx]
        if thieu_id:
            sys.exit(f"[LỖI] {tag}: index.tsv thiếu {len(thieu_id)} câu đo, ví dụ {thieu_id[:3]}")
        rtf = [idx[(tag, i)][1] for i in ids_do]
        giay = [idx[(tag, i)][0] for i in ids_do]
        rtf_fe = [(idx[(tag, i)][1] * idx[(tag, i)][0] + fe[i]) / max(idx[(tag, i)][0], 1e-6) for i in ids_do]
        t, tf = thong_ke(rtf), thong_ke(rtf_fe)
        dong.append({"tag": tag, "he_thong": k, "ten": ten, "n": len(rtf), "rtf_trung_vi": f"{t['trung_vi']:.4f}",
                     "rtf_tb": f"{t['tb']:.4f}", "rtf_p90": f"{t['p90']:.4f}",
                     "rtf_gom_frontend_trung_vi": f"{tf['trung_vi']:.4f}", "giay_audio_tb": f"{sum(giay) / len(giay):.2f}",
                     "frontend_ms_tb": f"{1000 * sum(fe.values()) / len(fe):.1f}"})
        md_dong.append(f"| {ten} | {len(rtf)} | {t['trung_vi']:.3f} | {t['tb']:.3f} | {t['p90']:.3f} | "
                       f"{tf['trung_vi']:.3f} | {sum(giay) / len(giay):.2f} |")
    with (out / "rtf_cpu.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, list(dong[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(dong)
    md = ["# RTF trên CPU (máy nhà)", "", f"_{time.strftime('%d/%m/%Y %H:%M')}_", "",
          f"- Máy: {cpu}; {os.cpu_count()} lõi logic; torch {torch.__version__}, {luong} luồng; {platform.platform()}.",
          f"- Câu: {len(do)} câu val (4 câu đầu mỗi giọng), {len(kd)} câu khởi động không tính. Chế độ chọn giọng như web: "
          "ID + audio mẫu chính thức, T 0,3, K1, không CFG, 10 bước, mốc 29 999.",
          "- RTF = thời gian từ IPA tới sóng âm (mô hình âm học + vocoder) / độ dài audio sinh ra. Frontend (chuẩn hóa + "
          f"espeak-ng) trung bình {1000 * sum(fe.values()) / len(fe):.1f} ms mỗi câu, cộng vào cột \"gồm frontend\".", "",
          "| Hệ thống | Câu | RTF trung vị | RTF trung bình | RTF phân vị 90 | RTF trung vị gồm frontend | Audio TB (s) |",
          "|---|---|---|---|---|---|---|"] + md_dong + ["", "Ngưỡng mục 5.4: RTF trên CPU < 1."]
    (out / "rtf_cpu.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))
    print(f"\n[XONG] {out / 'rtf_cpu.md'}, {out / 'rtf_cpu.tsv'}")


def tu_kiem() -> None:
    import tempfile
    dong = [f"data/clean12/wavs/x/{s}_{i}.wav|{s}|ipa" for s in (51, 50, 52, 53) for i in range(6)]
    kd, do = chon_cau(dong, 4, 3)
    assert len(do) == 16 and [d.split("|")[1] for d in do[:4]] == ["50"] * 4, do
    assert kd == ["data/clean12/wavs/x/50_4.wav|50|ipa", "data/clean12/wavs/x/51_4.wav|51|ipa",
                  "data/clean12/wavs/x/52_4.wav|52|ipa"], kd
    assert not set(kd) & set(do)
    t = thong_ke([0.1, 0.2, 0.3, 0.4, 1.0])
    assert abs(t["trung_vi"] - 0.3) < 1e-12 and abs(t["tb"] - 0.4) < 1e-12 and t["p90"] == 1.0
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "index.tsv"
        p.write_text("checkpoint\tid\tspk\tsteps\ttemperature\tlength_scale\tseconds\trtf\tipa\n"
                     "t\tc1\t50\t10\t0.3\t1.0\t5.00\t0.900\tx\nt\tc1\t50\t10\t0.3\t1.0\t5.00\t0.500\tx\n", encoding="utf-8")
        assert doc_index(p) == {("t", "c1"): (5.0, 0.5)}           # lần đo mới nhất
    assert {h[0] for h in HE} == {"doi_chung", "a", "moi", "demo"} and len({h[4] for h in HE}) == 4
    print("[TỰ KIỂM] đạt: chọn câu, thống kê, đọc index.tsv, bảng hệ thống")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "do_rtf_cpu"))
    ap.add_argument("--he", nargs="+", default=[h[0] for h in HE], choices=[h[0] for h in HE])
    ap.add_argument("--n-moi-giong", type=int, default=4)
    ap.add_argument("--khoi-dong", type=int, default=3)
    ap.add_argument("--lam-lai", action="store_true", help="Xóa wav cũ của các hệ thống được chọn rồi đo lại")
    ap.add_argument("--tu-kiem", action="store_true")
    a = ap.parse_args()
    tu_kiem() if a.tu_kiem else main(a)
