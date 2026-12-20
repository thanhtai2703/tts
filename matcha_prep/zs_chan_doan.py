#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vòng chẩn đoán sau bước 3 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4, phần "Vòng chẩn đoán sau bước 3"; luật ghi trước khi
đo). Không thuê máy: sinh ở máy nhà (GPU), đo trên Colab. "Audio mẫu" = đoạn audio ~3 s của giọng cần bắt chước.
Ba câu hỏi:
  Câu 1. Chỉ đổi cách sinh của web (ct_abc) thì zero-shot giống hơn không?            25 người chưa gặp (val_zs + PAB-U)
  Câu 2. Còn bao nhiêu "dấu vết giọng máy" (phần lệch chung của mọi câu sinh) cho một vocoder học lại sửa, và phần đó
         ước trên người đã gặp có dùng được cho người chưa gặp không?
  Câu 3. Nét riêng của giọng bị thiếu là do mô hình chưa khái quát sang người lạ (đòn bẩy: thêm nhiều giọng) hay do vẽ
         giọng kém cả với người đã gặp (đòn bẩy: cỡ mô hình)?                         200 người đã gặp (câu val PhoAudiobook)

Cách sinh. Mọi cách: K1, seed theo câu, 10 bước, HiFi-GAN universal, chỉ bản audio mẫu đúng người (--khong-khac).
25 người chưa gặp (thư mục val_zs/; 246 câu của bước 3; audio mẫu 3 s cắt trong một câu khác của cùng người):
  web          ct_abc 19 999, ID rỗng, T 0,3, khử rè 0,02 = tab zero-shot của web           <- mốc so của câu 1
  kr           như web, khử rè 0,00025 (gần như tắt)
  mutb         như web, CFG w = 2 kiểu mu_tb (cách của P-Flow, gamma = 1)
  mutb_t067    như mutb, T 0,667
  mutb_t1      như mutb, T 1,0 (P-Flow lấy nhiễu chuẩn)
  tb3          trung bình trọng số ct_abc 9 999 / 14 999 / 19 999 (tools_vi/trung_binh_ckpt.py), cách sinh như web
  nen400       mô hình nền 400k, cách sinh như web (lặp lại số của bước 3; mốc người chưa gặp của câu 3)
  chep_kr002   mel thật qua HiFi-GAN universal, khử rè 0,02 (dấu vết của riêng vocoder, như web)
  chep         mel thật qua HiFi-GAN universal, khử rè 0,00025
200 người đã gặp (thư mục da_gap/): câu đích = câu val của build_pho_nen.py (người có trong train, câu không có trong
train); audio mẫu 3 s cắt trong một trong 6 câu train_thu của cùng người (chọn bằng seed riêng từng câu); tâm giọng thật
= 6 câu đó (_tam/):
  nen400_zs    nền 400k, zero-shot (ID rỗng + audio mẫu)                                   <- câu 3
  nen400_id    nền 400k, chỉ ID của người (chọn giọng không audio mẫu)
  nen400_idam  nền 400k, ID + audio mẫu
  web_zs       ct_abc 19 999 như web, zero-shot                                             <- câu 2 (dấu vết ước trên người đã gặp)

Số đo:
  SECS cặp, % giống, CER: như bước 3 (25 người; ECAPA, WavLM-SV làm thước thứ hai, PhoWhisper-medium).
  Phân rã (vector ECAPA đã chuẩn hóa; mỗi người một phiếu, khoảng tin cậy bootstrap theo người, 2 000 lần):
    tâm giọng c   trung bình các bản thật khác của cùng người (người chưa gặp: các câu thật khác; người đã gặp: 6 câu
                  train_thu), chuẩn hóa
    giọng TB m    trung bình tâm giọng (chưa chuẩn hóa) của mọi người trong lần đo
    nét riêng     TB(alpha câu sinh) / TB(alpha câu thật), alpha(v) = <v - m, c - m> / |c - m|^2
    dấu vết       r = TB(v - c); phần dấu vết = |r|^2 / TB|v - c|^2
    mức tăng nếu bỏ dấu vết, ước chéo   TB cos(v - r, c) - TB cos(v, c), với r bỏ khỏi câu của mỗi người được ước trên
                  những người CÒN LẠI (tính trên vector; bản ước trên chính các câu đó, "trần trong mẫu", chỉ để xem)
    mức tăng chuyển được   r ước trên người đã gặp (web_zs), bỏ khỏi câu sinh của người chưa gặp (web)

Luật (ghi trước khi đo, mục 3.8.4):
  Câu 1, mỗi cách kr, mutb, mutb_t067, mutb_t1, tb3 so với web theo cặp câu (246 câu): ĐẠT khi Δ SECS ECAPA >= +0,02 với
    cận dưới > 0, Δ CER <= +0,5 điểm và Δ SECS WavLM > 0. ECAPA và WavLM ngược chiều, cả hai ngoài khoảng tin cậy: nghe
    trước khi quyết. Cách đạt có Δ lớn nhất -> nghe A/B mù 10 cặp (nghe-ab): áp dụng cho web nếu không thua nhiều hơn
    thắng. tb3 đổi cả chế độ chọn giọng: nếu thắng thì phải qua rào G4 trước khi áp dụng. tb3 và một cách sinh cùng đạt:
    đo thêm tổ hợp trước khi áp dụng.
  Câu 2, trên cách C* (cách đạt tốt nhất của câu 1, không có thì web): làm thử vocoder zero-shot (Hướng 2) khi mức tăng
    nếu bỏ dấu vết (ước chéo) của C* >= +0,04 VÀ mức tăng chuyển được >= +0,02 với cận dưới > 0; ngược lại bỏ Hướng 2.
  Câu 3, D = nét riêng(nen400_zs, đã gặp) - nét riêng(nen400, chưa gặp), theo điểm %:
    D >= 10 và cận dưới > 0        -> thiếu khái quát: thêm nhiều giọng (H2 lớn) là đòn bẩy đúng
    D < 5 và cận trên < 10         -> vẽ giọng kém cả với người đã gặp: giới hạn ở cỡ mô hình; thêm dữ liệu không đủ
    còn lại                        -> chưa đủ để quyết
  Đo phụ, không xét luật: nét riêng của chọn giọng (nen400_id, nen400_idam) so với zero-shot trên cùng người đã gặp; phổ
  mel sinh so với mel thật (độ mịn = phương sai theo thời gian, độ nghiêng phổ = mức trung bình) theo bốn dải tần.

Lệnh, theo thứ tự (phần đã xong được bỏ qua khi chạy lại):
  conda activate matcha_demo
  python matcha_prep/zs_chan_doan.py sinh --gpu
  python matcha_prep/dong_goi_colab_zs.py --kq E:/Research/Final/do_zs_chan_doan --out "G:/My Drive/colab_zs_chan_doan" --trinh zs_chan_doan.py
  # Colab: zs_chan_doan.py do --gpu; zs_chan_doan.py phan-tich -> bao_cao_chan_doan.md, tom_tat.json, nghe.html
  python matcha_prep/zs_chan_doan.py nghe-ab          # máy nhà, sau khi chép tom_tat.json về; chỉ khi câu 1 có cách đạt
Chạy thử (CPU, vài câu): sinh --n 2 --n-da-gap 2 --out <thư mục>; do và phan-tich với cùng --out (env danh_gia).
"""
import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import zs_tang1 as zs  # noqa: E402  (mức module chỉ dùng thư viện chuẩn)

CK = {
    "ct": "runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt",
    "ct_tb3": "runs/matcha_ct_abc/checkpoints/ct_abc_tb3_009999_014999_019999.ckpt",
    "nen": "runs/matcha_pho_nen_tiep/checkpoints/pho_nen_step=399999.ckpt",
}
CT_TB3_NGUON = [f"runs/matcha_ct_abc/checkpoints/ct_abc_step={b}.ckpt" for b in ("009999", "014999", "019999")]
CHUNG = ["--cach-do-dai", "tb", "--seed-theo-cau", "--khu-re", "0.02", "--temperature", "0.3", "--steps", "10", "--khong-khac"]
COT_TSV = ["id", "wav", "speaker", "spk", "duration", "text_raw", "text_norm", "ipa"]
SO_TAM = 6                      # câu train_thu mỗi người đã gặp: nguồn audio mẫu và tâm giọng thật
SEED_TAM = 0
# Luật (docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4, "Vòng chẩn đoán sau bước 3"), viết 11/12/2026 trước khi đo
C1_DSECS, C1_DCER = 0.02, 0.5
C2_TRAN, C2_CHUYEN = 0.04, 0.02
C3_KHAI_QUAT, C3_CO = 10.0, 5.0
SO_BOOT = 2000
SECS_BUOC3 = 0.628              # nen400 trên 246 câu ở bước 3 (bao_cao_h2.md), để kiểm lặp lại
DAI = ((0, 1000), (1000, 2000), (2000, 4000), (4000, 8000))


def cach_sinh():
    """(nhãn, mô tả, phần, khóa checkpoint (None: chép lại), tham số thêm, thư mục sinh_audio_mau.py đặt, vai)."""
    k, kr = "_k1_sc", "_kr0.02"
    mutb = ["--cfg-w", "2", "--cfg-kieu", "mu_tb"]
    return [
        ("web", "Web hiện tại (ct_abc, T 0,3, khử rè 0,02)", "val_zs", "ct", [], f"ct_abc_step019999_round_t0.3{k}{kr}", "moc"),
        ("kr", "Như web, khử rè 0,00025", "val_zs", "ct", ["--khu-re", "0.00025"], f"ct_abc_step019999_round_t0.3{k}",
         "cau1"),
        ("mutb", "Như web, CFG w 2 kiểu mu_tb (P-Flow)", "val_zs", "ct", mutb,
         f"ct_abc_step019999_round_t0.3_cfg2-mu_tb{k}{kr}", "cau1"),
        ("mutb_t067", "Như mutb, T 0,667", "val_zs", "ct", ["--temperature", "0.667", *mutb],
         f"ct_abc_step019999_round_t0.667_cfg2-mu_tb{k}{kr}", "cau1"),
        ("mutb_t1", "Như mutb, T 1,0", "val_zs", "ct", ["--temperature", "1.0", *mutb],
         f"ct_abc_step019999_round_t1_cfg2-mu_tb{k}{kr}", "cau1"),
        ("tb3", "Trung bình trọng số ct_abc 10k/15k/20k", "val_zs", "ct_tb3", [],
         f"ct_abc_tb3_009999_014999_019999_round_t0.3{k}{kr}", "cau1"),
        ("nen400", "Mô hình nền 400k (như web)", "val_zs", "nen", [], f"pho_nen_step399999_round_t0.3{k}{kr}", "nen"),
        ("chep_kr002", "Mel thật qua HiFi-GAN universal, khử rè 0,02", "val_zs", None, ["--chep-lai"], "chep_lai_kr0.02",
         "chep"),
        ("chep", "Mel thật qua HiFi-GAN universal, khử rè 0,00025", "val_zs", None, ["--chep-lai", "--khu-re", "0.00025"],
         "chep_lai", "chep"),
        ("nen400_zs", "Đã gặp: nền 400k, zero-shot", "da_gap", "nen", [], f"pho_nen_step399999_round_t0.3{k}{kr}", "cau3"),
        ("nen400_id", "Đã gặp: nền 400k, chỉ ID", "da_gap", "nen", ["--che-do", "id"],
         f"pho_nen_step399999_round_t0.3{k}_cdid{kr}", "cau3"),
        ("nen400_idam", "Đã gặp: nền 400k, ID + audio mẫu", "da_gap", "nen", ["--che-do", "id_audio"],
         f"pho_nen_step399999_round_t0.3{k}_cdidam{kr}", "cau3"),
        ("web_zs", "Đã gặp: web (ct_abc), zero-shot", "da_gap", "ct", [], f"ct_abc_step019999_round_t0.3{k}{kr}", "cau2"),
    ]


XET_CAU1 = ("kr", "mutb", "mutb_t067", "mutb_t1", "tb3")
CO_ASR = ("web", *XET_CAU1)          # CER chỉ cần cho câu 1


def doc_tsv(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def ghi_tsv(p: Path, cot: list, rows: list):
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\t".join(cot) + "\n")
        for r in rows:
            fh.write("\t".join(str(r.get(k, "")) for k in cot) + "\n")


def doc_cach(out: Path) -> list:
    p = out / "dieu_kien.json"
    if not p.is_file():
        sys.exit(f"[LỖI] chưa có {p}: chạy python matcha_prep/zs_chan_doan.py sinh (env matcha_demo) trước")
    return [tuple(c) for c in json.loads(p.read_text(encoding="utf-8"))]


def doc_cap(out: Path) -> list[dict]:
    rows = []
    for phan in ("val_zs", "da_gap"):
        p = out / phan / "cap.tsv"
        if p.is_file():
            for r in doc_tsv(p):
                r["phan"] = phan
                rows.append(r)
    return rows


def du(thu_muc: Path, tag: str, mong: int) -> bool:
    p = thu_muc / "cap.tsv"
    if not p.is_file():
        return False
    rs = [r for r in doc_tsv(p) if r["dieu_kien"] == tag and r["loai"] == "cung_nguoi"]
    return len(rs) == mong and all((thu_muc / r["file"]).is_file() for r in rs)


# ------------------------------------------------------------------ chuẩn bị câu

def tao_tsv_chua_gap(out: Path, a):
    """val_zs_nha.tsv: đúng 246 câu của bước 3 (chép từ --h2 nếu có, không thì dựng lại như zs_h2.py)."""
    src = Path(a.h2) / "val_zs_nha.tsv"
    if src.is_file():
        shutil.copy2(src, out / "val_zs_nha.tsv")
        print(f"[CÂU] chưa gặp: chép {src} ({len(doc_tsv(src))} câu, như bước 3)")
        return
    import zs_h2

    zs_h2.tao_tsv_h2(out, Path(a.g1), Path(a.pabu), Path(a.du_lieu))


def tao_tsv_da_gap(out: Path, du_lieu: Path, n: int):
    """Người đã gặp: câu val (đích) + SO_TAM câu train_thu cùng người (nguồn audio mẫu, tâm giọng), chép các câu train_thu
    vào da_gap/_tam/ để đo trên Colab. Ghi da_gap_nha.tsv, da_gap_dich.txt, da_gap/tam.tsv."""
    meta = {r["id"]: r for r in doc_tsv(du_lieu / "metadata.tsv")}

    def dong(line: str):
        wav, spk, ipa = line.rstrip("\n").split("|")[:3]
        i = Path(wav).stem
        if i not in meta:
            sys.exit(f"[LỖI] {i} không có trong {du_lieu / 'metadata.tsv'}")
        m = meta[i]
        p = du_lieu / Path(wav).relative_to("data/pho_nen")
        if not p.is_file():
            sys.exit(f"[LỖI] không thấy {p} (cần wav val và train_thu của PhoAudiobook ở máy nhà)")
        return {"id": i, "wav": p.as_posix(), "speaker": m["speaker"], "spk": spk, "duration": m["duration_s"],
                "text_raw": m["text_raw"], "text_norm": m["text_norm"], "ipa": ipa}

    val = [dong(x) for x in open(du_lieu / "filelists" / "val.txt", encoding="utf-8") if x.strip()]
    thu = defaultdict(list)
    for x in open(du_lieu / "filelists" / "train_thu.txt", encoding="utf-8"):
        if x.strip():
            thu[x.split("|")[1]].append(x)
    val.sort(key=lambda r: (int(r["spk"]), r["id"]))
    if len({r["spk"] for r in val}) != len(val):
        sys.exit("[LỖI] val.txt có người xuất hiện hơn một lần; vòng chẩn đoán cần mỗi người một câu đích")
    val = val[:n] if n else val
    rows, tam = [], []
    for r in val:
        cands = sorted(thu[r["spk"]])
        if len(cands) < SO_TAM:
            sys.exit(f"[LỖI] người {r['spk']} chỉ có {len(cands)} câu train_thu, cần {SO_TAM}")
        chon = sorted(random.Random(f"tam/{SEED_TAM}/{r['spk']}").sample(cands, SO_TAM))
        rr = [dong(x) for x in chon]
        if any(t["speaker"] != r["speaker"] for t in rr):
            sys.exit(f"[LỖI] người {r['spk']}: tên người trong metadata không khớp giữa câu val và train_thu")
        rows += [r, *rr]
        tam += rr
    ghi_tsv(out / "da_gap_nha.tsv", COT_TSV, rows)
    (out / "da_gap_dich.txt").write_text("".join(r["id"] + "\n" for r in val), encoding="utf-8")
    d = out / "da_gap" / "_tam"
    d.mkdir(parents=True, exist_ok=True)
    for t in tam:
        if not (d / f"{t['id']}.wav").is_file():
            shutil.copy2(t["wav"], d / f"{t['id']}.wav")
    ghi_tsv(out / "da_gap" / "tam.tsv", ["id", "speaker", "spk"], tam)
    print(f"[CÂU] đã gặp: {len(val)} câu đích (mỗi người một câu val), {len(tam)} câu train_thu ({SO_TAM} mỗi người) chép "
          f"vào {d}")


# ------------------------------------------------------------------ sinh (env matcha_demo)

def cmd_sinh(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "val_zs_nha.tsv").is_file():
        tao_tsv_chua_gap(out, a)
    if not (out / "da_gap_nha.tsv").is_file():
        tao_tsv_da_gap(out, Path(a.du_lieu), a.n_da_gap)
    n_u = len(doc_tsv(out / "val_zs_nha.tsv"))
    n_s = len([s for s in (out / "da_gap_dich.txt").read_text(encoding="utf-8").splitlines() if s.strip()])
    mong = {"val_zs": min(a.n, n_u) if a.n else n_u, "da_gap": min(a.n_da_gap, n_s) if a.n_da_gap else n_s}
    cs = [c for c in cach_sinh() if not a.chi or c[0] in a.chi]
    if any(c[3] == "ct_tb3" for c in cs) and not (ROOT / CK["ct_tb3"]).is_file():
        thieu = [p for p in CT_TB3_NGUON if not (ROOT / p).is_file()]
        if thieu:
            sys.exit(f"[LỖI] thiếu checkpoint để lấy trung bình: {thieu}")
        print("[TB3] lấy trung bình trọng số ct_abc 9 999 / 14 999 / 19 999", flush=True)
        r = subprocess.run([sys.executable, str(Path(a.goc) / "tools_vi" / "trung_binh_ckpt.py"), "--vao",
                            *[str(ROOT / p) for p in CT_TB3_NGUON], "--ra", str(ROOT / CK["ct_tb3"])], cwd=str(a.goc))
        if r.returncode != 0:
            sys.exit("[LỖI] tools_vi/trung_binh_ckpt.py dừng")
    thieu = sorted({CK[c[3]] for c in cs if c[3] and not (ROOT / CK[c[3]]).is_file()})
    if thieu:
        sys.exit(f"[LỖI] thiếu checkpoint: {thieu}")
    # trong mỗi phần: cách có mô hình trước (tạo _audio_mau), chép lại sau
    cs.sort(key=lambda c: (c[2] != "val_zs", c[3] is None))
    (out / "dieu_kien.json").write_text(json.dumps([[c[0], c[1], c[2], c[5], c[6]] for c in cach_sinh()],
                                                   ensure_ascii=False, indent=1), encoding="utf-8")
    script = Path(a.goc) / "tools_vi" / "sinh_audio_mau.py"
    env = dict(os.environ, **({} if a.gpu else {"CUDA_VISIBLE_DEVICES": "-1"}))   # "" trên Windows là xóa biến
    t_bd = time.time()
    for k, (nhan, mo_ta, phan, ck, them, tag, _vai) in enumerate(cs, 1):
        thu_muc = out / phan
        if du(thu_muc, tag, mong[phan]):
            print(f"[{k}/{len(cs)}] {nhan}: đã đủ {mong[phan]} câu, bỏ qua", flush=True)
            continue
        tsv = out / ("val_zs_nha.tsv" if phan == "val_zs" else "da_gap_nha.tsv")
        cmd = [sys.executable, str(script), *(["--ckpt", str(ROOT / CK[ck])] if ck else []), "--tsv", str(tsv),
               "--n", str(a.n if phan == "val_zs" else a.n_da_gap), "--out", str(thu_muc), *CHUNG, *them,
               *(["--chi-dich", str(out / "da_gap_dich.txt")] if phan == "da_gap" else []), *([] if a.gpu else ["--cpu"])]
        print(f"\n[{k}/{len(cs)}] {nhan} ({phan}, {mong[phan]} câu): {mo_ta}", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=str(a.goc), env=env)
        if r.returncode != 0:
            sys.exit(f"[LỖI] {nhan} dừng (mã {r.returncode}). Sửa xong chạy lại đúng lệnh này: phần đã xong được bỏ qua")
        if not du(thu_muc, tag, mong[phan]):
            sys.exit(f"[LỖI] {nhan}: không thấy đủ {mong[phan]} file của {tag} trong {thu_muc}")
        print(f"[{k}/{len(cs)}] xong sau {(time.time() - t0) / 60:.1f} phút; đã chạy {(time.time() - t_bd) / 60:.1f} phút",
              flush=True)
    print(f"\n[XONG] sinh -> {out}. Bước sau: python matcha_prep/dong_goi_colab_zs.py --kq {out} --out "
          f"\"G:/My Drive/colab_zs_chan_doan\" --trinh zs_chan_doan.py")


# ------------------------------------------------------------------ do (Colab)

def cmd_do(a):
    if not a.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import danh_gia as dg
    from pipeline import p5_build

    out = Path(a.out)
    nhan_cua = {(c[2], c[3]): c[0] for c in doc_cach(out)}
    cap = [r for r in doc_cap(out) if (r["phan"], r["dieu_kien"]) in nhan_cua and r["loai"] == "cung_nguoi"]
    if not cap:
        sys.exit(f"[LỖI] chưa có câu sinh trong {out}: chạy zs_chan_doan.py sinh (máy nhà) trước")
    sinh = sorted({out / r["phan"] / r["file"] for r in cap})
    am = sorted({out / r["phan"] / r["audio_mau_wav"] for r in cap if (out / r["phan"] / r["audio_mau_wav"]).is_file()})
    goc = sorted({out / r["phan"] / "_goc" / f"{r['id']}.wav" for r in cap})
    tam = sorted(out / "da_gap" / "_tam" / f"{r['id']}.wav" for r in doc_tsv(out / "da_gap" / "tam.tsv")) \
        if (out / "da_gap" / "tam.tsv").is_file() else []
    tat_ca = sorted(set(sinh + am + goc + tam))
    can_w = sorted(set(sinh + goc + tam))
    can_asr = sorted({out / r["phan"] / r["file"] for r in cap if r["phan"] == "val_zs"
                      and nhan_cua[(r["phan"], r["dieu_kien"])] in CO_ASR}
                     | {out / "val_zs" / "_goc" / f"{r['id']}.wav" for r in cap if r["phan"] == "val_zs"})
    thieu = [p for p in tat_ca if not p.is_file()]
    if thieu:
        sys.exit(f"[LỖI] thiếu {len(thieu)} file, ví dụ {thieu[:3]}")
    path = out / "do" / "dac_trung.jsonl"
    cache = zs.doc_cache(path)
    for p in tat_ca:
        cache.setdefault(zs.khoa(p), {"k": zs.khoa(p)})
    device = "cuda" if a.gpu else "cpu"
    print(f"[ĐO] {len(sinh)} câu sinh, {len(goc)} câu thật, {len(tam)} câu tâm giọng, {len(am)} audio mẫu; ASR "
          f"{len(can_asr)} file; thiết bị {device}", flush=True)
    todo = [p for p in tat_ca if "ecapa" not in cache[zs.khoa(p)]]
    if todo:
        t0 = time.time()
        print(f"[ECAPA] {len(todo)} file", flush=True)
        for p, v in dg.ecapa_embed(todo, device, a.batch_size).items():
            cache[zs.khoa(p)]["ecapa"] = [round(float(x), 6) for x in v]
        zs.luu_cache(path, cache)
        print(f"  xong sau {time.time() - t0:.0f} s", flush=True)
    todo = [p for p in can_w if "wavlm" not in cache[zs.khoa(p)]]
    if todo:
        t0 = time.time()
        print(f"[WavLM-SV] {len(todo)} file", flush=True)
        emb, _ = dg.wavlm_embed(todo, device)
        for p, v in emb.items():
            cache[zs.khoa(p)]["wavlm"] = [round(float(x), 6) for x in v]
        zs.luu_cache(path, cache)
        print(f"  xong sau {time.time() - t0:.0f} s", flush=True)
    todo = [p for p in can_asr if "asr" not in cache[zs.khoa(p)]]
    if todo:
        t0 = time.time()
        print(f"[ASR] {a.asr_model}: {len(todo)} file", flush=True)
        asr = dg.tao_asr(a.asr_model)
        la_whisper = "whisper" in a.asr_model.lower()
        if la_whisper:
            for gc_ in (getattr(asr, "generation_config", None), asr.model.generation_config):
                if gc_ is not None:
                    gc_.max_length = 164
        lo = dg.LoThichNghi(asr, a.batch_size, **({"generate_kwargs": {"language": "vi", "task": "transcribe"}}
                                                  if la_whisper else {}))
        for i in range(0, len(todo), a.batch_size):
            part = todo[i:i + a.batch_size]
            for p, t in zip(part, lo([dg.doc_16k(str(p)) for p in part])):
                cache[zs.khoa(p)]["asr"] = (t or "").strip()
            zs.luu_cache(path, cache)
            xong = min(i + a.batch_size, len(todo))
            con = (time.time() - t0) / xong * (len(todo) - xong)
            print(f"  {xong}/{len(todo)} file, {(time.time() - t0) / 60:.1f} phút, còn khoảng {con / 60:.0f} phút", flush=True)
        del asr, lo
        dg.giai_phong_vram()
    ref = {}
    for r in cap:
        ref[out / r["phan"] / r["file"]] = r["text_norm"]
        ref[out / r["phan"] / "_goc" / f"{r['id']}.wav"] = r["text_norm"]
    for p in can_asr:
        c = cache[zs.khoa(p)]
        c["hyp"] = p5_build.normalize_text(c["asr"]) if c["asr"] else ""
        c["cer"] = float(dg.cer(ref[p], c["hyp"]))
    zs.luu_cache(path, cache)
    print(f"\n[XONG] đo -> {path}. Bước sau: python matcha_prep/zs_chan_doan.py phan-tich --out {out}")


# ------------------------------------------------------------------ phân rã (numpy)

class PhanRa:
    """Một tập câu sinh của một cách: vector câu sinh G, câu thật R, tâm giọng C (chuẩn hóa), người của từng câu; giọng TB m.
    Mọi thống kê tính theo người (mỗi người một phiếu); boot(chi_so) nhận mảng chỉ số người (có lặp) của một lần bootstrap."""

    def __init__(self, G, R, C, nguoi, m):
        import numpy as np

        self.np = np
        self.G, self.R, self.C, self.m = G, R, C, m
        ds = sorted(set(nguoi))
        self.ds = ds
        idx = {s: k for k, s in enumerate(ds)}
        self.ng = np.array([idx[s] for s in nguoi])
        self.dem = np.bincount(self.ng, minlength=len(ds)).astype(float)
        d = C - m
        dd = np.sum(d * d, 1)
        self.a_g = self._tb_nguoi(np.sum((G - m) * d, 1) / dd)
        self.a_r = self._tb_nguoi(np.sum((R - m) * d, 1) / dd)
        E = G - C
        self.e = np.stack([np.bincount(self.ng, weights=E[:, j], minlength=len(ds)) for j in range(E.shape[1])], 1) \
            / self.dem[:, None]
        self.e2 = self._tb_nguoi(np.sum(E * E, 1))
        self.cos0 = self._tb_nguoi(np.sum(G * C, 1))
        self.cau_cua = [np.where(self.ng == k)[0] for k in range(len(ds))]
        self.tb_a_g, self.tb_a_r = float(self.a_g.mean()), float(self.a_r.mean())
        # mức tăng ước chéo của từng người: dấu vết ước trên MỌI người còn lại của tập, bỏ khỏi câu của người đó
        tong_e = self.e.sum(0)
        self.g_cheo = np.full(len(ds), np.nan)
        self.t_cheo = np.full(len(ds), np.nan)
        if len(ds) >= 2:
            for u in range(len(ds)):
                r = (tong_e - self.e[u]) / (len(ds) - 1)
                idx = self.cau_cua[u]
                Vu = G[idx] - r
                Vu = Vu / np.linalg.norm(Vu, axis=1, keepdims=True)
                self.g_cheo[u] = float(np.mean(np.sum(Vu * C[idx], 1))) - self.cos0[u]
                self.t_cheo[u] = float(self.e[u] @ r)

    def _tb_nguoi(self, x):
        return self.np.bincount(self.ng, weights=x, minlength=len(self.ds)) / self.dem

    def dau_vet(self, chi):
        return self.e[chi].mean(0)

    def net_rieng(self, chi):
        return float(self.a_g[chi].mean() / self.a_r[chi].mean())

    def phan_dau_vet(self, chi):
        """Phần dấu vết, ước chéo theo người: TB ⟨e_u, r_(−u)⟩ / TB |v − c|², r_(−u) ước trên những người còn lại.
        Sửa 11/12/2026 sau lần đo đầu (cột chỉ để xem, không vào luật): |r|² ước trên chính các câu bị cộng thêm phương sai
        của r nên lệch lên (25 người: điểm nằm ở hoặc dưới cận dưới của khoảng bootstrap); bản ước chéo không lệch kiểu đó.
        Bootstrap lấy lại người trên các số hạng đã tính, như tang_cheo."""
        return float(self.np.nanmean(self.t_cheo[chi]) / self.e2[chi].mean()) if len(self.ds) >= 2 else float("nan")

    def tang(self, chi, r):
        np = self.np
        V = self.G - r
        V = V / np.linalg.norm(V, axis=1, keepdims=True)
        return float(self._tb_nguoi(np.sum(V * self.C, 1))[chi].mean() - self.cos0[chi].mean())

    def tang_cheo(self, chi):
        """Mức tăng nếu bỏ dấu vết, ước chéo theo người: TB các mức tăng từng người (g_cheo: dấu vết ước trên mọi người còn
        lại của tập, nên không lạc quan như ước trên chính các câu đó). Bootstrap lấy lại người trên các mức tăng đã tính;
        không ước lại dấu vết trong từng lần lấy lại (lần lấy lại có người lặp, còn ít người khác nhau hơn để ước, làm lệch
        khoảng tin cậy xuống)."""
        return float(self.np.nanmean(self.g_cheo[chi])) if len(self.ds) >= 2 else float("nan")

    def tat_ca(self):
        return self.np.arange(len(self.ds))


def boot(f, cac_tap, so=SO_BOOT, seed=0):
    """(điểm, cận dưới, cận trên) của f(*chỉ số người của từng tập), bootstrap theo người, phân vị 2,5 / 97,5 %."""
    import numpy as np

    rng = np.random.default_rng(seed)
    diem = f(*[t.tat_ca() for t in cac_tap])
    xs = [f(*[rng.integers(0, len(t.ds), len(t.ds)) for t in cac_tap]) for _ in range(so)]
    xs = [x for x in xs if x == x]
    lo, hi = np.percentile(xs, [2.5, 97.5]) if xs else (float("nan"), float("nan"))
    return float(diem), float(lo), float(hi)


def f_b(t, nd=3, nhan=1.0, dau=False) -> str:
    d, lo, hi = t
    return f"{zs.so(d * nhan, nd, dau)} [{zs.so(lo * nhan, nd, dau)}; {zs.so(hi * nhan, nd, dau)}]"


def bo_loc_mel():
    """Bộ lọc mel 80 dải 0–8 000 Hz (thang Slaney như librosa mặc định) cho STFT 1024 điểm ở 22 050 Hz; trả (W, tần số tâm)."""
    import numpy as np

    sr, n_fft, n_mels, fmin, fmax = 22050, 1024, 80, 0.0, 8000.0
    f_sp, min_log_hz, logstep = 200.0 / 3, 1000.0, np.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp

    def hz_mel(f):
        f = np.atleast_1d(np.asarray(f, float))
        m = f / f_sp
        t = f >= min_log_hz
        m[t] = min_log_mel + np.log(f[t] / min_log_hz) / logstep
        return m

    def mel_hz(m):
        m = np.atleast_1d(np.asarray(m, float))
        f = f_sp * m
        t = m >= min_log_mel
        f[t] = min_log_hz * np.exp(logstep * (m[t] - min_log_mel))
        return f

    fft_f = np.linspace(0, sr / 2, n_fft // 2 + 1)
    pts = mel_hz(np.linspace(hz_mel(fmin)[0], hz_mel(fmax)[0], n_mels + 2))
    fd = np.diff(pts)
    ramps = pts[:, None] - fft_f[None, :]
    W = np.maximum(0, np.minimum(-ramps[:-2] / fd[:-1, None], ramps[2:] / fd[1:, None]))
    W *= (2.0 / (pts[2:] - pts[:-2]))[:, None]
    return W, pts[1:-1]


def thong_ke_mel(p: Path, W):
    """(TB theo thời gian, phương sai theo thời gian) của log-mel dB [80] trên các khung có tiếng nói rõ: năng lượng khung
    (tổng các dải mel) trong 15 dB của phân vị 95 % của file. Bỏ đoạn lặng để độ sâu của khoảng lặng (sinh ra gần như im
    tuyệt đối, bản ghi thật có tiếng phòng) không lấn số đo độ mịn."""
    import numpy as np
    import soundfile as sf

    y, sr = sf.read(str(p), dtype="float64", always_2d=False)
    if y.ndim > 1:
        y = y.mean(1)
    if sr != 22050:
        raise ValueError(f"{p}: {sr} Hz")
    n_fft, hop = 1024, 256
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    so = 1 + (len(y) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(so)[:, None]
    S = np.abs(np.fft.rfft(y[idx] * np.hanning(n_fft)[None, :], axis=1)) ** 2
    P = S @ W.T
    L = 10 * np.log10(np.maximum(P, 1e-10))
    e = 10 * np.log10(np.maximum(P.sum(1), 1e-10))
    L = L[e >= np.percentile(e, 95) - 15]
    return L.mean(0), L.var(0)


# ------------------------------------------------------------------ phan-tich

def cmd_phan_tich(a):
    import numpy as np

    out = Path(a.out)
    cs = doc_cach(out)
    mo_ta = {c[0]: c[1] for c in cs}
    nhan_cua = {(c[2], c[3]): c[0] for c in cs}
    cap = [r for r in doc_cap(out) if (r["phan"], r["dieu_kien"]) in nhan_cua and r["loai"] == "cung_nguoi"]
    cache = zs.doc_cache(out / "do" / "dac_trung.jsonl")
    if not cap or not cache:
        sys.exit("[LỖI] chưa sinh hoặc chưa đo: chạy zs_chan_doan.py sinh (máy nhà) rồi do (Colab)")

    def V(p: Path, k: str = "ecapa"):
        c = cache.get(zs.khoa(p))
        if c is None or k not in c:
            sys.exit(f"[LỖI] chưa đo {p} ({k}), hoặc file đã sinh lại sau khi đo: chạy lại bước đo")
        v = np.asarray(c[k], dtype=np.float64)
        return v / np.linalg.norm(v)

    def cer_cua(p: Path) -> float:
        c = cache.get(zs.khoa(p), {})
        return c["cer"] * 100 if "cer" in c else float("nan")

    theo = defaultdict(dict)                 # (phần, nhãn) -> {id: dòng}
    for r in cap:
        theo[(r["phan"], nhan_cua[(r["phan"], r["dieu_kien"])])][r["id"]] = r
    co = {ph: [c[0] for c in cs if c[2] == ph and theo.get((ph, c[0]))] for ph in ("val_zs", "da_gap")}

    # ---------- người chưa gặp: SECS cặp, % giống, CER như bước 3
    ids_u = sorted({r["id"] for r in cap if r["phan"] == "val_zs"})
    nguoi_u = {r["id"]: r["speaker"] for r in cap if r["phan"] == "val_zs"}
    goc_u = {i: out / "val_zs" / "_goc" / f"{i}.wav" for i in ids_u}
    tn_u = defaultdict(list)
    for i in ids_u:
        tn_u[nguoi_u[i]].append(i)
    m1 = {n: {} for n in co["val_zs"]}
    if ids_u:
        f0 = {s: zs.trung_vi_f0([goc_u[i] for i in ii]) for s, ii in tn_u.items()}
        gioi = {s: ("nam" if f < zs.NGUONG_NAM_HZ else "nữ") for s, f in f0.items()}
        for k in ("ecapa", "wavlm"):
            Eg = {i: V(goc_u[i], k) for i in ids_u}
            tran, san, ok = {}, {}, {}
            for i in ids_u:
                cung = [j for j in tn_u[nguoi_u[i]] if j != i]
                la = [j for j in ids_u if nguoi_u[j] != nguoi_u[i] and gioi[nguoi_u[j]] == gioi[nguoi_u[i]]]
                ok[i] = bool(la) and bool(cung)
                la = la or [j for j in ids_u if nguoi_u[j] != nguoi_u[i]]
                tran[i] = float(np.mean([Eg[i] @ Eg[j] for j in cung])) if cung else float("nan")
                san[i] = float(np.mean([Eg[i] @ Eg[j] for j in la])) if la else float("nan")
                ok[i] = ok[i] and tran[i] > san[i]
            for n in co["val_zs"]:
                for i, r in theo[("val_zs", n)].items():
                    s = float(V(out / "val_zs" / r["file"], k) @ Eg[i])
                    m1[n].setdefault(i, {})[f"secs_{k}"] = s
                    m1[n][i][f"giong_{k}"] = (s - san[i]) / (tran[i] - san[i]) * 100 if ok[i] else float("nan")
                    m1[n][i]["cer"] = cer_cua(out / "val_zs" / r["file"])
    cot = ("secs_ecapa", "giong_ecapa", "secs_wavlm", "giong_wavlm", "cer")

    def tong(n):
        return {c: zs.tb_ci(x[c] for x in m1[n].values()) for c in cot}

    def hieu(n1, n0, c):
        chung = [i for i in ids_u if i in m1.get(n1, {}) and i in m1.get(n0, {})]
        return zs.tb_ci(m1[n1][i][c] - m1[n0][i][c] for i in chung)

    def duong(d):
        return d[0] - d[1] > 0

    cau1 = {}
    if "web" in co["val_zs"]:
        for n in XET_CAU1:
            if n not in co["val_zs"]:
                continue
            de, dw, dc = hieu(n, "web", "secs_ecapa"), hieu(n, "web", "secs_wavlm"), hieu(n, "web", "cer")
            lech = bool((duong(de) and dw[0] + dw[1] < 0) or (de[0] + de[1] < 0 and duong(dw)))
            if lech:
                kq = "nghe"
            elif de[0] >= C1_DSECS and duong(de) and dc[0] <= C1_DCER and dw[0] > 0:
                kq = "dat"
            else:
                kq = "khong"
            cau1[n] = {"dsecs_ecapa": de, "dsecs_wavlm": dw, "dcer": dc, "ket_qua": kq}
    dat = sorted((n for n, v in cau1.items() if v["ket_qua"] == "dat"), key=lambda n: -cau1[n]["dsecs_ecapa"][0])
    c_sao = dat[0] if dat else "web"

    # ---------- phân rã (ECAPA): tâm giọng, giọng TB
    E_that, tam_nguoi = {}, {}
    for i in ids_u:
        E_that[("val_zs", i)] = V(goc_u[i])
    tam_rows = doc_tsv(out / "da_gap" / "tam.tsv") if (out / "da_gap" / "tam.tsv").is_file() else []
    ids_s = sorted({r["id"] for r in cap if r["phan"] == "da_gap"})
    nguoi_s = {r["id"]: r["speaker"] for r in cap if r["phan"] == "da_gap"}
    for i in ids_s:
        E_that[("da_gap", i)] = V(out / "da_gap" / "_goc" / f"{i}.wav")
    tam_theo = defaultdict(list)
    for t in tam_rows:
        tam_theo[t["speaker"]].append(V(out / "da_gap" / "_tam" / f"{t['id']}.wav"))
    for s, ii in tn_u.items():
        tam_nguoi[("val_zs", s)] = np.mean([E_that[("val_zs", i)] for i in ii], 0)
    for s in {nguoi_s[i] for i in ids_s}:
        if not tam_theo.get(s):
            sys.exit(f"[LỖI] người đã gặp {s} không có câu tâm giọng trong da_gap/tam.tsv")
        tam_nguoi[("da_gap", s)] = np.mean(tam_theo[s], 0)
    m = np.mean(list(tam_nguoi.values()), 0)

    def tam_cua(ph, i):
        if ph == "val_zs":
            khac = [E_that[(ph, j)] for j in tn_u[nguoi_u[i]] if j != i]
            if not khac:
                return None
            c = np.mean(khac, 0)
        else:
            c = tam_nguoi[(ph, nguoi_s[i])]
        return c / np.linalg.norm(c)

    pr = {}
    for ph in ("val_zs", "da_gap"):
        for n in co[ph]:
            G, R, C, ng = [], [], [], []
            for i, r in sorted(theo[(ph, n)].items()):
                c = tam_cua(ph, i)
                if c is None:
                    continue
                G.append(V(out / ph / r["file"]))
                R.append(E_that[(ph, i)])
                C.append(c)
                ng.append(r["speaker"])
            if len(set(ng)) >= 2:
                pr[(ph, n)] = PhanRa(np.array(G), np.array(R), np.array(C), ng, m)

    def so_pr(ph, n):
        t = pr[(ph, n)]
        return {"net_rieng": boot(lambda c: t.net_rieng(c), [t]),
                "phan_dau_vet": boot(lambda c: t.phan_dau_vet(c), [t]),
                "tang_cheo": boot(lambda c: t.tang_cheo(c), [t]),
                "tran_trong_mau": boot(lambda c: t.tang(c, t.dau_vet(c)), [t]),
                "alpha_sinh": t.tb_a_g, "alpha_that": t.tb_a_r, "so_nguoi": len(t.ds), "so_cau": len(t.ng)}

    bang_pr = {f"{ph}/{n}": so_pr(ph, n) for (ph, n) in pr}
    cau2 = None
    if ("val_zs", c_sao) in pr and ("val_zs", "web") in pr and ("da_gap", "web_zs") in pr:
        tu, ts = pr[("val_zs", "web")], pr[("da_gap", "web_zs")]
        chuyen = boot(lambda cu, cs_: tu.tang(cu, ts.dau_vet(cs_)), [tu, ts])
        cheo = bang_pr[f"val_zs/{c_sao}"]["tang_cheo"]
        lam = cheo[0] >= C2_TRAN and chuyen[0] >= C2_CHUYEN and chuyen[1] > 0
        cau2 = {"c_sao": c_sao, "tang_cheo": cheo, "tran_trong_mau": bang_pr[f"val_zs/{c_sao}"]["tran_trong_mau"],
                "tang_chuyen": chuyen, "ket_qua": "lam_thu_vocoder" if lam else "bo"}
    cau3 = None
    if ("da_gap", "nen400_zs") in pr and ("val_zs", "nen400") in pr:
        ts, tu = pr[("da_gap", "nen400_zs")], pr[("val_zs", "nen400")]
        d = boot(lambda cs_, cu: 100 * (ts.net_rieng(cs_) - tu.net_rieng(cu)), [ts, tu])
        if d[0] >= C3_KHAI_QUAT and d[1] > 0:
            kq = "khai_quat"
        elif d[0] < C3_CO and d[2] < C3_KHAI_QUAT:
            kq = "co_mo_hinh"
        else:
            kq = "chua_ro"
        phu = {}
        for n in ("nen400_id", "nen400_idam"):
            if ("da_gap", n) in pr:
                t = pr[("da_gap", n)]
                phu[n] = boot(lambda c: 100 * (t.net_rieng(c) - ts.net_rieng(c)), [ts]) \
                    if t.ds == ts.ds else None
        cau3 = {"d": d, "ket_qua": kq, "chon_giong_tru_zero_shot": phu}

    # ---------- đo phụ: phổ mel sinh so với mel thật (người chưa gặp)
    mel = {}
    try:
        W, tam_f = bo_loc_mel()
        dai_idx = [np.where((tam_f >= lo) & (tam_f < hi))[0] for lo, hi in DAI]
        tk_that = {i: thong_ke_mel(goc_u[i], W) for i in ids_u}
        for n in [x for x in ("web", c_sao, "nen400", "chep_kr002", "chep") if x in co["val_zs"]]:
            if n in mel:
                continue
            ty, lech = [], []
            for i, r in theo[("val_zs", n)].items():
                mu_g, var_g = thong_ke_mel(out / "val_zs" / r["file"], W)
                mu_r, var_r = tk_that[i]
                ty.append(var_g / np.maximum(var_r, 1e-6))
                lech.append(mu_g - mu_r)
            ty, lech = np.mean(ty, 0), np.mean(lech, 0)
            mel[n] = {"ty_le_phuong_sai": [float(np.mean(ty[ix])) for ix in dai_idx],
                      "lech_muc_db": [float(np.mean(lech[ix])) for ix in dai_idx]}
    except Exception as e:                        # đo phụ: lỗi thì bỏ, không chặn báo cáo
        mel = {"loi": str(e)}

    # ---------- báo cáo
    md = ["# Vòng chẩn đoán sau bước 3: cách sinh, dấu vết giọng máy, người đã gặp và chưa gặp", "",
          f"- Ngày {time.strftime('%Y-%m-%d %H:%M')}; luật trong docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4, phần \"Vòng chẩn "
          "đoán sau bước 3\" (ghi 11/12/2026, trước khi đo).",
          f"- Người chưa gặp: {len(ids_u)} câu của {len(tn_u)} người (val_zs + PAB-U, như bước 3). Người đã gặp: "
          f"{len(ids_s)} câu val của {len({nguoi_s[i] for i in ids_s})} người PhoAudiobook có trong train (câu không có "
          f"trong train), tâm giọng từ {SO_TAM} câu train_thu mỗi người.", "",
          "## Câu 1. Chỉ đổi cách sinh của web", "",
          "| Cách sinh | n | SECS ECAPA | % giống ECAPA | SECS WavLM | CER % | Δ SECS ECAPA so với web | Δ SECS WavLM | Δ CER | "
          "Kết quả |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n in co["val_zs"]:
        t = tong(n)
        v = cau1.get(n)
        kq = {"dat": "**đạt**", "khong": "không đạt", "nghe": "hai thước ngược chiều: nghe"}.get(v["ket_qua"], "") if v else \
            ("mốc" if n == "web" else "tham khảo")
        dd = (zs.f_ci(v["dsecs_ecapa"], 3, dau=True), zs.f_ci(v["dsecs_wavlm"], 3, dau=True), zs.f_ci(v["dcer"], 1, dau=True)) \
            if v else ("—", "—", "—")
        md.append(f"| {mo_ta[n]} | {t['secs_ecapa'][2]} | {zs.f_ci(t['secs_ecapa'])} | {zs.f_ci(t['giong_ecapa'], 0)} | "
                  f"{zs.f_ci(t['secs_wavlm'])} | {zs.f_ci(t['cer'], 1)} | {dd[0]} | {dd[1]} | {dd[2]} | {kq} |")
    md += ["", "Đạt khi Δ SECS ECAPA ≥ +0,02 với cận dưới > 0, Δ CER ≤ +0,5 điểm, Δ SECS WavLM > 0 (± là khoảng tin cậy "
           "95 % theo câu). " + (f"Cách đạt tốt nhất: **{mo_ta[c_sao]}** → nghe A/B mù 10 cặp (`python matcha_prep/"
                                "zs_chan_doan.py nghe-ab`); áp dụng cho web nếu không thua nhiều hơn thắng."
                                if dat else "Không cách nào đạt: web giữ nguyên cách sinh.")]
    if "tb3" in dat:
        md.append("- tb3 đổi cả chế độ chọn giọng: phải qua rào G4 trước khi áp dụng.")
    if "tb3" in dat and len(dat) > 1:
        md.append("- tb3 và một cách sinh cùng đạt: đo thêm tổ hợp trước khi áp dụng.")
    if "nen400" in co["val_zs"]:
        md.append(f"- Kiểm lặp lại: nền 400k SECS ECAPA {zs.f_ci(tong('nen400')['secs_ecapa'])} (bước 3: "
                  f"{zs.so(SECS_BUOC3)}).")
    md += ["", "## Phân rã độ giống (ECAPA; khoảng tin cậy 95 % bootstrap theo người)", "",
           "Nét riêng giữ được: 100 % = giữ nét riêng như một bản ghi thật khác của chính người đó. Dấu vết giọng máy: "
           "phần của sai lệch là lệch chung cho mọi câu sinh, ước chéo theo người (lệch của mỗi người nhân với lệch chung ước "
           "trên những người còn lại). Mức tăng nếu bỏ dấu vết (cos với tâm giọng; tính trên vector): "
           "ước chéo = dấu vết bỏ khỏi câu của mỗi người được ước trên những người còn lại (số của luật câu 2); trần trong "
           "mẫu = ước trên chính các câu đó (lạc quan hơn, chỉ để xem).", "",
           "| Phần | Cách sinh | Người | Nét riêng giữ được | Dấu vết giọng máy | Mức tăng nếu bỏ dấu vết, ước chéo | Trần trong "
           "mẫu |", "|---|---|---|---|---|---|---|"]
    for key, v in bang_pr.items():
        ph, n = key.split("/")
        md.append(f"| {'chưa gặp' if ph == 'val_zs' else 'đã gặp'} | {mo_ta[n]} | {v['so_nguoi']} | "
                  f"{f_b(v['net_rieng'], 0, 100)} % | {f_b(v['phan_dau_vet'], 0, 100)} % | {f_b(v['tang_cheo'], 3, dau=True)} | "
                  f"{zs.so(v['tran_trong_mau'][0], 3, dau=True)} |")
    md += ["", "## Câu 2. Dấu vết giọng máy còn lại cho vocoder", ""]
    if cau2 is None:
        md.append("- Chưa đủ cách sinh (cần web, web_zs và cách C*): chưa xét.")
    else:
        md += [f"- Cách C*: {mo_ta[cau2['c_sao']]}. Mức tăng nếu bỏ dấu vết, ước chéo theo người: "
               f"{f_b(cau2['tang_cheo'], 3, dau=True)} (ngưỡng +{zs.so(C2_TRAN, 2)}).",
               f"- Mức tăng chuyển được (dấu vết ước trên người đã gặp, web_zs, bỏ khỏi câu sinh của người chưa gặp, web): "
               f"{f_b(cau2['tang_chuyen'], 3, dau=True)} (ngưỡng +{zs.so(C2_CHUYEN, 2)}, cận dưới > 0).",
               "- **" + ("Làm thử vocoder zero-shot (Hướng 2)**: mel GTA chế độ zero-shot của khoảng 300 người train_thu, "
                         "tinh chỉnh HiFi-GAN khoảng 10k bước, xét bằng G5 trước khi làm bản 710 người."
                         if cau2["ket_qua"] == "lam_thu_vocoder" else
                         "Bỏ Hướng 2**: dấu vết còn lại quá nhỏ, hoặc dấu vết ước trên người đã gặp không dùng được cho "
                         "người chưa gặp.")]
    md += ["", "## Câu 3. Người đã gặp so với người chưa gặp (nền 400k, zero-shot)", ""]
    if cau3 is None:
        md.append("- Chưa đủ cách sinh (cần nen400 và nen400_zs): chưa xét.")
    else:
        md += [f"- D = nét riêng (đã gặp) − nét riêng (chưa gặp) = {f_b(cau3['d'], 1, dau=True)} điểm.",
               "- **" + {"khai_quat": "Thiếu khái quát sang người lạ**: mô hình vẽ giọng quen tốt hơn rõ. Thêm nhiều giọng "
                                      "(H2 lớn) là đòn bẩy đúng cho phần nét riêng.",
                         "co_mo_hinh": "Vẽ giọng kém cả với người đã gặp**: giới hạn ở cỡ mô hình và đường đưa giọng; thêm dữ "
                                       "liệu không đủ. Ghi vào báo cáo là hạn chế, không đầu tư H2.",
                         "chua_ro": "Chưa đủ để quyết** (D giữa hai ngưỡng hoặc khoảng tin cậy rộng)."}[cau3["ket_qua"]]]
        for n, v in cau3["chon_giong_tru_zero_shot"].items():
            if v:
                md.append(f"- Đo phụ: {mo_ta[n]} − zero-shot, cùng người đã gặp: {f_b(v, 1, dau=True)} điểm nét riêng.")
    md += ["", "## Đo phụ: phổ mel sinh so với mel thật (người chưa gặp)", ""]
    if "loi" in mel:
        md.append(f"- Không tính được: {mel['loi']}")
    elif mel:
        md += ["Tỉ lệ phương sai theo thời gian (độ mịn; 1 = như thật, nhỏ hơn 1 = mịn hơn thật) và lệch mức trung bình (dB) "
               "theo dải tần.", "",
               "| Cách sinh | " + " | ".join(f"Phương sai {lo // 1000}–{hi // 1000} kHz" for lo, hi in DAI) + " | "
               + " | ".join(f"Lệch mức {lo // 1000}–{hi // 1000} kHz" for lo, hi in DAI) + " |",
               "|---|" + "---|" * (2 * len(DAI))]
        for n, v in mel.items():
            md.append(f"| {mo_ta[n]} | " + " | ".join(zs.so(x, 2) for x in v["ty_le_phuong_sai"]) + " | "
                      + " | ".join(zs.so(x, 1, dau=True) for x in v["lech_muc_db"]) + " |")
    md += ["", "Nghe: mở nghe.html trong cùng thư mục (cần thư mục val_zs/ cạnh nó)."]
    (out / "bao_cao_chan_doan.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    def js(x):
        if isinstance(x, tuple):
            return list(x)
        if isinstance(x, dict):
            return {k: js(v) for k, v in x.items()}
        return x

    (out / "tom_tat.json").write_text(json.dumps(
        {"tong_chua_gap": {n: js(tong(n)) for n in co["val_zs"]}, "cau1": js(cau1), "cau1_dat": dat, "c_sao": c_sao,
         "phan_ra": js(bang_pr), "cau2": js(cau2), "cau3": js(cau3), "mel": js(mel),
         "tag": {f"{c[2]}/{c[0]}": c[3] for c in cs}, "n_chua_gap": len(ids_u), "n_da_gap": len(ids_s)},
        ensure_ascii=False, indent=1), encoding="utf-8")
    if ids_u:
        rows_u = [r for r in cap if r["phan"] == "val_zs"]
        nhan_u = {r["dieu_kien"]: nhan_cua[("val_zs", r["dieu_kien"])] for r in rows_u}
        zs.trang_nghe(out, rows_u, [], nhan_u, mo_ta, co["val_zs"], ids_u, goc_u, {}, so_cau=10)
        p = out / "nghe.html"
        if p.is_file():
            p.write_text(p.read_text(encoding="utf-8").replace("zero-shot tầng 1", "vòng chẩn đoán")
                         .replace("val_zs: người chưa gặp", "25 người chưa gặp"), encoding="utf-8")
    print("\n".join(md))
    print(f"\n[XONG] {out / 'bao_cao_chan_doan.md'}, {out / 'tom_tat.json'}, {out / 'nghe.html'}")


# ------------------------------------------------------------------ nghe-ab (máy nhà)

TRANG_AB = r"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nghe A/B: bản nào giống giọng audio mẫu hơn?</title>
<style>
:root{--nen:#f7f7f5;--the:#fff;--chu:#1d1d1b;--phu:#5f5e5a;--vien:#dcdbd5;--nhan:#2f6fde}
@media (prefers-color-scheme:dark){:root{--nen:#151514;--the:#1f1f1d;--chu:#ecebe6;--phu:#a3a29c;--vien:#3a3936;--nhan:#7aa7ff}}
*{box-sizing:border-box}body{margin:0;background:var(--nen);color:var(--chu);font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:860px;margin:0 auto;padding:24px 16px 64px}h1{font-size:1.4rem;margin:0 0 4px}p.phu{color:var(--phu)}
.the{background:var(--the);border:1px solid var(--vien);border-radius:10px;padding:16px;margin:0 0 14px}
.dau{display:flex;justify-content:space-between;color:var(--phu);font-size:.875rem;margin-bottom:6px}
.ab{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}@media (max-width:640px){.ab{grid-template-columns:1fr}}
.ab>div{border:1px solid var(--vien);border-radius:8px;padding:10px}.ab b{display:block;margin-bottom:6px}audio{width:100%}
label{display:inline-flex;align-items:center;gap:6px;margin:8px 14px 0 0;cursor:pointer}
button{font:inherit;padding:10px 18px;border-radius:8px;border:1px solid var(--nhan);background:var(--nhan);color:#fff;cursor:pointer}
button.phu{background:transparent;color:var(--nhan)}table{border-collapse:collapse}td,th{border-bottom:1px solid var(--vien);padding:6px 10px;text-align:left}
</style></head><body><main>
<h1>Nghe A/B mù: bản nào giống giọng audio mẫu hơn?</h1>
<p class="phu">Mỗi cặp: nghe <b>audio mẫu</b> (giọng cần bắt chước) trước, rồi hai bản A, B đọc cùng một câu (thứ tự ngẫu
nhiên). Chọn bản <b>giống giọng audio mẫu hơn</b>; không phân biệt được thì chọn "như nhau". Nên đeo tai nghe. Câu trả lời
được giữ nếu tải lại trang.</p>
<div id="ds"></div>
<p><button id="xem">Xem kết quả</button> <button class="phu" id="xoa">Làm lại từ đầu</button></p>
<section id="kq" class="the" style="display:none"></section>
<script>
const DATA = __DATA__;
const TEN = __TEN__;
const KHOA = "nghe_ab_cd_" + TEN.moi + "_" + DATA.length;
let tl = {};
try { tl = JSON.parse(localStorage.getItem(KHOA) || "{}"); } catch (e) { tl = {}; }
function luu() { try { localStorage.setItem(KHOA, JSON.stringify(tl)); } catch (e) {} }
const ds = document.getElementById("ds");
for (const d of DATA) {
  const n = String(d.n).padStart(2, "0");
  const el = document.createElement("div"); el.className = "the";
  el.innerHTML = `<div class="dau"><span>Cặp ${d.n} / ${DATA.length}</span><span></span></div>
    <div class="ab"><div><b>Audio mẫu</b><audio controls preload="none" src="wav/${n}_mau.wav"></audio></div>
    <div><b>A</b><audio controls preload="none" src="wav/${n}a.wav"></audio></div>
    <div><b>B</b><audio controls preload="none" src="wav/${n}b.wav"></audio></div></div>
    <div><label><input type="radio" name="c${d.n}" value="a"> A giống hơn</label>
    <label><input type="radio" name="c${d.n}" value="b"> B giống hơn</label>
    <label><input type="radio" name="c${d.n}" value="hoa"> Như nhau</label></div>`;
  el.querySelector(".dau span:last-child").textContent = d.text.length > 90 ? d.text.slice(0, 90) + "…" : d.text;
  for (const r of el.querySelectorAll("input[type=radio]")) {
    if (tl[d.n] === r.value) r.checked = true;
    r.addEventListener("change", () => { tl[d.n] = r.value; luu(); });
  }
  ds.appendChild(el);
}
function sign_p(w, l) {
  const n = w + l; if (n === 0) return 1; const k = Math.max(w, l); let s = 0, c = 1;
  for (let i = 0; i <= n; i++) { if (i > 0) c = c * (n - i + 1) / i; if (i >= k) s += c; }
  return Math.min(1, 2 * s / Math.pow(2, n));
}
document.getElementById("xem").onclick = () => {
  let w = 0, l = 0, h = 0, chua = 0; const dong = [["cap", "ban_moi", "chon", "ket_qua"]];
  for (const d of DATA) {
    const c = tl[d.n]; if (!c) { chua++; continue; }
    const kq = c === "hoa" ? "hoa" : (c === d.moi ? "moi_thang" : "moi_thua");
    if (kq === "hoa") h++; else if (kq === "moi_thang") w++; else l++;
    dong.push([d.n, d.moi, c, kq]);
  }
  const k = document.getElementById("kq"); k.style.display = "block";
  const ap = w >= l ? "ÁP DỤNG cho web (không thua nhiều hơn thắng)" : "KHÔNG áp dụng (thua nhiều hơn thắng)";
  k.innerHTML = `<h2>Kết quả</h2><table><tr><th>${TEN.moi_mo_ta} thắng</th><th>thua</th><th>như nhau</th><th>chưa chọn</th><th>p (dấu)</th></tr>
    <tr><td>${w}</td><td>${l}</td><td>${h}</td><td>${chua}</td><td>${sign_p(w, l).toFixed(3)}</td></tr></table>
    <p><b>${chua ? "Chưa chọn đủ các cặp." : ap}</b></p><p><a id="tai" href="#">Tải CSV</a></p>`;
  const csv = dong.map(r => r.join(",")).join("\n");
  document.getElementById("tai").onclick = (e) => { e.preventDefault();
    const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], {type: "text/csv"}));
    a.download = "ket_qua_nghe_ab_" + TEN.moi + ".csv"; a.click(); };
};
document.getElementById("xoa").onclick = () => { if (confirm("Xóa mọi câu trả lời?")) { tl = {}; luu(); location.reload(); } };
</script></main></body></html>
"""


def cmd_nghe_ab(a):
    out = Path(a.out)
    p = out / "tom_tat.json"
    if not p.is_file():
        sys.exit(f"[LỖI] chưa có {p}: chép tom_tat.json từ My Drive/colab_zs_chan_doan/ket_qua về {out} trước")
    tt = json.loads(p.read_text(encoding="utf-8"))
    if not tt.get("cau1_dat"):
        sys.exit("[KHÔNG CẦN] câu 1 không có cách nào đạt: không có gì để nghe A/B, web giữ nguyên cách sinh")
    moi = tt["c_sao"]
    mo_ta = {c[0]: c[1] for c in doc_cach(out)}
    tag = tt["tag"]
    cap = [r for r in doc_tsv(out / "val_zs" / "cap.tsv") if r["loai"] == "cung_nguoi"]
    theo = defaultdict(dict)
    for r in cap:
        theo[r["dieu_kien"]][r["id"]] = r
    t_moi, t_cu = theo[tag[f"val_zs/{moi}"]], theo[tag["val_zs/web"]]
    chung = sorted(set(t_moi) & set(t_cu))
    tn = defaultdict(list)
    for i in chung:
        tn[t_cu[i]["speaker"]].append(i)
    rng = random.Random(a.seed)
    nguoi = rng.sample(sorted(tn), min(a.so_cap, len(tn)))
    thu = [rng.choice(sorted(tn[s])) for s in nguoi]
    d = out / "nghe_ab"
    if d.exists():
        shutil.rmtree(d)
    (d / "wav").mkdir(parents=True)
    data = []
    for n, i in enumerate(thu, 1):
        moi_la = "a" if rng.random() < 0.5 else "b"
        shutil.copy2(out / "val_zs" / t_cu[i]["audio_mau_wav"], d / "wav" / f"{n:02d}_mau.wav")
        for ab in ("a", "b"):
            r = t_moi[i] if ab == moi_la else t_cu[i]
            shutil.copy2(out / "val_zs" / r["file"], d / "wav" / f"{n:02d}{ab}.wav")
        data.append({"n": n, "cau": i, "text": t_cu[i]["text_norm"], "moi": moi_la})
    (d / "dap_an.json").write_text(json.dumps({"moi": moi, "cu": "web", "cap": data}, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    trang = (TRANG_AB.replace("__DATA__", json.dumps(data, ensure_ascii=False))
             .replace("__TEN__", json.dumps({"moi": moi, "moi_mo_ta": mo_ta.get(moi, moi)}, ensure_ascii=False)))
    (d / "index.html").write_text(trang, encoding="utf-8")
    print(f"[XONG] {d / 'index.html'}: {len(data)} cặp, {mo_ta.get(moi, moi)} so với web, mỗi cặp một người khác nhau. Mở "
          "bằng trình duyệt, nghe hết, bấm \"Xem kết quả\", tải CSV gửi lại.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lenh", choices=["sinh", "do", "phan-tich", "nghe-ab"])
    ap.add_argument("--out", default=str(ROOT / "do_zs_chan_doan"))
    ap.add_argument("--h2", default=str(ROOT / "do_zs_h2"), help="Thư mục đo bước 3 (val_zs_nha.tsv: 246 câu, 25 người)")
    ap.add_argument("--g1", default=str(ROOT / "do_zs_h1"), help="Chỉ khi --h2 không có val_zs_nha.tsv: dựng lại như zs_h2.py")
    ap.add_argument("--pabu", default=str(ROOT / "data/matcha/pho_nen/test_pabu.tsv"))
    ap.add_argument("--du-lieu", default=str(ROOT / "data/matcha/pho_nen"),
                    help="Thư mục PhoAudiobook ở máy nhà (metadata.tsv, filelists/, wavs/)")
    ap.add_argument("--goc", default=str(ROOT / "_demo_moi"), help="Cây Matcha có tools_vi")
    ap.add_argument("--chi", nargs="*", default=[], help="sinh: chỉ các cách này (nhãn)")
    ap.add_argument("--n", type=int, default=0, help="sinh: số câu người chưa gặp (0 = cả 246; nhỏ hơn chỉ để chạy thử)")
    ap.add_argument("--n-da-gap", type=int, default=0, help="sinh: số người đã gặp (0 = cả 200; nhỏ hơn chỉ để chạy thử)")
    ap.add_argument("--gpu", action="store_true", help="Cho dùng GPU (mặc định chỉ CPU)")
    ap.add_argument("--rieng", nargs="*", default=[], help="(notebook Colab truyền vào; không dùng)")
    ap.add_argument("--asr-model", default="vinai/PhoWhisper-medium")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--so-cap", type=int, default=10, help="nghe-ab: số cặp (mỗi cặp một người)")
    ap.add_argument("--seed", type=int, default=0, help="nghe-ab: seed chọn câu và thứ tự A/B")
    a = ap.parse_args()
    {"sinh": cmd_sinh, "do": cmd_do, "phan-tich": cmd_phan_tich, "nghe-ab": cmd_nghe_ab}[a.lenh](a)


if __name__ == "__main__":
    main()
