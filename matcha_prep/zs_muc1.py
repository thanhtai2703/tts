#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đo zero-shot mức 1: chỉ chỉnh lúc sinh, không đổi trọng số của ct_abc (giữ một mô hình cho hai chế độ). Luật Z2 trong
docs/KE_HOACH_KHOA_LUAN.md mục 3.7, viết trước khi đo. "Audio mẫu" = đoạn audio ~3 s của giọng cần bắt chước (không phải
mô tả bằng chữ).

Bốn lệnh theo thứ tự; lệnh nào cũng chạy lại được (phần đã xong thì bỏ qua). Mọi cách sinh chạy trên cùng một thiết bị vì
CUDA và CPU cho nhiễu khác nhau dù cùng seed; cách web được sinh lại trong cùng thư mục để làm mốc so:
  conda activate danh_gia
  python matcha_prep/zs_muc1.py gan-nhat --gpu    # WavLM-SV: tâm giọng 710 người PhoAudiobook, người gần mỗi audio mẫu
  conda activate matcha_demo
  python matcha_prep/zs_muc1.py sinh --gpu        # 8 cách sinh x (25 câu val_zs + 2 file của Tài x 5 câu)
  conda activate danh_gia
  python matcha_prep/zs_muc1.py do --gpu          # ECAPA mọi file, WavLM-SV để chọn bản (chon8), ASR PhoWhisper-medium
  conda activate matcha_demo
  python matcha_prep/zs_muc1.py phan-tich         # -> <out>/bao_cao_muc1.md, tom_tat.json, nghe.html

Cách sinh. Mọi cách: ct_abc 19 999, K1, T 0,3, 10 bước, seed theo câu, ID rỗng (trừ knn), HiFi-GAN universal + khử rè 0,02
(trừ bigvgan); cùng câu, cùng audio mẫu như zs_tang1.py, nên so được theo cặp câu:
  web       đúng tab zero-shot của web (mốc so)
  bigvgan   vocoder BigVGAN v2 22 kHz thay HiFi-GAN universal (cùng mel với web)
  knn1      ID của người train (PhoAudiobook) có tâm giọng gần audio mẫu nhất, cộng audio mẫu
  knn10     ID trộn của 10 người gần nhất, trọng số theo độ giống, cộng audio mẫu
  cfg2      CFG 2 kiểu giong ở mọi bước (đã đo ở Z1; chỉ làm đối chứng cho hai dòng dưới, không xét luật)
  cfg2sau   CFG 2 chỉ ở 5 bước cuối (t >= 0,5)
  cfg2giua  CFG 2 chỉ ở 5 bước giữa (0,2 <= t < 0,7)
  chon8     sinh 8 bản (4 cửa sổ audio mẫu x 2 seed; bản w1s1 trùng cách web), giữ bản gần cả câu nguồn audio mẫu nhất
Tìm người gần nhất và chọn bản dùng WavLM-SV (microsoft/wavlm-base-plus-sv); số chính dùng ECAPA như Z1, để không chọn và
chấm bằng cùng một mô hình. Tham chiếu để tìm người và chọn bản là cả câu nguồn của audio mẫu (trên web là file người dùng
tải lên), không bao giờ là câu đích.

Số đo như zs_tang1.py: SECS cặp = cos ECAPA(câu sinh, câu thật cùng câu của đúng người); % giống = (SECS cặp - sàn) /
(trần - sàn), trần = câu thật khác của cùng người, sàn = câu thật của người lạ cùng giới. CER: PhoWhisper-medium.
Kiểm lại trên câu mới (luật Z2-2): sinh với --n 125 --chi web <nhãn> vào thư mục khác, rồi phan-tich --bo-dau 25 (bỏ 25
câu đã dùng ở lượt đầu; thứ tự câu và audio mẫu không phụ thuộc --n).
"""
import argparse
import json
import os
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

CT = zs.CT
BIGVGAN_DIR = ROOT.parent / "Matcha-TTS" / "third_party" / "BigVGAN"
ID_PHO = range(100, 810)            # ID PhoAudiobook trong bảng ID (configs/data/pho_nen.yaml)
SO_GAN = 20                         # số người gần nhất ghi vào gan_nhat.tsv
UV = (4, 2)                         # chon8: 4 cửa sổ audio mẫu x 2 seed
# Luật Z2 (docs/KE_HOACH_KHOA_LUAN.md mục 3.7), viết 02/12/2026 trước khi đo
Z2_DSECS, Z2_DCER = 0.02, 1.0       # Z2-1, như luật 1 của Z1: SECS cặp tăng >= 0,02 (cận dưới > 0), CER tăng <= 1,0 điểm
Z2_DSECS_LAI, Z2_DCER_LAI = 0.01, 0.5   # Z2-2, kiểm lại trên câu mới (như ngưỡng áp vào web của Z1)
XET_LUAT = ("bigvgan", "knn1", "knn10", "cfg2sau", "cfg2giua", "chon8")


def cach_sinh(a):
    """(nhãn, mô tả, tham số thêm cho sinh_audio_mau.py, tên thư mục sinh_audio_mau.py đặt cho cách đó)."""
    b = "ct_abc_step019999_round" + ("" if a.buoc == 10 else f"_s{a.buoc}") + "_t0.3"
    k = "_k1_sc"
    gn = str(Path(a.out) / "gan_nhat.tsv")
    cfg = ["--cfg-w", "2", "--cfg-kieu", "giong"]
    return [
        ("web", "Web hiện tại (T 0,3, audio mẫu 3 s, universal + khử rè 0,02)", [], f"{b}{k}_kr0.02"),
        ("bigvgan", "Vocoder BigVGAN v2", ["--vocoder", "bigvgan", "--bigvgan-dir", str(a.bigvgan_dir)], f"{b}{k}_bigvgan"),
        ("knn1", "ID người train gần nhất + audio mẫu", ["--gan-nhat", gn, "--k-gan-nhat", "1"], f"{b}{k}_knn1_kr0.02"),
        ("knn10", "ID trộn 10 người gần nhất + audio mẫu", ["--gan-nhat", gn, "--k-gan-nhat", "10"],
         f"{b}{k}_knn10_kr0.02"),
        ("cfg2", "CFG 2 mọi bước (đối chứng)", cfg, f"{b}_cfg2-giong{k}_kr0.02"),
        ("cfg2sau", "CFG 2, 5 bước cuối", cfg + ["--cfg-khoang", "0.5", "1"], f"{b}_cfg2-giong-ck0.5-1{k}_kr0.02"),
        ("cfg2giua", "CFG 2, 5 bước giữa", cfg + ["--cfg-khoang", "0.2", "0.7"], f"{b}_cfg2-giong-ck0.2-0.7{k}_kr0.02"),
        ("chon8", f"Chọn 1 trong {UV[0] * UV[1]} bản ({UV[0]} cửa sổ x {UV[1]} seed)",
         ["--ung-vien", str(UV[0]), str(UV[1])], f"{b}{k}_uv{UV[0]}x{UV[1]}_kr0.02"),
    ]


def nguon_day_du(a):
    """Hàm: dòng cap.tsv -> cả câu nguồn của audio mẫu (val_zs) hoặc file người dùng (rieng)."""
    tsv = {r["id"]: Path(r["wav"]) for r in zs.doc_tsv(Path(a.out) / "val_zs_nha.tsv")}
    rieng = {f"rieng_{Path(p).stem}": Path(p) for p in a.rieng}

    def f(r):
        p = rieng.get(r["audio_mau_id"]) or tsv.get(r["audio_mau_id"])
        if p is None:
            sys.exit(f"[LỖI] không biết câu nguồn của audio mẫu {r['audio_mau_id']}")
        return p
    return f


def chon_ban(out: Path, uv: list, cache: dict, nguon) -> dict:
    """chon8: (phần, id câu) -> dòng của bản có cos WavLM-SV lớn nhất với cả câu nguồn audio mẫu; hòa thì bản đứng trước
    theo tên (w1s1 trước). Thêm cột cos_chon."""
    import numpy as np

    def W(p: Path):
        c = cache.get(zs.khoa(p))
        if c is None or "wavlm" not in c:
            sys.exit(f"[LỖI] chưa có WavLM-SV của {p}: chạy python matcha_prep/zs_muc1.py do (env danh_gia)")
        v = np.asarray(c["wavlm"], dtype=np.float64)
        return v / np.linalg.norm(v)

    nhom = defaultdict(list)
    for r in uv:
        nhom[(r["phan"], r["id"])].append(r)
    chon = {}
    for k, rs in nhom.items():
        ref = W(nguon(rs[0]))
        diem = [(float(W(out / r["phan"] / r["file"]) @ ref), r) for r in sorted(rs, key=lambda r: r["file"])]
        best = max(diem, key=lambda t: t[0])
        chon[k] = dict(best[1], cos_chon=best[0])
    return chon


# ------------------------------------------------------------------ gan-nhat

def cmd_gan_nhat(a):
    import numpy as np

    if not a.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"       # "" trên Windows là xóa biến, GPU vẫn thấy
    import danh_gia as dg

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    du_lieu = Path(a.du_lieu)
    thu_muc = du_lieu / "wavs"
    nguoi = sorted(int(p.name) for p in thu_muc.iterdir() if p.is_dir() and p.name.isdigit() and int(p.name) in ID_PHO)
    if a.so_nguoi:
        nguoi = nguoi[:a.so_nguoi]                       # chỉ để chạy thử
    clip = {}
    for s in nguoi:
        fs = sorted((thu_muc / str(s)).glob("*.wav"))
        if len(fs) > a.so_cau:                           # lấy đều theo thứ tự tên file (trải trên các chương sách)
            fs = [fs[i] for i in np.linspace(0, len(fs) - 1, a.so_cau).round().astype(int)]
        if fs:
            clip[s] = fs
    if len(clip) < 2:
        sys.exit(f"[LỖI] {thu_muc}: chưa thấy thư mục wav của người PhoAudiobook (ID 100–809)")
    nguon = {}
    for r in zs.doc_tsv(a.tsv):                          # mọi câu val_zs (câu nào cũng có thể là nguồn audio mẫu)
        p = du_lieu / Path(r["wav"]).relative_to("data/pho_nen")
        if not p.is_file():
            sys.exit(f"[LỖI] không thấy {p} (thư mục --du-lieu có đủ wavs/val_zs chưa?)")
        nguon[r["id"]] = (p, r["speaker"])
    for p in map(Path, a.rieng):
        if not p.is_file():
            sys.exit(f"[LỖI] không thấy {p}")
        nguon[f"rieng_{p.stem}"] = (p, f"rieng:{p.stem}")

    path = out / "do" / "wavlm_gan_nhat.jsonl"
    cache = zs.doc_cache(path)
    tat_ca = list(dict.fromkeys([p for fs in clip.values() for p in fs] + [p for p, _ in nguon.values()]))
    todo = [p for p in tat_ca if "wavlm" not in cache.get(zs.khoa(p), {})]
    device = "cuda" if a.gpu else "cpu"
    print(f"[GẦN NHẤT] {len(clip)} người x tối đa {a.so_cau} câu, {len(nguon)} nguồn audio mẫu; WavLM-SV {len(todo)} file "
          f"chưa đo, thiết bị {device}", flush=True)
    ten = dg.WAVLM_SV
    t0 = time.time()
    for i in range(0, len(todo), 1000):                  # lưu sau mỗi 1000 file: dừng giữa chừng không mất phần đã đo
        part = todo[i:i + 1000]
        emb, ten = dg.wavlm_embed(part, device)
        for p, v in emb.items():
            cache[zs.khoa(p)] = {"k": zs.khoa(p), "wavlm": [round(float(x), 6) for x in v]}
        zs.luu_cache(path, cache)
        xong = i + len(part)
        con = (time.time() - t0) / xong * (len(todo) - xong)
        print(f"  {xong}/{len(todo)} file, {(time.time() - t0) / 60:.1f} phút, còn khoảng {con / 60:.0f} phút", flush=True)

    def E(p):
        v = np.asarray(cache[zs.khoa(p)]["wavlm"], dtype=np.float64)
        return v / np.linalg.norm(v)

    ids_ng = sorted(clip)
    tam = np.stack([np.mean([E(p) for p in clip[s]], axis=0) for s in ids_ng])
    tam /= np.linalg.norm(tam, axis=1, keepdims=True)
    top1 = {}
    with (out / "gan_nhat.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("nguon_id\tspeaker\tids\tsims\n")
        for nid, (p, sp) in nguon.items():
            sims = tam @ E(p)
            j = np.argsort(-sims)[:SO_GAN]
            fh.write(f"{nid}\t{sp}\t{','.join(str(ids_ng[x]) for x in j)}\t{','.join(f'{sims[x]:.4f}' for x in j)}\n")
            top1[nid] = float(sims[j[0]])
    S = tam @ tam.T
    np.fill_diagonal(S, np.nan)
    gan_train = float(np.nanmean(np.nanmax(S, axis=1)))
    vz = [v for k, v in top1.items() if not k.startswith("rieng_")]
    tt = {"mo_hinh": ten, "so_nguoi": len(clip), "so_cau_moi_nguoi": a.so_cau,
          "top1_val_zs_tb": float(np.mean(vz)), "top1_rieng": {k: v for k, v in top1.items() if k.startswith("rieng_")},
          "gan_nhat_giua_nguoi_train_tb": gan_train}
    (out / "gan_nhat.json").write_text(json.dumps(tt, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[XONG] {out / 'gan_nhat.tsv'}: độ giống WavLM-SV của người gần nhất với audio mẫu val_zs trung bình "
          f"{tt['top1_val_zs_tb']:.3f} (giữa các người train với nhau: {gan_train:.3f}); "
          + ", ".join(f"{k[6:]} {v:.3f}" for k, v in tt["top1_rieng"].items())
          + ".\nBước sau (env matcha_demo): python matcha_prep/zs_muc1.py sinh --gpu")


# ------------------------------------------------------------------ sinh

def du_cach(thu_muc: Path, nhan: str, tag: str, mong: int) -> bool:
    if nhan != "chon8":
        return zs.du(thu_muc, tag, mong)
    p = thu_muc / "cap.tsv"
    if not p.is_file():
        return False
    rs = [r for r in zs.doc_tsv(p) if r["dieu_kien"] == tag and r["loai"] == "ung_vien"]
    return len(rs) == mong * UV[0] * UV[1] and all((thu_muc / r["file"]).is_file() for r in rs)


def cmd_sinh(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tsv = out / "val_zs_nha.tsv"
    if not tsv.is_file():
        zs.tao_tsv(Path(a.tsv), tsv, Path(a.du_lieu))
    cs = [c for c in cach_sinh(a) if not a.chi or c[0] in a.chi]
    if any(c[0].startswith("knn") for c in cs) and not (out / "gan_nhat.tsv").is_file():
        sys.exit(f"[LỖI] chưa có {out / 'gan_nhat.tsv'}: chạy trước (env danh_gia) python matcha_prep/zs_muc1.py gan-nhat "
                 f"--out {out}")
    if any(c[0] == "bigvgan" for c in cs) and not (Path(a.bigvgan_dir) / "bigvgan.py").is_file():
        sys.exit(f"[LỖI] không thấy {Path(a.bigvgan_dir) / 'bigvgan.py'} (--bigvgan-dir)")
    script = Path(a.goc) / "tools_vi" / "sinh_audio_mau.py"
    rieng = [Path(p) for p in a.rieng]
    thieu = [str(p) for p in [script, ROOT / CT, *rieng] if not p.is_file()]
    if thieu:
        sys.exit(f"[LỖI] thiếu file: {thieu}")
    phan = [("val_zs", a.n, [])] + ([("rieng", a.n_rieng, ["--audio-mau-rieng", *map(str, rieng)])] if rieng else [])
    viec = [(c, p) for c in cs for p in phan]
    env = dict(os.environ, **({} if a.gpu else {"CUDA_VISIBLE_DEVICES": "-1"}))
    t_bd = time.time()
    for i, ((nhan, mo_ta, them, tag), (ten_phan, n, extra)) in enumerate(viec, 1):
        thu_muc = out / ten_phan
        mong = n * (len(rieng) if ten_phan == "rieng" else 1)
        if du_cach(thu_muc, nhan, tag, mong):
            print(f"[{i}/{len(viec)}] {nhan} / {ten_phan}: đã đủ, bỏ qua", flush=True)
            continue
        cmd = [sys.executable, str(script), "--ckpt", str(ROOT / CT), "--tsv", str(tsv), "--n", str(n),
               "--out", str(thu_muc), *zs.CHUNG, *(["--steps", str(a.buoc)] if a.buoc != 10 else []), *them, *extra,
               *([] if a.gpu else ["--cpu"])]
        so_file = mong * (UV[0] * UV[1] if nhan == "chon8" else 1)
        print(f"\n[{i}/{len(viec)}] {nhan} / {ten_phan}: {so_file} file — {mo_ta}", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=str(a.goc), env=env)
        if r.returncode != 0:
            sys.exit(f"[LỖI] {nhan} / {ten_phan} dừng (mã {r.returncode}). Sửa xong chạy lại đúng lệnh này: phần đã xong "
                     "được bỏ qua")
        if not du_cach(thu_muc, nhan, tag, mong):
            sys.exit(f"[LỖI] {nhan} / {ten_phan}: không thấy đủ file của {tag} trong {thu_muc}")
        print(f"[{i}/{len(viec)}] xong sau {(time.time() - t0) / 60:.1f} phút; đã chạy {(time.time() - t_bd) / 60:.1f} phút",
              flush=True)
    print(f"\n[XONG] sinh -> {out}. Bước sau (env danh_gia): python matcha_prep/zs_muc1.py do --out {out}"
          + (" --gpu" if a.gpu else ""))


# ------------------------------------------------------------------ do

def cmd_do(a, cach=None, wavlm_tat_ca=False):
    """cach: danh sách (nhãn, mô tả, tham số, thư mục) thay cho cach_sinh(a) (matcha_prep/zs_h1.py dùng lại bước đo này).
    wavlm_tat_ca: đo WavLM-SV cho MỌI câu sinh và câu thật (thước đo thứ hai, matcha_prep/zs_tham_chieu.py); mặc định chỉ
    bản ứng viên và câu nguồn của chúng như cũ."""
    if not a.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import danh_gia as dg
    from pipeline import p5_build

    out = Path(a.out)
    nhan_cua = {c[3]: c[0] for c in (cach if cach is not None else cach_sinh(a))}
    cap = [r for r in zs.doc_cap(out) if r["dieu_kien"] in nhan_cua]
    if not cap:
        sys.exit(f"[LỖI] chưa có dòng nào trong {out}/val_zs/cap.tsv: chạy python matcha_prep/zs_muc1.py sinh "
                 "(env matcha_demo) trước")
    nguon = nguon_day_du(a)
    sinh = sorted({out / r["phan"] / r["file"] for r in cap})
    am = sorted({out / r["phan"] / r["audio_mau_wav"] for r in cap})
    goc = sorted({out / "val_zs" / "_goc" / f"{r['id']}.wav" for r in cap if r["phan"] == "val_zs"})
    uv = [r for r in cap if r["loai"] == "ung_vien"]
    can_w = sorted({out / r["phan"] / r["file"] for r in uv} | {nguon(r) for r in uv})
    if wavlm_tat_ca:
        can_w = sorted(set(can_w) | set(sinh) | set(goc))
    tat_ca = sorted(set(sinh + am + goc + [Path(p) for p in a.rieng]))
    thieu = [p for p in tat_ca + can_w if not p.is_file()]
    if thieu:
        sys.exit(f"[LỖI] thiếu {len(thieu)} file, ví dụ {thieu[:3]}")
    path = out / "do" / "dac_trung.jsonl"
    cache = zs.doc_cache(path)
    for p in set(tat_ca + can_w):
        cache.setdefault(zs.khoa(p), {"k": zs.khoa(p)})
    device = "cuda" if a.gpu else "cpu"
    print(f"[ĐO] {len(sinh)} câu sinh ({len(uv)} bản ứng viên), {len(goc)} câu thật, {len(am)} audio mẫu; thiết bị "
          f"{device}", flush=True)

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
        print(f"[WavLM-SV] {len(todo)} file" + (" (mọi câu sinh và câu thật)" if wavlm_tat_ca else
                                                 " (bản ứng viên và câu nguồn audio mẫu của chúng)"), flush=True)
        emb, _ = dg.wavlm_embed(todo, device)
        for p, v in emb.items():
            cache[zs.khoa(p)]["wavlm"] = [round(float(x), 6) for x in v]
        zs.luu_cache(path, cache)
        print(f"  xong sau {time.time() - t0:.0f} s", flush=True)
    chon = chon_ban(out, uv, cache, nguon) if uv else {}

    # CER vào luật cho mọi cách trên val_zs: bản cung_nguoi của các cách thường, bản được chọn của chon8, và câu thật
    can_asr = sorted({out / "val_zs" / r["file"] for r in cap if r["phan"] == "val_zs" and r["loai"] == "cung_nguoi"}
                     | {out / "val_zs" / r["file"] for (ph, _), r in chon.items() if ph == "val_zs"})
    can_asr = can_asr + goc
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
        if r["phan"] == "val_zs":
            ref[out / "val_zs" / "_goc" / f"{r['id']}.wav"] = r["text_norm"]
    for p in can_asr:
        c = cache[zs.khoa(p)]
        c["hyp"] = p5_build.normalize_text(c["asr"]) if c["asr"] else ""
        c["cer"] = float(dg.cer(ref[p], c["hyp"]))
    zs.luu_cache(path, cache)
    print(f"\n[XONG] đo -> {path}. Bước sau (env matcha_demo): python matcha_prep/{Path(sys.argv[0]).name} phan-tich "
          f"--out {out}")


# ------------------------------------------------------------------ phan-tich

def cmd_phan_tich(a):
    import numpy as np

    out = Path(a.out)
    cs = cach_sinh(a)
    mo_ta = {c[0]: c[1] for c in cs}
    nhan_cua = {c[3]: c[0] for c in cs}
    thu_tu = [c[0] for c in cs]
    cap = [r for r in zs.doc_cap(out) if r["dieu_kien"] in nhan_cua]
    cache = zs.doc_cache(out / "do" / "dac_trung.jsonl")
    if not cap or not cache:
        sys.exit("[LỖI] chưa sinh hoặc chưa đo: chạy zs_muc1.py sinh (env matcha_demo) rồi zs_muc1.py do (env danh_gia)")

    def lay(p: Path, k: str):
        c = cache.get(zs.khoa(p))
        if c is None or k not in c:
            sys.exit(f"[LỖI] chưa đo {p} ({k}), hoặc file đã sinh lại sau khi đo: chạy python matcha_prep/zs_muc1.py do "
                     "(env danh_gia)")
        return c[k]

    def E(p: Path):
        v = np.asarray(lay(p, "ecapa"), dtype=np.float64)
        return v / np.linalg.norm(v)

    def cer_cua(p: Path) -> float:
        c = cache.get(zs.khoa(p), {})
        return c["cer"] * 100 if "cer" in c else float("nan")

    nguon = nguon_day_du(a)
    uv = [r for r in cap if r["loai"] == "ung_vien"]
    chon = chon_ban(out, uv, cache, nguon) if uv else {}
    dong = [r for r in cap if r["loai"] == "cung_nguoi"] + [dict(r, loai="cung_nguoi") for r in chon.values()]
    vz_all = [r for r in dong if r["phan"] == "val_zs"]
    # Thứ tự câu = thứ tự vòng tròn theo người của sinh_audio_mau (như nhau ở mọi cách sinh và mọi --n), nên --bo-dau 25 bỏ
    # đúng 25 câu của lượt đầu
    co_id = {r["id"] for r in vz_all}
    ids = [i for i in dict.fromkeys(r["id"] for r in cap if r["phan"] == "val_zs") if i in co_id][a.bo_dau:]
    if len(ids) < 3:
        sys.exit(f"[LỖI] chỉ còn {len(ids)} câu sau --bo-dau {a.bo_dau}")
    tap = set(ids)
    vz = [r for r in vz_all if r["id"] in tap]
    rr = [r for r in dong if r["phan"] == "rieng"]
    nguoi = {r["id"]: r["speaker"] for r in vz}
    goc = {i: out / "val_zs" / "_goc" / f"{i}.wav" for i in ids}
    Eg = {i: E(goc[i]) for i in ids}
    theo_nguoi = defaultdict(list)
    for i in ids:
        theo_nguoi[nguoi[i]].append(i)
    f0 = {s: zs.trung_vi_f0([goc[i] for i in ii]) for s, ii in theo_nguoi.items()}
    gioi = {s: ("nam" if f < zs.NGUONG_NAM_HZ else "nữ") for s, f in f0.items()}
    tran, san, co_san = {}, {}, {}
    for i in ids:
        cung = [j for j in theo_nguoi[nguoi[i]] if j != i]
        la = [j for j in ids if nguoi[j] != nguoi[i] and gioi[nguoi[j]] == gioi[nguoi[i]]]
        co_san[i] = bool(la)
        la = la or [j for j in ids if nguoi[j] != nguoi[i]]
        tran[i] = float(np.mean([Eg[i] @ Eg[j] for j in cung])) if cung else float("nan")
        san[i] = float(np.mean([Eg[i] @ Eg[j] for j in la]))

    m = defaultdict(dict)                                          # nhãn -> id -> số đo
    for r in vz:
        n, i = nhan_cua[r["dieu_kien"]], r["id"]
        f = out / "val_zs" / r["file"]
        s = float(E(f) @ Eg[i])
        ok = co_san[i] and tran[i] > san[i]
        m[n][i] = {"secs": s, "giong": (s - san[i]) / (tran[i] - san[i]) * 100 if ok else float("nan"), "cer": cer_cua(f)}
    co = [n for n in thu_tu if n in m]
    tong = {n: {k: zs.tb_ci(x[k] for x in m[n].values()) for k in ("secs", "giong", "cer")} for n in co}
    cer_that = zs.tb_ci([cer_cua(goc[i]) for i in ids])

    def hieu(n1, n0, k):
        chung = [i for i in ids if i in m[n1] and i in m[n0]]
        return zs.tb_ci(m[n1][i][k] - m[n0][i][k] for i in chung)

    lai = a.bo_dau > 0                                             # kiểm lại trên câu mới: luật Z2-2
    ng_s, ng_c = (Z2_DSECS_LAI, Z2_DCER_LAI) if lai else (Z2_DSECS, Z2_DCER)
    quyet = {}
    if "web" in m:
        for n in XET_LUAT:
            if n in m:
                ds, dc = hieu(n, "web", "secs"), hieu(n, "web", "cer")
                quyet[n] = {"dsecs": ds, "dgiong": hieu(n, "web", "giong"), "dcer": dc,
                            "dat": bool(ds[0] >= ng_s and ds[0] - ds[1] > 0 and dc[0] <= ng_c)}
        if "cfg2" in m:
            quyet["cfg2"] = {"dsecs": hieu("cfg2", "web", "secs"), "dgiong": hieu("cfg2", "web", "giong"),
                             "dcer": hieu("cfg2", "web", "cer")}

    # thông tin thêm: người gần nhất (knn), cách chọn (chon8)
    them = []
    gn_path = out / "gan_nhat.json"
    if gn_path.is_file() and any(n.startswith("knn") for n in co):
        g = json.loads(gn_path.read_text(encoding="utf-8"))
        them.append(f"- knn: độ giống WavLM-SV giữa audio mẫu val_zs và tâm giọng của người train gần nhất trung bình "
                    f"{zs.so(g['top1_val_zs_tb'])}; giữa mỗi người train với người train gần nhất của họ "
                    f"{zs.so(g['gan_nhat_giua_nguoi_train_tb'])} ({g['so_nguoi']} người, mỗi người tối đa "
                    f"{g['so_cau_moi_nguoi']} câu).")
    tran_chon = None
    if chon:
        cv = {i: r for (ph, i), r in chon.items() if ph == "val_zs" and i in tap}
        w1s1 = sum(r["file"].endswith("__w1s1.wav") for r in cv.values())
        tot_nhat = defaultdict(float)
        for r in uv:
            if r["phan"] == "val_zs" and r["id"] in tap:
                tot_nhat[r["id"]] = max(tot_nhat[r["id"]], float(E(out / "val_zs" / r["file"]) @ Eg[r["id"]]))
        tran_chon = zs.tb_ci(tot_nhat[i] for i in ids if i in tot_nhat)
        them.append(f"- chon8: bản được chọn trùng cách web (w1s1) ở {w1s1}/{len(cv)} câu. Nếu chọn đúng bản tốt nhất theo "
                    f"ECAPA (biết trước câu thật, không làm được khi dùng thật) thì SECS cặp là {zs.f_ci(tran_chon)}: đây "
                    "chỉ là trần của cách chọn, không phải luật.")

    # ---- báo cáo
    md = ["# Zero-shot mức 1: chỉnh lúc sinh (luật Z2)", "",
          f"- Ngày {time.strftime('%Y-%m-%d %H:%M')}; luật Z2 trong docs/KE_HOACH_KHOA_LUAN.md mục 3.7, viết trước khi đo."
          + (f" **Kiểm lại trên câu mới (Z2-2): bỏ {a.bo_dau} câu đầu đã dùng ở lượt đầu.**" if lai else ""),
          f"- {len(ids)} câu val_zs của {len(theo_nguoi)} người chưa gặp; ± là khoảng tin cậy 95 % (t, theo câu).",
          "- SECS cặp = cos ECAPA giữa câu sinh và câu thật cùng câu của đúng người. % giống = (SECS cặp − sàn) / (trần − "
          "sàn): 0 là như một người lạ cùng giới, 100 là như chính người đó đọc câu khác.",
          f"- Trần trung bình {zs.so(float(np.nanmean(list(tran.values()))))}, sàn trung bình "
          f"{zs.so(float(np.mean(list(san.values()))))}; CER audio thật {zs.f_ci(cer_that, 1)} %.",
          "- Giới theo trung vị F0: " + ", ".join(f"{s} {f:.0f} Hz ({gioi[s]})" for s, f in f0.items()) + ".", ""]
    khong_san = sorted({nguoi[i] for i in ids if not co_san[i]})
    if khong_san:
        md += [f"- {', '.join(khong_san)}: không có người lạ cùng giới nên không tính % giống; SECS cặp và luật vẫn tính đủ.",
               ""]
    md += ["## 1. Từng cách sinh trên val_zs", "", "| Cách sinh | n | SECS cặp | % giống | CER % |", "|---|---|---|---|---|"]
    for n in co:
        t = tong[n]
        md.append(f"| {mo_ta[n]} | {t['secs'][2]} | {zs.f_ci(t['secs'])} | {zs.f_ci(t['giong'], 0)} | "
                  f"{zs.f_ci(t['cer'], 1)} |")
    md += ["", f"## 2. So với cách web (theo cặp câu): luật {'Z2-2' if lai else 'Z2-1'}", "",
           f"Ngưỡng: Δ SECS cặp ≥ +{zs.so(ng_s, 2)} với cận dưới > 0, Δ CER ≤ +{zs.so(ng_c, 1)} điểm.", "",
           "| Cách sinh | Δ SECS cặp | Δ % giống | Δ CER (điểm) | Kết quả |", "|---|---|---|---|---|"]
    for n in co:
        if n in quyet:
            q = quyet[n]
            kq = "đối chứng, không xét luật" if "dat" not in q else ("**đạt**" if q["dat"] else "không đạt")
            md.append(f"| {mo_ta[n]} | {zs.f_ci(q['dsecs'], 3, dau=True)} | {zs.f_ci(q['dgiong'], 0, dau=True)} | "
                      f"{zs.f_ci(q['dcer'], 1, dau=True)} | {kq} |")
    md += ["", "## 3. Theo người: Δ SECS cặp so với web", "",
           "| Cách sinh | " + " | ".join(sorted(theo_nguoi)) + " |", "|---|" + "---|" * len(theo_nguoi)]
    for n in co:
        if n == "web" or "web" not in m:
            continue
        o = []
        for sp in sorted(theo_nguoi):
            d = [m[n][i]["secs"] - m["web"][i]["secs"] for i in theo_nguoi[sp] if i in m[n] and i in m["web"]]
            o.append(zs.so(float(np.mean(d)), 3, True) if d else "—")
        md.append(f"| {mo_ta[n]} | " + " | ".join(o) + " |")
    if them:
        md += ["", "## 4. Ghi chú", ""] + them
    rieng_file = {Path(p).stem: Path(p) for p in a.rieng}
    if rr and not lai:
        md += ["", "## 5. Audio của bạn (không xét luật)", "",
               "Không có câu thật thứ hai của người trong file nên chỉ so câu sinh với chính đoạn audio mẫu mô hình nhận "
               "(SECS với audio mẫu); số này luôn cao hơn SECS cặp, chỉ dùng để so giữa các cách sinh.", "",
               "| Cách sinh | " + " | ".join(sorted(rieng_file)) + " |", "|---|" + "---|" * len(rieng_file)]
        for n in co:
            o = []
            for st in sorted(rieng_file):
                v = [float(E(out / "rieng" / r["file"]) @ E(out / "rieng" / r["audio_mau_wav"])) for r in rr
                     if nhan_cua[r["dieu_kien"]] == n and r["speaker"] == f"rieng:{st}"]
                o.append(zs.f_ci(zs.tb_ci(v)) if v else "—")
            md.append(f"| {mo_ta[n]} | " + " | ".join(o) + " |")
    md += ["", "## 6. Kết luận theo luật", ""]
    if "web" in tong:
        md.append(f"- Mốc so: cách web đạt {zs.so(tong['web']['giong'][0], 0)} % giống, SECS cặp "
                  f"{zs.f_ci(tong['web']['secs'])} (Z1 trên CPU: 0,668, 58 %).")
    dat = [n for n in XET_LUAT if n in quyet and quyet[n]["dat"]]
    for n in XET_LUAT:
        if n in quyet:
            if quyet[n]["dat"]:
                viec = ("nghe mù A/B 10 cặp với web; không thua nhiều hơn thắng thì áp vào tab zero-shot." if lai else
                        "kiểm lại trên câu mới (Z2-2: sinh --n 125 --chi web " + n + " vào thư mục khác, phan-tich "
                        "--bo-dau 25).")
                md.append(f"- {mo_ta[n]}: **đạt** → {viec}")
            else:
                md.append(f"- {mo_ta[n]}: không đạt → không áp.")
    if not lai and len(dat) >= 2:
        md.append(f"- Có {len(dat)} cách đạt ({', '.join(dat)}): theo luật Z2-3, thử thêm tổ hợp của chúng với cùng ngưỡng "
                  "Z2-1.")
    if not dat and quyet:
        md.append("- Không cách nào đạt: zero-shot giữ cấu hình web; chỉnh lúc sinh không đủ, ghi vào báo cáo cùng số đo.")
    md += ["", "Nghe: mở nghe.html trong cùng thư mục."]
    (out / "bao_cao_muc1.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    def js(x):
        if isinstance(x, tuple):
            return list(x)
        if isinstance(x, dict):
            return {k: js(v) for k, v in x.items()}
        return x

    (out / "tom_tat.json").write_text(json.dumps({"tong": js(tong), "quyet": js(quyet), "f0": f0, "gioi": gioi,
                                                  "n_cau": len(ids), "bo_dau": a.bo_dau,
                                                  "tran_chon8": js(tran_chon) if tran_chon else None},
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    zs.trang_nghe(out, vz, rr, nhan_cua, mo_ta, co, ids, goc, rieng_file)
    p = out / "nghe.html"
    p.write_text(p.read_text(encoding="utf-8").replace("zero-shot tầng 1", "zero-shot mức 1"), encoding="utf-8")
    print("\n".join(md))
    print(f"\n[XONG] {out / 'bao_cao_muc1.md'}, {out / 'tom_tat.json'}, {out / 'nghe.html'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lenh", choices=["gan-nhat", "sinh", "do", "phan-tich"])
    ap.add_argument("--out", default=str(ROOT / "do_zs_muc1"))
    ap.add_argument("--goc", default=str(ROOT / "_demo_moi"), help="Cây Matcha có tools_vi (sinh)")
    ap.add_argument("--tsv", default=str(ROOT / "data/matcha/pho_nen/val_zs.tsv"))
    ap.add_argument("--du-lieu", default=str(ROOT / "data/matcha/pho_nen"), help="Thư mục thay cho data/pho_nen của cột wav")
    ap.add_argument("--rieng", nargs="*", default=[str(ROOT / "zeroshot_nam.wav"), str(ROOT / "zeroshot_nu.wav")],
                    help="Audio mẫu riêng (audio Tài đã thử trên web); --rieng không kèm file = bỏ phần này")
    ap.add_argument("--n", type=int, default=25, help="Số câu val_zs (vòng tròn theo người)")
    ap.add_argument("--n-rieng", type=int, default=5, help="Số câu cho mỗi file audio mẫu riêng")
    ap.add_argument("--chi", nargs="*", default=None,
                    help="Chỉ các cách sinh này (nhãn: web bigvgan knn1 knn10 cfg2 cfg2sau cfg2giua chon8)")
    ap.add_argument("--bigvgan-dir", default=str(BIGVGAN_DIR), help="Mã BigVGAN (third_party/BigVGAN của bản clone Matcha)")
    ap.add_argument("--so-cau", type=int, default=10, help="gan-nhat: số câu mỗi người train để dựng tâm giọng")
    ap.add_argument("--so-nguoi", type=int, default=0, help="gan-nhat: chỉ N người đầu (chạy thử; 0 = tất cả)")
    ap.add_argument("--bo-dau", type=int, default=0,
                    help="phan-tich: bỏ N câu đầu (kiểm lại trên câu mới, luật Z2-2: --n 125 rồi --bo-dau 25)")
    ap.add_argument("--buoc", type=int, default=10, help="Số bước ODE (chỉ để chạy thử nhanh; luật dùng 10)")
    ap.add_argument("--gpu", action="store_true", help="Cho dùng GPU (mặc định chỉ CPU)")
    ap.add_argument("--asr-model", default="vinai/PhoWhisper-medium")
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()
    nhan = {c[0] for c in cach_sinh(a)}
    if a.chi and set(a.chi) - nhan:
        ap.error(f"--chi: nhãn không biết {sorted(set(a.chi) - nhan)}; có {sorted(nhan)}")
    {"gan-nhat": cmd_gan_nhat, "sinh": cmd_sinh, "do": cmd_do, "phan-tich": cmd_phan_tich}[a.lenh](a)


if __name__ == "__main__":
    main()
