#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đo zero-shot tầng 1 ở máy nhà, trên CPU (docs/KE_HOACH_KHOA_LUAN.md mục 3.7, "Z1. Đo zero-shot tầng 1"; luật viết trước
khi đo). "Audio mẫu" = đoạn audio ~3 s của giọng cần bắt chước (không phải mô tả bằng chữ).

Ba lệnh theo thứ tự; lệnh nào cũng chạy lại được (phần đã xong thì bỏ qua):
  conda activate matcha_demo
  python matcha_prep/zs_tang1.py sinh        # 8 cách sinh x (25 câu val_zs + 2 file audio của Tài x 5 câu)
  conda activate danh_gia
  python matcha_prep/zs_tang1.py do          # ECAPA mọi file; ASR PhoWhisper-medium các câu sinh và câu thật
  conda activate matcha_demo
  python matcha_prep/zs_tang1.py phan-tich   # -> <out>/bao_cao_tang1.md, tom_tat.json, nghe.html

Luật Z1-3b (xu hướng của mô hình nền qua 21 mốc 100k–200k, mỗi 5 000 bước; chỉ val_zs, không ASR). Chạy trên GPU máy
nhà thì sinh đủ 21 mốc vào thư mục mới, vì CUDA và CPU cho nhiễu khác nhau dù cùng seed; 3 mốc chung với lần CPU của Z1
dùng để kiểm lệch (--so-voi):
  conda activate matcha_demo
  python matcha_prep/zs_tang1.py sinh --xu-huong --gpu --out E:/Research/Final/do_zs_xu_huong_gpu
  conda activate danh_gia
  python matcha_prep/zs_tang1.py do --gpu --out E:/Research/Final/do_zs_xu_huong_gpu
  conda activate matcha_demo
  python matcha_prep/zs_tang1.py xu-huong --out E:/Research/Final/do_zs_xu_huong_gpu --so-voi E:/Research/Final/do_zs_tang1
  # -> <out>/bao_cao_xu_huong.md, xu_huong.json
Luật Z1-3c (dừng sớm ở 300k): kéo pho_nen_step=289999/294999/299999.ckpt về runs/matcha_pho_nen_tiep/checkpoints, rồi
  python matcha_prep/zs_tang1.py sinh --xu-huong --gpu --moc 290000 295000 300000 --out E:/Research/Final/do_zs_xu_huong_gpu
  (rồi do --gpu và xu-huong với cùng --out; kết luận ở mục 5 của báo cáo)
  Thêm --moc 390000 395000 400000 (pho_nen_step=389999/394999/399999.ckpt): mục 6, nền 400k so với 200k (không phải luật)

Cách sinh. Mọi cách: ID rỗng, 10 bước ODE, K1, seed theo câu (cùng seed nên so theo cặp câu), không sinh bản audio mẫu
người khác (sinh_audio_mau.py --khong-khac):
  web     ct_abc 19 999, T 0,3, audio mẫu 3 s, HiFi-GAN universal + khử rè 0,02 (đúng tab zero-shot của web)
  t0667   như web, T 0,667
  cfg2    như web, CFG w = 2 kiểu giong
  am6s    như web, audio mẫu 6 s
  ft050k  như web, vocoder HiFi-GAN tinh chỉnh g_00050000 + khử rè 0,00025 (vocoder chọn giọng của web)
  nen100, nen150, nen200   mô hình nền pho_nen ở 99 999 / 149 999 / 199 999 bước (bộ độ dài tất định), còn lại như web
Câu: 25 câu val_zs (5 người chưa gặp x 5; bỏ câu có từ nước ngoài theo ba điều kiện của giai_doan_a.py ds-tieng-anh);
audio mẫu = 3 s có nhiều tiếng nói nhất của một câu KHÁC cùng người. Audio của Tài (--rieng): mỗi file làm audio mẫu cho 5
câu đầu, đọc như tab zero-shot của web (-20 LUFS).

Số đo (ECAPA speechbrain/spkrec-ecapa-voxceleb, cùng hàm của danh_gia.py):
  SECS cặp  cos(câu sinh, câu thật cùng câu của đúng người): tham chiếu cố định, so được giữa mọi cách sinh (số chính)
  trần      cos(câu thật, các câu thật khác của cùng người); sàn: cos(câu thật, câu thật của người lạ cùng giới)
  % giống   (SECS cặp - sàn) / (trần - sàn): 0 = như một người lạ cùng giới, 100 = như chính người đó đọc câu khác
  Chỉ số audio mẫu (chỉ để đặt file của Tài cạnh val_zs, không đọc như % giống vì câu sinh bám sát đúng đoạn nó nhận):
  (cos(câu sinh, audio mẫu) - sàn) / (trần - sàn), trần = cos(câu thật, audio mẫu), sàn = cos(câu thật của người lạ cùng
  giới, audio mẫu). File của Tài không có câu thật thứ hai nên trần lấy trung bình val_zs.
  Người val_zs không có người lạ cùng giới (val_zs có 1 nam): không tính % giống và chỉ số audio mẫu cho người đó.
  Giới: trung vị F0 (Praat, 60-500 Hz) dưới 165 Hz là nam.
"""
import argparse
import csv
import html
import json
import math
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
CHUNG = ["--cach-do-dai", "tb", "--seed-theo-cau", "--khu-re", "0.02", "--temperature", "0.3", "--steps", "10",
         "--khong-khac"]
CT = "runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt"
NEN = "runs/matcha_pho_nen/checkpoints/pho_nen_step={}.ckpt"
NEN_TIEP = "runs/matcha_pho_nen_tiep/checkpoints/pho_nen_step={}.ckpt"     # mốc sau 200k (train tiếp, kéo từ máy thuê)
HIFI_FT = "runs/hifigan_ft/g_00050000"
NGUONG_NAM_HZ = 165.0
# Luật Z1 (docs/KE_HOACH_KHOA_LUAN.md mục 3.7), viết trước khi đo
Z1_DSECS, Z1_DCER = 0.02, 1.0          # luật 1, 2: SECS cặp tăng >= 0,02 (cận dưới > 0), CER tăng <= 1,0 điểm
Z1_DSECS_NEN = 0.01                    # luật 3: nền 200k - 150k
Z1_THAP_HON = 15.0                     # luật 4: chỉ số audio mẫu của file Tài thấp hơn val_zs quá 15 điểm
ASR_CACH = {"web", "t0667", "cfg2", "am6s", "ft050k"}      # cách sinh có CER trong luật (zs_tang1.py do mặc định)
# Luật Z1-3b, viết trước khi đo (sau khi Z1-3 đạt nhờ chủ yếu 2/5 người)
NEN_XU_HUONG = tuple(range(100000, 200001, 5000))          # 21 mốc mô hình nền
Z1B_TANG = 0.03                                            # SECS cặp tăng mỗi lần gấp đôi số bước (cận dưới > 0)
Z1B_NGUOI = 4                                              # số người val_zs (trên 5) có hệ số góc dương
# Luật Z1-3c (dừng sớm ở 300k), viết 27/11/2026 trước khi train tiếp: trung bình 3 mốc 290k–300k so với 190k–200k
NEN_DS_TRUOC = (190000, 195000, 200000)
NEN_DS_SAU = (290000, 295000, 300000)
Z1C_TANG = 0.013                                           # nửa mức dự kiến +0,027 (hệ số góc Z1-3b +0,045)
# Đo thêm 29/11/2026, không phải luật: Z1-3c đo muộn, lúc chuỗi đã qua 400k; mô hình nền mà các chặng sau dùng là 399 999
NEN_DS_400 = (390000, 395000, 400000)


def cach_nen(buocs):
    """Cách sinh của mô hình nền ở các mốc (bước tròn: 100000 là checkpoint 099999), cùng tham số với dòng web."""
    return [(f"nen{b // 1000}", f"Mô hình nền {b // 1000}k bước", (NEN if b <= 200000 else NEN_TIEP).format(f"{b - 1:06d}"),
             [], f"pho_nen_step{b - 1:06d}_round_t0.3_k1_sc_kr0.02") for b in buocs]


def moc_xu_huong(a) -> tuple:
    """Các mốc của sinh --xu-huong: --moc nếu có, không thì 21 mốc 100k–200k."""
    return tuple(a.moc) if a.moc else NEN_XU_HUONG


def cach_sinh():
    """(nhãn, mô tả, checkpoint tương đối ROOT, tham số thêm, tên thư mục sinh_audio_mau.py đặt cho cách đó)."""
    k = "_k1_sc"
    nen = cach_nen((100000, 150000, 200000))
    return [
        ("web", "Web hiện tại (T 0,3, audio mẫu 3 s, universal + khử rè 0,02)", CT, [],
         f"ct_abc_step019999_round_t0.3{k}_kr0.02"),
        ("t0667", "T 0,667", CT, ["--temperature", "0.667"], f"ct_abc_step019999_round_t0.667{k}_kr0.02"),
        ("cfg2", "CFG 2", CT, ["--cfg-w", "2", "--cfg-kieu", "giong"], f"ct_abc_step019999_round_t0.3_cfg2-giong{k}_kr0.02"),
        ("am6s", "Audio mẫu 6 s", CT, ["--giay-audio-mau", "6"], f"ct_abc_step019999_round_t0.3{k}_am6s_kr0.02"),
        ("ft050k", "Vocoder ft050k", CT,
         ["--vocoder", "hifigan_ft", "--hifigan-ft", str(ROOT / HIFI_FT), "--khu-re", "0.00025"],
         f"ct_abc_step019999_round_t0.3{k}_hifigan_ft"),
        *nen,
    ]


def doc_tsv(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def doc_cap(out: Path) -> list[dict]:
    rows = []
    for phan in ("val_zs", "rieng"):
        p = out / phan / "cap.tsv"
        if p.is_file():
            for r in doc_tsv(p):
                r["phan"] = phan
                rows.append(r)
    return rows


def khoa(p: Path) -> str:
    """Khóa cache như danh_gia.py: đường dẫn + cỡ + thời điểm sửa (sinh lại file là đo lại)."""
    st = p.stat()
    return f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}"


def doc_cache(path: Path) -> dict:
    cache = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cache[r["k"]] = r
    return cache


def luu_cache(path: Path, cache: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in cache.values()), encoding="utf-8")
    tmp.replace(path)


# ------------------------------------------------------------------ sinh

def tao_tsv(src: Path, dst: Path, du_lieu: Path):
    """val_zs.tsv (cột wav tương đối thư mục Matcha: data/pho_nen/...) -> bản cho máy nhà: đường dẫn tuyệt đối dưới
    du_lieu, bỏ câu có từ nước ngoài (ba điều kiện của giai_doan_a.py ds-tieng-anh: không theo cấu trúc âm tiết tiếng Việt,
    có f/j/w/z, espeak "vi" tự chuyển sang tiếng khác). Chỉ lọc tập đo, không đổi IPA."""
    import re

    sys.path.insert(0, str(HERE))
    import vi_frontend
    from build_da_giong import _AM_TIET
    from phonemizer.backend import EspeakBackend

    vi_frontend._espeak()
    co_co = EspeakBackend("vi", preserve_punctuation=False, language_switch="keep-flags", with_stress=True, tie=True)
    nho = {}

    def tu_ngoai(text: str) -> list[str]:
        out = []
        for w in vi_frontend.words_of(text):
            w = w.rstrip(".,!?;:'")
            if w and w not in nho:
                nho[w] = (not _AM_TIET.match(w) or re.search(r"[fjwz]", w) is not None
                          or "(" in co_co.phonemize([w], strip=True)[0])
            if w and nho[w]:
                out.append(w)
        return out

    rows = doc_tsv(src)
    giu, bo = [], []
    for r in rows:
        w = tu_ngoai(r["text_norm"])
        if w:
            bo.append((r["id"], r["speaker"], " ".join(w)))
            continue
        rel = Path(r["wav"]).relative_to("data/pho_nen")
        r = dict(r, wav=str((du_lieu / rel).as_posix()))
        if not Path(r["wav"]).is_file():
            sys.exit(f"[LỖI] không thấy {r['wav']} (thư mục --du-lieu có đủ wavs/val_zs chưa?)")
        giu.append(r)
    cot = list(rows[0].keys())
    with dst.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\t".join(cot) + "\n")
        for r in giu:
            fh.write("\t".join(r[k] for k in cot) + "\n")
    with dst.with_name("val_zs_bo_tu_ngoai.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("id\tspeaker\ttu\n" + "".join("\t".join(x) + "\n" for x in bo))
    dem = defaultdict(int)
    for r in giu:
        dem[r["speaker"]] += 1
    print(f"[CÂU] {src}: giữ {len(giu)}/{len(rows)} câu, bỏ {len(bo)} câu có từ nước ngoài; theo người {dict(dem)} -> {dst}")


def du(thu_muc: Path, tag: str, mong: int) -> bool:
    p = thu_muc / "cap.tsv"
    if not p.is_file():
        return False
    rs = [r for r in doc_tsv(p) if r["dieu_kien"] == tag and r["loai"] == "cung_nguoi"]
    return len(rs) == mong and all((thu_muc / r["file"]).is_file() for r in rs)


def cmd_sinh(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tsv = out / "val_zs_nha.tsv"
    if not tsv.is_file():
        tao_tsv(Path(a.tsv), tsv, Path(a.du_lieu))
    script = Path(a.goc) / "tools_vi" / "sinh_audio_mau.py"
    rieng = [] if a.xu_huong else [Path(p) for p in a.rieng]       # Z1-3b chỉ cần val_zs
    cs = [c for c in (cach_nen(moc_xu_huong(a)) if a.xu_huong else cach_sinh()) if not a.chi or c[0] in a.chi]
    can = [script, *rieng, *{ROOT / c[2] for c in cs}] + ([ROOT / HIFI_FT] if any(c[0] == "ft050k" for c in cs) else [])
    thieu = [str(p) for p in can if not p.is_file()]
    if thieu:
        sys.exit(f"[LỖI] thiếu file: {thieu}")
    phan = [("val_zs", a.n, [])] + ([("rieng", a.n_rieng, ["--audio-mau-rieng", *map(str, rieng)])] if rieng else [])
    viec = [(c, p) for c in cs for p in phan]
    env = dict(os.environ, **({} if a.gpu else {"CUDA_VISIBLE_DEVICES": "-1"}))   # "" trên Windows là xóa biến
    t_bd = time.time()
    for i, ((nhan, mo_ta, ck, them, tag), (ten_phan, n, extra)) in enumerate(viec, 1):
        thu_muc = out / ten_phan
        mong = n * (len(rieng) if ten_phan == "rieng" else 1)
        if du(thu_muc, tag, mong):
            print(f"[{i}/{len(viec)}] {nhan} / {ten_phan}: đã đủ {mong} file, bỏ qua", flush=True)
            continue
        cmd = [sys.executable, str(script), "--ckpt", str(ROOT / ck), "--tsv", str(tsv), "--n", str(n),
               "--out", str(thu_muc), *CHUNG, *them, *extra, *([] if a.gpu else ["--cpu"])]
        print(f"\n[{i}/{len(viec)}] {nhan} / {ten_phan}: {mong} câu — {mo_ta}", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=str(a.goc), env=env)
        if r.returncode != 0:
            sys.exit(f"[LỖI] {nhan} / {ten_phan} dừng (mã {r.returncode}). Sửa xong chạy lại đúng lệnh này: phần đã xong "
                     "được bỏ qua")
        if not du(thu_muc, tag, mong):
            sys.exit(f"[LỖI] {nhan} / {ten_phan}: không thấy đủ {mong} file của {tag} trong {thu_muc}")
        print(f"[{i}/{len(viec)}] xong sau {(time.time() - t0) / 60:.1f} phút; đã chạy {(time.time() - t_bd) / 60:.1f} phút",
              flush=True)
    print(f"\n[XONG] sinh -> {out}. Bước sau (env danh_gia): python matcha_prep/zs_tang1.py do"
          + (", rồi (env matcha_demo): python matcha_prep/zs_tang1.py xu-huong" if a.xu_huong else ""))


# ------------------------------------------------------------------ do

def cmd_do(a):
    if not a.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"       # "" trên Windows là xóa biến, GPU vẫn thấy
    sys.path.insert(0, str(HERE))
    import danh_gia as dg
    from pipeline import p5_build

    out = Path(a.out)
    cap = doc_cap(out)
    if not cap:
        sys.exit(f"[LỖI] chưa có {out}/val_zs/cap.tsv: chạy python matcha_prep/zs_tang1.py sinh (env matcha_demo) trước")
    sinh = sorted({out / r["phan"] / r["file"] for r in cap})
    am = sorted({out / r["phan"] / r["audio_mau_wav"] for r in cap})
    goc = sorted({out / "val_zs" / "_goc" / f"{r['id']}.wav" for r in cap if r["phan"] == "val_zs"})
    rieng = sorted({Path(p) for p in a.rieng})
    tat_ca = sinh + am + goc + rieng
    thieu = [p for p in tat_ca if not p.is_file()]
    if thieu:
        sys.exit(f"[LỖI] thiếu {len(thieu)} file, ví dụ {thieu[:3]}")
    path = out / "do" / "dac_trung.jsonl"
    cache = doc_cache(path)
    for p in tat_ca:
        cache.setdefault(khoa(p), {"k": khoa(p)})
    device = "cuda" if a.gpu else "cpu"
    print(f"[ĐO] {len(sinh)} câu sinh, {len(goc)} câu thật, {len(am)} audio mẫu, {len(rieng)} file riêng; thiết bị {device}",
          flush=True)

    todo = [p for p in tat_ca if "ecapa" not in cache[khoa(p)]]
    if todo:
        t0 = time.time()
        print(f"[ECAPA] {len(todo)} file", flush=True)
        for p, v in dg.ecapa_embed(todo, device, a.batch_size).items():
            cache[khoa(p)]["ecapa"] = [round(float(x), 6) for x in v]
        luu_cache(path, cache)
        print(f"  xong sau {time.time() - t0:.0f} s", flush=True)

    # CER chỉ vào luật Z1-1, Z1-2 (các cách trên ct_abc, val_zs): mặc định ASR chỉ các câu đó và câu thật (ASR trên CPU
    # khoảng 10 s mỗi câu); --asr-tat-ca thì đo cả mô hình nền và audio của Tài
    nhan_cua = {c[4]: c[0] for c in cach_sinh()}
    if a.asr_tat_ca:
        can_asr = sinh + goc
    else:
        can_asr = sorted({out / r["phan"] / r["file"] for r in cap
                          if r["phan"] == "val_zs" and nhan_cua.get(r["dieu_kien"]) in ASR_CACH})
        # câu thật chỉ cần ASR làm mốc CER cho các cách trên; thư mục không có cách nào cần CER (chỉ mô hình nền, Z1-3b)
        # thì bỏ hẳn ASR
        can_asr = can_asr + goc if can_asr else []
    todo = [p for p in can_asr if "asr" not in cache[khoa(p)]]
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
                cache[khoa(p)]["asr"] = (t or "").strip()
            luu_cache(path, cache)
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
        c = cache[khoa(p)]
        c["hyp"] = p5_build.normalize_text(c["asr"]) if c["asr"] else ""
        c["cer"] = float(dg.cer(ref[p], c["hyp"]))
    luu_cache(path, cache)
    print(f"\n[XONG] đo -> {path}. Bước sau (env matcha_demo): python matcha_prep/zs_tang1.py phan-tich "
          "(hoặc xu-huong nếu vừa sinh --xu-huong)")


# ------------------------------------------------------------------ phan-tich

def t975(df: int) -> float:
    """Phân vị 97,5 % của Student t (khai triển Cornish-Fisher; df = 24 cho 2,064)."""
    z = 1.959964
    return (z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3))


def tb_ci(xs) -> tuple[float, float, int]:
    xs = [x for x in xs if x == x]
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan"), 0
    m = sum(xs) / n
    if n < 2:
        return m, float("nan"), n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, t975(n - 1) * sd / math.sqrt(n), n


def so(x: float, nd: int = 3, dau: bool = False) -> str:
    if x != x:
        return "—"
    s = f"{x:+.{nd}f}" if dau else f"{x:.{nd}f}"
    return s.replace(".", ",")


def f_ci(t, nd=3, nhan=1.0, dau=False) -> str:
    m, h, _ = t
    return f"{so(m * nhan, nd, dau)} ± {so(h * nhan, nd)}" if h == h else so(m * nhan, nd, dau)


def trung_vi_f0(paths) -> float:
    import numpy as np
    import parselmouth

    fs = []
    for p in paths:
        pt = parselmouth.Sound(str(p)).to_pitch(time_step=0.01, pitch_floor=60.0, pitch_ceiling=500.0)
        f = pt.selected_array["frequency"]
        fs.append(f[f > 0])
    f = np.concatenate(fs) if fs else np.array([])
    return float(np.median(f)) if f.size else float("nan")


def cmd_phan_tich(a):
    import numpy as np

    out = Path(a.out)
    cap = doc_cap(out)
    cache = doc_cache(out / "do" / "dac_trung.jsonl")
    if not cap or not cache:
        sys.exit("[LỖI] chưa sinh hoặc chưa đo: chạy zs_tang1.py sinh (env matcha_demo) rồi zs_tang1.py do (env danh_gia)")

    def lay(p: Path, k: str):
        c = cache.get(khoa(p))
        if c is None or k not in c:
            sys.exit(f"[LỖI] chưa đo {p} ({k}), hoặc file đã sinh lại sau khi đo: chạy python matcha_prep/zs_tang1.py do "
                     "(env danh_gia)")
        return c[k]

    def E(p: Path):
        return np.asarray(lay(p, "ecapa"), dtype=np.float64)

    def cer_cua(p: Path) -> float:
        """CER % của một file; NaN khi bước đo bỏ ASR file đó (mặc định chỉ đo 5 cách trên ct_abc)."""
        c = cache.get(khoa(p), {})
        return c["cer"] * 100 if "cer" in c else float("nan")

    def cos(u, v) -> float:
        return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))

    cs = cach_sinh()
    mo_ta = {c[0]: c[1] for c in cs}
    nhan_cua = {c[4]: c[0] for c in cs}
    thu_tu = [c[0] for c in cs]

    # ---- val_zs: câu đích, câu thật, giới, trần, sàn
    vz = [r for r in cap if r["phan"] == "val_zs" and r["dieu_kien"] in nhan_cua and r["loai"] == "cung_nguoi"]
    if not vz:
        sys.exit("[LỖI] chưa có dòng val_zs nào của các cách sinh")
    ids = list(dict.fromkeys(r["id"] for r in vz))                # giữ thứ tự vòng tròn theo người của sinh_audio_mau
    nguoi = {r["id"]: r["speaker"] for r in vz}
    goc = {i: out / "val_zs" / "_goc" / f"{i}.wav" for i in ids}
    Eg = {i: E(goc[i]) for i in ids}
    theo_nguoi = defaultdict(list)
    for i in ids:
        theo_nguoi[nguoi[i]].append(i)
    rieng_rows = [r for r in cap if r["phan"] == "rieng" and r["dieu_kien"] in nhan_cua and r["loai"] == "cung_nguoi"]
    rieng_file = {Path(p).stem: Path(p) for p in a.rieng}
    f0 = {s: trung_vi_f0([goc[i] for i in ii]) for s, ii in theo_nguoi.items()}
    for st in sorted({r["speaker"].split(":", 1)[1] for r in rieng_rows}):
        if st not in rieng_file:
            sys.exit(f"[LỖI] dòng rieng của {st} nhưng --rieng không có file {st}.wav")
        f0[f"rieng:{st}"] = trung_vi_f0([rieng_file[st]])
    gioi = {s: ("nam" if f < NGUONG_NAM_HZ else "nữ") for s, f in f0.items()}

    def nguoi_la(s_goc: str) -> tuple[list[str], bool]:
        """Câu thật của người lạ cùng giới (False nếu không có ai cùng giới: lấy mọi người khác)."""
        js = [j for j in ids if nguoi[j] != s_goc and gioi[nguoi[j]] == gioi[s_goc]]
        return (js, True) if js else ([j for j in ids if nguoi[j] != s_goc], False)

    tran, san, cung_gioi = {}, {}, {}
    for i in ids:
        cung = [j for j in theo_nguoi[nguoi[i]] if j != i]
        tran[i] = float(np.mean([cos(Eg[i], Eg[j]) for j in cung])) if cung else float("nan")
        js, cung_gioi[i] = nguoi_la(nguoi[i])
        san[i] = float(np.mean([cos(Eg[i], Eg[j]) for j in js]))

    m = defaultdict(dict)                                          # nhãn -> id -> số đo
    for r in vz:
        n, i = nhan_cua[r["dieu_kien"]], r["id"]
        f, am = out / "val_zs" / r["file"], out / "val_zs" / r["audio_mau_wav"]
        ef, ea = E(f), E(am)
        s = cos(ef, Eg[i])
        js, _ = nguoi_la(nguoi[i])
        tran_am, san_am = cos(Eg[i], ea), float(np.mean([cos(Eg[j], ea) for j in js]))
        # % giống chỉ tính khi có người lạ cùng giới làm sàn: sàn khác giới thấp hơn nhiều, làm % giống cao giả
        ok = cung_gioi[i]
        m[n][i] = {"secs": s,
                   "giong": (s - san[i]) / (tran[i] - san[i]) * 100 if ok and tran[i] > san[i] else float("nan"),
                   "secs_am": cos(ef, ea), "tran_am": tran_am, "san_am": san_am,
                   "giong_am": (cos(ef, ea) - san_am) / (tran_am - san_am) * 100 if ok and tran_am > san_am
                   else float("nan"),
                   "cer": cer_cua(f)}
    co = [n for n in thu_tu if n in m]
    cer_that = tb_ci([cer_cua(goc[i]) for i in ids])

    def bang_dk(n):
        v = list(m[n].values())
        return {k: tb_ci(x[k] for x in v) for k in ("secs", "giong", "secs_am", "giong_am", "cer")}

    tong = {n: bang_dk(n) for n in co}

    def hieu(n1, n0, k):
        chung = [i for i in ids if i in m[n1] and i in m[n0]]
        return tb_ci(m[n1][i][k] - m[n0][i][k] for i in chung)

    # ---- luật
    quyet = {}

    def dat_z1(n):
        ds, dc = hieu(n, "web", "secs"), hieu(n, "web", "cer")
        ok = ds[0] >= Z1_DSECS and ds[0] - ds[1] > 0 and dc[0] <= Z1_DCER
        return {"dsecs": ds, "dgiong": hieu(n, "web", "giong"), "dcer": dc, "dat": bool(ok)}

    if "web" in m:
        for n in ("t0667", "cfg2", "am6s", "ft050k"):
            if n in m:
                quyet[n] = dat_z1(n)
    for n1, n0 in (("nen150", "nen100"), ("nen200", "nen150"), ("web", "nen200")):
        if n1 in m and n0 in m:
            quyet[f"{n1}-{n0}"] = {"dsecs": hieu(n1, n0, "secs"), "dgiong": hieu(n1, n0, "giong"),
                                   "dcer": hieu(n1, n0, "cer")}
    if "nen200-nen150" in quyet:
        d = quyet["nen200-nen150"]["dsecs"]
        quyet["nen200-nen150"]["dat"] = bool(d[0] >= Z1_DSECS_NEN and d[0] - d[1] > 0)

    # ---- audio của Tài
    tran_am_tb = {n: float(np.mean([x["tran_am"] for x in m[n].values()])) for n in co}
    mr = defaultdict(lambda: defaultdict(list))                    # nhãn -> tên file -> [số đo từng câu]
    for r in rieng_rows:
        n, st = nhan_cua[r["dieu_kien"]], r["speaker"].split(":", 1)[1]
        f, am = out / "rieng" / r["file"], out / "rieng" / r["audio_mau_wav"]
        ef, ea = E(f), E(am)
        js = [j for j in ids if gioi[nguoi[j]] == gioi[f"rieng:{st}"]] or ids     # người val_zs cùng giới với file
        san_am = float(np.mean([cos(Eg[j], ea) for j in js]))
        tr = tran_am_tb.get(n, float("nan"))
        mr[n][st].append({"secs_am": cos(ef, ea), "secs_file": cos(ef, E(rieng_file[st])), "san_am": san_am,
                          "giong_am": (cos(ef, ea) - san_am) / (tr - san_am) * 100 if tr > san_am else float("nan"),
                          "cer": cer_cua(f)})
    if "web" in mr and "web" in tong:
        for st, v in mr["web"].items():
            g = tb_ci(x["giong_am"] for x in v)[0]
            quyet[f"rieng:{st}"] = {"giong_am": g, "giong_am_val_zs": tong["web"]["giong_am"][0],
                                    "thap_hon": bool(g < tong["web"]["giong_am"][0] - Z1_THAP_HON)}

    # ---- báo cáo
    md = ["# Zero-shot tầng 1: đo ở máy nhà", "",
          f"- Ngày {time.strftime('%Y-%m-%d %H:%M')}; luật Z1 trong docs/KE_HOACH_KHOA_LUAN.md mục 3.7, viết trước khi đo.",
          f"- {len(ids)} câu val_zs của {len(theo_nguoi)} người chưa gặp; ± là khoảng tin cậy 95 % (t, theo câu).",
          "- SECS cặp = cos ECAPA giữa câu sinh và câu thật cùng câu của đúng người. % giống = (SECS cặp − sàn) / (trần − "
          "sàn): 0 là như một người lạ cùng giới, 100 là như chính người đó đọc câu khác.",
          f"- Trần trung bình {so(float(np.nanmean(list(tran.values()))))}, sàn trung bình "
          f"{so(float(np.mean(list(san.values()))))}; CER audio thật {f_ci(cer_that, 1)} %.",
          "- Giới theo trung vị F0: " + ", ".join(f"{s} {f:.0f} Hz ({gioi[s]})" for s, f in f0.items()) + ".", ""]
    khong_san = sorted({nguoi[i] for i in ids if not cung_gioi[i]})
    if khong_san:
        md.append(f"- {', '.join(khong_san)}: không có người lạ cùng giới trong val_zs nên không tính % giống và chỉ số audio "
                  "mẫu (sàn khác giới làm số cao giả); SECS cặp và các luật theo cặp câu vẫn tính đủ.")
        md.append("")
    md += ["## 1. Từng cách sinh trên val_zs", "",
           "| Cách sinh | n | SECS cặp | % giống | CER % | SECS với audio mẫu | Chỉ số audio mẫu |",
           "|---|---|---|---|---|---|---|"]
    for n in co:
        t = tong[n]
        md.append(f"| {mo_ta[n]} | {t['secs'][2]} | {f_ci(t['secs'])} | {f_ci(t['giong'], 0)} | {f_ci(t['cer'], 1)} | "
                  f"{f_ci(t['secs_am'])} | {f_ci(t['giong_am'], 0)} |")
    md += ["", "Chỉ số audio mẫu = (cos(câu sinh, audio mẫu) − sàn) / (trần − sàn), trần và sàn đo trên chính đoạn audio mẫu "
           "đó. Câu sinh bám sát đúng đoạn nó đã nhận nên chỉ số này cao hơn % giống: chỉ dùng để đặt audio của bạn cạnh "
           "val_zs (mục 4), không đọc như % giống. Dòng \"Audio mẫu 6 s\" đo với chính đoạn 6 s nên không so được ở cột "
           "này; so bằng SECS cặp.", ""]

    def dong_luat(ten, q, nguong):
        kq = "—" if "dat" not in q else ("**đạt**" if q["dat"] else "không đạt")
        return (f"| {ten} | {f_ci(q['dsecs'], 3, dau=True)} | {f_ci(q['dgiong'], 0, dau=True)} | "
                f"{f_ci(q['dcer'], 1, dau=True)} | {nguong} | {kq} |")

    if any(n in quyet for n in ("t0667", "cfg2", "am6s", "ft050k")):
        md += ["## 2. So với cách web (theo cặp câu): luật Z1-1, Z1-2", "",
               "| Cách sinh | Δ SECS cặp | Δ % giống | Δ CER (điểm) | Ngưỡng | Kết quả |", "|---|---|---|---|---|---|"]
        for n in ("t0667", "cfg2", "am6s", "ft050k"):
            if n in quyet:
                md.append(dong_luat(mo_ta[n], quyet[n], f"Δ SECS ≥ +0,02, cận dưới > 0, Δ CER ≤ +{so(Z1_DCER, 1)}"))
        md.append("")
    if any(k.startswith("nen") or k == "web-nen200" for k in quyet):
        md += ["## 3. Mô hình nền qua các mốc: luật Z1-3", "",
               "| So sánh | Δ SECS cặp | Δ % giống | Δ CER (điểm) | Ngưỡng | Kết quả |", "|---|---|---|---|---|---|"]
        for k, ten in (("nen150-nen100", "Nền 150k − 100k"), ("nen200-nen150", "Nền 200k − 150k"),
                       ("web-nen200", "ct_abc (web) − nền 200k")):
            if k in quyet:
                md.append(dong_luat(ten, quyet[k], "Δ SECS ≥ +0,01, cận dưới > 0" if k == "nen200-nen150" else "chỉ để xem"))
        md.append("")
    if mr:
        md += ["## 4. Audio của bạn: luật Z1-4", "",
               "Không có câu thật thứ hai của người trong file, nên chỉ đo được bằng chỉ số audio mẫu; trần lấy trung bình "
               "val_zs cùng cách sinh (ước lượng), sàn là câu thật của người val_zs cùng giới.", "",
               "| Cách sinh | File | Giới | SECS với audio mẫu | Chỉ số audio mẫu | val_zs cùng cách | CER % |",
               "|---|---|---|---|---|---|---|"]
        for n in co:
            for st, v in sorted(mr.get(n, {}).items()):
                md.append(f"| {mo_ta[n]} | {st} | {gioi[f'rieng:{st}']} | {f_ci(tb_ci(x['secs_am'] for x in v))} | "
                          f"{f_ci(tb_ci(x['giong_am'] for x in v), 0)} | {f_ci(tong[n]['giong_am'], 0)} | "
                          f"{f_ci(tb_ci(x['cer'] for x in v), 1)} |")
        md.append("")
    md += ["## 5. Kết luận theo luật", ""]
    if "web" in tong:
        md.append(f"- Hiệu chỉnh tai: cách web đạt {so(tong['web']['giong'][0], 0)} % giống trên val_zs (cảm nhận của Tài "
                  "trên audio riêng: 30–40 %).")
    for n, viec in (("t0667", "kiểm lại trên máy thuê (141 câu), đạt thì áp vào web"),
                    ("cfg2", "kiểm lại trên máy thuê (141 câu), đạt thì áp vào web"),
                    ("am6s", "kiểm lại trên máy thuê (141 câu), đạt thì áp vào web"),
                    ("ft050k", "thêm tinh chỉnh HiFi-GAN trên mel GTA zero-shot của nhiều người vào lần thuê (~7 giờ)")):
        if n in quyet:
            md.append(f"- Z1-{'2' if n == 'ft050k' else '1'}, {mo_ta[n]}: "
                      + (f"**đạt** → {viec}." if quyet[n]["dat"] else "không đạt → không làm."))
    if "nen200-nen150" in quyet:
        md.append("- Z1-3, train thêm: " + ("**còn tăng** → đề xuất train tiếp, nhóm quyết riêng (20–30 giờ, v2 và 2b khởi "
                                             "tạo lại)." if quyet["nen200-nen150"]["dat"] else
                                             "không còn tăng rõ → không train thêm cùng dữ liệu; chỗ nghẽn là số người nói."))
    for k, q in quyet.items():
        if k.startswith("rieng:"):
            md.append(f"- Z1-4, {k[6:]}: chỉ số audio mẫu {so(q['giong_am'], 0)}, val_zs {so(q['giong_am_val_zs'], 0)} → "
                      + ("**thấp hơn rõ**: lệch miền thu âm là một nguyên nhân; ghi hướng dẫn thu audio mẫu." if q["thap_hon"]
                         else "không thấp hơn rõ: file này khó ngang người lạ trong val_zs."))
    md += ["", "Nghe: mở nghe.html trong cùng thư mục."]
    (out / "bao_cao_tang1.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    def js(x):
        if isinstance(x, tuple):
            return list(x)
        if isinstance(x, dict):
            return {k: js(v) for k, v in x.items()}
        return x

    (out / "tom_tat.json").write_text(json.dumps({"tong": js(tong), "quyet": js(quyet), "f0": f0, "gioi": gioi,
                                                  "n_cau": len(ids)}, ensure_ascii=False, indent=1), encoding="utf-8")
    trang_nghe(out, vz, rieng_rows, nhan_cua, mo_ta, co, ids, goc, rieng_file)
    print("\n".join(md))
    print(f"\n[XONG] {out / 'bao_cao_tang1.md'}, {out / 'tom_tat.json'}, {out / 'nghe.html'}")


def trang_nghe(out, vz, rieng_rows, nhan_cua, mo_ta, co, ids, goc, rieng_file, so_cau=5):
    def a_(p: Path) -> str:
        try:
            src = os.path.relpath(p, out).replace(os.sep, "/")
        except ValueError:                               # khác ổ đĩa với thư mục kết quả
            src = Path(p).resolve().as_uri()
        return f'<audio controls preload="none" src="{html.escape(src)}"></audio>'

    theo = defaultdict(dict)
    for r in vz:
        theo[r["id"]][nhan_cua[r["dieu_kien"]]] = r
    nguoi_da = set()
    chon = []
    for i in ids:                                    # mỗi người một câu trước, đủ so_cau câu
        s = next(iter(theo[i].values()))["speaker"]
        if s not in nguoi_da:
            nguoi_da.add(s)
            chon.append(i)
    chon += [i for i in ids if i not in chon][: max(0, so_cau - len(chon))]
    the = ["<!doctype html><html lang='vi'><meta charset='utf-8'><title>Nghe zero-shot tầng 1</title>",
           "<style>body{font-family:system-ui,sans-serif;margin:16px;background:#fff;color:#111}"
           "table{border-collapse:collapse;margin-bottom:24px}td,th{border:1px solid #ccc;padding:6px;vertical-align:top}"
           "th{background:#f3f3f3;text-align:left}td.vb{max-width:360px;font-size:14px}audio{width:220px}</style>",
           "<h1>Nghe zero-shot tầng 1</h1><p>Mỗi hàng là một câu. So từng cách sinh với <b>audio mẫu</b> (giọng cần bắt "
           "chước) và với <b>câu thật</b>.</p>",
           "<h2>val_zs: người chưa gặp</h2><table><tr><th>Câu</th><th>Audio mẫu (3 s)</th><th>Câu thật</th>"
           + "".join(f"<th>{html.escape(mo_ta[n])}</th>" for n in co) + "</tr>"]
    for i in chon[:so_cau]:
        d = theo[i]
        r0 = d.get("web") or next(iter(d.values()))
        the.append(f"<tr><td class='vb'>{html.escape(r0['speaker'])}<br>{html.escape(r0['text_norm'])}</td>"
                   f"<td>{a_(out / 'val_zs' / r0['audio_mau_wav'])}</td><td>{a_(goc[i])}</td>"
                   + "".join(f"<td>{a_(out / 'val_zs' / d[n]['file']) if n in d else '—'}</td>" for n in co) + "</tr>")
    the.append("</table>")
    if rieng_rows:
        theo_r = defaultdict(lambda: defaultdict(dict))
        for r in rieng_rows:
            st = r["speaker"].split(":", 1)[1]
            theo_r[st][r["id"]][nhan_cua[r["dieu_kien"]]] = r
        for st, cau in sorted(theo_r.items()):
            the.append(f"<h2>Audio của bạn: {html.escape(st)}</h2><p>File gốc: {a_(rieng_file[st])}</p><table><tr>"
                       "<th>Câu</th>" + "".join(f"<th>{html.escape(mo_ta[n])}</th>" for n in co) + "</tr>")
            for i, d in cau.items():
                r0 = next(iter(d.values()))
                the.append(f"<tr><td class='vb'>{html.escape(r0['text_norm'])}</td>"
                           + "".join(f"<td>{a_(out / 'rieng' / d[n]['file']) if n in d else '—'}</td>" for n in co) + "</tr>")
            the.append("</table>")
    (out / "nghe.html").write_text("\n".join(the) + "\n</html>\n", encoding="utf-8")


# ------------------------------------------------------------------ xu-huong (luật Z1-3b)

def cmd_xu_huong(a):
    """SECS cặp của mô hình nền qua các mốc 100k–200k; mức tăng mỗi lần gấp đôi số bước = hệ số góc theo log2(bước)."""
    import numpy as np

    out = Path(a.out)
    cap = doc_cap(out)
    cache = doc_cache(out / "do" / "dac_trung.jsonl")
    if not cap or not cache:
        sys.exit("[LỖI] chưa sinh hoặc chưa đo: chạy zs_tang1.py sinh --xu-huong (env matcha_demo) rồi zs_tang1.py do "
                 "(env danh_gia)")
    buoc_cua = {c[4]: int(c[0][3:]) * 1000 for c in cach_nen(NEN_XU_HUONG + NEN_DS_SAU + NEN_DS_400)}
    vz = [r for r in cap if r["phan"] == "val_zs" and r["dieu_kien"] in buoc_cua and r["loai"] == "cung_nguoi"]
    co_buoc = sorted({buoc_cua[r["dieu_kien"]] for r in vz})        # mọi mốc đã sinh (gồm 290k–300k nếu có)
    moc_fit = [b for b in co_buoc if b in NEN_XU_HUONG]              # Z1-3b chỉ khớp trên 100k–200k
    if len(moc_fit) < 3:
        sys.exit(f"[LỖI] mới có {len(co_buoc)} mốc: chạy python matcha_prep/zs_tang1.py sinh --xu-huong (env matcha_demo)")
    thieu = [b // 1000 for b in NEN_XU_HUONG if b not in co_buoc]

    def E_(cache_: dict, p: Path):
        c = cache_.get(khoa(p))
        if c is None or "ecapa" not in c:
            sys.exit(f"[LỖI] chưa đo {p}, hoặc file đã sinh lại sau khi đo: chạy python matcha_prep/zs_tang1.py do "
                     f"--out {p.parents[2]} (env danh_gia)")
        v = np.asarray(c["ecapa"], dtype=np.float64)
        return v / np.linalg.norm(v)

    def E(p: Path):
        return E_(cache, p)

    ids = list(dict.fromkeys(r["id"] for r in vz))
    nguoi = {r["id"]: r["speaker"] for r in vz}
    goc = {i: out / "val_zs" / "_goc" / f"{i}.wav" for i in ids}
    Eg = {i: E(goc[i]) for i in ids}
    s = defaultdict(dict)                                          # bước -> id -> SECS cặp
    for r in vz:
        s[buoc_cua[r["dieu_kien"]]][r["id"]] = float(E(out / "val_zs" / r["file"]) @ Eg[r["id"]])
    ids = [i for i in ids if all(i in s[b] for b in co_buoc)]     # so theo cặp câu: câu có đủ mọi mốc
    theo_nguoi = defaultdict(list)
    for i in ids:
        theo_nguoi[nguoi[i]].append(i)

    # % giống như phan-tich: trần = câu thật khác cùng người, sàn = câu thật người lạ cùng giới (không có thì bỏ câu đó)
    gioi = {sp: "nam" if trung_vi_f0([goc[i] for i in ii]) < NGUONG_NAM_HZ else "nữ" for sp, ii in theo_nguoi.items()}
    tran, san = {}, {}
    for i in ids:
        cung = [j for j in theo_nguoi[nguoi[i]] if j != i]
        la = [j for j in ids if nguoi[j] != nguoi[i] and gioi[nguoi[j]] == gioi[nguoi[i]]]
        if cung and la:
            tran[i] = float(np.mean([Eg[i] @ Eg[j] for j in cung]))
            san[i] = float(np.mean([Eg[i] @ Eg[j] for j in la]))
    ids_g = [i for i in ids if i in tran and tran[i] > san[i]]
    g = {b: {i: (s[b][i] - san[i]) / (tran[i] - san[i]) * 100 for i in ids_g} for b in co_buoc}

    x = np.log2(np.asarray(moc_fit, dtype=np.float64) / moc_fit[0])
    xc = x - x.mean()

    def goc_(y) -> float:                                          # OLS: hệ số góc theo log2(bước)
        y = np.asarray(y, dtype=np.float64)
        return float(xc @ (y - y.mean()) / (xc @ xc))

    def khop(theo_cau: dict, ds: list) -> dict:
        """Hệ số góc của trung bình theo mốc; CI theo câu (hệ số góc từng câu) và theo mốc (phần dư, t với n − 2)."""
        if not ds:
            return {"goc": float("nan"), "ci_cau": float("nan"), "ci_moc": float("nan"), "ci": float("nan"),
                    "y": [], "y_cuoi": float("nan"), "y_gap_doi": float("nan")}
        y = np.asarray([np.mean([theo_cau[b][i] for i in ds]) for b in moc_fit])
        k = goc_(y)
        du_ = y - y.mean() - k * xc
        ci_moc = t975(len(y) - 2) * math.sqrt(float(du_ @ du_) / (len(y) - 2) / float(xc @ xc))
        ci_cau = tb_ci([goc_([theo_cau[b][i] for b in moc_fit]) for i in ds])[1]
        y_cuoi = float(y.mean() + k * xc[-1])                     # đường khớp ở mốc cuối
        return {"goc": k, "ci_cau": ci_cau, "ci_moc": ci_moc, "ci": max(ci_cau, ci_moc) if ci_cau == ci_cau else ci_moc,
                "y": [float(v) for v in y], "y_cuoi": y_cuoi, "y_gap_doi": y_cuoi + k}

    ks, kg = khop(s, ids), khop(g, ids_g)

    # Kiểm lệch với một lần sinh khác ở các mốc chung (ví dụ lần GPU so với lần CPU của Z1): cùng mốc, cùng câu, cùng
    # audio mẫu, chỉ khác nhiễu lấy mẫu (CUDA và CPU cho nhiễu khác nhau dù cùng seed)
    kiem = None
    if a.so_voi:
        out2 = Path(a.so_voi)
        cache2 = doc_cache(out2 / "do" / "dac_trung.jsonl")
        s2 = defaultdict(dict)
        for r in doc_cap(out2):
            b = buoc_cua.get(r["dieu_kien"])
            if r["phan"] == "val_zs" and r["loai"] == "cung_nguoi" and b in s and r["id"] in ids:
                s2[b][r["id"]] = float(E_(cache2, out2 / "val_zs" / r["file"])
                                       @ E_(cache2, out2 / "val_zs" / "_goc" / f"{r['id']}.wav"))
        chung = sorted(s2)
        if chung:
            theo_cau = [float(np.mean([s[b][i] - s2[b][i] for b in chung if i in s2[b]])) for i in ids
                        if any(i in s2[b] for b in chung)]
            kiem = {"thu_muc": str(out2), "moc_k": [b // 1000 for b in chung],
                    "theo_moc": {b // 1000: tb_ci(s[b][i] - s2[b][i] for i in s2[b]) for b in chung},
                    "tong": tb_ci(theo_cau),
                    "tuyet_doi": float(np.mean([abs(s[b][i] - s2[b][i]) for b in chung for i in s2[b]]))}

    k_nguoi = {sp: goc_([np.mean([s[b][i] for i in ii]) for b in moc_fit]) for sp, ii in theo_nguoi.items()}
    so_tang = sum(v > 0 for v in k_nguoi.values())
    du_moc = not thieu
    dat = bool(du_moc and ks["goc"] >= Z1B_TANG and ks["goc"] - ks["ci"] > 0 and so_tang >= Z1B_NGUOI)

    # Luật Z1-3c: trung bình 3 mốc 290k–300k so với 3 mốc 190k–200k, theo cặp câu (trung bình 3 mốc giảm dao động giữa mốc)
    def so_3moc(ms):   # trung bình 3 mốc ms trừ trung bình 190k–200k, theo cặp câu; None nếu thiếu mốc
        if not all(b in s for b in NEN_DS_TRUOC + ms):
            return None
        def tb3(d, ms_, i):
            return float(np.mean([d[b][i] for b in ms_]))
        d_s = tb_ci(tb3(s, ms, i) - tb3(s, NEN_DS_TRUOC, i) for i in ids)
        d_g = tb_ci(tb3(g, ms, i) - tb3(g, NEN_DS_TRUOC, i) for i in ids_g)
        return {"dsecs": list(d_s), "dgiong": list(d_g), "tiep": bool(d_s[0] >= Z1C_TANG),
                "du_kien": ks["goc"] * math.log2(sum(ms) / sum(NEN_DS_TRUOC))}

    ds_kq, ds_400 = so_3moc(NEN_DS_SAU), so_3moc(NEN_DS_400)

    md = ["# Zero-shot: mô hình nền qua các mốc (luật Z1-3b)", "",
          f"- Ngày {time.strftime('%Y-%m-%d %H:%M')}; luật Z1-3b trong docs/KE_HOACH_KHOA_LUAN.md mục 3.7 (Z1), viết trước "
          "khi đo.",
          f"- {len(ids)} câu val_zs của {len(theo_nguoi)} người chưa gặp, {len(co_buoc)} mốc; cùng cách sinh với dòng \"Mô hình "
          "nền\" của bao_cao_tang1.md (ID rỗng, T 0,3, K1, seed theo câu, universal + khử rè 0,02).",
          "- Mức tăng mỗi lần gấp đôi số bước = hệ số góc của số đo theo log2(bước): 100k → 200k là một lần gấp đôi, 200k → "
          "400k là lần kế tiếp. ± là khoảng tin cậy 95 %, lấy rộng hơn trong hai cách: theo câu và theo mốc.",
          f"- % giống chỉ trên {len(ids_g)} câu có người lạ cùng giới làm sàn (như bao_cao_tang1.md)."]
    if thieu:
        md.append(f"- **Thiếu {len(thieu)} mốc** ({', '.join(f'{b}k' for b in thieu)}): chưa kết luận theo luật.")
    md += ["", "## 1. Từng mốc", "", "| Bước | SECS cặp | % giống |", "|---|---|---|"]
    for b in co_buoc:
        md.append(f"| {b // 1000}k | {f_ci(tb_ci(s[b][i] for i in ids))} | "
                  f"{so(float(np.mean([g[b][i] for i in ids_g])), 0) if ids_g else '—'} |")
    md += ["", "## 2. Mức tăng mỗi lần gấp đôi số bước", "",
           "| Số đo | Hệ số góc | CI theo câu | CI theo mốc | Đường khớp ở mốc cuối | Dự kiến ở gấp đôi mốc cuối |",
           "|---|---|---|---|---|---|"]
    for ten, k, nd in (("SECS cặp", ks, 3), ("% giống", kg, 1)):
        md.append(f"| {ten} | {so(k['goc'], nd, True)} | ± {so(k['ci_cau'], nd)} | ± {so(k['ci_moc'], nd)} | "
                  f"{so(k['y_cuoi'], nd)} | {so(k['y_gap_doi'], nd)} |")
    md += ["", "Dự kiến ở gấp đôi mốc cuối giả sử mỗi lần gấp đôi vẫn tăng như đoạn đã đo; nếu đường đang chậm lại thì số "
           "thật thấp hơn.", "",
           "Theo người (hệ số góc SECS cặp): " + ", ".join(f"{sp} {so(v, 3, True)}" for sp, v in sorted(k_nguoi.items()))
           + f" → {so_tang}/{len(k_nguoi)} người tăng.", "",
           "## 3. Kết luận theo luật Z1-3b", "",
           f"- Ngưỡng: hệ số góc SECS cặp ≥ +{so(Z1B_TANG, 2)} mỗi lần gấp đôi (cận dưới > 0) và ít nhất {Z1B_NGUOI}/5 người "
           "tăng."]
    if not du_moc:
        md.append(f"- Chưa đủ mốc: chạy lại sinh --xu-huong, rồi do, rồi xu-huong với cùng --out {out} (phần đã xong được "
                  "bỏ qua).")
    elif dat:
        md.append("- **Đạt** → đề xuất train tiếp mô hình nền tới 400k (khoảng 30 giờ trên RTX 3090; v2 và 2b khởi tạo lại "
                  "từ bản mới); nhóm quyết.")
    else:
        md.append("- Không đạt → không train thêm trên cùng dữ liệu; zero-shot giữ mức hiện tại và ghi là giới hạn (chỗ nghẽn "
                  "là số người nói); giai đoạn C thuê như kế hoạch (11–12 giờ).")
    if a.so_voi:
        md += ["", f"## 4. Kiểm lệch với lần sinh trong {a.so_voi}", ""]
        if kiem is None:
            md.append("- Không có mốc chung (hoặc thư mục đó chưa sinh, chưa đo).")
        else:
            md += ["Cùng mốc, cùng câu, cùng audio mẫu; chỉ khác nhiễu lấy mẫu. Lệch trung bình phải gần 0 (khoảng tin cậy "
                   "chứa 0); lệch tuyệt đối trung bình là độ dao động của SECS cặp từng câu do nhiễu.", "",
                   "| Mốc | Δ SECS cặp (lần này − lần kia) |", "|---|---|"]
            md += [f"| {b}k | {f_ci(t, 3, dau=True)} |" for b, t in kiem["theo_moc"].items()]
            md += ["", f"Chung: {f_ci(kiem['tong'], 3, dau=True)} (theo câu, {kiem['tong'][2]} câu); lệch tuyệt đối trung "
                   f"bình {so(kiem['tuyet_doi'])}."]
    if ds_kq is not None:
        md += ["", "## 5. Dừng sớm ở 300k: luật Z1-3c", "",
               f"- Trung bình 3 mốc 290k, 295k, 300k trừ trung bình 3 mốc 190k, 195k, 200k, theo cặp câu: SECS cặp "
               f"{f_ci(tuple(ds_kq['dsecs']), 3, dau=True)}, % giống {f_ci(tuple(ds_kq['dgiong']), 1, dau=True)}. Dự kiến theo "
               f"hệ số góc ở mục 2: {so(ds_kq['du_kien'], 3, True)}.",
               f"- Ngưỡng: SECS cặp tăng ≥ +{so(Z1C_TANG, 3)} (một nửa mức dự kiến +0,027 lúc viết luật).",
               "- **Tiếp** → để máy thuê train tới 400k rồi chạy tiếp chuỗi pho_nen_c_moi, ct_abc_moi, v2, 2b."
               if ds_kq["tiep"] else
               "- **Dừng** → tắt chuỗi train trên máy thuê; v2, 2b khởi tạo từ ct_abc cũ như kế hoạch ban đầu (THUE_MAY mục 14, "
               "nhánh dừng sớm)."]
    if ds_400 is not None:
        md += ["", "## 6. Mô hình nền 400k so với 200k (đo thêm, không phải luật)", "",
               f"- Trung bình 3 mốc 390k, 395k, 400k trừ trung bình 3 mốc 190k, 195k, 200k, theo cặp câu: SECS cặp "
               f"{f_ci(tuple(ds_400['dsecs']), 3, dau=True)}, % giống {f_ci(tuple(ds_400['dgiong']), 1, dau=True)}. Dự kiến theo "
               f"hệ số góc ở mục 2: {so(ds_400['du_kien'], 3, True)}.",
               "- Mốc 399 999 là mô hình nền của pho_nen_c_moi, ct_abc_moi, v2 và 2b."]
    (out / "bao_cao_xu_huong.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "xu_huong.json").write_text(json.dumps(
        {"buoc": co_buoc, "thieu_k": thieu, "n_cau": len(ids), "n_cau_giong": len(ids_g), "secs": ks, "giong": kg,
         "dung_som": ds_kq, "nen_400": ds_400,
         "theo_nguoi": k_nguoi, "so_nguoi_tang": so_tang, "gioi": gioi, "dat": dat,
         "kiem_lech": None if kiem is None else {k: (list(v) if isinstance(v, tuple) else
                                                     {kk: list(vv) for kk, vv in v.items()} if isinstance(v, dict) else v)
                                                 for k, v in kiem.items()}},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(md))
    print(f"\n[XONG] {out / 'bao_cao_xu_huong.md'}, {out / 'xu_huong.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lenh", choices=["sinh", "do", "phan-tich", "xu-huong"])
    ap.add_argument("--out", default=str(ROOT / "do_zs_tang1"))
    ap.add_argument("--goc", default=str(ROOT / "_demo_moi"), help="Cây Matcha có tools_vi (sinh)")
    ap.add_argument("--tsv", default=str(ROOT / "data/matcha/pho_nen/val_zs.tsv"))
    ap.add_argument("--du-lieu", default=str(ROOT / "data/matcha/pho_nen"), help="Thư mục thay cho data/pho_nen của cột wav")
    ap.add_argument("--rieng", nargs="*", default=[str(ROOT / "zeroshot_nam.wav"), str(ROOT / "zeroshot_nu.wav")],
                    help="Audio mẫu riêng (audio Tài đã thử trên web); --rieng không kèm file = bỏ phần này")
    ap.add_argument("--n", type=int, default=25, help="Số câu val_zs (vòng tròn theo người)")
    ap.add_argument("--n-rieng", type=int, default=5, help="Số câu cho mỗi file audio mẫu riêng")
    ap.add_argument("--chi", nargs="*", default=None, help="Chỉ các cách sinh này (nhãn: web t0667 cfg2 am6s ft050k nen100 "
                                                           "nen150 nen200; với --xu-huong: nen100 nen105 ... nen200)")
    ap.add_argument("--xu-huong", action="store_true",
                    help="sinh: 21 mốc mô hình nền 100k–200k (mỗi 5 000 bước), chỉ val_zs (luật Z1-3b)")
    ap.add_argument("--moc", type=int, nargs="+", default=None,
                    help="sinh --xu-huong: chỉ các mốc này (bước tròn, vd. 290000 295000 300000 cho luật Z1-3c); mặc định "
                         "21 mốc 100k–200k")
    ap.add_argument("--so-voi", default=None,
                    help="xu-huong: thư mục kết quả của một lần sinh khác (ví dụ do_zs_tang1, CPU) để kiểm lệch ở các mốc chung")
    ap.add_argument("--gpu", action="store_true", help="Cho dùng GPU (mặc định chỉ CPU)")
    ap.add_argument("--asr-model", default="vinai/PhoWhisper-medium")
    ap.add_argument("--asr-tat-ca", action="store_true",
                    help="do: ASR cả mô hình nền và audio của Tài (mặc định chỉ 5 cách trên ct_abc + câu thật, vì CER chỉ "
                         "vào luật Z1-1, Z1-2)")
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()
    nhan = {c[0] for c in (cach_nen(moc_xu_huong(a)) if a.xu_huong else cach_sinh())}
    if a.chi and set(a.chi) - nhan:
        ap.error(f"--chi: nhãn không biết {sorted(set(a.chi) - nhan)}; có {sorted(nhan)}")
    {"sinh": cmd_sinh, "do": cmd_do, "phan-tich": cmd_phan_tich, "xu-huong": cmd_xu_huong}[a.lenh](a)


if __name__ == "__main__":
    main()
