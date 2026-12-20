#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đo bước 2 của lộ trình 07/12/2026 (luật ghi trước khi train: docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4, phần "Bước 2"): ba thử
nghiệm ngắn, mỗi cái train 20 000 bước từ mô hình nền 400k, đo bằng TRỌNG SỐ THÔ của checkpoint mốc 20k (mô hình nền cũng
là trọng số thô) so với mô hình nền trên 125 câu val_zs, cùng câu, cùng câu nguồn audio mẫu, cùng seed như G1. Số đo:
SECS cặp ECAPA, % giống, CER PhoWhisper-medium, thêm SECS cặp WavLM-SV làm thước thứ hai.

Cách sinh (vai: chinh = cách xét luật của thử nghiệm; phu = đối chiếu):
  nen400      mô hình nền 400k, audio mẫu 3 s (file đã sinh ở G1, đo lại cùng lần)
  A h1b_cau   H1 buộc 20k (pho_nen_h1_buoc): cả câu nguồn làm mel cho sẵn, encoder không nhận audio mẫu, đặt lại vùng đầu
  A h1b_khong H1 buộc 20k, không mel cho sẵn (encoder nhận audio mẫu 3 s)                                         [phu]
  B sv        vector người nói 20k (pho_nen_sv): audio mẫu 3 s + x-vector của cả câu nguồn audio mẫu
  B sv_khong  vector người nói 20k, không x-vector                                                                [phu]
  C amd_10s   audio mẫu dài 20k (pho_nen_am_dai): audio mẫu tối đa 10 s (cả câu nếu ngắn hơn)
  C amd_3s    audio mẫu dài 20k, audio mẫu 3 s                                                                    [phu]
Checkpoint nào chưa kéo về thì bỏ các cách của thử nghiệm đó (đo được từng thử nghiệm khi xong).
Đo thử nghiệm thắng ở mốc 100k bằng luật cuối (Δ SECS >= +0,05): --moc 099999_ema --luat cuoi --out do_zs_buoc2_cuoi (bản
EMA xuất bằng tools_vi/xuat_ema.py, như G1). H1 buộc thắng thì đo bằng zs_h1.py --lan2 (luật G1 lần 2) thay cho lệnh này.

Lệnh, theo thứ tự (phần đã xong được bỏ qua khi chạy lại):
  conda activate danh_gia
  python matcha_prep/zs_buoc2.py xvector          # x-vector câu nguồn audio mẫu, trừ trung bình tập train (tb.npy từ máy thuê)
  conda activate matcha_demo
  python matcha_prep/zs_buoc2.py sinh --gpu
  python matcha_prep/dong_goi_colab_zs.py --kq E:/Research/Final/do_zs_buoc2 --out "G:/My Drive/colab_zs_buoc2" --trinh zs_buoc2.py
  # Colab: zs_buoc2.py do --gpu; zs_buoc2.py phan-tich -> bao_cao_buoc2.md, tom_tat.json, nghe.html
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NEN400 = "runs/matcha_pho_nen_tiep/checkpoints/pho_nen_step=399999.ckpt"
TAG_NEN = "pho_nen_step399999_round_t0.3_k1_sc_kr0.02"
CK_MAU = {"A": "runs/matcha_pho_nen_h1_buoc/checkpoints/pho_nen_h1_buoc_step={moc}.ckpt",
          "B": "runs/matcha_pho_nen_sv/checkpoints/pho_nen_sv_step={moc}.ckpt",
          "C": "runs/matcha_pho_nen_am_dai/checkpoints/pho_nen_am_dai_step={moc}.ckpt"}
CK = None                                          # đặt trong main theo --moc (019999 = mốc 20k, trọng số thô)
MOC_TEN = "20k"
TB_XV = "runs/matcha_pho_nen_sv/xvector_tb.npy"   # vector trung bình x-vector của tập train (kéo từ máy thuê)
CHUNG = ["--cach-do-dai", "tb", "--seed-theo-cau", "--khu-re", "0.02", "--temperature", "0.3", "--steps", "10", "--khong-khac"]
NGUONG = {"buoc2": 0.02, "cuoi": 0.05}               # Δ SECS ECAPA tối thiểu: luật bước 2 / luật cuối (KE_HOACH 3.8.4)
NGUONG_DCER = 1.0
TEN_TN = {"A": "H1 buộc", "B": "vector người nói", "C": "audio mẫu dài"}
COT_CAP = ["dieu_kien", "file", "id", "loai", "speaker", "audio_mau_id", "audio_mau_speaker", "audio_mau_wav",
           "am_bat_dau_giay", "am_so_khung", "text_norm"]


def doc_tsv(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def lap_cach(out: Path) -> list:
    """[(nhãn, mô tả, checkpoint, cờ của sinh_audio_mau.py, vai, thư mục, thử nghiệm)]."""
    xv = str(out / "xvector")
    m = MOC_TEN
    dinh = [("A", "h1b_cau", f"H1 buộc {m}, cả câu làm mel cho sẵn (đặt lại vùng đầu)", ["--tien-to", "cau", "--thay-dau"],
             "chinh", "_tt-cau-td"),
            ("A", "h1b_khong", f"H1 buộc {m}, không mel cho sẵn", [], "phu", ""),
            ("B", "sv", f"Vector người nói {m}, có x-vector", ["--vector-ngoai", xv], "chinh", "_vn"),
            ("B", "sv_khong", f"Vector người nói {m}, không x-vector", [], "phu", ""),
            ("C", "amd_10s", f"Audio mẫu dài {m}, audio mẫu 10 s", ["--giay-audio-mau", "10"], "chinh", "_am10s"),
            ("C", "amd_3s", f"Audio mẫu dài {m}, audio mẫu 3 s", [], "phu", "")]
    cs = [("nen400", "Mô hình nền 400k, audio mẫu 3 s (đối chứng)", NEN400, [], "doi_chung", TAG_NEN, "")]
    for tn, nhan, mo_ta, co, vai, hau in dinh:
        stem = Path(CK[tn]).stem.replace("=", "")
        cs.append((nhan, mo_ta, CK[tn], co, vai, f"{stem}_round_t0.3_k1_sc{hau}_kr0.02", tn))
    return cs


def doc_cach(out: Path) -> list:
    p = out / "dieu_kien.json"
    if not p.is_file():
        sys.exit(f"[LỖI] chưa có {p}: chạy python matcha_prep/zs_buoc2.py sinh (env matcha_demo) trước")
    return [tuple(c) for c in json.loads(p.read_text(encoding="utf-8"))]


def chuan_bi_g1(out: Path, g1: Path):
    """Chép val_zs_nha.tsv, câu thật, audio mẫu 3 s và file nen400 đã sinh ở G1 (đo lại cùng lần, không sinh lại)."""
    cap_g1 = [r for r in doc_tsv(g1 / "val_zs" / "cap.tsv") if r["loai"] == "cung_nguoi" and r["dieu_kien"] == TAG_NEN]
    if len(cap_g1) != 125:
        sys.exit(f"[LỖI] {g1}/val_zs/cap.tsv: cần 125 dòng nen400 của G1, có {len(cap_g1)}")
    (out / "val_zs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(g1 / "val_zs_nha.tsv", out / "val_zs_nha.tsv")
    for r in cap_g1:
        for rel in (r["file"], r["audio_mau_wav"], f"_goc/{r['id']}.wav"):
            dst = out / "val_zs" / rel
            if not dst.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(g1 / "val_zs" / rel, dst)
    p = out / "val_zs" / "cap.tsv"
    cu = [r for r in doc_tsv(p) if r["dieu_kien"] != TAG_NEN] if p.is_file() else []
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\t".join(COT_CAP) + "\n")
        for r in cap_g1 + cu:
            fh.write("\t".join(str(r[k]) for k in COT_CAP) + "\n")


# ------------------------------------------------------------------ xvector (env danh_gia)

def cmd_xvector(a):
    out, g1 = Path(a.out), Path(a.g1)
    tb = Path(a.tb)
    if not tb.is_file():
        sys.exit(f"[LỖI] không thấy {tb}: kéo data/pho_nen/xvector/tb.npy từ máy thuê về đúng chỗ này (THUE_MAY mục 17)")
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(Path(a.goc) / "tools_vi/trich_xvector.py"), str(g1 / "val_zs_nha.tsv"), "--ra",
           str(out / "xvector"), "--tb", str(tb), *([] if a.gpu else ["--cpu"])]
    r = subprocess.run(cmd, cwd=str(a.goc), env=dict(os.environ, **({} if a.gpu else {"CUDA_VISIBLE_DEVICES": "-1"})))
    if r.returncode != 0:
        sys.exit(f"[LỖI] trich_xvector.py dừng (mã {r.returncode})")
    print(f"[XONG] x-vector câu nguồn audio mẫu -> {out / 'xvector'}. Bước sau (env matcha_demo): python "
          f"matcha_prep/zs_buoc2.py sinh --gpu")


# ------------------------------------------------------------------ sinh (env matcha_demo)

def cmd_sinh(a):
    out, g1 = Path(a.out), Path(a.g1)
    chuan_bi_g1(out, g1)
    cs = lap_cach(out)
    co = [c for c in cs if c[0] == "nen400" or (ROOT / c[2]).is_file()]
    bo = sorted({TEN_TN[c[6]] for c in cs if c[0] != "nen400" and c not in co})
    if any(c[3] and "--vector-ngoai" in c[3] for c in co) and not (out / "xvector" / "xvector.npy").is_file():
        sys.exit("[LỖI] chưa có x-vector câu nguồn audio mẫu: chạy python matcha_prep/zs_buoc2.py xvector (env danh_gia)")
    (out / "dieu_kien.json").write_text(json.dumps(co, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "luat.json").write_text(json.dumps({"luat": a.luat, "moc": a.moc}), encoding="utf-8")
    if bo:
        print(f"[CHÚ Ý] chưa có checkpoint 20k của: {', '.join(bo)}; bỏ các cách của thử nghiệm đó lần này")
    script = Path(a.goc) / "tools_vi" / "sinh_audio_mau.py"
    env = dict(os.environ, **({} if a.gpu else {"CUDA_VISIBLE_DEVICES": "-1"}))
    t_bd = time.time()
    viec = [c for c in co if c[0] != "nen400"]
    for k, (nhan, mo_ta, ck, co_, _, tag, _) in enumerate(viec, 1):
        d = out / "val_zs" / tag
        if d.is_dir() and len(list(d.glob("*.wav"))) >= a.n:
            print(f"[{k}/{len(viec)}] {nhan}: đã đủ, bỏ qua", flush=True)
            continue
        cmd = [sys.executable, str(script), "--ckpt", str(ROOT / ck), "--tsv", str(out / "val_zs_nha.tsv"), "--n", str(a.n),
               "--out", str(out / "val_zs"), *CHUNG, *co_, *([] if a.gpu else ["--cpu"])]
        print(f"\n[{k}/{len(viec)}] {nhan}: {mo_ta}", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=str(a.goc), env=env)
        if r.returncode != 0:
            sys.exit(f"[LỖI] {nhan} dừng (mã {r.returncode}). Sửa xong chạy lại đúng lệnh này: phần đã xong được bỏ qua")
        if not d.is_dir() or len(list(d.glob("*.wav"))) < a.n:
            sys.exit(f"[LỖI] {nhan}: không thấy đủ {a.n} file trong {d} (tên thư mục lệch quy ước của sinh_audio_mau.py?)")
        print(f"[{k}/{len(viec)}] xong sau {(time.time() - t0) / 60:.1f} phút; đã chạy {(time.time() - t_bd) / 60:.1f} phút",
              flush=True)
    print(f"\n[XONG] sinh -> {out}. Bước sau: python matcha_prep/dong_goi_colab_zs.py --kq {out} --out "
          f"\"G:/My Drive/colab_zs_buoc2\" --trinh zs_buoc2.py")


# ------------------------------------------------------------------ do (Colab)

def cmd_do(a):
    sys.path.insert(0, str(HERE))
    import zs_muc1 as zm

    out = Path(a.out)
    zm.cmd_do(a, cach=[(c[0], c[1], [], c[5]) for c in doc_cach(out)], wavlm_tat_ca=True)


# ------------------------------------------------------------------ phan-tich

def cmd_phan_tich(a):
    import numpy as np

    sys.path.insert(0, str(HERE))
    import zs_tang1 as zs

    out = Path(a.out)
    cs = doc_cach(out)
    mo_ta = {c[0]: c[1] for c in cs}
    vai = {c[0]: c[4] for c in cs}
    tn_cua = {c[0]: c[6] for c in cs}
    nhan_cua = {c[5]: c[0] for c in cs}
    cap = [r for r in zs.doc_cap(out) if r["dieu_kien"] in nhan_cua and r["loai"] == "cung_nguoi" and r["phan"] == "val_zs"]
    co = [c[0] for c in cs if any(nhan_cua[r["dieu_kien"]] == c[0] for r in cap)]
    cache = zs.doc_cache(out / "do" / "dac_trung.jsonl")
    if "nen400" not in co or not cache:
        sys.exit("[LỖI] chưa sinh hoặc chưa đo: chạy zs_buoc2.py sinh (env matcha_demo) rồi zs_buoc2.py do")
    luat_p = out / "luat.json"
    luat = json.loads(luat_p.read_text(encoding="utf-8"))["luat"] if luat_p.is_file() else "buoc2"
    NGUONG_DSECS = NGUONG[luat]

    def V(p: Path, k: str):
        c = cache.get(zs.khoa(p))
        if c is None or k not in c:
            sys.exit(f"[LỖI] chưa đo {p} ({k}), hoặc file đã sinh lại sau khi đo: chạy lại bước đo")
        v = np.asarray(c[k], dtype=np.float64)
        return v / np.linalg.norm(v)

    def cer_cua(p: Path) -> float:
        c = cache.get(zs.khoa(p), {})
        return c["cer"] * 100 if "cer" in c else float("nan")

    ids = sorted({r["id"] for r in cap})
    nguoi = {r["id"]: r["speaker"] for r in cap}
    goc = {i: out / "val_zs" / "_goc" / f"{i}.wav" for i in ids}
    theo_nguoi = {}
    for i in ids:
        theo_nguoi.setdefault(nguoi[i], []).append(i)
    f0 = {s: zs.trung_vi_f0([goc[i] for i in ii]) for s, ii in theo_nguoi.items()}
    gioi = {s: ("nam" if f < zs.NGUONG_NAM_HZ else "nữ") for s, f in f0.items()}
    m = {n: {} for n in co}
    for k in ("ecapa", "wavlm"):
        Eg = {i: V(goc[i], k) for i in ids}
        tran, san, ok = {}, {}, {}
        for i in ids:
            cung = [j for j in theo_nguoi[nguoi[i]] if j != i]
            la = [j for j in ids if nguoi[j] != nguoi[i] and gioi[nguoi[j]] == gioi[nguoi[i]]]
            ok[i] = bool(la) and bool(cung)
            la = la or [j for j in ids if nguoi[j] != nguoi[i]]
            tran[i] = float(np.mean([Eg[i] @ Eg[j] for j in cung])) if cung else float("nan")
            san[i] = float(np.mean([Eg[i] @ Eg[j] for j in la]))
            ok[i] = ok[i] and tran[i] > san[i]
        for r in cap:
            n, i = nhan_cua[r["dieu_kien"]], r["id"]
            s = float(V(out / "val_zs" / r["file"], k) @ Eg[i])
            m[n].setdefault(i, {})[f"secs_{k}"] = s
            m[n][i][f"giong_{k}"] = (s - san[i]) / (tran[i] - san[i]) * 100 if ok[i] else float("nan")
            m[n][i]["cer"] = cer_cua(out / "val_zs" / r["file"])
    cot = ("secs_ecapa", "giong_ecapa", "secs_wavlm", "giong_wavlm", "cer")
    tong = {n: {c: zs.tb_ci(x[c] for x in m[n].values()) for c in cot} for n in co}

    def hieu(n1, n0, c):
        chung = [i for i in ids if i in m[n1] and i in m[n0]]
        return zs.tb_ci(m[n1][i][c] - m[n0][i][c] for i in chung)

    quyet = {}
    for n in co:
        if vai[n] != "chinh":
            continue
        de, dw, dc = hieu(n, "nen400", "secs_ecapa"), hieu(n, "nen400", "secs_wavlm"), hieu(n, "nen400", "cer")
        dat = bool(de[0] >= NGUONG_DSECS and de[0] - de[1] > 0 and dc[0] <= NGUONG_DCER)
        lech = (de[0] - de[1] > 0 and dw[0] + dw[1] < 0) or (de[0] + de[1] < 0 and dw[0] - dw[1] > 0)
        quyet[tn_cua[n]] = {"cach": n, "dsecs_ecapa": de, "dsecs_wavlm": dw, "dcer": dc, "dat": dat, "nguoc_chieu": bool(lech)}
    thang = sorted([t for t, q in quyet.items() if q["dat"]], key=lambda t: -quyet[t]["dsecs_ecapa"][0])

    md = [("# Bước 2: ba thử nghiệm ngắn (mốc 20k, trọng số thô) so với mô hình nền 400k" if luat == "buoc2" else
           "# Bước 2, luật cuối: thử nghiệm thắng ở mốc 100k (bản EMA) so với mô hình nền 400k"), "",
          f"- Ngày {time.strftime('%Y-%m-%d %H:%M')}; luật trong docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4 (phần \"Bước 2\"), viết "
          "trước khi train.",
          f"- {len(ids)} câu val_zs của {len(theo_nguoi)} người chưa gặp, cùng câu nguồn audio mẫu và seed như G1; ± là khoảng "
          "tin cậy 95 % (t, theo câu).", "",
          "## 1. Từng cách sinh", "",
          "| Thử nghiệm | Cách sinh | n | SECS ECAPA | % giống ECAPA | SECS WavLM | % giống WavLM | CER % | Δ SECS ECAPA so với nền "
          "| Δ SECS WavLM so với nền |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n in co:
        t = tong[n]
        de = zs.f_ci(hieu(n, "nen400", "secs_ecapa"), 3, dau=True) if n != "nen400" else "—"
        dw = zs.f_ci(hieu(n, "nen400", "secs_wavlm"), 3, dau=True) if n != "nen400" else "—"
        md.append(f"| {TEN_TN.get(tn_cua[n], 'đối chứng')} | {mo_ta[n]} | {t['secs_ecapa'][2]} | {zs.f_ci(t['secs_ecapa'])} | "
                  f"{zs.f_ci(t['giong_ecapa'], 0)} | {zs.f_ci(t['secs_wavlm'])} | {zs.f_ci(t['giong_wavlm'], 0)} | "
                  f"{zs.f_ci(t['cer'], 1)} | {de} | {dw} |")
    md += ["", f"## 2. Luật {'bước 2' if luat == 'buoc2' else 'cuối'}", "",
           f"Mỗi thử nghiệm, theo cách xét luật của nó, so với nền 400k theo cặp câu: đạt khi Δ SECS ECAPA ≥ +{NGUONG_DSECS} "
           f"với cận dưới > 0 và Δ CER ≤ +{NGUONG_DCER} điểm.", "",
           "| Thử nghiệm | Cách xét luật | Δ SECS ECAPA | Δ SECS WavLM | Δ CER | Kết quả |", "|---|---|---|---|---|---|"]
    for t in ("A", "B", "C"):
        if t not in quyet:
            md.append(f"| {TEN_TN[t]} | — | — | — | — | chưa đo (chưa có checkpoint 20k) |")
            continue
        q = quyet[t]
        md.append(f"| {TEN_TN[t]} | {mo_ta[q['cach']]} | {zs.f_ci(q['dsecs_ecapa'], 3, dau=True)} | "
                  f"{zs.f_ci(q['dsecs_wavlm'], 3, dau=True)} | {zs.f_ci(q['dcer'], 1, dau=True)} | "
                  f"{'**đạt**' if q['dat'] else 'không đạt'}{' (hai thước ngược chiều: nghe trước)' if q['nguoc_chieu'] else ''} |")
    md += ["", "## 3. Kết luận theo luật", ""]
    if len(quyet) < 3:
        md.append(f"- Mới đo {len(quyet)}/3 thử nghiệm: chưa kết luận chung.")
    if luat == "cuoi":
        md.append("- " + (f"**Đạt luật cuối**: {', '.join(TEN_TN[t] for t in thang)} thành hướng của mô hình nền mới (gộp với "
                          "các thử nghiệm đạt khác và H2 ở lần train sau)." if thang else
                          "Không đạt luật cuối (dưới +0,05): giữ làm phần phụ nếu không hại; H2 thành hướng chính."))
    elif thang:
        md.append(f"- Đạt: {', '.join(TEN_TN[t] for t in thang)}. Train tiếp **{TEN_TN[thang[0]]}** (Δ SECS lớn nhất) tới 100k "
                  "trên máy thuê, đo bằng luật cuối (Δ SECS ≥ +0,05 với cận dưới > 0, Δ CER ≤ +1,0).")
    elif len(quyet) == 3:
        md.append("- Không thử nghiệm nào đạt: với 710 người nói, các cách chỉnh kiến trúc rẻ đã hết (điểm dừng B). Sang "
                  "bước 3: H2 thử nhỏ.")
    md += ["", "Nghe: mở nghe.html trong cùng thư mục (cần thư mục val_zs/ cạnh nó)."]
    (out / "bao_cao_buoc2.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    def js(x):
        if isinstance(x, tuple):
            return list(x)
        if isinstance(x, dict):
            return {k: js(v) for k, v in x.items()}
        return x

    (out / "tom_tat.json").write_text(json.dumps({"tong": js(tong), "quyet": js(quyet), "thang": thang, "f0": f0,
                                                  "gioi": gioi, "n_cau": len(ids)}, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    zs.trang_nghe(out, cap, [], nhan_cua, mo_ta, co, ids, goc, {})
    p = out / "nghe.html"
    if p.is_file():
        p.write_text(p.read_text(encoding="utf-8").replace("zero-shot tầng 1", "bước 2"), encoding="utf-8")
    print("\n".join(md))
    print(f"\n[XONG] {out / 'bao_cao_buoc2.md'}, {out / 'tom_tat.json'}, {out / 'nghe.html'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lenh", choices=["xvector", "sinh", "do", "phan-tich"])
    ap.add_argument("--out", default=str(ROOT / "do_zs_buoc2"))
    ap.add_argument("--g1", default=str(ROOT / "do_zs_h1"), help="Thư mục đo G1 (cặp câu, file nen400, câu thật)")
    ap.add_argument("--goc", default=str(ROOT / "_demo_moi"), help="Cây Matcha có tools_vi")
    ap.add_argument("--tb", default=str(ROOT / TB_XV), help="xvector: vector trung bình x-vector của tập train")
    ap.add_argument("--n", type=int, default=125, help="sinh: số câu val_zs (125 = cả tập; nhỏ hơn chỉ để chạy thử)")
    ap.add_argument("--moc", default="019999", help="sinh: mốc checkpoint (019999 = 20k thô; 099999_ema = 100k bản EMA)")
    ap.add_argument("--luat", choices=["buoc2", "cuoi"], default="buoc2",
                    help="sinh: luật ghi vào thư mục đo (buoc2: +0,02 ở 20k; cuoi: +0,05 ở 100k)")
    ap.add_argument("--gpu", action="store_true", help="Cho dùng GPU (mặc định chỉ CPU)")
    ap.add_argument("--rieng", nargs="*", default=[], help="do: audio thu ở nhà (bước 2 không dùng)")
    ap.add_argument("--asr-model", default="vinai/PhoWhisper-medium")
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()
    global CK, MOC_TEN
    CK = {k: v.format(moc=a.moc) for k, v in CK_MAU.items()}
    MOC_TEN = f"{(int(a.moc.split('_')[0]) + 1) // 1000}k" + (" (EMA)" if a.moc.endswith("_ema") else "")
    {"xvector": cmd_xvector, "sinh": cmd_sinh, "do": cmd_do, "phan-tich": cmd_phan_tich}[a.lenh](a)


if __name__ == "__main__":
    main()
