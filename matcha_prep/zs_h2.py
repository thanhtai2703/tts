#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đo bước 3 của lộ trình 07/12/2026, H2 thử nhỏ (docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4, phần "Bước 3"). Luật sửa 09/12/2026,
trước khi train: không train K. Lần V (PhoAudiobook + viVoice, 50 000 bước từ mô hình nền 400k) so thẳng với mô hình nền
400k, theo cặp câu trên 25 người chưa gặp: val_zs (5 người) và PAB-U (20 người). Số đo như bước 2: SECS cặp ECAPA (câu sinh
với câu thật), % giống, CER PhoWhisper-medium, SECS cặp WavLM-SV làm thước thứ hai.

Câu đo: val_zs_nha.tsv = các câu val_zs của lần đo G1 (đã bỏ câu có từ nước ngoài) + câu PAB-U (test_pabu.tsv, cùng cách
lọc; người còn dưới 2 câu bị bỏ). Mọi câu là câu đích; audio mẫu 3 s cắt trong một câu KHÁC của cùng người, chọn bằng seed
riêng từng câu (tools_vi/sinh_audio_mau.py), nên cặp câu của phần val_zs y như G1 và bước 2.

Cách sinh (cách zero-shot của web như bước 2: K1, seed theo câu, khử rè 0,02, temperature 0,3, 10 bước):
  nen400   mô hình nền 400k, trọng số thô (mô hình hiện tại)   <- mốc so của luật
  v25      V, bản EMA mốc 25k (chỉ để xem)
  v50      V, bản EMA mốc 50k                                  <- luật
  v50tho   V, trọng số thô mốc 50k                             <- chặn: phần tăng không chỉ do EMA
  k25, k50 K (chỉ PhoAudiobook), bản EMA: chỉ có nếu nhóm quyết train K sau; có file thì sinh và báo thêm, không có thì
           bỏ qua không báo
Checkpoint nào chưa kéo về thì bỏ cách đó (luật cần đủ nen400, v50, v50tho).

Luật (Δ = v50 − nen400, theo cặp câu, 25 người, khoảng tin cậy 95 % theo câu):
  Δ SECS ECAPA >= +0,02 với cận dưới > 0, Δ CER <= +1,0, Δ SECS WavLM > 0, và chặn: v50tho − nen400 có Δ SECS ECAPA với
      cận dưới > 0                                                     -> ĐẠT: H2 đúng hướng, mở rộng dữ liệu
  Như trên nhưng chặn không qua                                         -> nhóm quyết (phần tăng có thể chỉ do EMA)
  Δ SECS ECAPA có cận dưới > 0 nhưng dưới +0,02 (Δ CER <= +1,0)          -> nhóm quyết (dừng, hoặc train K để tách)
  còn lại                                                                -> điểm dừng C: dừng H2
  Hai thước ngược chiều (cả hai ngoài khoảng tin cậy) thì nghe trước khi quyết. Báo thêm riêng val_zs (so với số cũ), riêng
  PAB-U, và theo từng người.

Lệnh, theo thứ tự (phần đã xong được bỏ qua khi chạy lại):
  conda activate matcha_demo
  python matcha_prep/zs_h2.py sinh --gpu          # sinh nen400 lúc nào cũng được; v25, v50, v50tho sau khi kéo V về
  python matcha_prep/dong_goi_colab_zs.py --kq E:/Research/Final/do_zs_h2 --out "G:/My Drive/colab_zs_h2" --trinh zs_h2.py
  # Colab: zs_h2.py do --gpu; zs_h2.py phan-tich -> bao_cao_h2.md, tom_tat.json, nghe.html
Chạy thử (CPU, vài câu, checkpoint thay thế): sinh --n 6 --ck v50=<ckpt> --ck v50tho=<ckpt> --out <thư mục>
"""
import argparse
import json
import os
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
CK_MAC_DINH = {
    "nen400": "runs/matcha_pho_nen_tiep/checkpoints/pho_nen_step=399999.ckpt",
    "v25": "runs/matcha_pho_nen_h2_vv/checkpoints/pho_nen_h2_vv_step=024999_ema.ckpt",
    "v50": "runs/matcha_pho_nen_h2_vv/checkpoints/pho_nen_h2_vv_step=049999_ema.ckpt",
    "v50tho": "runs/matcha_pho_nen_h2_vv/checkpoints/pho_nen_h2_vv_step=049999.ckpt",
}
CK_TUY_CHON = {   # K chỉ train nếu nhóm quyết sau (luật sửa 09/12/2026); thiếu file thì bỏ qua, không báo
    "k25": "runs/matcha_pho_nen_h2_dc/checkpoints/pho_nen_h2_dc_step=024999_ema.ckpt",
    "k50": "runs/matcha_pho_nen_h2_dc/checkpoints/pho_nen_h2_dc_step=049999_ema.ckpt",
}
THU_TU = [*CK_MAC_DINH, *CK_TUY_CHON]
MO_TA = {"nen400": "Mô hình nền 400k (mô hình hiện tại)", "v25": "V (PhoAudiobook + viVoice), EMA 25k",
         "v50": "V (PhoAudiobook + viVoice), EMA 50k", "v50tho": "V, trọng số thô 50k",
         "k25": "K (chỉ PhoAudiobook), EMA 25k", "k50": "K (chỉ PhoAudiobook), EMA 50k"}
VAI = {"nen400": "luat", "v25": "xem", "v50": "luat", "v50tho": "chan", "k25": "xem", "k50": "xem"}
CHUNG = ["--cach-do-dai", "tb", "--seed-theo-cau", "--khu-re", "0.02", "--temperature", "0.3", "--steps", "10", "--khong-khac"]
NGUONG_DSECS, NGUONG_DCER = 0.02, 1.0
COT_TSV = ["id", "wav", "speaker", "spk", "duration", "text_raw", "text_norm", "ipa"]


def doc_tsv(p: Path) -> list[dict]:
    import csv

    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def tag_cua(ck: str) -> str:
    """Tên thư mục sinh_audio_mau.py đặt cho checkpoint với các cờ của CHUNG."""
    return f"{Path(ck).stem.replace('=', '')}_round_t0.3_k1_sc_kr0.02"


def co_file(ck: str) -> bool:
    return (ROOT / ck).is_file() or Path(ck).is_file()


def lap_cach(a) -> tuple[list, set]:
    """([(nhãn, mô tả, checkpoint, [], vai, thư mục)] theo THU_TU, các nhãn phải có file). Cách tùy chọn (K) chỉ vào danh
    sách khi có file hoặc được chỉ bằng --ck."""
    ck = {**CK_MAC_DINH, **CK_TUY_CHON}
    thay = set()
    for s in a.ck:
        k, _, v = s.partition("=")
        if k not in ck or not v:
            sys.exit(f"[LỖI] --ck {s}: cần NHÃN=ĐƯỜNG_DẪN với NHÃN trong {list(ck)}")
        ck[k] = v
        thay.add(k)
    can = set(CK_MAC_DINH) | thay
    cs = [(n, MO_TA[n], ck[n], [], VAI[n], tag_cua(ck[n])) for n in THU_TU
          if (not a.chi or n in a.chi) and (n in can or co_file(ck[n]))]
    trung = sorted({c[5] for c in cs if sum(d[5] == c[5] for d in cs) > 1})
    if trung:
        sys.exit(f"[LỖI] hai cách dùng cùng một checkpoint (cùng thư mục {trung}): mỗi cách cần checkpoint riêng")
    return cs, can


def doc_cach(out: Path) -> list:
    p = out / "dieu_kien.json"
    if not p.is_file():
        sys.exit(f"[LỖI] chưa có {p}: chạy python matcha_prep/zs_h2.py sinh (env matcha_demo) trước")
    return [tuple(c) for c in json.loads(p.read_text(encoding="utf-8"))]


def tao_tsv_h2(out: Path, g1: Path, pabu: Path, du_lieu: Path):
    """val_zs_nha.tsv của lần đo: câu val_zs của G1 + câu PAB-U (lọc từ nước ngoài như tao_tsv; bỏ người còn < 2 câu)."""
    sys.path.insert(0, str(HERE))
    import zs_tang1 as zs

    vz = doc_tsv(g1 / "val_zs_nha.tsv")
    tam = out / "_pabu"
    tam.mkdir(parents=True, exist_ok=True)
    zs.tao_tsv(pabu, tam / "pabu_nha.tsv", du_lieu)     # file phụ val_zs_bo_tu_ngoai.tsv nằm trong _pabu/ (câu PAB-U bị bỏ)
    pb = doc_tsv(tam / "pabu_nha.tsv")
    dem = defaultdict(int)
    for r in pb:
        dem[r["speaker"]] += 1
    it = sorted(s for s, n in dem.items() if n < 2)
    pb = [r for r in pb if dem[r["speaker"]] >= 2]
    trung = {r["speaker"] for r in vz} & {r["speaker"] for r in pb}
    if trung:
        sys.exit(f"[LỖI] người có trong cả val_zs và PAB-U: {sorted(trung)}")
    with (out / "val_zs_nha.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\t".join(COT_TSV) + "\n")
        for r in vz + pb:
            fh.write("\t".join(r.get(k, "") for k in COT_TSV) + "\n")
    print(f"[CÂU] val_zs {len(vz)} câu ({len({r['speaker'] for r in vz})} người) + PAB-U {len(pb)} câu "
          f"({len({r['speaker'] for r in pb})} người; bỏ người còn < 2 câu: {it or 'không'}) -> {out / 'val_zs_nha.tsv'}")


def du_cach(thu_muc: Path, tag: str, mong: int) -> bool:
    p = thu_muc / "cap.tsv"
    if not p.is_file():
        return False
    rs = [r for r in doc_tsv(p) if r["dieu_kien"] == tag and r["loai"] == "cung_nguoi"]
    return len(rs) == mong and all((thu_muc / r["file"]).is_file() for r in rs)


# ------------------------------------------------------------------ sinh (env matcha_demo)

def cmd_sinh(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tsv = out / "val_zs_nha.tsv"
    if not tsv.is_file():
        tao_tsv_h2(out, Path(a.g1), Path(a.pabu), Path(a.du_lieu))
    so_cau = len(doc_tsv(tsv))
    mong = min(a.n, so_cau) if a.n else so_cau
    cs, can = lap_cach(a)
    co = [c for c in cs if co_file(c[2])]
    bo = [c[0] for c in cs if c not in co and c[0] in can]
    if bo:
        print(f"[CHÚ Ý] chưa có checkpoint của: {', '.join(bo)}; bỏ các cách đó lần này")
    if not co:
        sys.exit("[LỖI] không có checkpoint nào")
    cu = {c[0]: c for c in doc_cach(out)} if (out / "dieu_kien.json").is_file() else {}
    cu.update({c[0]: c for c in co})
    (out / "dieu_kien.json").write_text(json.dumps([cu[n] for n in THU_TU if n in cu], ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    script = Path(a.goc) / "tools_vi" / "sinh_audio_mau.py"
    env = dict(os.environ, **({} if a.gpu else {"CUDA_VISIBLE_DEVICES": "-1"}))
    t_bd = time.time()
    for k, (nhan, mo_ta, ck, _, _, tag) in enumerate(co, 1):
        if du_cach(out / "val_zs", tag, mong):
            print(f"[{k}/{len(co)}] {nhan}: đã đủ {mong} câu, bỏ qua", flush=True)
            continue
        ck_p = ROOT / ck if (ROOT / ck).is_file() else Path(ck)
        cmd = [sys.executable, str(script), "--ckpt", str(ck_p), "--tsv", str(tsv), "--n", str(a.n), "--out",
               str(out / "val_zs"), *CHUNG, *([] if a.gpu else ["--cpu"])]
        print(f"\n[{k}/{len(co)}] {nhan}: {mo_ta} ({mong} câu)", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=str(a.goc), env=env)
        if r.returncode != 0:
            sys.exit(f"[LỖI] {nhan} dừng (mã {r.returncode}). Sửa xong chạy lại đúng lệnh này: phần đã xong được bỏ qua")
        if not du_cach(out / "val_zs", tag, mong):
            sys.exit(f"[LỖI] {nhan}: không thấy đủ {mong} file của {tag} trong {out / 'val_zs'}")
        print(f"[{k}/{len(co)}] xong sau {(time.time() - t0) / 60:.1f} phút; đã chạy {(time.time() - t_bd) / 60:.1f} phút",
              flush=True)
    print(f"\n[XONG] sinh -> {out}. Bước sau: python matcha_prep/dong_goi_colab_zs.py --kq {out} --out "
          f"\"G:/My Drive/colab_zs_h2\" --trinh zs_h2.py")


# ------------------------------------------------------------------ do (Colab)

def cmd_do(a):
    sys.path.insert(0, str(HERE))
    import zs_muc1 as zm

    zm.cmd_do(a, cach=[(c[0], c[1], [], c[5]) for c in doc_cach(Path(a.out))], wavlm_tat_ca=True)


# ------------------------------------------------------------------ phan-tich

def cmd_phan_tich(a):
    import numpy as np

    sys.path.insert(0, str(HERE))
    import zs_tang1 as zs

    out = Path(a.out)
    cs = doc_cach(out)
    mo_ta = {c[0]: c[1] for c in cs}
    nhan_cua = {c[5]: c[0] for c in cs}
    cap = [r for r in zs.doc_cap(out) if r["dieu_kien"] in nhan_cua and r["loai"] == "cung_nguoi" and r["phan"] == "val_zs"]
    co = [c[0] for c in cs if any(nhan_cua[r["dieu_kien"]] == c[0] for r in cap)]
    cache = zs.doc_cache(out / "do" / "dac_trung.jsonl")
    if not cache:
        sys.exit("[LỖI] chưa đo: chạy zs_h2.py do (Colab) trước")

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
    tap = {i: ("val_zs" if i.startswith("validation") else "PAB-U") for i in ids}
    goc = {i: out / "val_zs" / "_goc" / f"{i}.wav" for i in ids}
    theo_nguoi = defaultdict(list)
    for i in ids:
        theo_nguoi[nguoi[i]].append(i)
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

    def tong(n, loc=None):
        return {c: zs.tb_ci(x[c] for i, x in m[n].items() if loc is None or loc(i)) for c in cot}

    def hieu(n1, n0, c, loc=None):
        chung = [i for i in ids if i in m[n1] and i in m[n0] and (loc is None or loc(i))]
        return zs.tb_ci(m[n1][i][c] - m[n0][i][c] for i in chung)

    def duong(d) -> bool:          # cận dưới khoảng tin cậy > 0
        return d[0] - d[1] > 0

    phan = {f"tất cả ({len(theo_nguoi)} người)": None, "val_zs": lambda i: tap[i] == "val_zs", "PAB-U": lambda i: tap[i] == "PAB-U"}
    quyet = None
    if all(n in co for n in ("nen400", "v50", "v50tho")):
        de, dw, dc = hieu("v50", "nen400", "secs_ecapa"), hieu("v50", "nen400", "secs_wavlm"), hieu("v50", "nen400", "cer")
        chan = hieu("v50tho", "nen400", "secs_ecapa")
        lech = bool((duong(de) and dw[0] + dw[1] < 0) or (de[0] + de[1] < 0 and duong(dw)))
        if lech:
            kq = "nghe"
        elif de[0] >= NGUONG_DSECS and duong(de) and dc[0] <= NGUONG_DCER and dw[0] > 0:
            kq = "dat" if duong(chan) else "nhom_quyet_ema"
        elif duong(de) and dc[0] <= NGUONG_DCER:
            kq = "nhom_quyet"
        else:
            kq = "dung"
        theo_ng = {s: zs.tb_ci(m["v50"][i]["secs_ecapa"] - m["nen400"][i]["secs_ecapa"] for i in ii if i in m["v50"]
                               and i in m["nen400"]) for s, ii in theo_nguoi.items()}
        quyet = {"dsecs_ecapa": de, "dsecs_wavlm": dw, "dcer": dc, "chan_tho": chan, "qua_chan": duong(chan),
                 "ket_qua": kq, "nguoc_chieu": lech,
                 "theo_phan": {p: {c: hieu("v50", "nen400", c, f) for c in ("secs_ecapa", "secs_wavlm", "cer")}
                               for p, f in phan.items()},
                 "theo_nguoi": theo_ng, "so_nguoi_tang": sum(1 for v in theo_ng.values() if v[0] > 0)}

    md = ["# Bước 3, H2 thử nhỏ: V (PhoAudiobook + viVoice) so với mô hình nền 400k", "",
          f"- Ngày {time.strftime('%Y-%m-%d %H:%M')}; luật trong docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4 (phần \"Bước 3\"), sửa "
          "09/12/2026 trước khi train: không train K, so V với mô hình nền 400k.",
          f"- {len(ids)} câu của {len(theo_nguoi)} người chưa gặp: val_zs {sum(t == 'val_zs' for t in tap.values())} câu "
          f"({len({nguoi[i] for i in ids if tap[i] == 'val_zs'})} người), PAB-U {sum(t == 'PAB-U' for t in tap.values())} "
          f"câu ({len({nguoi[i] for i in ids if tap[i] == 'PAB-U'})} người). Audio mẫu 3 s cắt trong một câu khác của cùng "
          "người; ± là khoảng tin cậy 95 % (t, theo câu).", "",
          f"## 1. Từng cách sinh ({len(theo_nguoi)} người)", "",
          "| Cách sinh | n | SECS ECAPA | % giống ECAPA | SECS WavLM | % giống WavLM | CER % | Δ SECS ECAPA so với nền 400k |",
          "|---|---|---|---|---|---|---|---|"]
    for n in co:
        t = tong(n)
        d = zs.f_ci(hieu(n, "nen400", "secs_ecapa"), 3, dau=True) if n != "nen400" and "nen400" in co else "—"
        md.append(f"| {mo_ta[n]} | {t['secs_ecapa'][2]} | {zs.f_ci(t['secs_ecapa'])} | {zs.f_ci(t['giong_ecapa'], 0)} | "
                  f"{zs.f_ci(t['secs_wavlm'])} | {zs.f_ci(t['giong_wavlm'], 0)} | {zs.f_ci(t['cer'], 1)} | {d} |")
    md += ["", "## 2. Luật: V 50k (bản EMA) so với mô hình nền 400k", ""]
    if quyet is None:
        md.append("- Chưa đủ nen400, v50 và v50tho: chưa xét luật.")
    else:
        md += [f"Đạt khi Δ SECS ECAPA ≥ +{str(NGUONG_DSECS).replace('.', ',')} với cận dưới > 0, Δ CER ≤ "
               f"+{str(NGUONG_DCER).replace('.', ',')} điểm, Δ SECS WavLM > 0, "
               "và chặn: bản thô V 50k cũng tăng chắc chắn so với nền (cận dưới > 0).", "",
               "| Phần | Δ SECS ECAPA | Δ SECS WavLM | Δ CER |", "|---|---|---|---|"]
        for p, d in quyet["theo_phan"].items():
            md.append(f"| {p} | {zs.f_ci(d['secs_ecapa'], 3, dau=True)} | {zs.f_ci(d['secs_wavlm'], 3, dau=True)} | "
                      f"{zs.f_ci(d['cer'], 1, dau=True)} |")
        md += ["", f"Chặn, bản thô V 50k so với nền 400k: Δ SECS ECAPA {zs.f_ci(quyet['chan_tho'], 3, dau=True)} "
               f"({'qua' if quyet['qua_chan'] else 'không qua'}).", "",
               f"Theo người (Δ SECS ECAPA, V 50k − nền 400k): tăng ở {quyet['so_nguoi_tang']}/{len(theo_nguoi)} người.", "",
               "| Người | Tập | n | Δ SECS ECAPA |", "|---|---|---|---|"]
        for s, v in sorted(quyet["theo_nguoi"].items(), key=lambda kv: -kv[1][0]):
            md.append(f"| {s} | {tap[theo_nguoi[s][0]]} | {v[2]} | {zs.f_ci(v, 3, dau=True)} |")
        md += ["", "## 3. Kết luận theo luật", ""]
        kq = quyet["ket_qua"]
        md.append("- " + {
            "dat": "**Đạt**: V hơn mô hình hiện tại rõ, và phần tăng không chỉ do EMA. H2 đúng hướng: mở rộng dữ liệu (cổng "
                   "G2: thêm nguồn nhiều người như GigaSpeech 2, VieSpeaker), train dài hơn, cân nhắc mô hình lớn hơn (bước "
                   "3a/3b). Không có K nên chưa tách riêng phần của giọng mới với phần của 50k bước train thêm.",
            "nhom_quyet_ema": "**Bản EMA đạt ngưỡng nhưng bản thô không tăng chắc chắn**: phần tăng có thể chỉ do lấy trung "
                              "bình trọng số (EMA), không phải do giọng mới. Nhóm quyết: dừng H2, hoặc train K (một lần "
                              "thuê khoảng 12–13 giờ) rồi xét bằng luật ban đầu (V so với K).",
            "nhom_quyet": "**Tăng chắc chắn nhưng dưới +0,02**. Không có K nên một phần tăng có thể bị hiệu ứng train tiếp "
                          "che bớt (bước 2: khoảng −0,017). Nhóm quyết: dừng H2, hoặc train K (một lần thuê khoảng 12–13 "
                          "giờ) rồi xét bằng luật ban đầu (V so với K).",
            "dung": "**Không đạt: điểm dừng C**, dừng H2. Lưu ý: viVoice chỉ thêm khoảng 186 kênh (khoảng +26 % số người), "
                    "nên kết luận là \"thêm vài trăm giọng chưa đủ\", không phải \"hàng nghìn giọng cũng không giúp\". "
                    "Không có K nên phần tăng nhỏ, cỡ dưới +0,02, có thể bị hiệu ứng train tiếp che; điều này đã chấp nhận "
                    "khi bỏ K.",
            "nghe": "**ECAPA và WavLM-SV ngược chiều**, cả hai ngoài khoảng tin cậy: nghe trang nghe trước khi quyết (luật "
                    "mục 3.8.4)."}[kq])
    md += ["", "## 4. Tham khảo", ""]
    for n0, n1, ten in (("v50tho", "v50", "V 50k: bản EMA so với bản thô (phần do EMA)"),
                        ("nen400", "v25", "V 25k so với nền 400k (chỉ để xem)"),
                        ("v25", "v50", "V 50k so với V 25k (xu hướng)"),
                        ("k50", "v50", "V 50k so với K 50k (luật ban đầu, chỉ khi có K)"),
                        ("nen400", "k50", "K 50k so với nền 400k (riêng việc train tiếp)"),
                        ("k25", "v25", "V 25k so với K 25k")):
        if n0 in co and n1 in co:
            md.append(f"- {ten}: Δ SECS ECAPA {zs.f_ci(hieu(n1, n0, 'secs_ecapa'), 3, dau=True)} | Δ SECS WavLM "
                      f"{zs.f_ci(hieu(n1, n0, 'secs_wavlm'), 3, dau=True)} | Δ CER {zs.f_ci(hieu(n1, n0, 'cer'), 1, dau=True)}")
    for p in ("val_zs", "PAB-U"):
        md.append(f"- Chỉ {p}: " + " | ".join(f"{n} SECS {zs.f_ci(tong(n, phan[p])['secs_ecapa'])}" for n in co))
    md += ["", "Nghe: mở nghe.html trong cùng thư mục (cần thư mục val_zs/ cạnh nó)."]
    (out / "bao_cao_h2.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    def js(x):
        if isinstance(x, tuple):
            return list(x)
        if isinstance(x, dict):
            return {k: js(v) for k, v in x.items()}
        return x

    (out / "tom_tat.json").write_text(json.dumps({"tong": {n: js(tong(n)) for n in co}, "quyet": js(quyet), "f0": f0,
                                                  "gioi": gioi, "n_cau": len(ids), "n_nguoi": len(theo_nguoi)},
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    zs.trang_nghe(out, cap, [], nhan_cua, mo_ta, co, ids, goc, {})
    p = out / "nghe.html"
    if p.is_file():
        p.write_text(p.read_text(encoding="utf-8").replace("zero-shot tầng 1", "H2 thử nhỏ"), encoding="utf-8")
    print("\n".join(md))
    print(f"\n[XONG] {out / 'bao_cao_h2.md'}, {out / 'tom_tat.json'}, {out / 'nghe.html'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lenh", choices=["sinh", "do", "phan-tich"])
    ap.add_argument("--out", default=str(ROOT / "do_zs_h2"))
    ap.add_argument("--g1", default=str(ROOT / "do_zs_h1"), help="Thư mục đo G1 (val_zs_nha.tsv: câu val_zs đã lọc)")
    ap.add_argument("--pabu", default=str(ROOT / "data/matcha/pho_nen/test_pabu.tsv"), help="test_pabu.tsv của build_pho_nen.py")
    ap.add_argument("--du-lieu", default=str(ROOT / "data/matcha/pho_nen"), help="Thư mục chứa wavs/ của PhoAudiobook ở máy nhà")
    ap.add_argument("--goc", default=str(ROOT / "_demo_moi"), help="Cây Matcha có tools_vi")
    ap.add_argument("--ck", action="append", default=[], metavar="NHÃN=ĐƯỜNG_DẪN",
                    help="sinh: thay checkpoint của một cách (chạy thử); NHÃN: nen400, v25, v50, v50tho, k25, k50")
    ap.add_argument("--chi", nargs="*", default=[], help="sinh: chỉ các cách này")
    ap.add_argument("--n", type=int, default=0, help="sinh: số câu đích (0 = mọi câu; nhỏ hơn chỉ để chạy thử)")
    ap.add_argument("--gpu", action="store_true", help="Cho dùng GPU (mặc định chỉ CPU)")
    ap.add_argument("--rieng", nargs="*", default=[], help="do: audio thu ở nhà (bước 3 không dùng)")
    ap.add_argument("--asr-model", default="vinai/PhoWhisper-medium")
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()
    {"sinh": cmd_sinh, "do": cmd_do, "phan-tich": cmd_phan_tich}[a.lenh](a)


if __name__ == "__main__":
    main()
