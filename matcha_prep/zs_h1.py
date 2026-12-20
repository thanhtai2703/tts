#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đo cổng G1 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8): mô hình H1 (cùng phần rẻ của H3, experiment pho_nen_h1) so với mô hình nền
400k mà nó train tiếp từ đó, ở chế độ zero-shot trên 125 câu val_zs. Luật viết trước khi đo. "Audio mẫu" = đoạn audio của
giọng cần bắt chước (không phải mô tả bằng chữ).

Lệnh, theo thứ tự (phần đã xong được bỏ qua khi chạy lại). Mọi cách sinh chạy trên cùng một thiết bị:
  conda activate matcha_demo
  python matcha_prep/zs_h1.py sinh --gpu --h1 "E:/Research/Final/runs/matcha_pho_nen_h1/checkpoints/pho_nen_h1_step=*_ema.ckpt"
  # đo trên Colab (GPU máy nhà không đủ bộ nhớ cho bước đo):
  python matcha_prep/dong_goi_colab_zs.py --kq E:/Research/Final/do_zs_h1 --out "G:/My Drive/colab_zs_h1" --trinh zs_h1.py
  # hoặc ở máy nhà:
  conda activate danh_gia
  python matcha_prep/zs_h1.py do
  conda activate matcha_demo
  python matcha_prep/zs_h1.py phan-tich       # -> <out>/bao_cao_g1.md, tom_tat.json, nghe.html
Audio thu ở nhà (tùy chọn, không xét luật): các cách có mel cho sẵn cần lời của file. Chép lời bằng PhoWhisper rồi sửa tay
<out>/loi_rieng.tsv nếu sai, trước bước sinh:
  conda activate danh_gia
  python matcha_prep/zs_h1.py loi-rieng --gpu
Không có loi_rieng.tsv thì phần audio thu ở nhà chỉ chạy các cách không cần lời.

Cách sinh. Cùng câu, cùng audio mẫu, cùng seed như Z1, Z2; ID rỗng, K1, T 0,3, 10 bước, HiFi-GAN universal + khử rè 0,02:
  nen400          mô hình nền pho_nen_step=399999 (đối chứng của luật G1; bộ độ dài tất định nên K1 như K0)
  web             ct_abc 19 999, zero-shot hiện tại trên web (tham chiếu, không xét luật)
  h1_<k>k_cau     H1 ở mốc k (bản EMA): cả câu nguồn audio mẫu (5–15 s, lời có trong dữ liệu) làm mel cho sẵn; mọi mốc có
                  trong --h1, cho đường học
  h1_<cuối>k_cs   H1 mốc cuối: chỉ các từ trong cửa sổ 3 s của encoder làm mel cho sẵn (đo phụ: tách phần lợi của việc
                  decoder nhận thẳng mel khỏi phần lợi của audio mẫu dài hơn)
  h1_<cuối>k_khong  H1 mốc cuối, không mel cho sẵn (đo phụ: mô hình còn chạy như cũ khi không có lời audio mẫu)
Luật G1: h1_<cuối>k_cau so với nen400, theo cặp câu: Δ SECS cặp >= +0,05 với cận dưới > 0 và Δ CER <= +1,0 điểm.

G1 lần 2, "H1 buộc" (mục 3.8.4, ghi 07/12/2026; mô hình configs/experiment/pho_nen_h1_buoc.yaml): thêm --lan2 vào MỌI lệnh
(mặc định --out do_zs_h1_buoc, --h1 runs/matcha_pho_nen_h1_buoc/checkpoints/pho_nen_h1_buoc_step=*_ema.ckpt). Cách sinh:
  nen400, web     như trên
  h1_<k>k_cau     cả câu làm mel cho sẵn, encoder không nhận audio mẫu (mô hình buộc), vùng mel cho sẵn của x_t đặt lại đúng
                  dạng lúc train trước mỗi bước Euler (sinh_audio_mau.py --thay-dau); mốc cuối là cách của luật
  h1_<cuối>k_cau_tudo  như trên nhưng vùng đó tự trôi như G1 (đo phụ)
  h1_<cuối>k_cs   các từ trong cửa sổ 3 s làm mel cho sẵn, có đặt lại vùng đầu (đo phụ)
  h1_<cuối>k_khong  không mel cho sẵn: encoder nhận audio mẫu 3 s như mô hình nền (đo phụ: chế độ không cần lời)
Luật G1 lần 2: y hệt G1 (cùng ngưỡng, cùng phép so với nen400) cho h1_<cuối>k_cau. Báo cáo: bao_cao_g1_lan2.md.
Số đo như zs_tang1.py, zs_muc1.py (SECS cặp ECAPA, % giống, CER PhoWhisper-medium).
"""
import argparse
import json
import os
import re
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
import zs_muc1 as zm  # noqa: E402
import zs_tang1 as zs  # noqa: E402

NEN400 = "runs/matcha_pho_nen_tiep/checkpoints/pho_nen_step=399999.ckpt"
# Luật G1 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8), viết trước khi đo
G1_DSECS, G1_DCER = 0.05, 1.0
# kiểu mel cho sẵn -> (--tien-to của sinh_audio_mau.py, hậu tố tên thư mục, --thay-dau)
TIEN_TO = {"cau": ("cau", "_tt-cau", False), "cs": ("cua_so", "_tt-cs", False), "khong": (None, "", False),
           "cau_td": ("cau", "_tt-cau-td", True), "cs_td": ("cua_so", "_tt-cs-td", True)}


def ten_tag(ckpt: str, kieu: str, a) -> str:
    """Tên thư mục sinh_audio_mau.py đặt cho checkpoint và kiểu mel cho sẵn (ten_thu_muc với các tham số của zs_tang1.CHUNG)."""
    return (Path(ckpt).stem.replace("=", "") + "_round" + ("" if a.buoc == 10 else f"_s{a.buoc}") + "_t0.3_k1_sc"
            + TIEN_TO[kieu][1] + "_kr0.02")


def buoc_cua(ckpt: str) -> int:
    m = re.search(r"step=?(\d+)", Path(ckpt).name)
    if not m:
        sys.exit(f"[LỖI] không đọc được số bước trong tên {ckpt}")
    return int(m.group(1)) + 1


def lap_cach(a) -> list:
    """[(nhãn, mô tả, checkpoint, kiểu mel cho sẵn, vai trò, tag)]; vai trò: doi_chung, tham_chieu, luat, duong_hoc, phu."""
    import glob

    h1 = sorted({p for g in a.h1 for p in glob.glob(str(Path(g).expanduser()))}, key=buoc_cua)
    if not h1:
        sys.exit(f"[LỖI] --h1 không khớp checkpoint nào: {a.h1} (xuất bản EMA bằng tools_vi/xuat_ema.py trước)")
    cs = [("nen400", "Mô hình nền 400k (đối chứng)", str(ROOT / NEN400), "khong", "doi_chung"),
          ("web", "Web hiện tại (ct_abc, tham chiếu)", str(ROOT / zs.CT), "khong", "tham_chieu")]
    cuoi = h1[-1]
    if a.lan2:                        # G1 lần 2, H1 buộc (mục 3.8.4)
        for p in h1:
            k = buoc_cua(p) // 1000
            cs.append((f"h1_{k}k_cau", f"H1 buộc {k}k, cả câu làm mel cho sẵn (đặt lại vùng đầu)", p, "cau_td",
                       "luat" if p == cuoi else "duong_hoc"))
        k = buoc_cua(cuoi) // 1000
        cs.append((f"h1_{k}k_cau_tudo", f"H1 buộc {k}k, cả câu, vùng đầu tự trôi", cuoi, "cau", "phu"))
        cs.append((f"h1_{k}k_cs", f"H1 buộc {k}k, 3 s làm mel cho sẵn (đặt lại vùng đầu)", cuoi, "cs_td", "phu"))
        cs.append((f"h1_{k}k_khong", f"H1 buộc {k}k, không mel cho sẵn (encoder nhận audio mẫu)", cuoi, "khong", "phu"))
        return [(*c, ten_tag(c[2], c[3], a)) for c in cs]
    for p in h1:
        k = buoc_cua(p) // 1000
        cs.append((f"h1_{k}k_cau", f"H1 {k}k, cả câu làm mel cho sẵn", p, "cau", "luat" if p == cuoi else "duong_hoc"))
    k = buoc_cua(cuoi) // 1000
    cs.append((f"h1_{k}k_cs", f"H1 {k}k, 3 s làm mel cho sẵn", cuoi, "cs", "phu"))
    cs.append((f"h1_{k}k_khong", f"H1 {k}k, không mel cho sẵn", cuoi, "khong", "phu"))
    return [(*c, ten_tag(c[2], c[3], a)) for c in cs]


def doc_cach(out: Path) -> list:
    p = out / "dieu_kien.json"
    if not p.is_file():
        sys.exit(f"[LỖI] chưa có {p}: chạy python matcha_prep/zs_h1.py sinh (env matcha_demo) trước")
    return [tuple(c) for c in json.loads(p.read_text(encoding="utf-8"))]


def cach_cho_do(cs: list) -> list:
    """Dạng (nhãn, mô tả, tham số, tag) mà zs_muc1.cmd_do nhận."""
    return [(c[0], c[1], [], c[5]) for c in cs]


# ------------------------------------------------------------------ loi-rieng

def cmd_loi_rieng(a):
    if not a.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import danh_gia as dg

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rieng = [Path(p) for p in a.rieng]
    if not rieng:
        sys.exit("[LỖI] không có file --rieng")
    asr = dg.tao_asr(a.asr_loi)
    kw = {"generate_kwargs": {"language": "vi", "task": "transcribe"}} if "whisper" in a.asr_loi.lower() else {}
    lo = dg.LoThichNghi(asr, 1, **kw)
    dong = []
    for p in rieng:
        t = (lo([dg.doc_16k(str(p))])[0] or "").strip()
        dong.append((f"rieng_{p.stem}", t))
        print(f"  {p.name}: {t}")
    with (out / "loi_rieng.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("nguon_id\ttext\n" + "".join(f"{i}\t{t}\n" for i, t in dong))
    print(f"\n[XONG] {out / 'loi_rieng.tsv'}: kiểm và sửa tay nếu chép sai, rồi chạy bước sinh (env matcha_demo)")


# ------------------------------------------------------------------ sinh

def ipa_rieng(out: Path):
    """loi_rieng.tsv (lời thô) -> loi_rieng_ipa.tsv (nguon_id, ipa) bằng vi_frontend, như văn bản của câu đích."""
    src = out / "loi_rieng.tsv"
    if not src.is_file():
        return None
    import vi_frontend

    dst = out / "loi_rieng_ipa.tsv"
    with dst.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("nguon_id\tipa\n")
        for r in zs.doc_tsv(src):
            if not r["text"].strip():
                sys.exit(f"[LỖI] {src}: dòng {r['nguon_id']} chưa có lời")
            fh.write(f"{r['nguon_id']}\t{vi_frontend.text_to_ipa(r['text'])[1]}\n")
    return dst


def du_cach(thu_muc: Path, tag: str, mong: int) -> bool:
    return zs.du(thu_muc, tag, mong)


def cmd_sinh(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tsv = out / "val_zs_nha.tsv"
    if not tsv.is_file():
        zs.tao_tsv(Path(a.tsv), tsv, Path(a.du_lieu))
    cs = [c for c in lap_cach(a) if not a.chi or c[0] in a.chi]
    (out / "dieu_kien.json").write_text(json.dumps(lap_cach(a), ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "cong.json").write_text(json.dumps({"lan2": bool(a.lan2)}), encoding="utf-8")
    script = Path(a.goc) / "tools_vi" / "sinh_audio_mau.py"
    rieng = [Path(p) for p in a.rieng]
    thieu = [str(p) for p in [script, *rieng, *{Path(c[2]) for c in cs}] if not p.is_file()]
    if thieu:
        sys.exit(f"[LỖI] thiếu file: {thieu}")
    loi = ipa_rieng(out) if rieng else None
    env = dict(os.environ, **({} if a.gpu else {"CUDA_VISIBLE_DEVICES": "-1"}))
    viec = []
    for c in cs:
        viec.append((c, "val_zs", a.n, []))
        if rieng and (c[3] == "khong" or loi is not None):
            viec.append((c, "rieng", a.n_rieng, ["--audio-mau-rieng", *map(str, rieng)]
                         + (["--loi-audio-mau", str(loi)] if c[3] != "khong" else [])))
    if rieng and loi is None:
        print("[CHÚ Ý] chưa có loi_rieng.tsv: audio thu ở nhà chỉ chạy các cách không cần lời (zs_h1.py loi-rieng)")
    t_bd = time.time()
    for i, ((nhan, mo_ta, ck, kieu, _, tag), phan, n, extra) in enumerate(viec, 1):
        thu_muc = out / phan
        mong = n * (len(rieng) if phan == "rieng" else 1)
        if du_cach(thu_muc, tag, mong):
            print(f"[{i}/{len(viec)}] {nhan} / {phan}: đã đủ, bỏ qua", flush=True)
            continue
        tt, _, td = TIEN_TO[kieu]
        cmd = [sys.executable, str(script), "--ckpt", ck, "--tsv", str(tsv), "--n", str(n), "--out", str(thu_muc),
               *zs.CHUNG, *(["--steps", str(a.buoc)] if a.buoc != 10 else []), *(["--tien-to", tt] if tt else []),
               *(["--thay-dau"] if td else []), *extra, *([] if a.gpu else ["--cpu"])]
        print(f"\n[{i}/{len(viec)}] {nhan} / {phan}: {mong} câu — {mo_ta}", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=str(a.goc), env=env)
        if r.returncode != 0:
            sys.exit(f"[LỖI] {nhan} / {phan} dừng (mã {r.returncode}). Sửa xong chạy lại đúng lệnh này: phần đã xong được bỏ qua")
        if not du_cach(thu_muc, tag, mong):
            sys.exit(f"[LỖI] {nhan} / {phan}: không thấy đủ {mong} file của {tag} trong {thu_muc}")
        print(f"[{i}/{len(viec)}] xong sau {(time.time() - t0) / 60:.1f} phút; đã chạy {(time.time() - t_bd) / 60:.1f} phút",
              flush=True)
    print(f"\n[XONG] sinh -> {out}. Bước sau: đo (Colab: dong_goi_colab_zs.py --trinh zs_h1.py; máy nhà: env danh_gia, "
          f"python matcha_prep/zs_h1.py do --out {out})")


# ------------------------------------------------------------------ do

def cmd_do(a):
    zm.cmd_do(a, cach=cach_cho_do(doc_cach(Path(a.out))))


# ------------------------------------------------------------------ phan-tich

def cmd_phan_tich(a):
    import numpy as np

    out = Path(a.out)
    cs = doc_cach(out)
    mo_ta = {c[0]: c[1] for c in cs}
    vai = {c[0]: c[4] for c in cs}
    nhan_cua = {c[5]: c[0] for c in cs}
    thu_tu = [c[0] for c in cs]
    cap = [r for r in zs.doc_cap(out) if r["dieu_kien"] in nhan_cua and r["loai"] == "cung_nguoi"]
    cache = zs.doc_cache(out / "do" / "dac_trung.jsonl")
    if not cap or not cache:
        sys.exit("[LỖI] chưa sinh hoặc chưa đo: chạy zs_h1.py sinh (env matcha_demo) rồi đo (Colab hoặc zs_h1.py do)")

    def lay(p: Path, k: str):
        c = cache.get(zs.khoa(p))
        if c is None or k not in c:
            sys.exit(f"[LỖI] chưa đo {p} ({k}), hoặc file đã sinh lại sau khi đo: chạy lại bước đo")
        return c[k]

    def E(p: Path):
        v = np.asarray(lay(p, "ecapa"), dtype=np.float64)
        return v / np.linalg.norm(v)

    def cer_cua(p: Path) -> float:
        c = cache.get(zs.khoa(p), {})
        return c["cer"] * 100 if "cer" in c else float("nan")

    cong = out / "cong.json"
    lan2 = bool(json.loads(cong.read_text(encoding="utf-8")).get("lan2")) if cong.is_file() else False
    ten_cong = "G1 lần 2 (H1 buộc)" if lan2 else "G1"
    vz = [r for r in cap if r["phan"] == "val_zs"]
    rr = [r for r in cap if r["phan"] == "rieng"]
    ids = list(dict.fromkeys(r["id"] for r in vz))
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
    m = defaultdict(dict)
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

    luat = next((n for n in co if vai[n] == "luat"), None)
    quyet = None
    if luat and "nen400" in m:
        ds, dc = hieu(luat, "nen400", "secs"), hieu(luat, "nen400", "cer")
        quyet = {"dsecs": ds, "dgiong": hieu(luat, "nen400", "giong"), "dcer": dc,
                 "dat": bool(ds[0] >= G1_DSECS and ds[0] - ds[1] > 0 and dc[0] <= G1_DCER)}

    md = [f"# Cổng {ten_cong}: H1{' buộc' if lan2 else ''} so với mô hình nền 400k (zero-shot)", "",
          f"- Ngày {time.strftime('%Y-%m-%d %H:%M')}; luật {ten_cong} trong docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4, viết trước khi "
          "đo.",
          f"- {len(ids)} câu val_zs của {len(theo_nguoi)} người chưa gặp; ± là khoảng tin cậy 95 % (t, theo câu).",
          "- SECS cặp = cos ECAPA giữa câu sinh và câu thật cùng câu của đúng người. % giống = (SECS cặp − sàn) / (trần − sàn).",
          f"- Trần trung bình {zs.so(float(np.nanmean(list(tran.values()))))}, sàn trung bình "
          f"{zs.so(float(np.mean(list(san.values()))))}; CER audio thật {zs.f_ci(cer_that, 1)} %.", "",
          "## 1. Từng cách sinh", "", "| Cách sinh | n | SECS cặp | % giống | CER % | Δ SECS so với nền 400k |",
          "|---|---|---|---|---|---|"]
    for n in co:
        t = tong[n]
        d = zs.f_ci(hieu(n, "nen400", "secs"), 3, dau=True) if n != "nen400" and "nen400" in m else "—"
        md.append(f"| {mo_ta[n]} | {t['secs'][2]} | {zs.f_ci(t['secs'])} | {zs.f_ci(t['giong'], 0)} | "
                  f"{zs.f_ci(t['cer'], 1)} | {d} |")
    md += ["", f"## 2. Luật {ten_cong}", "",
           f"Ngưỡng: {mo_ta.get(luat, 'H1 mốc cuối, cả câu')} so với nền 400k theo cặp câu: Δ SECS cặp ≥ +{zs.so(G1_DSECS, 2)} "
           f"với cận dưới > 0, Δ CER ≤ +{zs.so(G1_DCER, 1)} điểm.", ""]
    if quyet:
        md += ["| Δ SECS cặp | Δ % giống | Δ CER (điểm) | Kết quả |", "|---|---|---|---|",
               f"| {zs.f_ci(quyet['dsecs'], 3, dau=True)} | {zs.f_ci(quyet['dgiong'], 0, dau=True)} | "
               f"{zs.f_ci(quyet['dcer'], 1, dau=True)} | {'**đạt**' if quyet['dat'] else 'không đạt'} |", ""]
    else:
        md += ["- Chưa đủ cách sinh để xét luật (cần nen400 và H1 mốc cuối, cả câu).", ""]
    if luat:
        md += ["## 3. Theo người: Δ SECS cặp của luật", "", "| " + " | ".join(sorted(theo_nguoi)) + " |",
               "|" + "---|" * len(theo_nguoi)]
        o = []
        for sp in sorted(theo_nguoi):
            dd = [m[luat][i]["secs"] - m["nen400"][i]["secs"] for i in theo_nguoi[sp] if i in m[luat] and i in m["nen400"]]
            o.append(zs.so(float(np.mean(dd)), 3, True) if dd else "—")
        md += ["| " + " | ".join(o) + " |", ""]
    if rr:
        stem = sorted({r["speaker"].split(":", 1)[1] for r in rr})
        md += ["## 4. Audio thu ở nhà (không xét luật)", "",
               "SECS giữa câu sinh và chính đoạn audio mẫu 3 s của encoder (không có câu thật để so).", "",
               "| Cách sinh | " + " | ".join(stem) + " |", "|---|" + "---|" * len(stem)]
        for n in co:
            o = []
            for st in stem:
                v = [float(E(out / "rieng" / r["file"]) @ E(out / "rieng" / r["audio_mau_wav"])) for r in rr
                     if nhan_cua[r["dieu_kien"]] == n and r["speaker"] == f"rieng:{st}"]
                o.append(zs.f_ci(zs.tb_ci(v)) if v else "—")
            md.append(f"| {mo_ta[n]} | " + " | ".join(o) + " |")
        md.append("")
    md += ["## 5. Kết luận theo luật", ""]
    if quyet:
        tb, ci = quyet["dsecs"][0], quyet["dsecs"][1]
        if lan2 and quyet["dat"]:
            md.append("- **Đạt** → H1 buộc vào mô hình nền mới (KE_HOACH mục 3.8, bước 3a); tab zero-shot của web cần chép lời "
                      "audio mẫu; chọn giọng qua rào G4.")
        elif lan2 and tb + ci <= 0:
            md.append("- Không tăng (cận trên ≤ 0) → kể cả khi bị buộc, decoder không lấy được giọng từ audio mẫu với 710 "
                      "người nói: bỏ H1 và H1b ở quy mô này; thêm người nói (H2) thành hướng chính.")
        elif lan2:
            md.append(f"- Chưa tới ngưỡng (cận dưới {zs.so(tb - ci, 3, True)}, cận trên {zs.so(tb + ci, 3, True)}) → giữ H1 "
                      "buộc nếu rào G4 cho phép; thêm người nói (H2) thành hướng chính.")
        elif quyet["dat"]:
            md.append("- **Đạt** → H1 vào mô hình nền mới (KE_HOACH mục 3.8, bước 3a).")
        elif tb + ci <= 0:          # cận trên <= 0: không tăng
            md.append("- Không tăng (cận trên ≤ 0) → bỏ H1; thử phương án H1b (cross-attention, không cần lời audio mẫu) với "
                      "cùng luật.")
        else:
            md.append(f"- Chưa tới ngưỡng (cận dưới {zs.so(tb - ci, 3, True)}, cận trên {zs.so(tb + ci, 3, True)}) → giữ H1 vì "
                      "chi phí thấp; thêm người nói (H2) thành hướng chính.")
    md += ["", "Nghe: mở nghe.html trong cùng thư mục."]
    ten_bc = "bao_cao_g1_lan2.md" if lan2 else "bao_cao_g1.md"
    (out / ten_bc).write_text("\n".join(md) + "\n", encoding="utf-8")

    def js(x):
        if isinstance(x, tuple):
            return list(x)
        if isinstance(x, dict):
            return {k: js(v) for k, v in x.items()}
        return x

    (out / "tom_tat.json").write_text(json.dumps({"tong": js(tong), "quyet": js(quyet), "f0": f0, "gioi": gioi,
                                                  "n_cau": len(ids)}, ensure_ascii=False, indent=1), encoding="utf-8")
    rieng_file = {Path(p).stem: Path(p) for p in a.rieng}
    zs.trang_nghe(out, vz, rr, nhan_cua, mo_ta, co, ids, goc, rieng_file)
    p = out / "nghe.html"
    p.write_text(p.read_text(encoding="utf-8").replace("zero-shot tầng 1", f"cổng {ten_cong}"), encoding="utf-8")
    print("\n".join(md))
    print(f"\n[XONG] {out / ten_bc}, {out / 'tom_tat.json'}, {out / 'nghe.html'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lenh", choices=["loi-rieng", "sinh", "do", "phan-tich"])
    ap.add_argument("--lan2", action="store_true", help="G1 lần 2, H1 buộc (mục 3.8.4): đổi mặc định --out, --h1 và cách sinh")
    ap.add_argument("--out", default=None, help="Mặc định do_zs_h1 (G1) hoặc do_zs_h1_buoc (--lan2)")
    ap.add_argument("--h1", nargs="+", default=None,
                    help="Checkpoint H1 (bản EMA của tools_vi/xuat_ema.py) hoặc glob; mốc lớn nhất là mốc của luật. Mặc định "
                         "runs/matcha_pho_nen_h1/... (G1) hoặc runs/matcha_pho_nen_h1_buoc/... (--lan2)")
    ap.add_argument("--goc", default=str(ROOT / "_demo_moi"), help="Cây Matcha có tools_vi (sinh)")
    ap.add_argument("--tsv", default=str(ROOT / "data/matcha/pho_nen/val_zs.tsv"))
    ap.add_argument("--du-lieu", default=str(ROOT / "data/matcha/pho_nen"), help="Thư mục thay cho data/pho_nen của cột wav")
    ap.add_argument("--rieng", nargs="*", default=[str(ROOT / "zeroshot_nam.wav"), str(ROOT / "zeroshot_nu.wav")],
                    help="Audio thu ở nhà; --rieng không kèm file = bỏ phần này")
    ap.add_argument("--n", type=int, default=125, help="Số câu val_zs (125 = mọi câu không có từ nước ngoài)")
    ap.add_argument("--n-rieng", type=int, default=5)
    ap.add_argument("--chi", nargs="*", default=None, help="Chỉ các cách sinh này (nhãn)")
    ap.add_argument("--buoc", type=int, default=10, help="Số bước ODE (chỉ để chạy thử nhanh; luật dùng 10)")
    ap.add_argument("--gpu", action="store_true", help="Cho dùng GPU (mặc định chỉ CPU)")
    ap.add_argument("--asr-model", default="vinai/PhoWhisper-medium")
    ap.add_argument("--asr-loi", default="vinai/PhoWhisper-large", help="loi-rieng: mô hình chép lời audio thu ở nhà")
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()
    a.rieng = a.rieng or []
    a.out = a.out or str(ROOT / ("do_zs_h1_buoc" if a.lan2 else "do_zs_h1"))
    a.h1 = a.h1 or [str(ROOT / ("runs/matcha_pho_nen_h1_buoc/checkpoints/pho_nen_h1_buoc_step=*_ema.ckpt" if a.lan2
                               else "runs/matcha_pho_nen_h1/checkpoints/pho_nen_h1_step=*_ema.ckpt"))]
    {"loi-rieng": cmd_loi_rieng, "sinh": cmd_sinh, "do": cmd_do, "phan-tich": cmd_phan_tich}[a.lenh](a)


if __name__ == "__main__":
    main()
