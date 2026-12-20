#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bước Z3: đưa zero-shot lên ≥ 80 % giống (luật ghi trước ở docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4, phần "Bước Z3"; cơ sở ở
docs/NGHIEN_CUU_ZERO_SHOT.md). Sinh ở máy nhà, đo trên Colab, phân tích theo luật của từng vòng (--pha):

  z3_0  sway sampling trên ct_abc, không thuê máy: sway10, sway16 so với web
  b1    dừng sớm Z3-B ở mốc 20k: S20 so với K20 (EMA)
  b2    luật B2 ở mốc 50k: S50 (EMA) so với mô hình nền 400k cùng cách sinh (sửa 14/12/2026, trước khi đo: không train
        K tới 50k); đo phụ K20 so với nền 400k (phần do train thêm + EMA) và S50 so với S20
  a1    dừng sớm Z3-A ở mốc 10k: vocoder zero-shot (khử rè 0,00025) so với universal + khử rè 0,02 (web)
  a2    luật A2 (G5) ở mốc 50k
  ghep  cấu hình web sau Z3 (--ghep-ck, --ghep-vocoder, --ghep-sway) so với đích 80 % trên val_zs

Câu đo: 246 câu của 25 người chưa gặp (val_zs + PAB-U), chép val_zs_nha.tsv của vòng chẩn đoán. Cách sinh của web
zero-shot: T 1,0, CFG w 2 kiểu mu_tb, K1, seed theo câu, 10 bước, HiFi-GAN universal + khử rè 0,02. Mọi cách cùng seed
nên so theo cặp câu; cách chỉ đổi vocoder dùng đúng mel của web.

Lệnh (máy nhà, env matcha_demo, từ E:\\Research\\Final):
  python matcha_prep/zs_z3.py sinh --pha z3_0 --gpu
  python matcha_prep/dong_goi_colab_zs.py --kq E:/Research/Final/do_zs_z3 --out "G:/My Drive/colab_zs_z3" --trinh zs_z3.py --pha z3_0
  # Colab (notebook tự chạy): zs_z3.py do --gpu; zs_z3.py phan-tich --pha z3_0
  # chép ket_qua về E:/Research/Final/do_zs_z3/, rồi nếu báo cáo ghi có cách đạt:
  python matcha_prep/zs_z3.py nghe-ab --pha z3_0
Các vòng sau cần checkpoint kéo về từ máy thuê vào E:/Research/Final/runs/z3/ (THUE_MAY.md mục 19):
  pho_nen_z3_k_step=019999_ema.ckpt, pho_nen_z3_s_step=019999_ema.ckpt (b1, b2), pho_nen_z3_s_step=049999_ema.ckpt (b2),
  hifigan_zs/g_00010000 (a1), hifigan_zs/g_00050000 (a2).

Đo dùng lại số đo của vòng trước: dac_trung_colab.jsonl (chép về từ Colab, nằm ở gốc --out, được đóng gói kèm) được nạp
làm cache, khớp theo đường dẫn tương đối và cỡ file, nên mỗi vòng chỉ đo các file mới.
"""
import argparse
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
import zs_chan_doan as zcd  # noqa: E402
import zs_tang1 as zs  # noqa: E402

KHU_RE_MAC_DINH = 0.00025
CK = {
    "ct": "runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt",
    "nen400": "runs/matcha_pho_nen_tiep/checkpoints/pho_nen_step=399999.ckpt",
    "k20": "runs/z3/pho_nen_z3_k_step=019999_ema.ckpt",
    "s20": "runs/z3/pho_nen_z3_s_step=019999_ema.ckpt",
    "k50": "runs/z3/pho_nen_z3_k_step=049999_ema.ckpt",
    "s50": "runs/z3/pho_nen_z3_s_step=049999_ema.ckpt",
}
VOC = {"zs010k": "runs/z3/hifigan_zs/g_00010000", "zs050k": "runs/z3/hifigan_zs/g_00050000"}
WEB = {"temperature": 1.0, "cfg_w": 2.0, "cfg_kieu": "mu_tb", "steps": 10, "kr": 0.02, "sway": 0.0, "vocoder": None}
TRAN_VZ, SAN_VZ = 0.844, 0.356          # trần, sàn ECAPA của val_zs (báo cáo mốc tham chiếu 08/12/2026)
DICH_VZ = 80.0                          # đích: % giống trên val_zs -> SECS SAN + 0,8 (TRAN - SAN) = 0,746
PHA = ("z3_0", "b1", "b2", "a1", "a2", "ghep")
# vòng -> (mốc so, các cách xét, ngưỡng Δ SECS ECAPA, ngưỡng Δ CER, cần WavLM > 0, kiểu luật)
LUAT = {
    "z3_0": ("web", ("sway10", "sway16"), 0.01, 0.5, True, "dat"),
    "b1": ("k20", ("s20",), 0.005, 1.0, False, "dung_som"),
    "b2": ("nen400", ("s50",), 0.02, 1.0, True, "dat"),       # sửa 14/12/2026 trước khi đo: bỏ K50, so với nền 400k
    "a1": ("web", ("vz10",), 0.005, 1.0, False, "dung_som"),
    "a2": ("web", ("vz50",), 0.02, 0.5, True, "dat"),
    "ghep": ("web", ("ghep",), None, None, False, "dich"),
}
DO_PHU = {"b2": (("k20", "nen400"), ("s50", "s20"))}        # đo phụ, không xét luật
CO_AB = ("z3_0", "a2", "ghep")                              # vòng có nghe A/B khi đạt


def tag_cua(ck: str, c: dict) -> str:
    """Tên thư mục kết quả của tools_vi/sinh_audio_mau.py cho đúng các cờ dùng ở đây (ten_thu_muc + hau_to_vocoder)."""
    tag = Path(ck).stem.replace("=", "") + "_round"
    tag += f"_s{c['steps']}" if c["steps"] != 10 else ""
    tag += f"_t{c['temperature']:g}"
    tag += f"_cfg{c['cfg_w']:g}-{c['cfg_kieu']}" if c["cfg_w"] != 1.0 else ""
    tag += f"_sw{c['sway']:g}" if c["sway"] else ""
    tag += "_k1_sc"
    tag += f"_kr{c['kr']:g}" if c["kr"] != KHU_RE_MAC_DINH else ""
    tag += f"_hifigan_ft-{c['vocoder']}" if c["vocoder"] else ""
    return tag


def tham_so(c: dict) -> list:
    """Cờ của sinh_audio_mau.py cho một cách (ngoài --ckpt, --tsv, --out, --n, --cpu)."""
    return ["--cach-do-dai", "tb", "--seed-theo-cau", "--khong-khac", "--temperature", f"{c['temperature']:g}",
            "--steps", str(c["steps"]), "--khu-re", f"{c['kr']:g}",
            *(["--cfg-w", f"{c['cfg_w']:g}", "--cfg-kieu", c["cfg_kieu"]] if c["cfg_w"] != 1.0 else []),
            *(["--sway", f"{c['sway']:g}"] if c["sway"] else []),
            *(["--vocoder", "hifigan_ft", "--hifigan-ft", str(ROOT / VOC[c["vocoder"]]), "--nhan-vocoder", c["vocoder"]]
              if c["vocoder"] else [])]


def cac_cach(a) -> list[dict]:
    """Mọi cách của bước Z3: nhãn, mô tả, checkpoint, tham số sinh, các vòng dùng."""
    def c(nhan, mo_ta, ck, pha, **kw):
        cfg = {**WEB, **kw}
        ck_path = CK.get(ck, ck)
        return {"nhan": nhan, "mo_ta": mo_ta, "ck": ck_path, "cfg": cfg, "tag": tag_cua(ck_path, cfg), "pha": list(pha)}

    ds = [
        c("web", "Web hiện tại (ct_abc, T 1,0, CFG mu_tb, khử rè 0,02)", "ct", PHA),
        c("sway10", "Như web, sway −1, 10 bước", "ct", ("z3_0",), sway=-1.0),
        c("sway16", "Như web, sway −1, 16 bước", "ct", ("z3_0",), sway=-1.0, steps=16),
        c("k20", "K, mốc 20k (EMA), cách sinh của web", "k20", ("b1", "b2")),
        c("s20", "S (loss căn chỉnh giọng), mốc 20k (EMA), cách sinh của web", "s20", ("b1", "b2")),
        c("k50", "K, mốc 50k (EMA), cách sinh của web", "k50", ()),      # không train (14/12/2026)
        c("s50", "S (loss căn chỉnh giọng), mốc 50k (EMA), cách sinh của web", "s50", ("b2",)),
        c("nen400", "Mô hình nền 400k, cách sinh của web", "nen400", ("b2",)),
        c("vz10", "Như web, vocoder zero-shot 10k, khử rè 0,00025", "ct", ("a1",), kr=KHU_RE_MAC_DINH, vocoder="zs010k"),
        c("vz50", "Như web, vocoder zero-shot 50k, khử rè 0,00025", "ct", ("a2",), kr=KHU_RE_MAC_DINH, vocoder="zs050k"),
    ]
    if getattr(a, "pha", None) == "ghep" and getattr(a, "lenh", "") == "sinh":
        voc = None if a.ghep_vocoder in (None, "", "none") else a.ghep_vocoder
        if voc and voc not in VOC:
            sys.exit(f"[LỖI] --ghep-vocoder {voc}: chọn một trong {sorted(VOC)} hoặc none")
        kr = KHU_RE_MAC_DINH if voc else 0.02
        mo = (f"Ghép: {Path(CK.get(a.ghep_ck, a.ghep_ck)).stem}, vocoder {voc or 'universal'}, khử rè {kr:g}"
              + (f", sway {a.ghep_sway:g}, {a.ghep_steps} bước" if a.ghep_sway else ""))
        ds.append(c("ghep", mo, a.ghep_ck, ("ghep",), sway=a.ghep_sway, steps=a.ghep_steps, kr=kr, vocoder=voc))
    return ds


def doc_dieu_kien(out: Path) -> dict:
    p = out / "dieu_kien.json"
    if not p.is_file():
        sys.exit(f"[LỖI] chưa có {p}: chạy python matcha_prep/zs_z3.py sinh --pha ... (env matcha_demo) trước")
    return {c["nhan"]: c for c in json.loads(p.read_text(encoding="utf-8"))}


def ghi_dieu_kien(out: Path, cs: list[dict]):
    """Gộp với các cách đã có (giữ các vòng trước), ghi lại."""
    p = out / "dieu_kien.json"
    cu = {c["nhan"]: c for c in json.loads(p.read_text(encoding="utf-8"))} if p.is_file() else {}
    for c in cs:
        if c["nhan"] in cu and cu[c["nhan"]]["tag"] != c["tag"]:
            sys.exit(f"[LỖI] cách {c['nhan']} đã có với tag {cu[c['nhan']]['tag']}, nay là {c['tag']}: dùng thư mục --out khác")
        cu[c["nhan"]] = c
    p.write_text(json.dumps(list(cu.values()), ensure_ascii=False, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ sinh (máy nhà, env matcha_demo)

def cmd_sinh(a):
    out = Path(a.out)
    (out / "val_zs").mkdir(parents=True, exist_ok=True)
    tsv = out / "val_zs_nha.tsv"
    if not tsv.is_file():
        src = Path(a.cau)
        if not src.is_file():
            sys.exit(f"[LỖI] không thấy {src} (246 câu của vòng chẩn đoán)")
        shutil.copy2(src, tsv)
        print(f"[CÂU] chép {src} ({len(zcd.doc_tsv(src))} câu)")
    n_cau = len(zcd.doc_tsv(tsv))
    mong = min(a.n, n_cau) if a.n else n_cau
    tat_ca = cac_cach(a)
    cs = [c for c in tat_ca if a.pha in c["pha"] and (not a.chi or c["nhan"] in a.chi)]
    thieu = sorted({c["ck"] for c in cs if not (ROOT / c["ck"]).is_file()}
                   | {VOC[c["cfg"]["vocoder"]] for c in cs if c["cfg"]["vocoder"]
                      and not (ROOT / VOC[c["cfg"]["vocoder"]]).is_file()})
    if thieu:
        sys.exit(f"[LỖI] thiếu checkpoint (kéo về từ máy thuê theo THUE_MAY.md mục 19): {thieu}")
    ghi_dieu_kien(out, [c for c in tat_ca if a.pha in c["pha"]])
    script = Path(a.goc) / "tools_vi" / "sinh_audio_mau.py"
    env = dict(os.environ, **({} if a.gpu else {"CUDA_VISIBLE_DEVICES": "-1"}))   # "" trên Windows là xóa biến
    t_bd = time.time()
    for k, c in enumerate(cs, 1):
        if zcd.du(out / "val_zs", c["tag"], mong):
            print(f"[{k}/{len(cs)}] {c['nhan']}: đã đủ {mong} câu, bỏ qua", flush=True)
            continue
        cmd = [sys.executable, str(script), "--ckpt", str(ROOT / c["ck"]), "--tsv", str(tsv), "--n", str(a.n),
               "--out", str(out / "val_zs"), *tham_so(c["cfg"]), *([] if a.gpu else ["--cpu"])]
        print(f"\n[{k}/{len(cs)}] {c['nhan']} ({mong} câu): {c['mo_ta']}", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=str(a.goc), env=env)
        if r.returncode != 0:
            sys.exit(f"[LỖI] {c['nhan']} dừng (mã {r.returncode}). Sửa xong chạy lại đúng lệnh này: phần đã xong được bỏ qua")
        if not zcd.du(out / "val_zs", c["tag"], mong):
            sys.exit(f"[LỖI] {c['nhan']}: không thấy đủ {mong} file của {c['tag']} trong {out / 'val_zs'}")
        print(f"[{k}/{len(cs)}] xong sau {(time.time() - t0) / 60:.1f} phút; đã chạy {(time.time() - t_bd) / 60:.1f} phút",
              flush=True)
    print(f"\n[XONG] sinh vòng {a.pha} -> {out}. Bước sau: python matcha_prep/dong_goi_colab_zs.py --kq {out} --out "
          f"\"G:/My Drive/colab_zs_z3\" --trinh zs_z3.py --pha {a.pha}")


# ------------------------------------------------------------------ cache

def nap_cache(out: Path) -> dict:
    """Cache số đo: do/dac_trung.jsonl; thiếu thì dựng từ dac_trung_colab.jsonl (số đo vòng trước, chép về từ Colab), khớp
    theo đường dẫn tương đối sau tên thư mục --out và cỡ file (khóa gồm thời điểm sửa nên đổi máy là lệch)."""
    cache = zs.doc_cache(out / "do" / "dac_trung.jsonl")
    cu = out / "dac_trung_colab.jsonl"
    if not cu.is_file():
        return cache
    n = 0
    moc = f"/{out.name}/"
    for line in cu.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        duong, co, _ = r["k"].rsplit("|", 2)
        duong = duong.replace("\\", "/")
        if moc not in duong:
            continue
        p = out / duong.split(moc, 1)[1]
        if not p.is_file() or p.stat().st_size != int(co):
            continue
        k = zs.khoa(p)
        if k not in cache:
            cache[k] = {**r, "k": k}
            n += 1
    if n:
        print(f"[CACHE] dùng lại {n} bản ghi đo từ {cu.name}", flush=True)
    return cache


def cap_cua(out: Path, dk: dict) -> list[dict]:
    tags = {c["tag"] for c in dk.values()}
    p = out / "val_zs" / "cap.tsv"
    if not p.is_file():
        sys.exit(f"[LỖI] chưa có {p}: chạy zs_z3.py sinh trước")
    return [r for r in zcd.doc_tsv(p) if r["dieu_kien"] in tags and r["loai"] == "cung_nguoi"]


# ------------------------------------------------------------------ do (Colab)

def cmd_do(a):
    if not a.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import danh_gia as dg
    from pipeline import p5_build

    out = Path(a.out)
    dk = doc_dieu_kien(out)
    cap = cap_cua(out, dk)
    if not cap:
        sys.exit(f"[LỖI] chưa có câu sinh trong {out}: chạy zs_z3.py sinh (máy nhà) trước")
    vz = out / "val_zs"
    sinh = sorted({vz / r["file"] for r in cap if (vz / r["file"]).is_file()})
    am = sorted({vz / r["audio_mau_wav"] for r in cap if (vz / r["audio_mau_wav"]).is_file()})
    goc = sorted({vz / "_goc" / f"{r['id']}.wav" for r in cap})
    thieu = [p for p in goc if not p.is_file()] + [vz / r["file"] for r in cap if not (vz / r["file"]).is_file()]
    if thieu:
        sys.exit(f"[LỖI] thiếu {len(thieu)} file, ví dụ {thieu[:3]}")
    tat_ca, can_w, can_asr = sorted(set(sinh + am + goc)), sorted(set(sinh + goc)), sorted(set(sinh + goc))
    path = out / "do" / "dac_trung.jsonl"
    cache = nap_cache(out)
    for p in tat_ca:
        cache.setdefault(zs.khoa(p), {"k": zs.khoa(p)})
    device = "cuda" if a.gpu else "cpu"
    print(f"[ĐO] {len(sinh)} câu sinh ({len(dk)} cách), {len(goc)} câu thật, {len(am)} audio mẫu; thiết bị {device}",
          flush=True)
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
        ref[vz / r["file"]] = r["text_norm"]
        ref[vz / "_goc" / f"{r['id']}.wav"] = r["text_norm"]
    for p in can_asr:
        c = cache[zs.khoa(p)]
        c["hyp"] = p5_build.normalize_text(c["asr"]) if c["asr"] else ""
        c["cer"] = float(dg.cer(ref[p], c["hyp"]))
    zs.luu_cache(path, cache)
    print(f"\n[XONG] đo -> {path}")


# ------------------------------------------------------------------ phan-tich

def so_do_cau(out: Path, cap: list[dict], cache: dict, dk: dict, nhan_xet: list) -> tuple:
    """Số đo từng câu của mỗi cách: SECS cặp ECAPA và WavLM, % giống (trần, sàn theo người như vòng chẩn đoán), CER."""
    import numpy as np

    def V(p: Path, k: str):
        c = cache.get(zs.khoa(p))
        if c is None or k not in c:
            sys.exit(f"[LỖI] chưa đo {p} ({k}), hoặc file đã sinh lại sau khi đo: chạy lại bước đo")
        v = np.asarray(c[k], dtype=np.float64)
        return v / np.linalg.norm(v)

    def cer_cua(p: Path) -> float:
        c = cache.get(zs.khoa(p), {})
        return c["cer"] * 100 if "cer" in c else float("nan")

    vz = out / "val_zs"
    ids = sorted({r["id"] for r in cap})
    nguoi = {r["id"]: r["speaker"] for r in cap}
    goc = {i: vz / "_goc" / f"{i}.wav" for i in ids}
    tn = defaultdict(list)
    for i in ids:
        tn[nguoi[i]].append(i)
    f0 = {s: zs.trung_vi_f0([goc[i] for i in ii]) for s, ii in tn.items()}
    gioi = {s: ("nam" if f < zs.NGUONG_NAM_HZ else "nữ") for s, f in f0.items()}
    theo = {(r["dieu_kien"], r["id"]): r for r in cap}
    m = {n: {} for n in nhan_xet}
    for k in ("ecapa", "wavlm"):
        Eg = {i: V(goc[i], k) for i in ids}
        tran, san, ok = {}, {}, {}
        for i in ids:
            cung = [j for j in tn[nguoi[i]] if j != i]
            la = [j for j in ids if nguoi[j] != nguoi[i] and gioi[nguoi[j]] == gioi[nguoi[i]]]
            ok[i] = bool(la) and bool(cung)
            la = la or [j for j in ids if nguoi[j] != nguoi[i]]
            tran[i] = float(np.mean([Eg[i] @ Eg[j] for j in cung])) if cung else float("nan")
            san[i] = float(np.mean([Eg[i] @ Eg[j] for j in la])) if la else float("nan")
            ok[i] = ok[i] and tran[i] > san[i]
        for n in nhan_xet:
            for i in ids:
                r = theo.get((dk[n]["tag"], i))
                if r is None:
                    continue
                s = float(V(vz / r["file"], k) @ Eg[i])
                m[n].setdefault(i, {})[f"secs_{k}"] = s
                m[n][i][f"giong_{k}"] = (s - san[i]) / (tran[i] - san[i]) * 100 if ok[i] else float("nan")
                m[n][i]["cer"] = cer_cua(vz / r["file"])
    return m, ids, nguoi, goc


def hieu(m, n1, n0, c, chi=None):
    chung = [i for i in m.get(n1, {}) if i in m.get(n0, {}) and (chi is None or chi(i))]
    return zs.tb_ci(m[n1][i][c] - m[n0][i][c] for i in chung)


def la_vz(i: str) -> bool:
    return i.startswith("validation")


def phan_tram_vz(secs: float) -> float:
    return (secs - SAN_VZ) / (TRAN_VZ - SAN_VZ) * 100


def cmd_phan_tich(a):
    out = Path(a.out)
    dk = doc_dieu_kien(out)
    moc, xet, nguong, nguong_cer, can_w, kieu = LUAT[a.pha]
    nhan = [moc, *xet] + [n for cap_ in DO_PHU.get(a.pha, ()) for n in cap_]
    pha_nay = {c["nhan"]: c["pha"] for c in cac_cach(a)}            # vòng theo định nghĩa hiện tại, không theo file cũ
    nhan += [n for n in dk if a.pha in pha_nay.get(n, dk[n]["pha"]) and n not in nhan]
    nhan = [n for n in dict.fromkeys(nhan) if n in dk]
    thieu = [n for n in [moc, *xet] if n not in dk]
    if thieu:
        sys.exit(f"[LỖI] vòng {a.pha} thiếu cách {thieu}: chạy zs_z3.py sinh --pha {a.pha} rồi đo trước")
    cap = cap_cua(out, {n: dk[n] for n in nhan})
    cache = nap_cache(out)
    if not cache:
        sys.exit("[LỖI] chưa có số đo: chạy zs_z3.py do (Colab) trước")
    m, ids, nguoi, goc = so_do_cau(out, cap, cache, dk, nhan)
    cot = ("secs_ecapa", "giong_ecapa", "secs_wavlm", "cer")

    def tong(n, chi=None):
        return {c: zs.tb_ci(x[c] for i, x in m[n].items() if chi is None or chi(i)) for c in cot}

    md = [f"# Bước Z3, vòng {a.pha}: {TIEU_DE[a.pha]}", "",
          f"- Ngày {time.strftime('%Y-%m-%d %H:%M')}; luật trong docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4, phần \"Bước Z3\" "
          "(ghi 12/12/2026, trước khi viết mã và train"
          + ("; luật B2 sửa 14/12/2026, trước khi đo: so với mô hình nền 400k, không train K tới 50k)." if a.pha == "b2"
             else ")."),
          f"- {len(ids)} câu của {len(set(nguoi.values()))} người chưa gặp (val_zs và PAB-U). ± là khoảng tin cậy 95 % theo "
          "câu; so theo cặp câu. % giống val_zs dùng trần 0,844, sàn 0,356 (đích 80 % = SECS 0,746).", "",
          "| Cách sinh | n | SECS ECAPA | % giống ECAPA | SECS WavLM | CER % | SECS ECAPA val_zs | % giống val_zs |",
          "|---|---|---|---|---|---|---|---|"]
    for n in nhan:
        if not m[n]:
            continue
        t, tv = tong(n), tong(n, la_vz)
        md.append(f"| {dk[n]['mo_ta']} | {t['secs_ecapa'][2]} | {zs.f_ci(t['secs_ecapa'])} | {zs.f_ci(t['giong_ecapa'], 0)} | "
                  f"{zs.f_ci(t['secs_wavlm'])} | {zs.f_ci(t['cer'], 1)} | {zs.so(tv['secs_ecapa'][0])} | "
                  f"{zs.so(phan_tram_vz(tv['secs_ecapa'][0]), 0)} |")
    ket = {}
    md += ["", "## Luật", ""]
    if kieu == "dich":
        sv = tong(xet[0], la_vz)["secs_ecapa"][0]
        dat = sv >= SAN_VZ + DICH_VZ / 100 * (TRAN_VZ - SAN_VZ)
        de = hieu(m, xet[0], moc, "secs_ecapa")
        ket[xet[0]] = {"secs_vz": sv, "giong_vz": phan_tram_vz(sv), "dsecs_ecapa": de, "ket_qua": "dat" if dat else "khong"}
        md.append(f"- {dk[xet[0]]['mo_ta']}: SECS val_zs {zs.so(sv)} = {zs.so(phan_tram_vz(sv), 0)} % giống "
                  f"(đích {DICH_VZ:.0f} %): **{'đạt đích' if dat else 'chưa đạt đích'}**. So với web (25 người): Δ SECS "
                  f"{zs.f_ci(de, dau=True)}.")
    else:
        md += [f"| Cách | Δ SECS ECAPA so với {dk[moc]['mo_ta']} | Δ SECS WavLM | Δ CER (điểm) | Δ val_zs | Δ PAB-U | Kết quả |",
               "|---|---|---|---|---|---|---|"]
        for n in xet:
            if not m[n]:
                continue
            de, dw, dc = hieu(m, n, moc, "secs_ecapa"), hieu(m, n, moc, "secs_wavlm"), hieu(m, n, moc, "cer")
            dv = hieu(m, n, moc, "secs_ecapa", la_vz)
            dp = hieu(m, n, moc, "secs_ecapa", lambda i: not la_vz(i))
            if kieu == "dung_som":
                kq = "tiep" if de[0] >= nguong and dc[0] <= nguong_cer else "dung"
                chu = {"tiep": "**train tiếp**", "dung": "**dừng sớm**"}[kq]
            else:
                kq = "dat" if (de[0] >= nguong and de[0] - de[1] > 0 and dc[0] <= nguong_cer
                               and (dw[0] > 0 or not can_w)) else "khong"
                chu = {"dat": "**đạt**", "khong": "không đạt"}[kq]
            ket[n] = {"dsecs_ecapa": de, "dsecs_wavlm": dw, "dcer": dc, "d_val_zs": dv, "d_pabu": dp, "ket_qua": kq}
            md.append(f"| {dk[n]['mo_ta']} | {zs.f_ci(de, dau=True)} | {zs.f_ci(dw, dau=True)} | {zs.f_ci(dc, 1, dau=True)} | "
                      f"{zs.f_ci(dv, dau=True)} | {zs.f_ci(dp, dau=True)} | {chu} |")
        if kieu == "dung_som":
            md += ["", f"Train tiếp khi Δ SECS ECAPA ≥ +{zs.so(nguong)} (điểm ước) và Δ CER ≤ +{zs.so(nguong_cer, 1)} điểm; "
                   "ngược lại dừng sớm."]
        else:
            md += ["", f"Đạt khi Δ SECS ECAPA ≥ +{zs.so(nguong, 2)} với cận dưới > 0, Δ CER ≤ +{zs.so(nguong_cer, 1)} điểm"
                   + (", Δ SECS WavLM > 0" if can_w else "") + "."]
        for n1, n0 in DO_PHU.get(a.pha, ()):
            if m.get(n1) and m.get(n0):
                md.append(f"- Đo phụ, không xét luật: {dk[n1]['mo_ta']} so với {dk[n0]['mo_ta']}: Δ SECS ECAPA "
                          f"{zs.f_ci(hieu(m, n1, n0, 'secs_ecapa'), dau=True)}, Δ WavLM "
                          f"{zs.f_ci(hieu(m, n1, n0, 'secs_wavlm'), dau=True)}, Δ CER {zs.f_ci(hieu(m, n1, n0, 'cer'), 1, dau=True)}.")
    dat = sorted((n for n, v in ket.items() if v["ket_qua"] == "dat"), key=lambda n: -ket[n]["dsecs_ecapa"][0])
    c_sao = dat[0] if dat else None
    if a.pha in CO_AB and c_sao and kieu != "dich":
        md.append(f"- Cách đạt tốt nhất: **{dk[c_sao]['mo_ta']}** → nghe A/B mù 10 cặp (`python matcha_prep/zs_z3.py nghe-ab "
                  f"--pha {a.pha}`); áp dụng nếu không thua nhiều hơn thắng.")
    elif a.pha == "ghep" and c_sao:
        md.append("- Đạt đích → nghe A/B mù 10 cặp với web (`python matcha_prep/zs_z3.py nghe-ab --pha ghep`).")
    tt = {"pha": a.pha, "luat": LUAT[a.pha][:5], "ket": ket, "c_sao": c_sao, "moc": moc,
          "tag": {n: dk[n]["tag"] for n in nhan}, "mo_ta": {n: dk[n]["mo_ta"] for n in nhan},
          "tong": {n: {c: tong(n)[c] for c in cot} for n in nhan if m[n]}}
    (out / f"bao_cao_z3_{a.pha}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for ten in (f"tom_tat_{a.pha}.json", "tom_tat.json"):
        (out / ten).write_text(json.dumps(tt, ensure_ascii=False, indent=1), encoding="utf-8")
    nhan_cua = {dk[n]["tag"]: n for n in nhan}
    zs.trang_nghe(out, cap, [], nhan_cua, {n: dk[n]["mo_ta"] for n in nhan}, [n for n in nhan if m[n]], ids, goc, {},
                  so_cau=10)
    p = out / "nghe.html"
    if p.is_file():
        p.write_text(p.read_text(encoding="utf-8").replace("zero-shot tầng 1", f"bước Z3, vòng {a.pha}")
                     .replace("val_zs: người chưa gặp", "25 người chưa gặp"), encoding="utf-8")
    print("\n".join(md))
    print(f"\n[XONG] {out / f'bao_cao_z3_{a.pha}.md'}, {out / 'tom_tat.json'}, {out / 'nghe.html'}")


TIEU_DE = {
    "z3_0": "sway sampling trên web (không thuê máy)",
    "b1": "dừng sớm của loss căn chỉnh giọng ở mốc 20k (S so với K)",
    "b2": "luật B2 của loss căn chỉnh giọng ở mốc 50k (S so với mô hình nền 400k)",
    "a1": "dừng sớm của vocoder zero-shot ở mốc 10k",
    "a2": "luật A2 (G5) của vocoder zero-shot ở mốc 50k",
    "ghep": "cấu hình web sau Z3 so với đích 80 %",
}


# ------------------------------------------------------------------ nghe-ab

def cmd_nghe_ab(a):
    out = Path(a.out)
    p = out / f"tom_tat_{a.pha}.json"
    if not p.is_file():
        sys.exit(f"[LỖI] chưa có {p}: chép tom_tat_{a.pha}.json từ My Drive/colab_zs_z3/ket_qua về {out} trước")
    tt = json.loads(p.read_text(encoding="utf-8"))
    if a.pha not in CO_AB or not tt.get("c_sao"):
        sys.exit(f"[KHÔNG CẦN] vòng {a.pha} không có cách nào đạt (hoặc không có nghe A/B): web giữ nguyên")
    moi = tt["c_sao"]
    cap = [r for r in zcd.doc_tsv(out / "val_zs" / "cap.tsv") if r["loai"] == "cung_nguoi"]
    theo = defaultdict(dict)
    for r in cap:
        theo[r["dieu_kien"]][r["id"]] = r
    t_moi, t_cu = theo[tt["tag"][moi]], theo[tt["tag"]["web"]]
    chung = sorted(set(t_moi) & set(t_cu))
    tn = defaultdict(list)
    for i in chung:
        tn[t_cu[i]["speaker"]].append(i)
    rng = random.Random(a.seed)
    nguoi = rng.sample(sorted(tn), min(a.so_cap, len(tn)))
    thu = [rng.choice(sorted(tn[s])) for s in nguoi]
    d = out / f"nghe_ab_{a.pha}"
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
    mo_ta = tt["mo_ta"].get(moi, moi)
    trang = (zcd.TRANG_AB.replace("__DATA__", json.dumps(data, ensure_ascii=False))
             .replace("__TEN__", json.dumps({"moi": moi, "moi_mo_ta": mo_ta}, ensure_ascii=False)))
    (d / "index.html").write_text(trang, encoding="utf-8")
    print(f"[XONG] {d / 'index.html'}: {len(data)} cặp, {mo_ta} so với web, mỗi cặp một người khác nhau. Mở bằng trình "
          "duyệt, nghe hết, bấm \"Xem kết quả\", tải CSV gửi lại. Ghi thêm nhận xét nếu bản nào bị rè.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lenh", choices=["sinh", "do", "phan-tich", "nghe-ab"])
    ap.add_argument("--pha", choices=PHA, default="z3_0", help="Vòng: z3_0, b1, b2, a1, a2, ghep")
    ap.add_argument("--out", default=str(ROOT / "do_zs_z3"))
    ap.add_argument("--cau", default=str(ROOT / "_luu_tru" / "do_cu" / "do_zs_chan_doan" / "val_zs_nha.tsv"),
                    help="sinh lần đầu: bảng 246 câu của vòng chẩn đoán")
    ap.add_argument("--goc", default=str(ROOT / "_demo_moi"), help="Cây Matcha có tools_vi")
    ap.add_argument("--chi", nargs="*", default=[], help="sinh: chỉ các cách này (nhãn)")
    ap.add_argument("--n", type=int, default=0, help="sinh: số câu (0 = cả 246; nhỏ hơn chỉ để chạy thử)")
    ap.add_argument("--gpu", action="store_true", help="Cho dùng GPU (mặc định chỉ CPU)")
    ap.add_argument("--ghep-ck", default="ct", help="ghep: khóa CK (ct, s50, ...) hoặc đường dẫn checkpoint tính từ gốc dự án")
    ap.add_argument("--ghep-vocoder", default="none", help="ghep: zs050k, zs010k hoặc none (universal + khử rè 0,02)")
    ap.add_argument("--ghep-sway", type=float, default=0.0, help="ghep: hệ số sway (0 = tắt)")
    ap.add_argument("--ghep-steps", type=int, default=10, help="ghep: số bước ODE")
    ap.add_argument("--rieng", nargs="*", default=[], help="(notebook Colab truyền vào; không dùng)")
    ap.add_argument("--asr-model", default="vinai/PhoWhisper-medium")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--so-cap", type=int, default=10, help="nghe-ab: số cặp (mỗi cặp một người)")
    ap.add_argument("--seed", type=int, default=0, help="nghe-ab: seed chọn câu và thứ tự A/B")
    a = ap.parse_args()
    {"sinh": cmd_sinh, "do": cmd_do, "phan-tich": cmd_phan_tich, "nghe-ab": cmd_nghe_ab}[a.lenh](a)


if __name__ == "__main__":
    main()
